"""Offline resolution parsing, bucket snapping, and shared denoise graph grouping."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

_RES_PATTERN = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")


class ResolutionLike(Protocol):
    """Protocol for any resolution or bucket object carrying positive width/height."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...


T_Bucket = TypeVar("T_Bucket", bound=ResolutionLike)


def _require_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class Resolution:
    """Immutable pixel resolution ``(width, height)``."""

    width: int
    height: int

    def __post_init__(self) -> None:
        _require_positive_int("width", self.width)
        _require_positive_int("height", self.height)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def canonical_size(self) -> str:
        return f"{self.width}x{self.height}"

    def __str__(self) -> str:
        return self.canonical_size


def parse_resolution(spec: str) -> Resolution:
    """Parse a ``WxH`` resolution string such as ``'1024x1024'`` or ``'1280X720'``."""
    if not isinstance(spec, str):
        raise ValueError(f"Resolution spec must be a string, got {type(spec).__name__}")
    match = _RES_PATTERN.match(spec)
    if match is None:
        raise ValueError(
            f"Invalid resolution specification {spec!r}; expected '<width>x<height>'"
        )
    width = int(match.group(1))
    height = int(match.group(2))
    return Resolution(width=width, height=height)


def _coerce_resolution(value: str | ResolutionLike | tuple[int, int]) -> Resolution:
    if isinstance(value, Resolution):
        return value
    if isinstance(value, str):
        return parse_resolution(value)
    if isinstance(value, tuple) and len(value) == 2:
        return Resolution(width=value[0], height=value[1])
    if hasattr(value, "width") and hasattr(value, "height"):
        return Resolution(width=value.width, height=value.height)
    raise ValueError(f"Unsupported resolution value: {value!r}")


def snap_resolution(
    requested: str | ResolutionLike | tuple[int, int],
    buckets: Sequence[T_Bucket],
    reference_size: str | ResolutionLike | tuple[int, int] | None = None,
) -> T_Bucket:
    """Snap ``'auto'`` or an arbitrary ``WxH`` size to the nearest prepared bucket.

    Selection minimizes a deterministic weighted log-space distance favoring
    aspect-ratio preservation (weight 4.0) with log-area matching (weight 1.0),
    returning exact ``(width, height)`` matches immediately. When ``requested``
    is ``'auto'``, ``reference_size`` is matched if provided; otherwise the
    first bucket in ``buckets`` (the recipe's default bucket) is returned.
    """
    if not buckets:
        raise ValueError("buckets must be non-empty")

    if isinstance(requested, str) and requested.strip().lower() == "auto":
        if reference_size is None:
            return buckets[0]
        target = _coerce_resolution(reference_size)
    else:
        target = _coerce_resolution(requested)

    for bucket in buckets:
        if bucket.width == target.width and bucket.height == target.height:
            return bucket

    target_ar = target.width / target.height
    target_area = float(target.width * target.height)

    best_bucket = buckets[0]
    best_key: tuple[float, float, float, int] | None = None
    for idx, bucket in enumerate(buckets):
        b_ar = bucket.width / bucket.height
        b_area = float(bucket.width * bucket.height)
        ar_err = abs(math.log(b_ar / target_ar))
        area_err = abs(math.log(b_area / target_area))
        score = 4.0 * ar_err + area_err
        key = (score, ar_err, area_err, idx)
        if best_key is None or key < best_key:
            best_key = key
            best_bucket = bucket
    return best_bucket


def latent_token_count(
    bucket: ResolutionLike,
    spatial_downsample: int = 8,
    patch_size: int = 2,
    temporal_downsample: int = 1,
) -> int:
    """Compute the exact DiT latent token count for a resolution/video bucket."""
    _require_positive_int("spatial_downsample", spatial_downsample)
    _require_positive_int("patch_size", patch_size)
    _require_positive_int("temporal_downsample", temporal_downsample)

    stride = spatial_downsample * patch_size
    width = _require_positive_int("bucket.width", bucket.width)
    height = _require_positive_int("bucket.height", bucket.height)
    if width % stride != 0 or height % stride != 0:
        raise ValueError(
            f"Bucket {width}x{height} is not divisible by spatial stride "
            f"{stride} (spatial_downsample={spatial_downsample}, patch_size={patch_size})"
        )

    frames = getattr(bucket, "frames", 1)
    _require_positive_int("bucket.frames", frames)
    if frames == 1:
        latent_frames = 1
    else:
        if (frames - 1) % temporal_downsample != 0:
            raise ValueError(
                f"Video bucket frames={frames} must satisfy (frames - 1) % "
                f"temporal_downsample == 0 (temporal_downsample={temporal_downsample})"
            )
        latent_frames = 1 + (frames - 1) // temporal_downsample

    return latent_frames * (width // stride) * (height // stride)


def group_shared_denoise_buckets(
    buckets: Sequence[T_Bucket],
    spatial_downsample: int = 8,
    patch_size: int = 2,
    temporal_downsample: int = 1,
) -> dict[int, tuple[T_Bucket, ...]]:
    """Group buckets with identical latent token counts onto shared ``DIFFUSION_DENOISE`` graphs.

    Buckets that map to the exact same DiT sequence length (for example,
    ``1280x768`` and ``768x1280``, or ``1024x1024`` and ``2048x512``) reuse one
    prepared denoise graph while keeping resolution-specific RoPE/VAE bindings.
    Returns a dict keyed by ascending latent token count.
    """
    grouped: dict[int, list[T_Bucket]] = {}
    for bucket in buckets:
        tokens = latent_token_count(
            bucket,
            spatial_downsample=spatial_downsample,
            patch_size=patch_size,
            temporal_downsample=temporal_downsample,
        )
        grouped.setdefault(tokens, []).append(bucket)
    return {tokens: tuple(grouped[tokens]) for tokens in sorted(grouped)}
