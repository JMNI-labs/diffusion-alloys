"""Core immutable declarations for ``diffusion-alloys`` recipes and runtime contracts.

All types here are pure-Python frozen dataclasses with zero dependency on
``alloys``, ``torch``, ``diffusers``, or ``transformers``, while remaining
structurally compatible with ``smelt.cli.main(..., recipes=...)`` inspection
attributes (``name``, ``canonical_model_id``, ``status``, ``is_implemented``,
``implemented_module``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from diffusion_alloys.components.compact import (
    CODEC_RAW,
    CompactMode,
)

INGOT_PAGE_ALIGN_BYTES: int = 16_384
METAL4_STRIDE_ALIGN_BYTES: int = 128

_FORBIDDEN_NIBBLE_CODEC_TOKENS: tuple[str, ...] = ("e2m1", "nibble_huff", "fp4_huff")


class DiffusionRecipeStatus(StrEnum):
    """Honest maturity tier for each registered diffusion recipe."""

    VERIFIED = "verified"
    EXPORTER_READY = "exporter_ready"
    SPEC_ONLY = "spec_only"
    PLANNED = "planned"

    @property
    def is_implemented(self) -> bool:
        """True for any recipe with an implemented planner module (non-PLANNED)."""
        return self is not DiffusionRecipeStatus.PLANNED

    @property
    def has_exporter(self) -> bool:
        """True for recipes that ship a real Metal 4 exporter."""
        return self in (
            DiffusionRecipeStatus.VERIFIED,
            DiffusionRecipeStatus.EXPORTER_READY,
        )

    @property
    def is_verified(self) -> bool:
        """True only for recipes with a real-checkpoint live serving receipt."""
        return self is DiffusionRecipeStatus.VERIFIED


class DiffusionModality(StrEnum):
    """Primary generation modality for a diffusion recipe."""

    IMAGE = "image"
    IMAGE_EDIT = "image-edit"
    AUDIO_VIDEO = "audio-video"


@dataclass(frozen=True, slots=True)
class IterationBoundsSpec:
    """Verified step-count, CFG guidance, and flow-shift bounds for a recipe."""

    default_steps: int
    min_steps: int
    max_steps: int
    default_guidance_scale: float
    min_guidance_scale: float = 1.0
    max_guidance_scale: float = 15.0
    default_shift: float = 1.0
    supports_cfg: bool = True
    source: str = ""

    def __post_init__(self) -> None:
        for field_name, val in (
            ("min_steps", self.min_steps),
            ("default_steps", self.default_steps),
            ("max_steps", self.max_steps),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"IterationBoundsSpec.{field_name} must be an int >= 1, got {val!r}")
        if not (self.min_steps <= self.default_steps <= self.max_steps):
            raise ValueError(
                f"Step bounds violated: min={self.min_steps}, default={self.default_steps}, "
                f"max={self.max_steps}"
            )
        for field_name, fval in (
            ("min_guidance_scale", self.min_guidance_scale),
            ("default_guidance_scale", self.default_guidance_scale),
            ("max_guidance_scale", self.max_guidance_scale),
            ("default_shift", self.default_shift),
        ):
            if not math.isfinite(fval):
                raise ValueError(f"IterationBoundsSpec.{field_name} must be finite, got {fval!r}")
        if self.min_guidance_scale < 0.0:
            raise ValueError(
                f"min_guidance_scale must be >= 0.0, got {self.min_guidance_scale}"
            )
        if not (self.min_guidance_scale <= self.default_guidance_scale <= self.max_guidance_scale):
            raise ValueError(
                f"Guidance bounds violated: min={self.min_guidance_scale}, "
                f"default={self.default_guidance_scale}, max={self.max_guidance_scale}"
            )
        if self.default_shift <= 0.0:
            raise ValueError(f"default_shift must be > 0.0, got {self.default_shift}")
        if not self.source.strip():
            raise ValueError(
                "IterationBoundsSpec.source must document the verified upstream reference"
            )


@dataclass(frozen=True, slots=True)
class ResolutionBucket:
    """Single prepared spatial (and optional temporal/audio) generation bucket."""

    width: int
    height: int
    frames: int = 1
    fps: float | None = None
    audio_sample_rate: int | None = None
    label: str = ""

    def __post_init__(self) -> None:
        for field_name, val in (
            ("width", self.width),
            ("height", self.height),
            ("frames", self.frames),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(
                    f"ResolutionBucket.{field_name} must be a positive int, got {val!r}"
                )
        if self.fps is not None and (not math.isfinite(self.fps) or self.fps <= 0.0):
            raise ValueError(f"ResolutionBucket.fps must be finite and > 0, got {self.fps!r}")
        if self.audio_sample_rate is not None and (
            isinstance(self.audio_sample_rate, bool)
            or not isinstance(self.audio_sample_rate, int)
            or self.audio_sample_rate <= 0
        ):
            raise ValueError(
                f"ResolutionBucket.audio_sample_rate must be a positive int, "
                f"got {self.audio_sample_rate!r}"
            )

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def canonical_size(self) -> str:
        if self.frames > 1:
            return f"{self.width}x{self.height}x{self.frames}f"
        return f"{self.width}x{self.height}"


@dataclass(frozen=True, slots=True)
class DiffusionQuantArm:
    """Export quantization arm across DiT, text encoder, and VAE(s)."""

    name: str
    description: str
    dit_precision: str
    text_encoder_precision: str
    vae_precision: str
    audio_vae_precision: str | None = None
    weight_group_size: int | None = None
    weight_bits_per_param: float = 16.0
    scale_dtype: str | None = None
    compact_mode: CompactMode = CompactMode.OFF
    stride_align_bytes: int = METAL4_STRIDE_ALIGN_BYTES
    payload_align_bytes: int = INGOT_PAGE_ALIGN_BYTES

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("DiffusionQuantArm.name must be non-empty")
        if not self.dit_precision or not self.text_encoder_precision or not self.vae_precision:
            raise ValueError("DiffusionQuantArm precisions must be non-empty")
        if not math.isfinite(self.weight_bits_per_param) or self.weight_bits_per_param <= 0.0:
            raise ValueError(
                f"weight_bits_per_param must be positive, got {self.weight_bits_per_param!r}"
            )
        if not isinstance(self.compact_mode, CompactMode):
            raise ValueError(
                f"compact_mode must be a CompactMode enum, got {self.compact_mode!r}"
            )
        if self.stride_align_bytes != METAL4_STRIDE_ALIGN_BYTES:
            raise ValueError(
                f"Metal 4 outer stride alignment must be {METAL4_STRIDE_ALIGN_BYTES} bytes, "
                f"got {self.stride_align_bytes}"
            )
        if self.payload_align_bytes != INGOT_PAGE_ALIGN_BYTES:
            raise ValueError(
                f"ingot payload alignment must be {INGOT_PAGE_ALIGN_BYTES} bytes, "
                f"got {self.payload_align_bytes}"
            )
        dit_norm = self.dit_precision.lower()
        if dit_norm in ("mxfp4", "mxfp8") and self.weight_group_size != 32:
            raise ValueError(f"OCP {dit_norm.upper()} requires weight_group_size == 32")
        if dit_norm == "nvfp4" and self.weight_group_size != 16:
            raise ValueError("NVFP4 requires weight_group_size == 16")


@dataclass(frozen=True, slots=True)
class CompactProfile:
    """Lossless ``superalloy-lossless`` codec profile declared for a diffusion recipe."""

    mode: CompactMode
    dit_codec: str
    text_encoder_codec: str
    vae_codec: str
    scale_codec: str | None = None
    audio_vae_codec: str | None = None
    nibble_codec: str = CODEC_RAW
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.mode, CompactMode):
            raise ValueError(f"CompactProfile.mode must be a CompactMode, got {self.mode!r}")
        for field_name, val in (
            ("dit_codec", self.dit_codec),
            ("text_encoder_codec", self.text_encoder_codec),
            ("vae_codec", self.vae_codec),
            ("nibble_codec", self.nibble_codec),
        ):
            if not val or not val.strip():
                raise ValueError(f"CompactProfile.{field_name} must be non-empty")
        if self.nibble_codec != CODEC_RAW:
            raise ValueError(
                f"E2M1 4-bit nibbles are NO-GO for lossless compression; "
                f"nibble_codec must be {CODEC_RAW!r}, got {self.nibble_codec!r}"
            )
        dit_lower = self.dit_codec.lower()
        for forbidden in _FORBIDDEN_NIBBLE_CODEC_TOKENS:
            if forbidden in dit_lower:
                raise ValueError(
                    f"CompactProfile.dit_codec must not claim E2M1 nibble compression: "
                    f"{self.dit_codec!r}"
                )


@dataclass(frozen=True, slots=True)
class DiffusionRecipeDeclaration:
    """Explicit registry entry for an official diffusion model recipe.

    Preserves ``smelt.cli.main`` inspection attributes (``name``,
    ``canonical_model_id``, ``status``, ``is_implemented``,
    ``implemented_module``) while carrying diffusion-native geometry and
    modality metadata.
    """

    name: str
    rung: int
    stage: str
    milestone: str
    status: DiffusionRecipeStatus
    modality: DiffusionModality
    canonical_model_id: str
    pipeline_classes: tuple[str, ...]
    dit_architecture: str
    text_encoder: str
    vae_architecture: str
    iteration_bounds: IterationBoundsSpec
    resolution_buckets: tuple[ResolutionBucket, ...]
    quant_arms: tuple[DiffusionQuantArm, ...]
    compact_profile: CompactProfile
    supported_modalities: tuple[DiffusionModality, ...] = ()
    audio_vae_architecture: str | None = None
    supports_rgba: bool = False
    supports_multi_ref: bool = False
    implemented_module: str | None = None
    notes: str = ""
    build_prepared_artifacts: Callable[..., Any] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("DiffusionRecipeDeclaration.name must be non-empty")
        if isinstance(self.rung, bool) or not isinstance(self.rung, int) or self.rung < 0:
            raise ValueError(f"Recipe {self.name!r} rung must be a non-negative int")
        if not self.canonical_model_id or "/" not in self.canonical_model_id:
            raise ValueError(
                f"Recipe {self.name!r} canonical_model_id must be a valid repo id, "
                f"got {self.canonical_model_id!r}"
            )
        if not self.pipeline_classes:
            raise ValueError(f"Recipe {self.name!r} must declare at least one pipeline class")
        if not self.resolution_buckets:
            raise ValueError(f"Recipe {self.name!r} must declare at least one ResolutionBucket")
        if not self.quant_arms:
            raise ValueError(f"Recipe {self.name!r} must declare at least one DiffusionQuantArm")

        if self.supported_modalities:
            if self.modality not in self.supported_modalities:
                raise ValueError(
                    f"Recipe {self.name!r} primary modality {self.modality.value!r} "
                    f"must appear in supported_modalities"
                )
        else:
            object.__setattr__(self, "supported_modalities", (self.modality,))

        if self.modality is DiffusionModality.AUDIO_VIDEO and not self.audio_vae_architecture:
            raise ValueError(
                f"Audio-video recipe {self.name!r} must declare audio_vae_architecture"
            )

        if self.status is DiffusionRecipeStatus.PLANNED:
            if self.implemented_module is not None:
                raise ValueError(
                    f"Planned recipe stub {self.name!r} must have implemented_module=None"
                )
        else:
            if not self.implemented_module:
                raise ValueError(
                    f"Recipe {self.name!r} with status {self.status.value!r} "
                    f"must specify implemented_module"
                )

    @property
    def is_implemented(self) -> bool:
        return self.status.is_implemented

    @property
    def has_exporter(self) -> bool:
        return self.status.has_exporter

    @property
    def is_verified(self) -> bool:
        return self.status.is_verified

    def supports_modality(self, modality: DiffusionModality) -> bool:
        return modality in self.supported_modalities

    def get_arm(self, arm_name: str) -> DiffusionQuantArm:
        for arm in self.quant_arms:
            if arm.name == arm_name:
                return arm
        available = ", ".join(a.name for a in self.quant_arms) or "<none>"
        raise KeyError(
            f"Unknown quant arm {arm_name!r} for recipe {self.name!r} (available: {available})"
        )
