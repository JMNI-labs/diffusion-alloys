"""256-byte-aligned flat ``STATE_ROWS`` layout for single- and multi-modal diffusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

STATE_ROW_ALIGN_BYTES: int = 256


def align_up(value: int, alignment: int) -> int:
    """Round non-negative ``value`` up to a positive multiple of ``alignment``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"value must be a non-negative integer, got {value!r}")
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0:
        raise ValueError(f"alignment must be a positive integer, got {alignment!r}")
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True, slots=True)
class StateRegionSpec:
    """Requested logical region inside a flat diffusion ``STATE_ROWS`` row."""

    name: str
    size_bytes: int
    dtype: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("StateRegionSpec.name must be non-empty")
        if not self.dtype or not self.dtype.strip():
            raise ValueError(f"StateRegionSpec {self.name!r} dtype must be non-empty")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes <= 0:
            raise ValueError(
                f"StateRegionSpec {self.name!r} size_bytes must be a positive int, "
                f"got {self.size_bytes!r}"
            )


@dataclass(frozen=True, slots=True)
class PlacedStateRegion:
    """Resolved aligned byte placement for one region inside a ``STATE_ROWS`` row."""

    name: str
    offset_bytes: int
    size_bytes: int
    aligned_size_bytes: int
    dtype: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.dtype:
            raise ValueError("PlacedStateRegion name and dtype must be non-empty")
        if self.offset_bytes < 0 or self.offset_bytes % STATE_ROW_ALIGN_BYTES != 0:
            raise ValueError(
                f"PlacedStateRegion {self.name!r} offset_bytes ({self.offset_bytes}) "
                f"must be a non-negative multiple of {STATE_ROW_ALIGN_BYTES}"
            )
        if self.size_bytes <= 0:
            raise ValueError(
                f"PlacedStateRegion {self.name!r} size_bytes must be positive"
            )
        if self.aligned_size_bytes < self.size_bytes or self.aligned_size_bytes % STATE_ROW_ALIGN_BYTES != 0:
            raise ValueError(
                f"PlacedStateRegion {self.name!r} aligned_size_bytes ({self.aligned_size_bytes}) "
                f"must be >= size_bytes ({self.size_bytes}) and a multiple of {STATE_ROW_ALIGN_BYTES}"
            )

    @property
    def end_bytes(self) -> int:
        return self.offset_bytes + self.size_bytes

    @property
    def aligned_end_bytes(self) -> int:
        return self.offset_bytes + self.aligned_size_bytes


@dataclass(frozen=True, slots=True)
class DiffusionStateLayout:
    """Complete flat ``STATE_ROWS`` pool layout ``[total_rows, row_bytes]``.

    Row partitioning mirrors ``superalloy``'s ``ContinuationPool`` ABI:
    - ``row 0``: immutable zeroed null row for inactive/padded lanes.
    - ``1 ..= max_active``: dedicated active generation slots (each holding
      video/image latents, optional audio latents, conditioning tensors,
      schedule table, and RNG/step metadata).
    """

    regions: tuple[PlacedStateRegion, ...]
    row_bytes: int
    max_active: int
    null_row_index: int = 0
    alignment_bytes: int = STATE_ROW_ALIGN_BYTES

    def __post_init__(self) -> None:
        if self.null_row_index != 0:
            raise ValueError(
                f"DiffusionStateLayout null_row_index must be 0, got {self.null_row_index}"
            )
        if self.alignment_bytes <= 0 or self.alignment_bytes % STATE_ROW_ALIGN_BYTES != 0:
            raise ValueError(
                f"alignment_bytes ({self.alignment_bytes}) must be a positive multiple "
                f"of {STATE_ROW_ALIGN_BYTES}"
            )
        if isinstance(self.max_active, bool) or not isinstance(self.max_active, int) or self.max_active <= 0:
            raise ValueError(f"max_active must be a positive int, got {self.max_active!r}")
        if self.row_bytes <= 0 or self.row_bytes % self.alignment_bytes != 0:
            raise ValueError(
                f"row_bytes ({self.row_bytes}) must be a positive multiple of "
                f"alignment_bytes ({self.alignment_bytes})"
            )
        if not self.regions:
            raise ValueError("DiffusionStateLayout must declare at least one region")

        seen: set[str] = set()
        ordered = sorted(self.regions, key=lambda r: r.offset_bytes)
        prev_end = 0
        for region in ordered:
            if region.name in seen:
                raise ValueError(f"Duplicate state region name: {region.name!r}")
            seen.add(region.name)
            if region.offset_bytes % self.alignment_bytes != 0:
                raise ValueError(
                    f"Region {region.name!r} offset_bytes ({region.offset_bytes}) "
                    f"is not aligned to {self.alignment_bytes} bytes"
                )
            if region.offset_bytes < prev_end:
                raise ValueError(
                    f"Region {region.name!r} overlaps previous region at offset {region.offset_bytes}"
                )
            if region.aligned_end_bytes > self.row_bytes:
                raise ValueError(
                    f"Region {region.name!r} aligned end ({region.aligned_end_bytes}) "
                    f"exceeds row_bytes ({self.row_bytes})"
                )
            prev_end = region.aligned_end_bytes

    @property
    def execution_rows(self) -> int:
        return self.max_active

    @property
    def execution_row_range(self) -> range:
        return range(1, 1 + self.max_active)

    @property
    def total_rows(self) -> int:
        """Row 0 (immutable null row) + ``max_active`` execution rows."""
        return 1 + self.max_active

    @property
    def total_bytes(self) -> int:
        return self.total_rows * self.row_bytes

    def row_byte_offset(self, row_index: int) -> int:
        """64-bit byte offset for ``row_index`` inside ``STATE_ROWS``."""
        if not (0 <= row_index < self.total_rows):
            raise IndexError(
                f"STATE_ROWS row_index {row_index} out of range [0, {self.total_rows})"
            )
        return row_index * self.row_bytes

    def region_by_name(self, name: str) -> PlacedStateRegion:
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(f"Unknown STATE_ROWS region: {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "null_row_index": self.null_row_index,
            "alignment_bytes": self.alignment_bytes,
            "max_active": self.max_active,
            "total_rows": self.total_rows,
            "row_bytes": self.row_bytes,
            "total_bytes": self.total_bytes,
            "regions": [
                {
                    "name": r.name,
                    "offset_bytes": r.offset_bytes,
                    "size_bytes": r.size_bytes,
                    "aligned_size_bytes": r.aligned_size_bytes,
                    "dtype": r.dtype,
                    "description": r.description,
                }
                for r in self.regions
            ],
        }


def build_diffusion_state_layout(
    regions: Sequence[StateRegionSpec],
    *,
    max_active: int = 1,
    alignment: int = STATE_ROW_ALIGN_BYTES,
) -> DiffusionStateLayout:
    """Pack ``regions`` into a 256-byte-aligned flat ``STATE_ROWS`` layout.

    Reserves row 0 as the immutable null row and allocates ``max_active``
    execution rows (indices ``1..=max_active``) of identical ``row_bytes``.
    """
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0 or alignment % STATE_ROW_ALIGN_BYTES != 0:
        raise ValueError(
            f"alignment must be a positive multiple of {STATE_ROW_ALIGN_BYTES}, got {alignment!r}"
        )
    if not regions:
        raise ValueError("regions must be non-empty")

    placed: list[PlacedStateRegion] = []
    seen_names: set[str] = set()
    offset = 0
    for spec in regions:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate StateRegionSpec name: {spec.name!r}")
        seen_names.add(spec.name)
        aligned_size = align_up(spec.size_bytes, alignment)
        placed.append(
            PlacedStateRegion(
                name=spec.name,
                offset_bytes=offset,
                size_bytes=spec.size_bytes,
                aligned_size_bytes=aligned_size,
                dtype=spec.dtype,
                description=spec.description,
            )
        )
        offset += aligned_size

    return DiffusionStateLayout(
        regions=tuple(placed),
        row_bytes=offset,
        max_active=max_active,
        null_row_index=0,
        alignment_bytes=alignment,
    )
