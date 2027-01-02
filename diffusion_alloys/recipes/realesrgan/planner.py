"""Offline geometry, workspace planner, and Contract-v4 builder for ``RealESRGAN_x2plus``.

Models the single-pass 2x spatial ``RRDBNet`` upscaler:
- ``pixel_unshuffle(2)`` -> ``conv_first(12 -> 64)``
- 23 RRDBs (69 RDBs x 5 convs = 345 dense-concat 3x3 convs; channels ``64/96/128/160 -> 32``, ``192 -> 64``)
- ``conv_body(64 -> 64)`` -> 2x nearest + ``conv_up1(64 -> 64)`` -> 2x nearest + ``conv_up2(64 -> 64)``
- ``conv_hr(64 -> 64)`` -> ``conv_last(64 -> 3)`` + optional separable 8-tap Lanczos4 (a=4) 2x blend

Strictly offline-isolated: zero imports of ``torch``, ``diffusers``,
``transformers``, ``spandrel``, ``cv2``, ``mlx``, or ``alloys``, and zero
environment-variable toggles. ``smelt.preparation`` is imported lazily only
inside :func:`build_realesrgan_prepared_artifacts`.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from diffusion_alloys.components.compact import CompactMode
from diffusion_alloys.components.state import (
    STATE_ROW_ALIGN_BYTES,
    StateRegionSpec,
    align_up,
    build_diffusion_state_layout,
)
from diffusion_alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    ResolutionBucket,
)

# ---------------------------------------------------------------------------
# Authoritative RealESRGAN_x2plus (RRDBNet) architecture constants
# ---------------------------------------------------------------------------

REALESRGAN_NUM_BLOCKS: int = 23
REALESRGAN_RDBS_PER_BLOCK: int = 3
REALESRGAN_CONVS_PER_RDB: int = 5
REALESRGAN_NUM_FEAT: int = 64
REALESRGAN_NUM_GROW_CH: int = 32
REALESRGAN_SCALE: int = 2
REALESRGAN_IN_CHANNELS: int = 3
REALESRGAN_OUT_CHANNELS: int = 3
REALESRGAN_RDB_RES_SCALE: float = 0.2
REALESRGAN_RRDB_RES_SCALE: float = 0.2
REALESRGAN_LEAKY_RELU_SLOPE: float = 0.2
REALESRGAN_DEFAULT_LANCZOS_BLEND: float = 0.0
REALESRGAN_DEFAULT_RDB_STRIP_H: int = 60
REALESRGAN_DEFAULT_TARGET_TILES: int = 65_536

REALESRGAN_RDB_CIN: tuple[int, ...] = (64, 96, 128, 160, 192)
REALESRGAN_RDB_COUT: tuple[int, ...] = (32, 32, 32, 32, 64)

# Generic `grain` 2D Winograd / Lanczos4 kernel module and verbatim entry points
# (matching `grain.catalog.KERNEL_CATALOG["conv2d_winograd_nax"]`).
GRAIN_WINO2D_LIBRARY: str = "conv2d_winograd_nax"
GRAIN_KERNEL_INPUT_TO_RGB: str = "grain_conv2d_input_to_rgb_f32"
GRAIN_KERNEL_CONV_FIRST: str = "grain_conv2d_first_unshuffle_f16"
GRAIN_KERNEL_WINO_IN: str = "grain_wino2d_in_f16"
GRAIN_KERNEL_WINO_GEMM_N32: str = "grain_wino2d_gemm_n32_f16"
GRAIN_KERNEL_WINO_GEMM_N64: str = "grain_wino2d_gemm_n64_f16"
GRAIN_KERNEL_WINO_OUT: str = "grain_wino2d_out_f16"
GRAIN_KERNEL_LANCZOS4_H: str = "grain_lanczos4_h_2x_f32"
GRAIN_KERNEL_CONV_LAST_BLEND: str = "grain_conv2d_last_blend_out"

REALESRGAN_GRAIN_KERNELS: tuple[str, ...] = (
    GRAIN_KERNEL_INPUT_TO_RGB,
    GRAIN_KERNEL_CONV_FIRST,
    GRAIN_KERNEL_WINO_IN,
    GRAIN_KERNEL_WINO_GEMM_N32,
    GRAIN_KERNEL_WINO_GEMM_N64,
    GRAIN_KERNEL_WINO_OUT,
    GRAIN_KERNEL_LANCZOS4_H,
    GRAIN_KERNEL_CONV_LAST_BLEND,
)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True, slots=True)
class RealEsrganGeometry:
    """Immutable architecture geometry for ``RealESRGAN_x2plus`` (``RRDBNet``)."""

    num_blocks: int = REALESRGAN_NUM_BLOCKS
    rdbs_per_block: int = REALESRGAN_RDBS_PER_BLOCK
    convs_per_rdb: int = REALESRGAN_CONVS_PER_RDB
    num_feat: int = REALESRGAN_NUM_FEAT
    num_grow_ch: int = REALESRGAN_NUM_GROW_CH
    scale: int = REALESRGAN_SCALE
    in_channels: int = REALESRGAN_IN_CHANNELS
    out_channels: int = REALESRGAN_OUT_CHANNELS
    default_lanczos_blend: float = REALESRGAN_DEFAULT_LANCZOS_BLEND
    rdb_res_scale: float = REALESRGAN_RDB_RES_SCALE
    rrdb_res_scale: float = REALESRGAN_RRDB_RES_SCALE
    leaky_relu_slope: float = REALESRGAN_LEAKY_RELU_SLOPE

    def __post_init__(self) -> None:
        if self.num_blocks <= 0 or self.rdbs_per_block <= 0 or self.convs_per_rdb != 5:
            raise ValueError(
                f"Invalid RRDBNet block config: num_blocks={self.num_blocks}, "
                f"rdbs_per_block={self.rdbs_per_block}, convs_per_rdb={self.convs_per_rdb}"
            )
        if self.num_feat <= 0 or self.num_grow_ch <= 0 or self.scale != 2:
            raise ValueError(
                f"RealESRGAN_x2plus requires scale=2 and positive channels; "
                f"got feat={self.num_feat}, grow={self.num_grow_ch}, scale={self.scale}"
            )
        if not (0.0 <= self.default_lanczos_blend <= 1.0):
            raise ValueError(
                f"default_lanczos_blend must be in [0, 1], got {self.default_lanczos_blend}"
            )

    @property
    def unshuffled_channels(self) -> int:
        """Channels after ``pixel_unshuffle(scale)`` (3 * 2 * 2 = 12)."""
        return self.in_channels * self.scale * self.scale

    @property
    def rdb_channel_pairs(self) -> tuple[tuple[int, int], ...]:
        """``(Cin, Cout)`` channel schedule for the 5 conv layers inside each RDB."""
        nf = self.num_feat
        gc = self.num_grow_ch
        return (
            (nf, gc),
            (nf + gc, gc),
            (nf + 2 * gc, gc),
            (nf + 3 * gc, gc),
            (nf + 4 * gc, nf),
        )

    @property
    def total_rdbs(self) -> int:
        return self.num_blocks * self.rdbs_per_block

    @property
    def total_rdb_convs(self) -> int:
        return self.total_rdbs * self.convs_per_rdb

    @property
    def total_wino_layers(self) -> int:
        """345 RDB convs + conv_body + conv_up1 + conv_up2 + conv_hr = 349."""
        return self.total_rdb_convs + 4

    @property
    def total_conv_layers(self) -> int:
        """conv_first + 349 Winograd convs + conv_last = 351."""
        return self.total_wino_layers + 2

    @property
    def total_checkpoint_tensors(self) -> int:
        """Weight + bias for each of the 351 conv layers = 702 tensors."""
        return self.total_conv_layers * 2

    @property
    def wino_weights_bytes(self) -> int:
        """Exact byte size of all 349 pre-transformed Winograd ``U[16, Cout, Cin]`` FP16 weights."""
        return compute_realesrgan_slab_layout(self).wino_section_bytes

    def aux_weights_bytes(self) -> int:
        """Exact 128 B-aligned byte size of FP32 ``conv_first``, ``conv_last``, and all 351 biases."""
        return compute_realesrgan_slab_layout(self).aux_section_bytes

    def total_slab_bytes(self) -> int:
        """Total 16 KiB-aligned single resident slab size (Winograd U + aux section)."""
        return compute_realesrgan_slab_layout(self).total_slab_bytes

    @property
    def total_params(self) -> int:
        """Exact scalar parameter count of ``RealESRGAN_x2plus``."""
        conv_first = self.num_feat * self.unshuffled_channels * 9 + self.num_feat
        per_rdb = sum(cout * cin * 9 + cout for cin, cout in self.rdb_channel_pairs)
        tail_4 = 4 * (self.num_feat * self.num_feat * 9 + self.num_feat)
        conv_last = self.out_channels * self.num_feat * 9 + self.out_channels
        return conv_first + self.total_rdbs * per_rdb + tail_4 + conv_last

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "RRDBNet",
            "num_blocks": self.num_blocks,
            "rdbs_per_block": self.rdbs_per_block,
            "convs_per_rdb": self.convs_per_rdb,
            "num_feat": self.num_feat,
            "num_grow_ch": self.num_grow_ch,
            "scale": self.scale,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "unshuffled_channels": self.unshuffled_channels,
            "pixel_unshuffle": self.scale,
            "rdb_res_scale": self.rdb_res_scale,
            "rrdb_res_scale": self.rrdb_res_scale,
            "leaky_relu_slope": self.leaky_relu_slope,
            "default_lanczos_blend": self.default_lanczos_blend,
            "total_rdbs": self.total_rdbs,
            "total_rdb_convs": self.total_rdb_convs,
            "total_wino_layers": self.total_wino_layers,
            "total_conv_layers": self.total_conv_layers,
            "total_checkpoint_tensors": self.total_checkpoint_tensors,
            "total_params": self.total_params,
        }


REALESRGAN_X2PLUS_GEOMETRY = RealEsrganGeometry()


def expected_realesrgan_wino_layers(
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> tuple[tuple[str, int, int], ...]:
    """Return ordered ``(layer_prefix, Cin, Cout)`` for all 349 Winograd 3x3 layers."""
    layers: list[tuple[str, int, int]] = []
    for blk in range(geometry.num_blocks):
        for rdb in range(1, geometry.rdbs_per_block + 1):
            for c_idx, (cin, cout) in enumerate(geometry.rdb_channel_pairs, start=1):
                layers.append((f"body.{blk}.rdb{rdb}.conv{c_idx}", cin, cout))
    nf = geometry.num_feat
    layers.append(("conv_body", nf, nf))
    layers.append(("conv_up1", nf, nf))
    layers.append(("conv_up2", nf, nf))
    layers.append(("conv_hr", nf, nf))
    return tuple(layers)


@dataclass(frozen=True, slots=True)
class RealEsrganSlabEntrySpec:
    """Deterministic byte offset, dtype, and shape for one packed tensor in the weight slab."""

    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]
    byte_offset: int
    byte_length: int
    aligned_byte_length: int


@dataclass(frozen=True, slots=True)
class RealEsrganSlabLayout:
    """Deterministic resident weight slab layout shared by both planner and exporter."""

    entries: tuple[RealEsrganSlabEntrySpec, ...]
    by_name: Mapping[str, RealEsrganSlabEntrySpec]
    wino_section_offset_bytes: int
    wino_section_bytes: int
    aux_section_offset_bytes: int
    aux_section_bytes: int
    total_slab_bytes: int

    def entry(self, name: str) -> RealEsrganSlabEntrySpec:
        return self.by_name[name]

    def offset_of(self, name: str) -> int:
        return self.by_name[name].byte_offset


def compute_realesrgan_slab_layout(
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> RealEsrganSlabLayout:
    """Compute exact 128 B / 16 KiB-aligned byte offsets for all 702 packed weight/bias tensors.

    Single source of truth used by both :func:`build_realesrgan_prepared_artifacts`
    (Contract-v4 symbolic operand bindings) and :func:`pack_realesrgan_x2plus_slab`
    (offline binary slab packing):
    - **Section 1 (offset 0):** 349 Winograd ``U[16, Cout, Cin]`` FP16 weights
      (23 RRDB x 3 RDB x 5 convs + ``conv_body``, ``conv_up1``, ``conv_up2``, ``conv_hr``).
    - **Section 2 (16 KiB-aligned):** FP32 ``conv_first.weight``, ``conv_first.bias``,
      transposed ``conv_last.weight_transposed`` ``[3, 9, 64]``, ``conv_last.bias``,
      and all 349 Winograd layer FP32 biases.
    """
    nf = geometry.num_feat
    c_unshuf = geometry.unshuffled_channels
    c_out = geometry.out_channels
    wino_layers = expected_realesrgan_wino_layers(geometry)

    entries: list[RealEsrganSlabEntrySpec] = []
    cursor = 0

    def _add(name: str, role: str, dtype: str, shape: tuple[int, ...], elem_bytes: int) -> None:
        nonlocal cursor
        numel = 1
        for dim in shape:
            numel *= dim
        raw_len = numel * elem_bytes
        aligned_len = align_up(raw_len, METAL4_STRIDE_ALIGN_BYTES)
        entries.append(
            RealEsrganSlabEntrySpec(
                name=name,
                role=role,
                dtype=dtype,
                shape=shape,
                byte_offset=cursor,
                byte_length=raw_len,
                aligned_byte_length=aligned_len,
            )
        )
        cursor += aligned_len

    # Section 1: 349 pre-transformed Winograd U[16, Cout, Cin] FP16 tensors
    for prefix, cin, cout in wino_layers:
        _add(f"{prefix}.wino_u", "wino_u", "F16", (16, cout, cin), 2)
    wino_section_bytes = cursor

    # Section 2 (16 KiB-aligned): FP32 conv_first, transposed conv_last, and all 351 FP32 biases
    cursor = align_up(cursor, INGOT_PAGE_ALIGN_BYTES)
    aux_section_offset = cursor

    _add("conv_first.weight", "conv_first_weight", "F32", (nf, c_unshuf, 3, 3), 4)
    _add("conv_first.bias", "bias", "F32", (nf,), 4)
    _add("conv_last.weight_transposed", "conv_last_weight_transposed", "F32", (c_out, 9, nf), 4)
    _add("conv_last.bias", "bias", "F32", (c_out,), 4)
    for prefix, _cin, cout in wino_layers:
        _add(f"{prefix}.bias", "bias", "F32", (cout,), 4)

    aux_section_bytes = cursor - aux_section_offset
    total_slab_bytes = align_up(cursor, INGOT_PAGE_ALIGN_BYTES)
    entries_tuple = tuple(entries)
    by_name = MappingProxyType({e.name: e for e in entries_tuple})
    return RealEsrganSlabLayout(
        entries=entries_tuple,
        by_name=by_name,
        wino_section_offset_bytes=0,
        wino_section_bytes=wino_section_bytes,
        aux_section_offset_bytes=aux_section_offset,
        aux_section_bytes=aux_section_bytes,
        total_slab_bytes=total_slab_bytes,
    )


@dataclass(frozen=True, slots=True)
class RealEsrganScratchRegion:
    """One 128 B-aligned, non-overlapping region inside the DECODE scratch arena."""

    name: str
    byte_offset: int
    byte_length: int
    aligned_byte_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "aligned_byte_length": self.aligned_byte_length,
        }


@dataclass(frozen=True, slots=True)
class RealEsrganScratchLayout:
    """Explicit non-overlapping scratch arena byte offsets for all DECODE buffers."""

    feat_skip_offset: int
    feat_rrdb_offset: int
    feat_rdb_a_offset: int
    feat_rdb_b_offset: int
    rdb_dense_buf_offset: int
    up1_buf_offset: int
    up2_strip_buf_offset: int
    hr_strip_buf_offset: int
    v_buf_offset: int
    m_buf_offset: int
    lanczos_tmp_offset: int
    total_bytes: int
    regions: tuple[RealEsrganScratchRegion, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "regions": [r.to_dict() for r in self.regions],
        }


@dataclass(frozen=True, slots=True)
class RealEsrganWorkspacePlan:
    """Exact per-resolution tiling, workspace memory, FLOP, and DRAM estimate."""

    input_width: int
    input_height: int
    output_width: int
    output_height: int
    padded_width: int
    padded_height: int
    h_u: int
    w_u: int
    tile_h_u: int
    tile_w_u: int
    tiles_u: int
    rdb_strip_out_h: int
    max_rdb_rows: int
    max_rdb_tiles: int
    num_rdb_strips: int
    body_strip_tile_h: int
    up1_strip_tile_h: int
    tail_out_h: int
    max_tail_rows: int
    max_tail_tiles: int
    num_tail_strips: int
    max_c64_tiles: int
    lanczos_blend: float
    # Workspace buffer sizes (bytes)
    in_rgb_bytes: int
    feat_skip_bytes: int
    feat_rrdb_bytes: int
    feat_rdb_a_bytes: int
    feat_rdb_b_bytes: int
    rdb_dense_buf_bytes: int
    up1_buf_bytes: int
    up2_strip_buf_bytes: int
    hr_strip_buf_bytes: int
    v_buf_bytes: int
    m_buf_bytes: int
    lanczos_tmp_bytes: int
    out_rgb8_bytes: int
    total_workspace_bytes: int
    weight_slab_bytes: int
    total_resident_bytes: int
    # Compute & traffic estimates
    direct_conv_flops: int
    winograd_gemm_flops: int
    winograd_arithmetic_speedup: float
    estimated_dram_bytes: int
    scratch_layout: RealEsrganScratchLayout

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_size": f"{self.input_width}x{self.input_height}",
            "output_size": f"{self.output_width}x{self.output_height}",
            "input_width": self.input_width,
            "input_height": self.input_height,
            "output_width": self.output_width,
            "output_height": self.output_height,
            "padded_width": self.padded_width,
            "padded_height": self.padded_height,
            "h_u": self.h_u,
            "w_u": self.w_u,
            "tile_h_u": self.tile_h_u,
            "tile_w_u": self.tile_w_u,
            "tiles_u": self.tiles_u,
            "rdb_strip_out_h": self.rdb_strip_out_h,
            "max_rdb_rows": self.max_rdb_rows,
            "max_rdb_tiles": self.max_rdb_tiles,
            "num_rdb_strips": self.num_rdb_strips,
            "body_strip_tile_h": self.body_strip_tile_h,
            "up1_strip_tile_h": self.up1_strip_tile_h,
            "tail_out_h": self.tail_out_h,
            "max_tail_rows": self.max_tail_rows,
            "max_tail_tiles": self.max_tail_tiles,
            "num_tail_strips": self.num_tail_strips,
            "max_c64_tiles": self.max_c64_tiles,
            "lanczos_blend": self.lanczos_blend,
            "buffers": {
                "in_rgb_bytes": self.in_rgb_bytes,
                "feat_skip_bytes": self.feat_skip_bytes,
                "feat_rrdb_bytes": self.feat_rrdb_bytes,
                "feat_rdb_a_bytes": self.feat_rdb_a_bytes,
                "feat_rdb_b_bytes": self.feat_rdb_b_bytes,
                "rdb_dense_buf_bytes": self.rdb_dense_buf_bytes,
                "up1_buf_bytes": self.up1_buf_bytes,
                "up2_strip_buf_bytes": self.up2_strip_buf_bytes,
                "hr_strip_buf_bytes": self.hr_strip_buf_bytes,
                "v_buf_bytes": self.v_buf_bytes,
                "m_buf_bytes": self.m_buf_bytes,
                "lanczos_tmp_bytes": self.lanczos_tmp_bytes,
                "out_rgb8_bytes": self.out_rgb8_bytes,
            },
            "total_workspace_bytes": self.total_workspace_bytes,
            "weight_slab_bytes": self.weight_slab_bytes,
            "total_resident_bytes": self.total_resident_bytes,
            "direct_conv_flops": self.direct_conv_flops,
            "winograd_gemm_flops": self.winograd_gemm_flops,
            "winograd_arithmetic_speedup": round(self.winograd_arithmetic_speedup, 4),
            "estimated_dram_bytes": self.estimated_dram_bytes,
            "scratch_layout": self.scratch_layout.to_dict(),
        }


def plan_realesrgan_x2plus(
    width: int,
    height: int,
    *,
    rdb_strip_h: int = REALESRGAN_DEFAULT_RDB_STRIP_H,
    target_tiles: int = REALESRGAN_DEFAULT_TARGET_TILES,
    lanczos_blend: float = REALESRGAN_DEFAULT_LANCZOS_BLEND,
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> RealEsrganWorkspacePlan:
    """Compute exact tiled workspace, Winograd tile geometry, FLOPs, and DRAM traffic.

    Matches the Apple10 Metal 4 strip-tiled ``RRDBNet`` buffer layout exactly:
    - Reflect-pad odd input dimensions to even ``(H_p, W_p)``, then ``pixel_unshuffle(2)``
      to ``(H_u, W_u) = (H_p // 2, W_p // 2)``.
    - Per-RDB horizontal strip tiling with exact ``+/-4`` halo rows (ping-pong
      ``feat_rrdb`` / ``feat_rdb_a`` / ``feat_rdb_b`` + strip-local 192-ch ``rdb_dense_buf``).
    - Fused strip-tiled upsample tail (``conv_up2 -> conv_hr -> conv_last``) with
      exact ``+/-2`` halo rows eliminating full-frame 4x feature buffers.
    """
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive int, got {width!r}")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive int, got {height!r}")
    if isinstance(rdb_strip_h, bool) or not isinstance(rdb_strip_h, int) or rdb_strip_h < 4:
        raise ValueError(f"rdb_strip_h must be an int >= 4, got {rdb_strip_h!r}")
    if isinstance(target_tiles, bool) or not isinstance(target_tiles, int) or target_tiles < 1:
        raise ValueError(f"target_tiles must be a positive int, got {target_tiles!r}")
    if not math.isfinite(lanczos_blend) or not (0.0 <= lanczos_blend <= 1.0):
        raise ValueError(f"lanczos_blend must be finite in [0, 1], got {lanczos_blend!r}")

    h_p = (height + 1) & ~1
    w_p = (width + 1) & ~1
    h_u = h_p // 2
    w_u = w_p // 2
    tile_h_u = (h_u + 1) // 2
    tile_w_u = (w_u + 1) // 2
    tiles_u = tile_h_u * tile_w_u

    # Per-RDB spatial strip tiling (+/-4 halo rows -> +8 total halo rows)
    max_rdb_tile_h_budget = max(6, target_tiles // max(1, tile_w_u))
    rdb_strip_out_h = min(rdb_strip_h, (max_rdb_tile_h_budget - 4) * 2)
    rdb_strip_out_h = max(4, rdb_strip_out_h & ~1)
    max_rdb_rows = min(h_u, rdb_strip_out_h + 8)
    max_rdb_tiles = ((max_rdb_rows + 1) // 2) * tile_w_u
    num_rdb_strips = _div_ceil(h_u, rdb_strip_out_h)

    # Strip tiling for conv_body (H_u x W_u) and conv_up1 (2*H_u x 2*W_u)
    tile_h_1 = h_u
    tile_w_1 = w_u
    body_strip_tile_h = min(tile_h_u, max(1, target_tiles // max(1, tile_w_u)))
    up1_strip_tile_h = min(tile_h_1, max(1, target_tiles // max(1, tile_w_1)))
    max_body_tiles = body_strip_tile_h * tile_w_u
    max_up1_tiles = up1_strip_tile_h * tile_w_1

    # Fused strip-tiled tail (conv_up2 -> conv_hr -> conv_last) at 4*H_u x 4*W_u
    h2 = 4 * h_u
    w2 = 4 * w_u
    out_h = geometry.scale * height
    out_w = geometry.scale * width
    tile_h_2 = 2 * h_u
    tile_w_2 = 2 * w_u
    max_tail_tile_h_budget = max(3, target_tiles // max(1, tile_w_2))
    if tile_h_2 <= max_tail_tile_h_budget:
        tail_out_h = out_h
    else:
        tail_out_h = max(2, (max_tail_tile_h_budget - 2) * 2)
    max_tail_rows = min(h2, tail_out_h + 4)
    max_tail_tiles = ((max_tail_rows + 1) // 2) * tile_w_2
    num_tail_strips = _div_ceil(out_h, tail_out_h)

    max_c64_tiles = max(max_body_tiles, max_up1_tiles, max_tail_tiles)

    nf = geometry.num_feat
    gc = geometry.num_grow_ch
    v_channels_rdb = nf + 4 * gc  # 192
    body64_bytes = h_u * w_u * nf * 2
    in_rgb_bytes = height * width * geometry.in_channels * 4
    # 4 distinct 128 B-aligned 32-channel intermediate slices (rdb_x1..rdb_x4) per RDB;
    # sizing each slice with align_up guarantees slice 4 never overruns even on odd custom dims.
    rdb_slice32_bytes = align_up(max_rdb_rows * w_u * gc * 2, METAL4_STRIDE_ALIGN_BYTES)
    rdb_dense_buf_bytes = 4 * rdb_slice32_bytes
    up1_buf_bytes = (2 * h_u) * (2 * w_u) * nf * 2
    up2_strip_buf_bytes = max_tail_rows * w2 * nf * 2
    hr_strip_buf_bytes = max_tail_rows * w2 * nf * 2
    v_buf_bytes = max(
        16 * max_rdb_tiles * v_channels_rdb * 2,
        16 * max_c64_tiles * nf * 2,
    )
    m_buf_bytes = max(
        16 * max_rdb_tiles * nf * 2,
        16 * max_c64_tiles * nf * 2,
    )
    lanczos_tmp_reserved_bytes = height * out_w * geometry.out_channels * 4
    lanczos_tmp_bytes = lanczos_tmp_reserved_bytes if lanczos_blend > 0.0 else 0
    out_rgb8_bytes = out_h * out_w * geometry.out_channels

    # Explicit 128 B-aligned, pairwise non-overlapping DECODE scratch offsets.
    # Always reserve `lanczos_tmp` in the scratch arena so runtime opt-in
    # `lanczos_blend > 0.0` never aliases any other buffer.
    scratch_regions: list[RealEsrganScratchRegion] = []
    sc_cursor = 0

    def _alloc_scratch(name: str, nbytes: int) -> int:
        nonlocal sc_cursor
        offset = sc_cursor
        aligned = align_up(nbytes, METAL4_STRIDE_ALIGN_BYTES)
        scratch_regions.append(
            RealEsrganScratchRegion(
                name=name,
                byte_offset=offset,
                byte_length=nbytes,
                aligned_byte_length=aligned,
            )
        )
        sc_cursor += aligned
        return offset

    scratch_layout = RealEsrganScratchLayout(
        feat_skip_offset=_alloc_scratch("feat_skip", body64_bytes),
        feat_rrdb_offset=_alloc_scratch("feat_rrdb", body64_bytes),
        feat_rdb_a_offset=_alloc_scratch("feat_rdb_a", body64_bytes),
        feat_rdb_b_offset=_alloc_scratch("feat_rdb_b", body64_bytes),
        rdb_dense_buf_offset=_alloc_scratch("rdb_dense_buf", rdb_dense_buf_bytes),
        up1_buf_offset=_alloc_scratch("up1_buf", up1_buf_bytes),
        up2_strip_buf_offset=_alloc_scratch("up2_strip_buf", up2_strip_buf_bytes),
        hr_strip_buf_offset=_alloc_scratch("hr_strip_buf", hr_strip_buf_bytes),
        v_buf_offset=_alloc_scratch("wino_v", v_buf_bytes),
        m_buf_offset=_alloc_scratch("wino_m", m_buf_bytes),
        lanczos_tmp_offset=_alloc_scratch("lanczos_tmp", lanczos_tmp_reserved_bytes),
        total_bytes=align_up(sc_cursor, INGOT_PAGE_ALIGN_BYTES),
        regions=tuple(scratch_regions),
    )

    # Scratch workspace bytes (FP32 in_rgb lives in STATE_ROWS `state.input_rgb_f32`).
    total_workspace_bytes = (
        4 * body64_bytes  # feat_skip, feat_rrdb, feat_rdb_a, feat_rdb_b
        + rdb_dense_buf_bytes
        + up1_buf_bytes
        + up2_strip_buf_bytes
        + hr_strip_buf_bytes
        + v_buf_bytes
        + m_buf_bytes
        + lanczos_tmp_bytes
    )
    weight_slab_bytes = geometry.total_slab_bytes()
    total_resident_bytes = total_workspace_bytes + weight_slab_bytes

    # Exact arithmetic FLOPs: direct 3x3 spatial vs Winograd F(2x2, 3x3) GEMM
    # Direct 3x3 conv FLOPs: 2 * H * W * Cout * Cin * 9
    # Winograd F(2x2, 3x3) GEMM FLOPs: 2 * 16 * tiles * Cout * Cin
    conv_first_flops = 2 * h_u * w_u * nf * geometry.unshuffled_channels * 9
    conv_last_flops = 2 * out_h * out_w * geometry.out_channels * nf * 9

    rdb_direct_per_block = sum(
        2 * h_u * w_u * cout * cin * 9 for cin, cout in geometry.rdb_channel_pairs
    )
    rdb_wino_per_block = sum(
        2 * 16 * tiles_u * cout * cin for cin, cout in geometry.rdb_channel_pairs
    )

    h1, w1 = 2 * h_u, 2 * w_u
    tiles_1 = h_u * w_u  # (2*H_u)/2 * (2*W_u)/2
    tiles_2 = (2 * h_u) * (2 * w_u)  # (4*H_u)/2 * (4*W_u)/2

    body_direct = 2 * h_u * w_u * nf * nf * 9
    up1_direct = 2 * h1 * w1 * nf * nf * 9
    up2_direct = 2 * h2 * w2 * nf * nf * 9
    hr_direct = 2 * h2 * w2 * nf * nf * 9

    body_wino = 2 * 16 * tiles_u * nf * nf
    up1_wino = 2 * 16 * tiles_1 * nf * nf
    up2_wino = 2 * 16 * tiles_2 * nf * nf
    hr_wino = 2 * 16 * tiles_2 * nf * nf

    direct_conv_flops = (
        conv_first_flops
        + geometry.total_rdbs * rdb_direct_per_block
        + body_direct
        + up1_direct
        + up2_direct
        + hr_direct
        + conv_last_flops
    )
    winograd_gemm_flops = (
        conv_first_flops
        + geometry.total_rdbs * rdb_wino_per_block
        + body_wino
        + up1_wino
        + up2_wino
        + hr_wino
        + conv_last_flops
    )
    winograd_arithmetic_speedup = direct_conv_flops / max(1, winograd_gemm_flops)

    # Conservative DRAM traffic estimate per frame (weights + non-SLC-elided global I/O):
    # - Resident weights read once per strip for RDBs (or once from SLC/DRAM)
    # - Global feature maps: in_rgb -> feat_skip/rrdb -> 69 RDBs read/write global 64ch ->
    #   conv_body -> up1 -> fused tail -> out_rgb8 (+ optional Lanczos4)
    rdb_global_feat_traffic = geometry.total_rdbs * (2 * body64_bytes)
    tail_global_traffic = (
        2 * body64_bytes  # conv_body
        + body64_bytes + up1_buf_bytes  # conv_up1
        + up1_buf_bytes + out_rgb8_bytes  # fused tail (up2/hr stay SLC-resident)
    )
    lanczos_traffic = (in_rgb_bytes + 2 * lanczos_tmp_bytes) if lanczos_blend > 0.0 else 0
    estimated_dram_bytes = (
        weight_slab_bytes
        + in_rgb_bytes
        + 2 * body64_bytes  # conv_first write to feat_skip + feat_rrdb
        + rdb_global_feat_traffic
        + tail_global_traffic
        + lanczos_traffic
    )

    return RealEsrganWorkspacePlan(
        input_width=width,
        input_height=height,
        output_width=out_w,
        output_height=out_h,
        padded_width=w_p,
        padded_height=h_p,
        h_u=h_u,
        w_u=w_u,
        tile_h_u=tile_h_u,
        tile_w_u=tile_w_u,
        tiles_u=tiles_u,
        rdb_strip_out_h=rdb_strip_out_h,
        max_rdb_rows=max_rdb_rows,
        max_rdb_tiles=max_rdb_tiles,
        num_rdb_strips=num_rdb_strips,
        body_strip_tile_h=body_strip_tile_h,
        up1_strip_tile_h=up1_strip_tile_h,
        tail_out_h=tail_out_h,
        max_tail_rows=max_tail_rows,
        max_tail_tiles=max_tail_tiles,
        num_tail_strips=num_tail_strips,
        max_c64_tiles=max_c64_tiles,
        lanczos_blend=lanczos_blend,
        in_rgb_bytes=in_rgb_bytes,
        feat_skip_bytes=body64_bytes,
        feat_rrdb_bytes=body64_bytes,
        feat_rdb_a_bytes=body64_bytes,
        feat_rdb_b_bytes=body64_bytes,
        rdb_dense_buf_bytes=rdb_dense_buf_bytes,
        up1_buf_bytes=up1_buf_bytes,
        up2_strip_buf_bytes=up2_strip_buf_bytes,
        hr_strip_buf_bytes=hr_strip_buf_bytes,
        v_buf_bytes=v_buf_bytes,
        m_buf_bytes=m_buf_bytes,
        lanczos_tmp_bytes=lanczos_tmp_bytes,
        out_rgb8_bytes=out_rgb8_bytes,
        total_workspace_bytes=total_workspace_bytes,
        weight_slab_bytes=weight_slab_bytes,
        total_resident_bytes=total_resident_bytes,
        direct_conv_flops=direct_conv_flops,
        winograd_gemm_flops=winograd_gemm_flops,
        winograd_arithmetic_speedup=winograd_arithmetic_speedup,
        estimated_dram_bytes=estimated_dram_bytes,
        scratch_layout=scratch_layout,
    )


def build_realesrgan_prepared_artifacts(
    *,
    arm_name: str = "wino2d_f16",
    device: Any = None,
    working_set_bytes: int | None = None,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | None = None,
    reproduction_args: tuple[str, ...] = (),
    compact: str = CompactMode.OFF.value,
    buckets: tuple[ResolutionBucket, ...] | None = None,
    default_lanczos_blend: float = REALESRGAN_DEFAULT_LANCZOS_BLEND,
    rdb_strip_h: int = REALESRGAN_DEFAULT_RDB_STRIP_H,
    target_tiles: int = REALESRGAN_DEFAULT_TARGET_TILES,
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> Any:
    """Build validated Contract-v4 ``smelt.preparation.PreparedBuildArtifacts`` for ``RealESRGAN_x2plus``.

    Lazily imports ``smelt.preparation`` so offline recipe inspection and pure-NumPy
    planning/export remain usable even when ``smelt`` is not installed.

    Contract-v4 features emitted:
    - ``DiffusionDeliveryContract`` (``MediaModality.IMAGE``, ``IterationBounds(1, 1, 1)``,
      ``supports_edits=True``, ``max_reference_media=1``, ``requires_text_encoder=False``,
      ``MediaPixelFormat.RGB8``) with ``MediaBucketSpec`` entries for ``540p -> 1080p``,
      ``720p -> 1440p``, and ``1080p -> 4K``.
    - Single resident persistent weight slab (~56.6 MiB Winograd FP16 + aux) with
      **0 tiered slabs** (``tiered_slabs=()``).
    - Symbolic ``DIFFUSION_DECODE`` program graph per bucket referencing the 8 generic
      ``grain`` 2D Winograd + Lanczos4 kernels:
      ``grain_conv2d_input_to_rgb_f32``, ``grain_conv2d_first_unshuffle_f16``,
      ``grain_wino2d_in_f16``, ``grain_wino2d_gemm_n32_f16``,
      ``grain_wino2d_gemm_n64_f16``, ``grain_wino2d_out_f16``,
      ``grain_lanczos4_h_2x_f32``, ``grain_conv2d_last_blend_out``.
    - Runtime ``CoreParameterSpec`` for ``lanczos_blend`` (default ``0.0`` in ``[0.0, 1.0]``).
    """
    from smelt.components.capacity import ProgramKind, VisionCapacity
    from smelt.components.state import ContinuationPoolLayout, StateRegion
    from smelt.preparation import (
        M5_PRO_ROOFLINE_PROFILE,
        CacheGeometryContract,
        CoreStorage,
        DynamicCapacityGroup,
        FrontendContract,
        PreparedBuildArtifacts,
        ProgramCatalog,
        ProgramRecorder,
        ProgramSignature,
        RebuildManifest,
        ServingContractSpec,
        Sizing,
        StateAccessKind,
        SymbolicArgBinding,
        ValueSourceKind,
    )
    from smelt.preparation.contract import (
        CoreParameterSpec,
        ImageLayoutKind,
        ImagePreprocessorKind,
    )
    from smelt.preparation.diffusion import (
        AudioPcmFormat,
        DiffusionDeliveryContract,
        IterationBounds,
        MediaBucketSpec,
        MediaModality,
        MediaPixelFormat,
        bind_diffusion_seed,
        bind_diffusion_step_count,
        bind_diffusion_step_index,
        bind_image_feature_slot,
        bind_media_output_bytes,
        expected_visual_output_bytes,
    )
    from smelt.preparation.programs import BarrierKind, InputIndexingKind

    from diffusion_alloys.recipes import REALESRGAN_X2PLUS_RECIPE

    del context_limit, snapshot_rows

    arm = REALESRGAN_X2PLUS_RECIPE.get_arm(arm_name)
    resolved_buckets = (
        REALESRGAN_X2PLUS_RECIPE.resolution_buckets if buckets is None else buckets
    )
    if not resolved_buckets:
        raise ValueError("buckets must be non-empty")
    if not math.isfinite(default_lanczos_blend) or not (0.0 <= default_lanczos_blend <= 1.0):
        raise ValueError(
            f"default_lanczos_blend must be finite in [0, 1], got {default_lanczos_blend!r}"
        )

    active_slots = max_active if max_active is not None and max_active > 0 else 1

    if device is None:
        hw_identity = M5_PRO_ROOFLINE_PROFILE.hardware_identity
        default_ws = int(M5_PRO_ROOFLINE_PROFILE.recommended_working_set_bytes)
    else:
        hw_identity = str(
            getattr(device, "hardware_identity", M5_PRO_ROOFLINE_PROFILE.hardware_identity)
        )
        default_ws = int(
            getattr(
                device,
                "recommended_working_set_bytes",
                M5_PRO_ROOFLINE_PROFILE.recommended_working_set_bytes,
            )
        )
    working_set = int(working_set_bytes) if working_set_bytes is not None else default_ws
    if working_set <= 0:
        raise ValueError(f"working_set_bytes must be > 0, got {working_set}")

    # Plan workspace for each bucket (bucket dimensions are output WxH; input is W/2 x H/2).
    bucket_plans: list[tuple[ResolutionBucket, RealEsrganWorkspacePlan]] = []
    for bucket in resolved_buckets:
        if (bucket.width % geometry.scale) != 0 or (bucket.height % geometry.scale) != 0:
            raise ValueError(
                f"Output bucket {bucket.label!r} ({bucket.width}x{bucket.height}) "
                f"must be divisible by scale={geometry.scale}"
            )
        in_w = bucket.width // geometry.scale
        in_h = bucket.height // geometry.scale
        ws_plan = plan_realesrgan_x2plus(
            in_w,
            in_h,
            rdb_strip_h=rdb_strip_h,
            target_tiles=target_tiles,
            lanczos_blend=default_lanczos_blend,
            geometry=geometry,
        )
        bucket_plans.append((bucket, ws_plan))

    max_plan = max((p for _, p in bucket_plans), key=lambda p: p.total_workspace_bytes)
    max_in_rgb8_bytes = max(
        p.input_width * p.input_height * geometry.in_channels for _, p in bucket_plans
    )
    max_in_rgb_f32_bytes = max(
        p.input_width * p.input_height * geometry.in_channels * 4 for _, p in bucket_plans
    )
    max_out_rgb8_bytes = max(
        expected_visual_output_bytes(MediaPixelFormat.RGB8, b.width, b.height, 1)
        for b, _ in bucket_plans
    )

    # Flat 256 B-aligned STATE_ROWS layout (row 0 null + active_slots).
    # Single active region: FP32 [H, W, 3] input frame written once by VISION ingest
    # and consumed directly by DECODE conv_first + lanczos4_h (zero duplicate ingest).
    state_layout = build_diffusion_state_layout(
        (
            StateRegionSpec(
                "input_rgb_f32",
                max_in_rgb_f32_bytes,
                "fp32",
                "FP32 [H, W, 3] input frame written by VISION ingest and read by DECODE",
            ),
        ),
        max_active=active_slots,
        alignment=STATE_ROW_ALIGN_BYTES,
    )

    # Precompute exact per-bucket strip schedules matching the Apple10 Metal 4
    # strip-tiled RRDBNet execution model and pack every grain#69 binary ABI struct
    # (InputConvert, FirstUnshuffle, Wino2dIn, Wino2dGemm, Wino2dOut, Lanczos4H,
    # Conv2dLastBlend) at distinct 128 B-aligned offsets inside persistent
    # `abi.wino2d_params`.
    wino_params_buf = bytearray()
    param_offsets: dict[tuple[Any, ...], int] = {}

    def _pack_param_slot(key: tuple[Any, ...], raw: bytes) -> int:
        existing = param_offsets.get(key)
        if existing is not None:
            return existing
        off = len(wino_params_buf)
        wino_params_buf.extend(raw)
        pad = align_up(len(raw), METAL4_STRIDE_ALIGN_BYTES) - len(raw)
        if pad:
            wino_params_buf.extend(b"\x00" * pad)
        param_offsets[key] = off
        return off

    v_stride_rdb = geometry.num_feat + 4 * geometry.num_grow_ch  # 192
    # Pack VISION ingest InputConvertParams (max-bucket W, H) into persistent
    # `abi.wino2d_params` so VISION never aliases `abi.scalars@0` (used by ENCODE seed).
    _pack_param_slot(
        ("vision_input_convert",),
        struct.pack("<4I", max_plan.input_width, max_plan.input_height, 0, 0),
    )
    bucket_rdb_strips: list[list[tuple[int, int, int, int, int, int, int, int]]] = []
    bucket_body_strips: list[list[tuple[int, int, int]]] = []
    bucket_up1_strips: list[list[tuple[int, int, int]]] = []
    bucket_tail_strips: list[list[tuple[int, int, int, int, int, int, int, int]]] = []

    for b_idx, (_bucket, ws_plan) in enumerate(bucket_plans):
        _pack_param_slot(
            (b_idx, "conv_first"),
            struct.pack(
                "<4I", ws_plan.input_height, ws_plan.input_width, ws_plan.h_u, ws_plan.w_u
            ),
        )
        _pack_param_slot(
            (b_idx, "lanczos4_h"),
            struct.pack(
                "<4I", ws_plan.input_height, ws_plan.input_width, ws_plan.output_width, 0
            ),
        )

        # 1. Per-RDB spatial strips covering [0, h_u) with exact +/-4 halo rows
        rdb_strips: list[tuple[int, int, int, int, int, int, int, int]] = []
        for s_idx, y0 in enumerate(range(0, ws_plan.h_u, ws_plan.rdb_strip_out_h)):
            y1 = min(y0 + ws_plan.rdb_strip_out_h, ws_plan.h_u)
            y_start = ((y0 - 4) & ~1) if y0 >= 4 else 0
            y_end = min(ws_plan.h_u, y1 + 4)
            strip_rows = y_end - y_start
            ty0 = y_start // 2
            strip_tile_h = (strip_rows + 1) // 2
            tiles_s = strip_tile_h * ws_plan.tile_w_u
            rdb_strips.append((y0, y1, y_start, y_end, strip_rows, ty0, strip_tile_h, tiles_s))

            for conv_idx, (cin, cout) in enumerate(geometry.rdb_channel_pairs):
                is_first = conv_idx == 0
                wino_in_ch = geometry.num_feat if is_first else geometry.num_grow_ch
                c_dst_off = 0 if is_first else (cin - geometry.num_grow_ch)
                h_in_c = ws_plan.h_u if is_first else strip_rows
                y_in_base_c = 0 if is_first else y_start
                _pack_param_slot(
                    (b_idx, "rdb_in", s_idx, conv_idx),
                    struct.pack(
                        "<11Ii",
                        h_in_c,
                        ws_plan.w_u,
                        ws_plan.h_u,
                        ws_plan.w_u,
                        wino_in_ch,
                        v_stride_rdb,
                        c_dst_off,
                        ty0,
                        strip_tile_h,
                        ws_plan.tile_w_u,
                        0,
                        y_in_base_c,
                    ),
                )
                _pack_param_slot(
                    (b_idx, "rdb_gemm", s_idx, conv_idx),
                    struct.pack("<4I", tiles_s, cin, v_stride_rdb, cout),
                )
                if conv_idx < 4:
                    _pack_param_slot(
                        (b_idx, "rdb_out", s_idx, conv_idx, 1),
                        struct.pack(
                            "<7Ii2I2f",
                            ws_plan.h_u,
                            ws_plan.w_u,
                            cout,
                            ty0,
                            strip_tile_h,
                            ws_plan.tile_w_u,
                            1,  # LeakyReLU(0.2)
                            y_start,
                            y_start,
                            y_end,
                            0.0,
                            0.0,
                        ),
                    )
                else:
                    for out_flags in (2, 4):  # 2=RES1 (rdb1/2), 4=RES2 (rdb3)
                        _pack_param_slot(
                            (b_idx, "rdb_out", s_idx, conv_idx, out_flags),
                            struct.pack(
                                "<7Ii2I2f",
                                ws_plan.h_u,
                                ws_plan.w_u,
                                cout,
                                ty0,
                                strip_tile_h,
                                ws_plan.tile_w_u,
                                out_flags,
                                0,
                                y0,
                                y1,
                                REALESRGAN_RDB_RES_SCALE,
                                REALESRGAN_RRDB_RES_SCALE,
                            ),
                        )
        bucket_rdb_strips.append(rdb_strips)

        # 2. conv_body strips covering [0, tile_h_u)
        body_strips: list[tuple[int, int, int]] = []
        for s_idx, ty0 in enumerate(range(0, ws_plan.tile_h_u, ws_plan.body_strip_tile_h)):
            strip_h = min(ws_plan.body_strip_tile_h, ws_plan.tile_h_u - ty0)
            tiles_s = strip_h * ws_plan.tile_w_u
            body_strips.append((ty0, strip_h, tiles_s))
            _pack_param_slot(
                (b_idx, "body_in", s_idx),
                struct.pack(
                    "<11Ii",
                    ws_plan.h_u,
                    ws_plan.w_u,
                    ws_plan.h_u,
                    ws_plan.w_u,
                    geometry.num_feat,
                    geometry.num_feat,
                    0,
                    ty0,
                    strip_h,
                    ws_plan.tile_w_u,
                    0,
                    0,
                ),
            )
            _pack_param_slot(
                (b_idx, "body_gemm", s_idx),
                struct.pack("<4I", tiles_s, geometry.num_feat, geometry.num_feat, geometry.num_feat),
            )
            _pack_param_slot(
                (b_idx, "body_out", s_idx),
                struct.pack(
                    "<7Ii2I2f",
                    ws_plan.h_u,
                    ws_plan.w_u,
                    geometry.num_feat,
                    ty0,
                    strip_h,
                    ws_plan.tile_w_u,
                    2,  # RES1 (feat_skip + conv_body)
                    0,
                    0,
                    ws_plan.h_u,
                    1.0,
                    0.0,
                ),
            )
        bucket_body_strips.append(body_strips)

        # 3. conv_up1 strips covering [0, h_u) tile rows (output 2*h_u x 2*w_u, upsample2x=1)
        h1, w1 = 2 * ws_plan.h_u, 2 * ws_plan.w_u
        up1_strips: list[tuple[int, int, int]] = []
        for s_idx, ty0 in enumerate(range(0, ws_plan.h_u, ws_plan.up1_strip_tile_h)):
            strip_h = min(ws_plan.up1_strip_tile_h, ws_plan.h_u - ty0)
            tiles_s = strip_h * ws_plan.w_u
            up1_strips.append((ty0, strip_h, tiles_s))
            _pack_param_slot(
                (b_idx, "up1_in", s_idx),
                struct.pack(
                    "<11Ii",
                    ws_plan.h_u,
                    ws_plan.w_u,
                    h1,
                    w1,
                    geometry.num_feat,
                    geometry.num_feat,
                    0,
                    ty0,
                    strip_h,
                    ws_plan.w_u,
                    1,
                    0,
                ),
            )
            _pack_param_slot(
                (b_idx, "up1_gemm", s_idx),
                struct.pack("<4I", tiles_s, geometry.num_feat, geometry.num_feat, geometry.num_feat),
            )
            _pack_param_slot(
                (b_idx, "up1_out", s_idx),
                struct.pack(
                    "<7Ii2I2f",
                    h1,
                    w1,
                    geometry.num_feat,
                    ty0,
                    strip_h,
                    ws_plan.w_u,
                    1,  # LeakyReLU(0.2)
                    0,
                    0,
                    h1,
                    0.0,
                    0.0,
                ),
            )
        bucket_up1_strips.append(up1_strips)

        # 4. Fused tail strips (conv_up2 -> conv_hr -> conv_last) covering [0, output_height)
        h2, w2 = 4 * ws_plan.h_u, 4 * ws_plan.w_u
        tile_w_2 = 2 * ws_plan.w_u
        tail_strips: list[tuple[int, int, int, int, int, int, int, int]] = []
        for s_idx, y0 in enumerate(range(0, ws_plan.output_height, ws_plan.tail_out_h)):
            y1 = min(y0 + ws_plan.tail_out_h, ws_plan.output_height)
            y_start = ((y0 - 2) & ~1) if y0 >= 2 else 0
            y_end = min(h2, y1 + 2)
            strip_rows = y_end - y_start
            ty0 = y_start // 2
            strip_tile_h = (strip_rows + 1) // 2
            tiles_s = strip_tile_h * tile_w_2
            tail_strips.append((y0, y1, y_start, y_end, strip_rows, ty0, strip_tile_h, tiles_s))

            _pack_param_slot(
                (b_idx, "up2_in", s_idx),
                struct.pack(
                    "<11Ii",
                    h1,
                    w1,
                    h2,
                    w2,
                    geometry.num_feat,
                    geometry.num_feat,
                    0,
                    ty0,
                    strip_tile_h,
                    tile_w_2,
                    1,
                    0,
                ),
            )
            _pack_param_slot(
                (b_idx, "tail_gemm", s_idx),
                struct.pack("<4I", tiles_s, geometry.num_feat, geometry.num_feat, geometry.num_feat),
            )
            _pack_param_slot(
                (b_idx, "tail_out", s_idx),
                struct.pack(
                    "<7Ii2I2f",
                    h2,
                    w2,
                    geometry.num_feat,
                    ty0,
                    strip_tile_h,
                    tile_w_2,
                    1,  # LeakyReLU(0.2)
                    y_start,
                    y_start,
                    y_end,
                    0.0,
                    0.0,
                ),
            )
            _pack_param_slot(
                (b_idx, "hr_in", s_idx),
                struct.pack(
                    "<11Ii",
                    strip_rows,
                    w2,
                    h2,
                    w2,
                    geometry.num_feat,
                    geometry.num_feat,
                    0,
                    ty0,
                    strip_tile_h,
                    tile_w_2,
                    0,
                    y_start,
                ),
            )
            _pack_param_slot(
                (b_idx, "conv_last", s_idx),
                struct.pack(
                    "<8If2Ii4I",
                    h2,
                    w2,
                    ws_plan.output_height,
                    ws_plan.output_width,
                    ws_plan.input_height,
                    0,  # dst_row_stride (packed RGB8)
                    0,  # GRAIN_CONV2D_OUT_MODE_RGB8
                    0,  # write_f32 = 0
                    float(default_lanczos_blend),
                    y0,
                    y1,
                    y_start,
                    strip_rows,
                    0,
                    0,
                    0,
                ),
            )
        bucket_tail_strips.append(tail_strips)

    wino_params_total = align_up(
        max(INGOT_PAGE_ALIGN_BYTES, len(wino_params_buf)), INGOT_PAGE_ALIGN_BYTES
    )
    if len(wino_params_buf) < wino_params_total:
        wino_params_buf.extend(b"\x00" * (wino_params_total - len(wino_params_buf)))
    wino_params_bytes = bytes(wino_params_buf)

    # CoreStorage allocations: single resident weight slab (0 tiered slabs!).
    slab_layout = compute_realesrgan_slab_layout(geometry)
    storage = CoreStorage(rank=0)
    weight_slab_bytes = slab_layout.total_slab_bytes
    weights_alloc = storage.allocate_persistent(
        "weights.realesrgan_x2plus_wino2d_f16",
        weight_slab_bytes,
        dtype="fp16",
    )
    wino_params_alloc = storage.allocate_persistent(
        "abi.wino2d_params",
        len(wino_params_bytes),
        dtype="u8",
    )
    scalars_alloc = storage.allocate_retained(
        "abi.scalars",
        nbytes=4096,
        alignment=STATE_ROW_ALIGN_BYTES,
    )
    image_tensor_alloc = storage.allocate_retained(
        "abi.image_tensor",
        nbytes=align_up(max_in_rgb8_bytes, STATE_ROW_ALIGN_BYTES),
        alignment=STATE_ROW_ALIGN_BYTES,
    )
    media_out_alloc = storage.allocate_retained(
        "abi.media_out",
        nbytes=align_up(max_out_rgb8_bytes * active_slots, STATE_ROW_ALIGN_BYTES),
        alignment=STATE_ROW_ALIGN_BYTES,
    )
    cont_alloc = storage.allocate_dynamic(
        "state.realesrgan_rows",
        Sizing(
            group=DynamicCapacityGroup.STATE_ROWS,
            unit_bytes=state_layout.row_bytes,
            maximum=state_layout.total_rows,
        ),
        planned_units=state_layout.total_rows,
    )
    # Size the scratch arena from the explicit 128 B-aligned non-overlapping layout
    # (which always reserves a non-overlapping slot for runtime opt-in `lanczos_tmp`).
    scratch_bytes = align_up(
        max(p.scratch_layout.total_bytes for _, p in bucket_plans),
        INGOT_PAGE_ALIGN_BYTES,
    )
    scratch_alloc = storage.allocate_scratch_arena("scratch.realesrgan_workspace", scratch_bytes)

    catalog = ProgramCatalog()

    # 1. VISION ingest program: converts input RGB8/BGRA8/RGBA8 reference frame
    # directly into STATE_ROWS (`state.input_rgb_f32`) for DECODE consumption.
    vis_rec = ProgramRecorder(
        ProgramSignature(
            name="realesrgan_vision_ingest",
            kind=ProgramKind.VISION,
            batch_capacity=active_slots,
            token_capacity=64,
        )
    )
    vis_rec.bind_input(
        image_tensor_alloc.id,
        ValueSourceKind.IMAGE_TENSOR,
        byte_offset=0,
        indexing=InputIndexingKind.SCALAR,
    )
    vis_rec.dispatch(
        GRAIN_WINO2D_LIBRARY,
        GRAIN_KERNEL_INPUT_TO_RGB,
        grid=(_div_ceil(max_plan.input_width, 16), _div_ceil(max_plan.input_height, 16), 1),
        tg=(16, 16, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, image_tensor_alloc.id, 0, label="image_tensor"),
            SymbolicArgBinding.buffer(
                1, cont_alloc.id, state_layout.row_bytes, label="state.input_rgb_f32"
            ),
            SymbolicArgBinding.buffer(
                2,
                wino_params_alloc.id,
                param_offsets[("vision_input_convert",)],
                label="input_convert_params:vision",
            ),
        ),
    )
    vis_rec.record_state_access(
        cont_alloc.id,
        state_layout.row_bytes,
        active_slots * state_layout.row_bytes,
        state_layout.row_bytes,
        StateAccessKind.WRITE,
    )
    catalog.add_program(vis_rec.finalize())

    # 2. Per-bucket DIFFUSION_ENCODE / DIFFUSION_DENOISE / DIFFUSION_DECODE triad.
    media_buckets: list[MediaBucketSpec] = []
    for b_idx, (bucket, ws_plan) in enumerate(bucket_plans):
        vis_bytes = expected_visual_output_bytes(
            MediaPixelFormat.RGB8, bucket.width, bucket.height, 1
        )
        req_row_bytes = align_up(
            ws_plan.input_width * ws_plan.input_height * geometry.in_channels * 4,
            STATE_ROW_ALIGN_BYTES,
        )
        label = bucket.label or bucket.canonical_size
        media_buckets.append(
            MediaBucketSpec(
                bucket_index=b_idx,
                label=label,
                width=bucket.width,
                height=bucket.height,
                frames=1,
                visual_output_bytes=vis_bytes,
                required_state_row_bytes=req_row_bytes,
            )
        )

        # DIFFUSION_ENCODE: stages reference frame slot & seed metadata into STATE_ROWS.
        enc_rec = ProgramRecorder(
            ProgramSignature(
                name=f"realesrgan_encode_{label}",
                kind=ProgramKind.DIFFUSION_ENCODE,
                batch_capacity=active_slots,
                token_capacity=1,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_seed(enc_rec, scalars_alloc.id, byte_offset=0)
        bind_image_feature_slot(enc_rec, scalars_alloc.id, byte_offset=16)
        enc_rec.buffer_fill(SymbolicArgBinding.buffer(0, scalars_alloc.id, 32), 16, 0)
        enc_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.WRITE,
        )
        catalog.add_program(enc_rec.finalize())

        # DIFFUSION_DENOISE: single-step (1/1) pass-through honoring Contract-v4 triad.
        den_rec = ProgramRecorder(
            ProgramSignature(
                name=f"realesrgan_denoise_{label}",
                kind=ProgramKind.DIFFUSION_DENOISE,
                batch_capacity=active_slots,
                token_capacity=1,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_step_index(den_rec, scalars_alloc.id, byte_offset=0)
        bind_diffusion_step_count(den_rec, scalars_alloc.id, byte_offset=16)
        den_rec.bind_input(
            scalars_alloc.id,
            ValueSourceKind.CORE_PARAMETER,
            byte_offset=64,
            indexing=InputIndexingKind.SCALAR,
            core_parameter_index=0,
        )
        den_rec.buffer_fill(SymbolicArgBinding.buffer(0, scalars_alloc.id, 48), 16, 0)
        den_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.READ_WRITE,
        )
        catalog.add_program(den_rec.finalize())

        # DIFFUSION_DECODE: full symbolic Apple10 Winograd 2D RRDBNet + Lanczos4 graph.
        dec_rec = ProgramRecorder(
            ProgramSignature(
                name=f"realesrgan_decode_{label}",
                kind=ProgramKind.DIFFUSION_DECODE,
                batch_capacity=active_slots,
                token_capacity=max(1, ws_plan.tiles_u),
                media_bucket_index=b_idx,
            )
        )
        bind_media_output_bytes(dec_rec, media_out_alloc.id, byte_offset=0)
        dec_rec.bind_input(
            scalars_alloc.id,
            ValueSourceKind.CORE_PARAMETER,
            byte_offset=64,
            indexing=InputIndexingKind.SCALAR,
            core_parameter_index=0,
        )

        sc = ws_plan.scratch_layout

        # Stage 1: reflect-pad(2) + pixel_unshuffle(2) + conv_first(12 -> 64)
        # Reads FP32 [H, W, 3] directly from STATE_ROWS written by VISION ingest.
        dec_rec.dispatch(
            GRAIN_WINO2D_LIBRARY,
            GRAIN_KERNEL_CONV_FIRST,
            grid=(ws_plan.w_u, ws_plan.h_u, 1),
            tg=(64, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(
                    0, cont_alloc.id, state_layout.row_bytes, label="state.input_rgb_f32"
                ),
                SymbolicArgBinding.buffer(
                    1,
                    weights_alloc.id,
                    slab_layout.offset_of("conv_first.weight"),
                    label="conv_first.weight",
                ),
                SymbolicArgBinding.buffer(
                    2,
                    weights_alloc.id,
                    slab_layout.offset_of("conv_first.bias"),
                    label="conv_first.bias",
                ),
                SymbolicArgBinding.buffer(
                    3, scratch_alloc.id, sc.feat_skip_offset, label="feat_skip"
                ),
                SymbolicArgBinding.buffer(
                    4, scratch_alloc.id, sc.feat_rrdb_offset, label="feat_rrdb"
                ),
                SymbolicArgBinding.buffer(
                    5,
                    wino_params_alloc.id,
                    param_offsets[(b_idx, "conv_first")],
                    label="conv_first_params",
                ),
            ),
        )

        # Stage 2: 23 RRDBs x 3 RDBs x num_rdb_strips x 5 Winograd F(2x2,3x3) conv layers.
        # Rotate 3 distinct 64-channel working buffers (rrdb_in, buf1, buf2) so
        # every single dispatch — including rdb3 double-residual conv5 — binds
        # pairwise distinct scratch offsets for all inputs and outputs.
        wino_in_tg = (4, 32, 1)
        wino_gemm_tg = (128, 1, 1)
        wino_out_tg = (4, 32, 1)
        rdb_strips = bucket_rdb_strips[b_idx]
        # Each RDB strip covers [y0, y1) with +/-4 halo rows [y_start, y_end) and uses
        # incremental channel-offset Winograd input transforms into `wino_v` (stride
        # V_stride = nf + 4*gc = 192, via GrainWino2dInParams.c_dst_off packed into
        # persistent `abi.wino2d_params`):
        #   conv1 transforms global `rdb_in` (64ch) -> wino_v[0:64], writes x1 (32ch) -> rdb_x1
        #   conv2 transforms strip `rdb_x1` (32ch) -> wino_v[64:96], writes x2 (32ch) -> rdb_x2
        #   conv3 transforms strip `rdb_x2` (32ch) -> wino_v[96:128], writes x3 (32ch) -> rdb_x3
        #   conv4 transforms strip `rdb_x3` (32ch) -> wino_v[128:160], writes x4 (32ch) -> rdb_x4
        #   conv5 transforms strip `rdb_x4` (32ch) -> wino_v[160:192], writes [y0, y1) -> rdb_out
        rdb_slice32_bytes = align_up(
            ws_plan.max_rdb_rows * ws_plan.w_u * geometry.num_grow_ch * 2,
            METAL4_STRIDE_ALIGN_BYTES,
        )
        rdb_slices: tuple[tuple[int, str], ...] = tuple(
            (sc.rdb_dense_buf_offset + k * rdb_slice32_bytes, f"rdb_x{k + 1}")
            for k in range(4)
        )

        rrdb_in: tuple[int, str] = (sc.feat_rrdb_offset, "feat_rrdb")
        buf1: tuple[int, str] = (sc.feat_rdb_a_offset, "feat_rdb_a")
        buf2: tuple[int, str] = (sc.feat_rdb_b_offset, "feat_rdb_b")

        for blk in range(geometry.num_blocks):
            rdb_schedule: tuple[
                tuple[int, tuple[int, str], tuple[int, str], tuple[int, str] | None], ...
            ] = (
                (1, rrdb_in, buf1, None),
                (2, buf1, buf2, None),
                (3, buf2, buf1, rrdb_in),
            )
            for rdb, rdb_in, rdb_out, rdb_res2 in rdb_schedule:
                conv5_flags = 4 if rdb_res2 is not None else 2
                for s_idx, (_y0, _y1, _ys, _ye, _srows, _ty0, _sth, tiles_s) in enumerate(
                    rdb_strips
                ):
                    for conv_idx, (cin, cout) in enumerate(geometry.rdb_channel_pairs):
                        prefix = f"body.{blk}.rdb{rdb}.conv{conv_idx + 1}"
                        if conv_idx == 0:
                            src_off, src_label = rdb_in
                            wino_in_ch = geometry.num_feat  # 64
                            v_ch_start = 0
                        else:
                            src_off, src_label = rdb_slices[conv_idx - 1]
                            wino_in_ch = geometry.num_grow_ch  # 32 (incremental append)
                            v_ch_start = cin - geometry.num_grow_ch
                        v_ch_end = v_ch_start + wino_in_ch
                        dec_rec.dispatch(
                            GRAIN_WINO2D_LIBRARY,
                            GRAIN_KERNEL_WINO_IN,
                            grid=(_div_ceil(wino_in_ch, 32), _div_ceil(tiles_s, 32), 1),
                            tg=wino_in_tg,
                            bindings=(
                                SymbolicArgBinding.buffer(
                                    0, scratch_alloc.id, src_off, label=src_label
                                ),
                                SymbolicArgBinding.buffer(
                                    1,
                                    scratch_alloc.id,
                                    sc.v_buf_offset,
                                    label=f"wino_v[{v_ch_start}:{v_ch_end}]",
                                ),
                                SymbolicArgBinding.buffer(
                                    2,
                                    wino_params_alloc.id,
                                    param_offsets[(b_idx, "rdb_in", s_idx, conv_idx)],
                                    label=f"wino_in_params:s{s_idx}:c{wino_in_ch}@v{v_ch_start}/{v_stride_rdb}",
                                ),
                            ),
                        )
                        is_n32 = cout == 32
                        gemm_kernel = (
                            GRAIN_KERNEL_WINO_GEMM_N32
                            if is_n32
                            else GRAIN_KERNEL_WINO_GEMM_N64
                        )
                        n_tile = 32 if is_n32 else 64
                        wino_u_name = f"{prefix}.wino_u"
                        dec_rec.dispatch(
                            GRAIN_WINO2D_LIBRARY,
                            gemm_kernel,
                            grid=(_div_ceil(cout, n_tile), _div_ceil(tiles_s, 64), 16),
                            tg=wino_gemm_tg,
                            bindings=(
                                SymbolicArgBinding.buffer(
                                    0,
                                    scratch_alloc.id,
                                    sc.v_buf_offset,
                                    label=f"wino_v[0:{cin}]",
                                ),
                                SymbolicArgBinding.buffer(
                                    1,
                                    weights_alloc.id,
                                    slab_layout.offset_of(wino_u_name),
                                    label=wino_u_name,
                                ),
                                SymbolicArgBinding.buffer(
                                    2, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                                ),
                                SymbolicArgBinding.buffer(
                                    3,
                                    wino_params_alloc.id,
                                    param_offsets[(b_idx, "rdb_gemm", s_idx, conv_idx)],
                                    label=f"wino_gemm_params:s{s_idx}:c{cin}x{cout}/v{v_stride_rdb}",
                                ),
                            ),
                        )
                        bias_name = f"{prefix}.bias"
                        out_bindings: list[SymbolicArgBinding] = [
                            SymbolicArgBinding.buffer(
                                0, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                            ),
                            SymbolicArgBinding.buffer(
                                1,
                                weights_alloc.id,
                                slab_layout.offset_of(bias_name),
                                label=bias_name,
                            ),
                        ]
                        if conv_idx == 4:
                            out_bindings.append(
                                SymbolicArgBinding.buffer(
                                    2, scratch_alloc.id, rdb_in[0], label=f"res1:{rdb_in[1]}"
                                )
                            )
                            if rdb_res2 is not None:
                                out_bindings.append(
                                    SymbolicArgBinding.buffer(
                                        3,
                                        scratch_alloc.id,
                                        rdb_res2[0],
                                        label=f"res2:{rdb_res2[1]}",
                                    )
                                )
                            dst_off, dst_label = rdb_out
                            out_param_key = (b_idx, "rdb_out", s_idx, conv_idx, conv5_flags)
                        else:
                            dst_off, dst_label = rdb_slices[conv_idx]
                            out_param_key = (b_idx, "rdb_out", s_idx, conv_idx, 1)
                        out_bindings.append(
                            SymbolicArgBinding.buffer(4, scratch_alloc.id, dst_off, label=dst_label)
                        )
                        out_bindings.append(
                            SymbolicArgBinding.buffer(
                                5,
                                wino_params_alloc.id,
                                param_offsets[out_param_key],
                                label=f"wino_out_params:s{s_idx}:c{conv_idx + 1}",
                            )
                        )
                        dec_rec.dispatch(
                            GRAIN_WINO2D_LIBRARY,
                            GRAIN_KERNEL_WINO_OUT,
                            grid=(_div_ceil(cout, 32), _div_ceil(tiles_s, 32), 1),
                            tg=wino_out_tg,
                            bindings=tuple(out_bindings),
                        )
            # After rdb3 conv5, the updated RRDB trunk resides in `buf1`.
            rrdb_in, buf1, buf2 = buf1, buf2, rrdb_in

        # Stage 3a: Strip-tiled conv_body (64 -> 64 + feat_skip residual) covering [0, tile_h_u)
        for s_idx, (_ty0, _strip_h, tiles_s) in enumerate(bucket_body_strips[b_idx]):
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_IN,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_in_tg,
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, rrdb_in[0], label=rrdb_in[1]),
                    SymbolicArgBinding.buffer(
                        1, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        2,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "body_in", s_idx)],
                        label=f"wino_in_params:conv_body:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_GEMM_N64,
                grid=(1, _div_ceil(tiles_s, 64), 16),
                tg=wino_gemm_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_body.wino_u"),
                        label="conv_body.wino_u",
                    ),
                    SymbolicArgBinding.buffer(
                        2, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        3,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "body_gemm", s_idx)],
                        label=f"wino_gemm_params:conv_body:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_OUT,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_out_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_body.bias"),
                        label="conv_body.bias",
                    ),
                    SymbolicArgBinding.buffer(
                        2, scratch_alloc.id, sc.feat_skip_offset, label="res1:feat_skip"
                    ),
                    SymbolicArgBinding.buffer(4, scratch_alloc.id, buf1[0], label=buf1[1]),
                    SymbolicArgBinding.buffer(
                        5,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "body_out", s_idx)],
                        label=f"wino_out_params:conv_body:s{s_idx}",
                    ),
                ),
            )

        # Stage 3b: Strip-tiled conv_up1 (fused 2x nearest upsample, 64 -> 64) covering [0, h_u)
        for s_idx, (_ty0, _strip_h, tiles_s) in enumerate(bucket_up1_strips[b_idx]):
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_IN,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_in_tg,
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, buf1[0], label=buf1[1]),
                    SymbolicArgBinding.buffer(
                        1, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        2,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "up1_in", s_idx)],
                        label=f"wino_in_params:conv_up1:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_GEMM_N64,
                grid=(1, _div_ceil(tiles_s, 64), 16),
                tg=wino_gemm_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_up1.wino_u"),
                        label="conv_up1.wino_u",
                    ),
                    SymbolicArgBinding.buffer(
                        2, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        3,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "up1_gemm", s_idx)],
                        label=f"wino_gemm_params:conv_up1:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_OUT,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_out_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_up1.bias"),
                        label="conv_up1.bias",
                    ),
                    SymbolicArgBinding.buffer(
                        4, scratch_alloc.id, sc.up1_buf_offset, label="up1_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        5,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "up1_out", s_idx)],
                        label=f"wino_out_params:conv_up1:s{s_idx}",
                    ),
                ),
            )

        # Stage 4: Separable horizontal 8-tap Lanczos4 2x upsample (populated once before tail strips)
        dec_rec.dispatch(
            GRAIN_WINO2D_LIBRARY,
            GRAIN_KERNEL_LANCZOS4_H,
            grid=(_div_ceil(ws_plan.output_width, 16), _div_ceil(ws_plan.input_height, 16), 1),
            tg=(16, 16, 1),
            bindings=(
                SymbolicArgBinding.buffer(
                    0, cont_alloc.id, state_layout.row_bytes, label="state.input_rgb_f32"
                ),
                SymbolicArgBinding.buffer(
                    1, scratch_alloc.id, sc.lanczos_tmp_offset, label="lanczos_tmp"
                ),
                SymbolicArgBinding.buffer(
                    2,
                    wino_params_alloc.id,
                    param_offsets[(b_idx, "lanczos4_h")],
                    label="lanczos4_h_params",
                ),
            ),
        )

        # Stage 5: Fused strip-tiled upsample tail (conv_up2 -> conv_hr -> conv_last)
        # covering [0, output_height) with exact +/-2 halo rows in up2_strip_buf / hr_strip_buf.
        last_op = 0
        for s_idx, (y0, y1, _ys, _ye, _srows, _ty0, _sth, tiles_s) in enumerate(
            bucket_tail_strips[b_idx]
        ):
            # 5a. conv_up2 (2x nearest upsample of global up1_buf -> strip up2_strip_buf)
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_IN,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_in_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.up1_buf_offset, label="up1_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        1, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        2,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "up2_in", s_idx)],
                        label=f"wino_in_params:conv_up2:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_GEMM_N64,
                grid=(1, _div_ceil(tiles_s, 64), 16),
                tg=wino_gemm_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_up2.wino_u"),
                        label="conv_up2.wino_u",
                    ),
                    SymbolicArgBinding.buffer(
                        2, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        3,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "tail_gemm", s_idx)],
                        label=f"wino_gemm_params:conv_up2:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_OUT,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_out_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_up2.bias"),
                        label="conv_up2.bias",
                    ),
                    SymbolicArgBinding.buffer(
                        4, scratch_alloc.id, sc.up2_strip_buf_offset, label="up2_strip_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        5,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "tail_out", s_idx)],
                        label=f"wino_out_params:conv_up2:s{s_idx}",
                    ),
                ),
            )

            # 5b. conv_hr (strip up2_strip_buf -> strip hr_strip_buf)
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_IN,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_in_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.up2_strip_buf_offset, label="up2_strip_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        1, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        2,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "hr_in", s_idx)],
                        label=f"wino_in_params:conv_hr:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_GEMM_N64,
                grid=(1, _div_ceil(tiles_s, 64), 16),
                tg=wino_gemm_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.v_buf_offset, label="wino_v"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_hr.wino_u"),
                        label="conv_hr.wino_u",
                    ),
                    SymbolicArgBinding.buffer(
                        2, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        3,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "tail_gemm", s_idx)],
                        label=f"wino_gemm_params:conv_hr:s{s_idx}",
                    ),
                ),
            )
            dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_WINO_OUT,
                grid=(_div_ceil(geometry.num_feat, 32), _div_ceil(tiles_s, 32), 1),
                tg=wino_out_tg,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.m_buf_offset, label="wino_m"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_hr.bias"),
                        label="conv_hr.bias",
                    ),
                    SymbolicArgBinding.buffer(
                        4, scratch_alloc.id, sc.hr_strip_buf_offset, label="hr_strip_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        5,
                        wino_params_alloc.id,
                        param_offsets[(b_idx, "tail_out", s_idx)],
                        label=f"wino_out_params:conv_hr:s{s_idx}",
                    ),
                ),
            )

            # 5c. Stage 64 B GrainConv2dLastBlendParams template into mutable abi.scalars@128
            # and patch its 4-byte `lanczos_blend` float (offsetof == 32) from runtime
            # CORE_PARAMETER 0 (`abi.scalars@64`), then dispatch conv_last -> RGB8 [y0, y1).
            # Explicit dst=/src= keywords match smelt.preparation.programs.ProgramRecorder.buffer_copy
            # (dst=bindings[0], src=bindings[1], serialized by OpRecord.to_bundle_op()).
            dec_rec.buffer_copy(
                dst=SymbolicArgBinding.buffer(
                    0, scalars_alloc.id, 128, label=f"conv_last_blend_params_live:s{s_idx}"
                ),
                src=SymbolicArgBinding.buffer(
                    1,
                    wino_params_alloc.id,
                    param_offsets[(b_idx, "conv_last", s_idx)],
                    label=f"conv_last_blend_params_tmpl:s{s_idx}",
                ),
                nbytes=64,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"copy_conv_last_params:s{s_idx}",
            )
            dec_rec.buffer_copy(
                dst=SymbolicArgBinding.buffer(
                    0,
                    scalars_alloc.id,
                    128 + 32,
                    label=f"conv_last_blend_params_live.lanczos_blend:s{s_idx}",
                ),
                src=SymbolicArgBinding.buffer(
                    1, scalars_alloc.id, 64, label="core_param:lanczos_blend"
                ),
                nbytes=4,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"patch_lanczos_blend:s{s_idx}",
            )
            last_op = dec_rec.dispatch(
                GRAIN_WINO2D_LIBRARY,
                GRAIN_KERNEL_CONV_LAST_BLEND,
                grid=(_div_ceil(ws_plan.output_width, 16), _div_ceil(y1 - y0, 16), 1),
                tg=(16, 16, 1),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                bindings=(
                    SymbolicArgBinding.buffer(
                        0, scratch_alloc.id, sc.hr_strip_buf_offset, label="hr_strip_buf"
                    ),
                    SymbolicArgBinding.buffer(
                        1,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_last.weight_transposed"),
                        label="conv_last.weight_transposed",
                    ),
                    SymbolicArgBinding.buffer(
                        2,
                        weights_alloc.id,
                        slab_layout.offset_of("conv_last.bias"),
                        label="conv_last.bias",
                    ),
                    SymbolicArgBinding.buffer(
                        3, scratch_alloc.id, sc.lanczos_tmp_offset, label="lanczos_tmp"
                    ),
                    SymbolicArgBinding.buffer(4, media_out_alloc.id, 0, label="media_out_rgb8"),
                    SymbolicArgBinding.buffer(
                        6,
                        scalars_alloc.id,
                        128,
                        label=f"conv_last_blend_params_live:s{s_idx}",
                    ),
                ),
            )
        dec_rec.register_scratch_interval("realesrgan_workspace", scratch_bytes, 0, last_op)
        dec_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.READ,
        )
        catalog.add_program(dec_rec.finalize())

    diffusion_contract = DiffusionDeliveryContract(
        modality=MediaModality.IMAGE,
        iterations=IterationBounds(min_steps=1, default_steps=1, max_steps=1),
        buckets=tuple(media_buckets),
        pixel_format=MediaPixelFormat.RGB8,
        audio_format=AudioPcmFormat.UNSPECIFIED,
        default_bucket_index=0,
        max_batch_outputs=active_slots,
        supports_edits=True,
        supports_mask=False,
        supports_negative_prompt=False,
        max_reference_media=1,
        max_reference_media_bytes=max_in_rgb8_bytes,
        requires_text_encoder=False,
        supported_output_formats=("png", "jpeg"),
        default_output_format="png",
    )

    smelt_regions = tuple(
        StateRegion(r.name, r.offset_bytes, r.aligned_size_bytes) for r in state_layout.regions
    )
    continuation = ContinuationPoolLayout(
        total_rows=state_layout.total_rows,
        execution_rows=state_layout.execution_rows,
        row_bytes=state_layout.row_bytes,
        regions=smelt_regions,
    )
    vision = VisionCapacity(
        max_images_per_request=1,
        patches_per_feature=4,
        patch_capacities=(64, 256, 1024),
        patch_size=16,
    )
    frontend = FrontendContract(
        image_preprocessor=ImagePreprocessorKind.STANDARD_RGB_RESIZE,
        image_layout=ImageLayoutKind.PATCH_FLAT_NHWC,
        position_dimensions=2,
    )
    lanczos_param = CoreParameterSpec(
        name="lanczos_blend",
        default_value=default_lanczos_blend,
        min_value=0.0,
        max_value=1.0,
        affects_prefix_cache=False,
        parameter_index=0,
    )

    contract = ServingContractSpec(
        model_id=REALESRGAN_X2PLUS_RECIPE.canonical_model_id,
        identity=f"realesrgan-x2plus-{arm.name}-apple10-v1",
        vocab=None,
        sampling_defaults=None,
        vision=vision,
        frontend=frontend,
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name=cont_alloc.name,
            row_bytes=state_layout.row_bytes,
        ),
        continuation=continuation,
        max_active=active_slots,
        max_sequence_tokens=max(1, max_plan.tiles_u),
        prefill_chunk_size=1,
        page_tokens=0,
        completion_token_capacity=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=reproduction_args
            or (
                "plan",
                "--recipe",
                REALESRGAN_X2PLUS_RECIPE.name,
                "--arm",
                arm.name,
                "--compact",
                compact,
            ),
            recipe_name=REALESRGAN_X2PLUS_RECIPE.name,
            arm_name=arm.name,
            model_id=REALESRGAN_X2PLUS_RECIPE.canonical_model_id,
            hardware_identity=hw_identity,
            compact=compact,
        ),
        model_contract_version=4,
        vision_feature_slots=active_slots,
        vision_features_per_request=1,
        core_parameters=(lanczos_param,),
        diffusion=diffusion_contract,
        tiered_slabs=(),
    )
    contract.validate(storage)

    weight_payloads: dict[str, bytes] = {
        wino_params_alloc.name: wino_params_bytes,
    }
    if checkpoint_path is not None:
        from diffusion_alloys.recipes.realesrgan.exporter import pack_realesrgan_x2plus_slab

        slab_bytes, _entries, _src_cnt = pack_realesrgan_x2plus_slab(
            checkpoint_path,
            geometry=geometry,
        )
        if len(slab_bytes) != weight_slab_bytes:
            raise ValueError(
                f"Packed RealESRGAN slab size ({len(slab_bytes)} B) != planned "
                f"weight_slab_bytes ({weight_slab_bytes} B)"
            )
        weight_payloads[weights_alloc.name] = slab_bytes

    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads=weight_payloads,
        inspection_summary={
            "serving_residency_limit_bytes": working_set,
            "architecture": geometry.to_dict(),
            "tiered_slab_count": 0,
            "resident_weight_slab_bytes": weight_slab_bytes,
            "wino_weights_bytes": geometry.wino_weights_bytes,
            "default_lanczos_blend": default_lanczos_blend,
            "grain_kernels": list(REALESRGAN_GRAIN_KERNELS),
            "bucket_plans": {
                (b.label or b.canonical_size): p.to_dict() for b, p in bucket_plans
            },
        },
    )


# Canonical smelt.cli hook alias
build_prepared_artifacts = build_realesrgan_prepared_artifacts
