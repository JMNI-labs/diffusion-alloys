"""Exact Sand.ai MAGI-2 (482B / 27B-active) geometry, state layout, and tiered-slab planner.

Pure-Python + NumPy offline module: zero imports of ``torch``, ``diffusers``,
``transformers``, ``mlx``, or ``alloys``, zero environment-variable toggles,
and zero plugin discovery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diffusion_alloys.components.resolutions import latent_token_count
from diffusion_alloys.components.state import (
    STATE_ROW_ALIGN_BYTES,
    DiffusionStateLayout,
    StateRegionSpec,
    align_up,
    build_diffusion_state_layout,
)
from diffusion_alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    DiffusionQuantArm,
    ResolutionBucket,
)

# Reference 256 GB UMA workstation working-set limit and external NVMe streaming budget.
M5_ULTRA_WORKING_SET_BYTES: int = 239_147_548_672  # 222.72 GiB recommendedMaxWorkingSetSize
M5_ULTRA_NVME_4T_GBPS: float = 14.87  # conservative multi-threaded direct-I/O streaming rate


@dataclass(frozen=True, slots=True)
class Magi2Geometry:
    """Verified architectural geometry from ``sand-ai/MAGI-2`` (``configs/magi2.json``)."""

    num_layers: int = 40
    dense_layer_indices: tuple[int, ...] = (0, 1, 38, 39)
    moe_layer_indices: tuple[int, ...] = tuple(range(2, 38))
    hidden_size: int = 6144
    num_streams: int = 4  # mHC multi-stream residual width
    sinkhorn_iters: int = 20
    num_q_heads: int = 64
    num_kv_heads: int = 8
    head_dim: int = 128
    has_attention_sinks: bool = True
    has_attn_sigmoid_gate: bool = True
    dense_intermediate_size: int = 16_384
    dense_modalities: int = 3  # video, audio, text
    moe_num_heads: int = 16
    moe_experts_per_head: int = 256
    moe_head_dim: int = 512
    moe_intermediate_size: int = 2048
    moe_top_k: int = 8
    moe_route_scale: float = 5.16
    video_z_dim: int = 48
    video_vae_stride: tuple[int, int, int] = (4, 16, 16)
    audio_latent_dim: int = 64
    text_hidden_size: int = 5120  # Qwen3.5-27B
    text_vocab_size: int = 248_320  # Qwen3.5-27B vocabulary
    text_eos_token_id: int = 248_044
    max_text_tokens: int = 512
    video_shift: float = 7.0
    audio_shift: float = 3.0
    default_steps: int = 16
    supports_cfg: bool = False

    @property
    def moe_total_experts(self) -> int:
        return self.moe_num_heads * self.moe_experts_per_head

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def is_dense_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dense_layer_indices

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layer_indices

    def video_token_count(self, bucket: ResolutionBucket) -> int:
        t_stride, h_stride, w_stride = self.video_vae_stride
        if h_stride != w_stride:
            raise ValueError(f"Asymmetric spatial stride unsupported: {self.video_vae_stride}")
        return latent_token_count(
            bucket,
            spatial_downsample=h_stride // 2,
            patch_size=2,
            temporal_downsample=t_stride,
        )

    def audio_token_count(self, bucket: ResolutionBucket) -> int:
        fps = bucket.fps or 24.0
        sample_rate = bucket.audio_sample_rate or MAGI2_AUDIO_VAE_SPEC.sample_rate_hz
        duration_s = max(bucket.frames / fps, 1.0 / fps)
        # Derived directly from EAR_VAE sample rate / hop_length (44.1 kHz / 1024 = 43.06640625 Hz).
        latent_rate_hz = sample_rate / MAGI2_AUDIO_VAE_SPEC.hop_length
        return max(1, math.ceil(duration_s * latent_rate_hz))

    def audio_sample_count(self, bucket: ResolutionBucket) -> int:
        fps = bucket.fps or 24.0
        sample_rate = bucket.audio_sample_rate or MAGI2_AUDIO_VAE_SPEC.sample_rate_hz
        duration_s = max(bucket.frames / fps, 1.0 / fps)
        return max(1, int(round(duration_s * sample_rate)))

    def estimate_dense_layer_bytes(self) -> int:
        """Exact BF16 dense layer footprint (attention + 3-modality dense MLP + residual mix)."""
        h = self.hidden_size
        # Attention Q/K/V/O + gate_proj (BF16)
        attn_params = h * (self.q_dim + 2 * self.kv_dim + self.q_dim + self.q_dim)
        # 3-modality dense SwiGLU MLP (gate, up, down)
        mlp_params = self.dense_modalities * (3 * h * self.dense_intermediate_size)
        return align_up((attn_params + mlp_params) * 2, INGOT_PAGE_ALIGN_BYTES)

    def estimate_moe_layer_bytes(self, arm: DiffusionQuantArm) -> int:
        """Estimate 16 KiB-aligned per-MoE-layer byte footprint for ``arm``."""
        h = self.hidden_size
        # Attention + router + norms stay in BF16 (~378 MiB per layer)
        attn_bf16_bytes = (
            h * (self.q_dim + 2 * self.kv_dim + self.q_dim + self.q_dim)
            + h * self.moe_total_experts
        ) * 2
        # MoE experts: W_gate_up [4096, 4096, 512] + W_down [4096, 512, 2048]
        # Total expert params = 4096 * (4096 * 512 + 512 * 2048) = 12,884,901,888 params/layer
        expert_params = self.moe_total_experts * (
            2 * self.moe_intermediate_size * self.moe_head_dim
            + self.moe_head_dim * self.moe_intermediate_size
        )
        prec = arm.dit_precision.lower()
        if prec in ("w6a16_sage2", "w6a16_bf16"):
            # 6-bit packed affine weights + BF16 scale + BF16 bias per group (g=64 -> 6.5 bpp)
            gs = arm.weight_group_size or 64
            eff_bits = 6.0 + 32.0 / gs
        elif prec == "bf16":
            eff_bits = 16.0
        else:
            eff_bits = arm.weight_bits_per_param
        expert_bytes = int((expert_params * eff_bits + 7) // 8)
        return align_up(attn_bf16_bytes + expert_bytes, INGOT_PAGE_ALIGN_BYTES)

    def estimate_adapters_bytes(self) -> int:
        # Patchify / unpatchify / timestep / text & audio adapters (~501 MiB on disk).
        return align_up(525_336_576, INGOT_PAGE_ALIGN_BYTES)


MAGI2_GEOMETRY = Magi2Geometry()


@dataclass(frozen=True, slots=True)
class Magi2VideoVaeSpec:
    """Declarative architecture geometry for the Wan2.2_VAE 3D causal video decoder."""

    architecture: str = "Wan2.2_VAE"
    z_dim: int = 48
    patch_size: int = 2
    temporal_stride: int = 4
    spatial_stride: int = 16
    cache_t: int = 2
    base_dim: int = 160
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    out_channels: int = 3
    color_space: str = "bt709"

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "z_dim": self.z_dim,
            "patch_size": self.patch_size,
            "temporal_stride": self.temporal_stride,
            "spatial_stride": self.spatial_stride,
            "cache_t": self.cache_t,
            "base_dim": self.base_dim,
            "dim_mult": list(self.dim_mult),
            "num_res_blocks": self.num_res_blocks,
            "out_channels": self.out_channels,
            "color_space": self.color_space,
        }


@dataclass(frozen=True, slots=True)
class Magi2AudioVaeSpec:
    """Declarative architecture geometry for the EAR_VAE 44.1 kHz stereo audio decoder."""

    architecture: str = "EAR_VAE"
    latent_dim: int = 64
    sample_rate_hz: int = 44_100
    channels: int = 2
    upsample_strides: tuple[int, ...] = (8, 4, 4, 4, 2)
    hop_length: int = 1024

    def __post_init__(self) -> None:
        stride_product = math.prod(self.upsample_strides)
        if self.hop_length <= 0 or self.hop_length != stride_product:
            raise ValueError(
                f"Magi2AudioVaeSpec.hop_length ({self.hop_length}) must equal "
                f"product of upsample_strides {self.upsample_strides} ({stride_product})"
            )

    @property
    def latent_rate_hz(self) -> float:
        return self.sample_rate_hz / self.hop_length

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "latent_dim": self.latent_dim,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "upsample_strides": list(self.upsample_strides),
            "hop_length": self.hop_length,
        }


MAGI2_VIDEO_VAE_SPEC = Magi2VideoVaeSpec()
MAGI2_AUDIO_VAE_SPEC = Magi2AudioVaeSpec()


@dataclass(frozen=True, slots=True)
class Magi2SlabEntry:
    """Single 16 KiB-aligned external per-layer weight slab in the MAGI-2 tiered plan."""

    slab_id: int
    name: str
    layer_index: int
    is_moe: bool
    shard_filename: str
    data_offset: int
    byte_length: int
    pin_resident: bool


@dataclass(frozen=True, slots=True)
class Magi2TieredSlabPlan:
    """Complete residency vs streaming plan for all 40 MAGI-2 layers."""

    arm_name: str
    working_set_bytes: int
    adapters_bytes: int
    dense_resident_bytes: int
    staging_slot_count: int
    staging_slot_bytes: int
    io_worker_threads: int
    slabs: tuple[Magi2SlabEntry, ...]
    resident_slab_count: int
    streamed_slab_count: int
    resident_slab_bytes: int
    streamed_slab_bytes: int
    estimated_stream_ms_per_layer: float

    @property
    def total_slab_bytes(self) -> int:
        return self.resident_slab_bytes + self.streamed_slab_bytes

    @property
    def total_serving_residency_bytes(self) -> int:
        return (
            self.adapters_bytes
            + self.resident_slab_bytes
            + self.staging_slot_count * self.staging_slot_bytes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "working_set_bytes": self.working_set_bytes,
            "adapters_bytes": self.adapters_bytes,
            "dense_resident_bytes": self.dense_resident_bytes,
            "staging_slot_count": self.staging_slot_count,
            "staging_slot_bytes": self.staging_slot_bytes,
            "io_worker_threads": self.io_worker_threads,
            "resident_slab_count": self.resident_slab_count,
            "streamed_slab_count": self.streamed_slab_count,
            "resident_slab_bytes": self.resident_slab_bytes,
            "streamed_slab_bytes": self.streamed_slab_bytes,
            "total_slab_bytes": self.total_slab_bytes,
            "total_serving_residency_bytes": self.total_serving_residency_bytes,
            "estimated_stream_ms_per_layer": round(self.estimated_stream_ms_per_layer, 2),
        }


def build_magi2_state_layout(
    bucket: ResolutionBucket,
    *,
    geometry: Magi2Geometry = MAGI2_GEOMETRY,
    max_active: int = 1,
) -> DiffusionStateLayout:
    """Build the 256 B-aligned flat ``STATE_ROWS`` layout for a MAGI-2 bucket.

    Row 0 is the immutable zeroed null row; rows ``1..=max_active`` hold the
    active joint video + audio latents, Qwen3.5-27B text conditioning, Fourier
    3D RoPE coordinates, dual video/audio flow-matching schedules, and Philox
    RNG/step cursor.
    """
    v_tokens = geometry.video_token_count(bucket)
    a_tokens = geometry.audio_token_count(bucket)
    # 48-channel Wan2.2/TurboVAED latent + 64-channel EAR_VAE latent (BF16).
    video_latent_bytes = v_tokens * geometry.video_z_dim * 2
    audio_latent_bytes = a_tokens * geometry.audio_latent_dim * 2
    # Fourier 3D RoPE coordinates: (t, h, w) per token in FP32.
    total_tokens = v_tokens + a_tokens + geometry.max_text_tokens
    rope_coord_bytes = total_tokens * 3 * 4
    text_cond_bytes = geometry.max_text_tokens * geometry.text_hidden_size * 2
    # Dual flow-matching schedules: (steps+1) sigmas + steps dts in FP32 (max 32 steps).
    schedule_bytes = (33 + 32) * 4

    regions = (
        StateRegionSpec(
            "video_latent",
            video_latent_bytes,
            "bf16",
            f"Wan2.2/TurboVAED 48ch video latent ({v_tokens} tokens)",
        ),
        StateRegionSpec(
            "audio_latent",
            audio_latent_bytes,
            "bf16",
            f"EAR_VAE 64ch joint audio latent ({a_tokens} tokens)",
        ),
        StateRegionSpec(
            "text_conditioning",
            text_cond_bytes,
            "bf16",
            f"Qwen3.5-27B hidden states ({geometry.max_text_tokens}x{geometry.text_hidden_size})",
        ),
        StateRegionSpec(
            "fourier_rope_coords",
            rope_coord_bytes,
            "fp32",
            f"3D Fourier RoPE (t,h,w) coordinates ({total_tokens} tokens)",
        ),
        StateRegionSpec(
            "video_sigma_schedule",
            schedule_bytes,
            "fp32",
            f"Shifted video flow-matching schedule (shift={geometry.video_shift})",
        ),
        StateRegionSpec(
            "audio_sigma_schedule",
            schedule_bytes,
            "fp32",
            f"Shifted audio flow-matching schedule (shift={geometry.audio_shift})",
        ),
        StateRegionSpec(
            "rng_cursor",
            64,
            "u64",
            "Philox-4x32-10 seed, step index, and active bucket tag",
        ),
    )
    return build_diffusion_state_layout(
        regions,
        max_active=max_active,
        alignment=STATE_ROW_ALIGN_BYTES,
    )


def plan_magi2_tiered_slabs(
    arm: DiffusionQuantArm,
    *,
    working_set_bytes: int = M5_ULTRA_WORKING_SET_BYTES,
    geometry: Magi2Geometry = MAGI2_GEOMETRY,
    checkpoint_path: str | Path | None = None,
    staging_slot_count: int = 2,
    io_worker_threads: int = 4,
    activation_headroom_bytes: int = 20 * (1024**3),
) -> Magi2TieredSlabPlan:
    """Compute a deterministic resident-vs-streamed 40-layer slab plan for MAGI-2.

    All 4 dense layers (0, 1, 38, 39) are always pinned resident. Remaining UMA
    working-set headroom (keeping a desktop-safe OS margin) pins a contiguous
    prefix of MoE layers resident, while the remaining MoE layers stream
    asynchronously through the ping-pong staging slots.
    """
    if staging_slot_count < 2:
        raise ValueError(
            f"staging_slot_count must be >= 2 for ping-pong overlap, got {staging_slot_count}"
        )
    if io_worker_threads < 1:
        raise ValueError(f"io_worker_threads must be >= 1, got {io_worker_threads}")

    ckpt_dir = Path(checkpoint_path) if checkpoint_path is not None else None

    def _resolve_layer_bytes(layer_idx: int) -> tuple[str, int]:
        fname = f"layer_{layer_idx:02d}.safetensors"
        if ckpt_dir is not None:
            candidate = ckpt_dir / fname
            if candidate.is_file():
                return fname, align_up(candidate.stat().st_size, INGOT_PAGE_ALIGN_BYTES)
        if geometry.is_dense_layer(layer_idx):
            return fname, geometry.estimate_dense_layer_bytes()
        return fname, geometry.estimate_moe_layer_bytes(arm)

    adapters_bytes = geometry.estimate_adapters_bytes()
    if ckpt_dir is not None and (ckpt_dir / "adapters.safetensors").is_file():
        adapters_bytes = align_up(
            (ckpt_dir / "adapters.safetensors").stat().st_size,
            INGOT_PAGE_ALIGN_BYTES,
        )

    raw_layers: list[tuple[int, bool, str, int]] = []
    max_moe_bytes = 0
    dense_total = 0
    for idx in range(geometry.num_layers):
        fname, nbytes = _resolve_layer_bytes(idx)
        is_moe = geometry.is_moe_layer(idx)
        raw_layers.append((idx, is_moe, fname, nbytes))
        if is_moe:
            max_moe_bytes = max(max_moe_bytes, nbytes)
        else:
            dense_total += nbytes

    staging_slot_bytes = align_up(max_moe_bytes, INGOT_PAGE_ALIGN_BYTES)
    fixed_residency = (
        adapters_bytes
        + dense_total
        + staging_slot_count * staging_slot_bytes
        + activation_headroom_bytes
    )
    usable_budget = int(working_set_bytes * 0.78)
    moe_resident_budget = max(0, usable_budget - fixed_residency)

    slabs: list[Magi2SlabEntry] = []
    resident_count = 0
    streamed_count = 0
    resident_bytes = 0
    streamed_bytes = 0
    moe_pinned_bytes = 0

    for idx, is_moe, fname, nbytes in raw_layers:
        if not is_moe:
            pin = True
        elif moe_pinned_bytes + nbytes <= moe_resident_budget:
            pin = True
            moe_pinned_bytes += nbytes
        else:
            pin = False

        slabs.append(
            Magi2SlabEntry(
                slab_id=idx,
                name=f"layer_{idx:02d}.{'moe' if is_moe else 'dense'}",
                layer_index=idx,
                is_moe=is_moe,
                shard_filename=fname,
                data_offset=0,
                byte_length=nbytes,
                pin_resident=pin,
            )
        )
        if pin:
            resident_count += 1
            resident_bytes += nbytes
        else:
            streamed_count += 1
            streamed_bytes += nbytes

    est_stream_ms = (max_moe_bytes / 1e9) / M5_ULTRA_NVME_4T_GBPS * 1000.0
    return Magi2TieredSlabPlan(
        arm_name=arm.name,
        working_set_bytes=working_set_bytes,
        adapters_bytes=adapters_bytes,
        dense_resident_bytes=dense_total,
        staging_slot_count=staging_slot_count,
        staging_slot_bytes=staging_slot_bytes,
        io_worker_threads=io_worker_threads,
        slabs=tuple(slabs),
        resident_slab_count=resident_count,
        streamed_slab_count=streamed_count,
        resident_slab_bytes=resident_bytes,
        streamed_slab_bytes=streamed_bytes,
        estimated_stream_ms_per_layer=est_stream_ms,
    )
