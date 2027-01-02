"""Offline preparation planner & Contract-v4 ``smelt`` builder for Sand.ai MAGI-2.

Exports ``build_prepared_artifacts(...)`` compatible with ``smelt.cli.main``
(``diffusion-alloys plan --recipe magi2 --arm w6a16_sage2`` and
``diffusion-alloys export --recipe magi2 ...``) using zero ``torch``/``diffusers``/
``transformers``/``mlx``/``alloys`` imports.

All kernel library names, entry points, and threadgroup dimensions match
``grain.catalog.KERNEL_CATALOG`` verbatim (``grain`` ``main`` + ``#65`` +
``#66`` + ``#68``). Contract output targets ``superalloy`` Contract v4
(``DiffusionDeliveryContract`` + orthogonal ``TieredSlabDesc`` /
``slab_staging_allocation_ids`` / ``ValueSourceKind.TIERED_SLAB_SLOT``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diffusion_alloys.components.compact import CompactMode
from diffusion_alloys.components.resolutions import group_shared_denoise_buckets
from diffusion_alloys.components.state import STATE_ROW_ALIGN_BYTES, align_up
from diffusion_alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES, ResolutionBucket
from diffusion_alloys.recipes.magi2.geometry import (
    MAGI2_GEOMETRY,
    M5_ULTRA_WORKING_SET_BYTES,
    Magi2Geometry,
    build_magi2_state_layout,
    plan_magi2_tiered_slabs,
)

# Device identification metadata for 256 GB M5 Ultra planning (no internal roofline ceilings).
M5_ULTRA_256GB_HARDWARE_PROFILE: dict[str, Any] = {
    "name": "Apple M5 Ultra",
    "hw_model": "Mac17,15",
    "gpu_family": "apple10",
    "macos_version": "27.0.1",
    "msl_version": "MTLLanguageVersion4_1",
    "recommended_working_set_bytes": M5_ULTRA_WORKING_SET_BYTES,
}

# Authoritative verbatim mapping from `grain.catalog.KERNEL_CATALOG` entry point
# to `(library_name, (threads_per_threadgroup, 1, 1))`.
# Every library name, entry point, and threadgroup size exists verbatim in
# `grain` (`main` + `#65` dense `sage2_nax` + `#66` W6A16 `moe_w6_affine_gs64`
# + `#68` `vae_3d_winograd_nax` & `vae_1d_audio_nax`).
MAGI2_GRAIN_KERNEL_DISPATCH: dict[str, tuple[str, tuple[int, int, int]]] = {
    # `grain` main: diffusion step & DiT ops
    "diffusion_philox_init_bf16": ("diffusion_step", (256, 1, 1)),
    "diffusion_patchify_2d_bf16": ("diffusion_step", (256, 1, 1)),
    "diffusion_unpatchify_2d_bf16": ("diffusion_step", (256, 1, 1)),
    "diffusion_euler_cfg_step_fp32": ("diffusion_step", (256, 1, 1)),
    "hc_4stream_pre_bf16": ("hc_mixer", (256, 1, 1)),
    "hc_4stream_post_bf16": ("hc_mixer", (256, 1, 1)),
    "rmsnorm_bf16": ("rmsnorm", (256, 1, 1)),
    "dit_qk_norm_rope_nd_bf16": ("dit_adaln_rope", (128, 1, 1)),
    "dit_flash_attn_nax_bf16_d128": ("dit_flash_attn_nax", (128, 1, 1)),
    "glimmer_attn_sigmoid_gate_bf16": ("glimmer_ops", (256, 1, 1)),
    "gemm_bf16_128x64": ("gemm_bf16", (128, 1, 1)),
    "gemm_bf16_64x64": ("gemm_bf16", (128, 1, 1)),
    "swiglu_bf16": ("swiglu", (256, 1, 1)),
    "router_topk_f32": ("router_topk", (128, 1, 1)),
    "moe_sort_tokens_by_expert": ("moe_grouped_nax", (256, 1, 1)),
    "moe_gather_sorted_a_bf16": ("moe_grouped_nax", (256, 1, 1)),
    "moe_weighted_scatter_reduce_bf16": ("moe_grouped_nax", (256, 1, 1)),
    # `grain#65`: dense rotated-INT8-QK / BF16-PV SageAttention2 (no SpargeAttn block skipping)
    "sage2_smooth_stats_part_d128": ("sage2_nax", (128, 1, 1)),
    "sage2_smooth_stats_fin_d128": ("sage2_nax", (128, 1, 1)),
    "sage2_smooth_v_bf16_d128": ("sage2_nax", (128, 1, 1)),
    "sage2_quant_k_smooth_i8_d128": ("sage2_nax", (128, 1, 1)),
    "sage2_quant_q_and_sink_i8_d128": ("sage2_nax", (128, 1, 1)),
    "sage2_fa_gqa_sinks_32x256_4sg_d128": ("sage2_nax", (128, 1, 1)),
    # `grain#66`: pure W6A16 affine group-64 grouped MoE
    "moe_w6a16_gu_swiglu_32x64_4sg": ("moe_w6_affine_gs64", (128, 1, 1)),
    "moe_w6a16_down_32x64_4sg": ("moe_w6_affine_gs64", (128, 1, 1)),
    # `grain#68`: 3D causal video VAE (Wan2.2_VAE) & 1D stereo audio VAE (EAR_VAE)
    "vae3d_winograd_f2x2_weight_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_winograd_f2x2_input_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_winograd_f2x2_gemm_nax_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_winograd_f2x2_output_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_rmsnorm_silu_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_upsample_2x_f16": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae3d_update_cache_f16": ("vae_3d_winograd_nax", (256, 1, 1)),
    "vae3d_pack_rgb8": ("vae_3d_winograd_nax", (128, 1, 1)),
    "vae1d_audio_snake1d_f32": ("vae_1d_audio_nax", (128, 1, 1)),
    "vae1d_audio_zero_guard_f32": ("vae_1d_audio_nax", (256, 1, 1)),
    "vae1d_audio_conv1d_nax_f32": ("vae_1d_audio_nax", (128, 1, 1)),
    "vae1d_audio_conv1d_small_out_f32": ("vae_1d_audio_nax", (32, 1, 1)),
    "vae1d_audio_conv_transpose1d_nax_f32": ("vae_1d_audio_nax", (128, 1, 1)),
    "vae1d_audio_gemm_nax_f32": ("vae_1d_audio_nax", (128, 1, 1)),
    "vae1d_audio_sdpa_f32": ("vae_1d_audio_nax", (32, 1, 1)),
    "vae1d_audio_rope_qkv_split_f32": ("vae_1d_audio_nax", (128, 1, 1)),
    "vae1d_audio_norm_f32": ("vae_1d_audio_nax", (64, 1, 1)),
    "vae1d_audio_swiglu_f32": ("vae_1d_audio_nax", (256, 1, 1)),
}

MAGI2_SAGE2_PIPELINE_KERNELS: tuple[str, ...] = (
    "sage2_smooth_stats_part_d128",
    "sage2_smooth_stats_fin_d128",
    "sage2_smooth_v_bf16_d128",
    "sage2_quant_k_smooth_i8_d128",
    "sage2_quant_q_and_sink_i8_d128",
    "sage2_fa_gqa_sinks_32x256_4sg_d128",
)

MAGI2_VIDEO_VAE_KERNELS: tuple[str, ...] = (
    "vae3d_rmsnorm_silu_f16",
    "vae3d_winograd_f2x2_weight_f16",
    "vae3d_winograd_f2x2_input_f16",
    "vae3d_winograd_f2x2_gemm_nax_f16",
    "vae3d_winograd_f2x2_output_f16",
    "vae3d_upsample_2x_f16",
    "vae3d_update_cache_f16",
    "vae3d_pack_rgb8",
)

MAGI2_AUDIO_VAE_KERNELS: tuple[str, ...] = (
    "vae1d_audio_norm_f32",
    "vae1d_audio_rope_qkv_split_f32",
    "vae1d_audio_sdpa_f32",
    "vae1d_audio_gemm_nax_f32",
    "vae1d_audio_swiglu_f32",
    "vae1d_audio_snake1d_f32",
    "vae1d_audio_conv1d_nax_f32",
    "vae1d_audio_conv_transpose1d_nax_f32",
    "vae1d_audio_conv1d_small_out_f32",
    "vae1d_audio_zero_guard_f32",
)


def _moe_kernel_entries_for_arm(dit_precision: str) -> tuple[str, str]:
    """Return verbatim ``grain`` ``(gate_up_kernel, down_kernel)`` entry points for ``arm``."""
    prec = dit_precision.lower()
    if prec in ("w6a16_sage2", "w6a16_bf16"):
        return (
            "moe_w6a16_gu_swiglu_32x64_4sg",
            "moe_w6a16_down_32x64_4sg",
        )
    if prec == "bf16":
        return (
            "gemm_bf16_64x64",
            "gemm_bf16_64x64",
        )
    raise ValueError(
        f"Unsupported MAGI-2 dit_precision {dit_precision!r} "
        "(expected one of 'w6a16_sage2', 'w6a16_bf16', 'bf16')"
    )


def _attention_kernel_entry_for_arm(dit_precision: str) -> str:
    """Return verbatim ``grain`` attention kernel entry point for ``arm``."""
    prec = dit_precision.lower()
    if prec == "w6a16_sage2":
        return "sage2_fa_gqa_sinks_32x256_4sg_d128"
    if prec in ("w6a16_bf16", "bf16"):
        return "dit_flash_attn_nax_bf16_d128"
    raise ValueError(
        f"Unsupported MAGI-2 dit_precision {dit_precision!r} "
        "(expected one of 'w6a16_sage2', 'w6a16_bf16', 'bf16')"
    )


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dispatch_grain(
    rec: Any,
    entry_point: str,
    *,
    grid: tuple[int, int, int],
    bindings: tuple[Any, ...],
) -> int:
    """Emit a ``ComputeDispatch`` using the exact verbatim ``grain`` library and TG size."""
    lib_name, tg = MAGI2_GRAIN_KERNEL_DISPATCH[entry_point]
    return int(
        rec.dispatch(
            lib_name,
            entry_point,
            grid=grid,
            tg=tg,
            bindings=bindings,
        )
    )


def build_prepared_artifacts(
    *,
    arm_name: str = "w6a16_sage2",
    device: Any = None,
    working_set_bytes: int | None = None,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | Path | None = None,
    reproduction_args: tuple[str, ...] = (),
    compact: str = CompactMode.AUTO.value,
    geometry: Magi2Geometry = MAGI2_GEOMETRY,
) -> Any:
    """Build validated Contract-v4 ``smelt.preparation.PreparedBuildArtifacts`` for Sand.ai MAGI-2.

    Produces a validated audio-video diffusion ``ServingContractSpec`` (Contract v4)
    paired with orthogonal ``superalloy#60`` tiered weight slabs:
    - ``DiffusionDeliveryContract`` (``MediaModality.AUDIO_VIDEO``,
      ``IterationBounds(8, 16, 32)``, ``MediaPixelFormat.RGB8``,
      ``AudioPcmFormat.PCM_F32LE``) with full ``DIFFUSION_ENCODE``,
      ``DIFFUSION_DENOISE``, and ``DIFFUSION_DECODE`` coverage across all buckets,
    - 41 orthogonal ``TieredSlabDesc`` external slabs (40 per-layer slabs: 4 dense
      + 36 MoE, plus 1 pinned ``weights.adapters`` slab) with dual 16 KiB-aligned
      ping-pong ``slab_staging_allocation_ids`` and
      ``ValueSourceKind.TIERED_SLAB_SLOT`` bindings,
    - Multi-modal 256 B-aligned ``STATE_ROWS`` layout (row 0 null + active slots),
    - 100% verbatim ``grain`` library/entry-point dispatches (``main`` + ``#65``
      dense ``sage2_nax`` + ``#66`` W6A16 ``moe_w6_affine_gs64`` + ``#68`` 3D/1D VAEs).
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
        TieredSlabDesc,
        ValueSourceKind,
        VocabContract,
    )
    from smelt.preparation.diffusion import (
        AudioPcmFormat,
        DiffusionDeliveryContract,
        IterationBounds,
        MediaBucketSpec,
        MediaModality,
        MediaPixelFormat,
        bind_audio_output_bytes,
        bind_diffusion_seed,
        bind_diffusion_step_count,
        bind_diffusion_step_index,
        bind_media_output_bytes,
        expected_audio_output_bytes,
        expected_visual_output_bytes,
    )
    from smelt.preparation.programs import InputIndexingKind

    from diffusion_alloys.recipes import MAGI2_RECIPE

    del snapshot_rows  # diffusion cores do not use autoregressive KV snapshots

    arm = MAGI2_RECIPE.get_arm(arm_name)
    active_slots = max_active if max_active is not None and max_active > 0 else 1

    if device is None:
        default_ws = int(M5_PRO_ROOFLINE_PROFILE.recommended_working_set_bytes)
        working_set = int(working_set_bytes) if working_set_bytes is not None else default_ws
        if working_set == M5_ULTRA_WORKING_SET_BYTES:
            hw_identity = (
                f"{M5_ULTRA_256GB_HARDWARE_PROFILE['name']}|"
                f"{M5_ULTRA_256GB_HARDWARE_PROFILE['hw_model']}|"
                f"{M5_ULTRA_256GB_HARDWARE_PROFILE['gpu_family']}|"
                f"{M5_ULTRA_256GB_HARDWARE_PROFILE['macos_version']}|"
                f"{M5_ULTRA_256GB_HARDWARE_PROFILE['msl_version']}"
            )
        else:
            hw_identity = M5_PRO_ROOFLINE_PROFILE.hardware_identity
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

    slab_plan = plan_magi2_tiered_slabs(
        arm,
        working_set_bytes=working_set,
        geometry=geometry,
        checkpoint_path=checkpoint_path,
    )

    t_stride, h_stride, _ = geometry.video_vae_stride
    bucket_groups = group_shared_denoise_buckets(
        MAGI2_RECIPE.resolution_buckets,
        spatial_downsample=h_stride // 2,
        patch_size=2,
        temporal_downsample=t_stride,
    )

    bucket_specs: list[tuple[int, ResolutionBucket, MediaBucketSpec, int]] = []
    for b_idx, bucket in enumerate(MAGI2_RECIPE.resolution_buckets):
        fps_num = int(round(bucket.fps or 24.0))
        sample_rate = bucket.audio_sample_rate or 44_100
        audio_channels = 2
        audio_samples = geometry.audio_sample_count(bucket)
        vis_bytes = expected_visual_output_bytes(
            MediaPixelFormat.RGB8,
            bucket.width,
            bucket.height,
            bucket.frames,
        )
        aud_bytes = expected_audio_output_bytes(
            AudioPcmFormat.PCM_F32LE,
            audio_samples,
            audio_channels,
        )
        b_layout = build_magi2_state_layout(bucket, geometry=geometry, max_active=active_slots)
        label = bucket.label or bucket.canonical_size
        spec = MediaBucketSpec(
            bucket_index=b_idx,
            label=label,
            width=bucket.width,
            height=bucket.height,
            frames=bucket.frames,
            fps_numerator=fps_num,
            fps_denominator=1,
            audio_sample_rate_hz=sample_rate,
            audio_channels=audio_channels,
            audio_samples=audio_samples,
            visual_output_bytes=vis_bytes,
            audio_output_bytes=aud_bytes,
            required_state_row_bytes=b_layout.row_bytes,
        )
        bucket_specs.append((b_idx, bucket, spec, b_layout.row_bytes))

    largest_bucket: ResolutionBucket = max(
        MAGI2_RECIPE.resolution_buckets,
        key=lambda b: geometry.video_token_count(b) + geometry.audio_token_count(b),
    )
    state_layout = build_magi2_state_layout(
        largest_bucket,
        geometry=geometry,
        max_active=active_slots,
    )
    max_vis_bytes = max(spec.visual_output_bytes for _, _, spec, _ in bucket_specs)
    max_aud_bytes = max(spec.audio_output_bytes for _, _, spec, _ in bucket_specs)

    storage = CoreStorage(rank=0)
    adapters_slab_id = geometry.num_layers
    # Persistent adapters (patchify, unpatchify, timestep, text/audio projections),
    # bound 1:1 to pinned TieredSlabDesc[adapters_slab_id] (`adapters.safetensors`).
    adapters_alloc = storage.allocate_persistent(
        "weights.adapters",
        slab_plan.adapters_bytes,
        dtype="bf16",
        metadata={
            "tiered_slab_id": adapters_slab_id,
            "shard_filename": "adapters.safetensors",
            "pin_resident": True,
        },
    )
    # Retained runtime ABI buffers & ping-pong external slab staging slots.
    scalars_alloc = storage.allocate_retained(
        "abi.scalars",
        nbytes=4096,
        alignment=STATE_ROW_ALIGN_BYTES,
        dtype="u8",
    )
    prompt_tokens_alloc = storage.allocate_retained(
        "abi.prompt_tokens",
        nbytes=align_up(geometry.max_text_tokens * active_slots * 4, STATE_ROW_ALIGN_BYTES),
        alignment=STATE_ROW_ALIGN_BYTES,
        dtype="u32",
    )
    media_out_alloc = storage.allocate_retained(
        "abi.media_out",
        nbytes=align_up(max_vis_bytes * active_slots, STATE_ROW_ALIGN_BYTES),
        alignment=STATE_ROW_ALIGN_BYTES,
        dtype="u8",
    )
    audio_out_alloc = storage.allocate_retained(
        "abi.audio_out",
        nbytes=align_up(max_aud_bytes * active_slots, STATE_ROW_ALIGN_BYTES),
        alignment=STATE_ROW_ALIGN_BYTES,
        dtype="fp32",
    )
    staging_slot_0 = storage.allocate_retained(
        "retained.slab_staging_0",
        slab_plan.staging_slot_bytes,
        alignment=INGOT_PAGE_ALIGN_BYTES,
        dtype="u8",
    )
    staging_slot_1 = storage.allocate_retained(
        "retained.slab_staging_1",
        slab_plan.staging_slot_bytes,
        alignment=INGOT_PAGE_ALIGN_BYTES,
        dtype="u8",
    )
    # Dynamic STATE_ROWS continuation pool (row 0 null + active_slots).
    cont_alloc = storage.allocate_dynamic(
        "state.diffusion_rows",
        Sizing(
            DynamicCapacityGroup.STATE_ROWS,
            unit_bytes=state_layout.row_bytes,
            maximum=state_layout.total_rows,
        ),
        planned_units=state_layout.total_rows,
    )

    # Phase-aliased activation scratch arena sized to peak across mHC, attention, and MoE.
    max_v_tokens = geometry.video_token_count(largest_bucket)
    max_a_tokens = geometry.audio_token_count(largest_bucket)
    max_total_tokens = max_v_tokens + max_a_tokens + geometry.max_text_tokens
    if context_limit is not None and context_limit > 0:
        max_total_tokens = min(max_total_tokens, context_limit)

    phase_mhc_bytes = align_up(
        max_total_tokens * geometry.num_streams * geometry.hidden_size * 2,
        INGOT_PAGE_ALIGN_BYTES,
    )
    qkv_bytes = align_up(
        max_total_tokens * (geometry.q_dim + 2 * geometry.kv_dim) * 2,
        INGOT_PAGE_ALIGN_BYTES,
    )
    qo_bytes = align_up(max_total_tokens * geometry.q_dim * 2, INGOT_PAGE_ALIGN_BYTES)
    kv_bytes = align_up(max_total_tokens * geometry.kv_dim * 2, INGOT_PAGE_ALIGN_BYTES)
    attn_proj_bytes = align_up(max_total_tokens * geometry.hidden_size * 2, INGOT_PAGE_ALIGN_BYTES)
    use_sage2 = arm.dit_precision.lower() == "w6a16_sage2"
    sage2_aux_bytes = (
        align_up(
            max_total_tokens * (geometry.q_dim + 2 * geometry.kv_dim + geometry.num_q_heads * 8),
            INGOT_PAGE_ALIGN_BYTES,
        )
        if use_sage2
        else 0
    )
    phase_attn_bytes = align_up(
        qkv_bytes + qo_bytes * 3 + kv_bytes * 2 + attn_proj_bytes + sage2_aux_bytes,
        INGOT_PAGE_ALIGN_BYTES,
    )
    moe_chunk = min(max_total_tokens, 32_768)
    moe_rows = moe_chunk * geometry.moe_top_k
    phase_moe_bytes = align_up(
        max_total_tokens * (geometry.hidden_size + 2 * geometry.q_dim) * 2
        + moe_rows * (geometry.moe_head_dim * 2 + geometry.moe_intermediate_size) * 2,
        INGOT_PAGE_ALIGN_BYTES,
    )
    scratch_peak_bytes = max(phase_mhc_bytes, phase_attn_bytes, phase_moe_bytes)
    scratch_alloc = storage.allocate_scratch_arena("scratch_arena", scratch_peak_bytes)

    gate_up_kernel, down_kernel = _moe_kernel_entries_for_arm(arm.dit_precision)
    attn_kernel = _attention_kernel_entry_for_arm(arm.dit_precision)
    is_bf16_moe = arm.dit_precision.lower() == "bf16"

    catalog = ProgramCatalog()
    for b_idx, bucket, b_spec, _ in bucket_specs:
        v_tokens = geometry.video_token_count(bucket)
        a_tokens = geometry.audio_token_count(bucket)
        seq_len = min(v_tokens + a_tokens + geometry.max_text_tokens, max_total_tokens)
        label = b_spec.label

        # 1. DIFFUSION_ENCODE: Philox latent init + text-conditioning projection into STATE_ROWS.
        enc_rec = ProgramRecorder(
            ProgramSignature(
                name=f"magi2_encode_{label}",
                kind=ProgramKind.DIFFUSION_ENCODE,
                batch_capacity=active_slots,
                token_capacity=geometry.max_text_tokens,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_seed(enc_rec, scalars_alloc.id, byte_offset=0)
        enc_rec.bind_input(
            prompt_tokens_alloc.id,
            ValueSourceKind.PROMPT_TOKEN,
            byte_offset=0,
            indexing=InputIndexingKind.PACKED_TOKEN,
        )
        enc_rec.bind_input(
            scalars_alloc.id,
            ValueSourceKind.QUERY_LENGTH,
            byte_offset=16,
            indexing=InputIndexingKind.SCALAR,
        )
        _dispatch_grain(
            enc_rec,
            "diffusion_philox_init_bf16",
            grid=(_div_ceil(v_tokens * geometry.video_z_dim, 256), 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scalars_alloc.id, 0),
                SymbolicArgBinding.buffer(1, cont_alloc.id, state_layout.row_bytes),
            ),
        )
        _dispatch_grain(
            enc_rec,
            "gemm_bf16_128x64",
            grid=(
                _div_ceil(geometry.hidden_size, 64),
                _div_ceil(geometry.max_text_tokens, 128),
                1,
            ),
            bindings=(
                SymbolicArgBinding.buffer(0, prompt_tokens_alloc.id, 0),
                SymbolicArgBinding.buffer(1, adapters_alloc.id, 0),
                SymbolicArgBinding.buffer(2, cont_alloc.id, state_layout.row_bytes),
            ),
        )
        enc_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.WRITE,
        )
        catalog.add_program(enc_rec.finalize())

        # 2. DIFFUSION_DENOISE: 40-layer (4 dense + 36 MoE) joint audio-video denoiser.
        den_rec = ProgramRecorder(
            ProgramSignature(
                name=f"magi2_denoise_{label}",
                kind=ProgramKind.DIFFUSION_DENOISE,
                batch_capacity=active_slots,
                token_capacity=seq_len,
                media_bucket_index=b_idx,
                allows_dual_frame_pipeline=False,
            )
        )
        bind_diffusion_step_index(den_rec, scalars_alloc.id, byte_offset=0)
        bind_diffusion_step_count(den_rec, scalars_alloc.id, byte_offset=16)
        den_rec.bind_input(
            staging_slot_0.id,
            ValueSourceKind.TIERED_SLAB_SLOT,
            byte_offset=0,
            indexing=InputIndexingKind.SCALAR,
        )
        den_rec.bind_input(
            staging_slot_1.id,
            ValueSourceKind.TIERED_SLAB_SLOT,
            byte_offset=0,
            indexing=InputIndexingKind.SCALAR,
        )

        # Patchify joint latents into token stream.
        _dispatch_grain(
            den_rec,
            "diffusion_patchify_2d_bf16",
            grid=(_div_ceil(seq_len, 256), 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, cont_alloc.id, state_layout.row_bytes),
                SymbolicArgBinding.buffer(1, adapters_alloc.id, 0),
                SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
            ),
        )

        # Record all 40 transformer blocks (4 dense + 36 MoE) alternating ping-pong slab slots.
        for layer_idx in range(geometry.num_layers):
            slot_alloc = staging_slot_0 if (layer_idx % 2 == 0) else staging_slot_1

            # 2a. 4-stream HC pre-mix + RMSNorm
            _dispatch_grain(
                den_rec,
                "hc_4stream_pre_bf16",
                grid=(seq_len, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, slot_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                ),
            )
            _dispatch_grain(
                den_rec,
                "rmsnorm_bf16",
                grid=(seq_len, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                    SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                ),
            )

            # 2b. QKV BF16 projection + QK-RMSNorm + N-D RoPE
            _dispatch_grain(
                den_rec,
                "gemm_bf16_128x64",
                grid=(
                    _div_ceil(geometry.q_dim + 2 * geometry.kv_dim, 64),
                    _div_ceil(seq_len, 128),
                    1,
                ),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                    SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                ),
            )
            _dispatch_grain(
                den_rec,
                "dit_qk_norm_rope_nd_bf16",
                grid=(seq_len, geometry.num_q_heads, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                ),
            )

            # 2c. Attention (dense Sage2 rotated-INT8-QK/BF16-PV OR exact BF16 FlashAttention)
            if use_sage2:
                _dispatch_grain(
                    den_rec,
                    "sage2_smooth_stats_part_d128",
                    grid=(_div_ceil(seq_len, 128), geometry.num_kv_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "sage2_smooth_stats_fin_d128",
                    grid=(geometry.num_kv_heads, 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "sage2_smooth_v_bf16_d128",
                    grid=(_div_ceil(seq_len, 128), geometry.num_kv_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "sage2_quant_k_smooth_i8_d128",
                    grid=(_div_ceil(seq_len, 128), geometry.num_kv_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "sage2_quant_q_and_sink_i8_d128",
                    grid=(_div_ceil(seq_len, 128), geometry.num_q_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "sage2_fa_gqa_sinks_32x256_4sg_d128",
                    grid=(_div_ceil(seq_len, 32), geometry.num_q_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                    ),
                )
            else:
                _dispatch_grain(
                    den_rec,
                    attn_kernel,
                    grid=(_div_ceil(seq_len, 32), geometry.num_q_heads, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                    ),
                )

            # 2d. Attention sigmoid output gate + O-proj + 4-stream HC post-mix
            _dispatch_grain(
                den_rec,
                "glimmer_attn_sigmoid_gate_bf16",
                grid=(_div_ceil(geometry.q_dim, 256), seq_len, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                ),
            )
            _dispatch_grain(
                den_rec,
                "gemm_bf16_128x64",
                grid=(_div_ceil(geometry.hidden_size, 64), _div_ceil(seq_len, 128), 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                    SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                ),
            )
            _dispatch_grain(
                den_rec,
                "hc_4stream_post_bf16",
                grid=(seq_len, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, slot_alloc.id, 0),
                    SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                ),
            )

            # 2e. Feed-Forward: dense BF16 SwiGLU (layers 0,1,38,39) or 16H x 256E MoE (layers 2..37)
            if geometry.is_dense_layer(layer_idx):
                _dispatch_grain(
                    den_rec,
                    "gemm_bf16_128x64",
                    grid=(
                        _div_ceil(geometry.dense_intermediate_size * 2, 64),
                        _div_ceil(seq_len, 128),
                        1,
                    ),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "swiglu_bf16",
                    grid=(_div_ceil(geometry.dense_intermediate_size, 256), seq_len, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "gemm_bf16_128x64",
                    grid=(_div_ceil(geometry.hidden_size, 64), _div_ceil(seq_len, 128), 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
                    ),
                )
            else:
                # Top-8 router + expert token sort + gather + grouped MoE + scatter-reduce
                _dispatch_grain(
                    den_rec,
                    "router_topk_f32",
                    grid=(seq_len, 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "moe_sort_tokens_by_expert",
                    grid=(_div_ceil(seq_len * geometry.moe_top_k, 256), 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "moe_gather_sorted_a_bf16",
                    grid=(_div_ceil(seq_len * geometry.moe_top_k, 256), 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    gate_up_kernel,
                    grid=(_div_ceil(geometry.moe_intermediate_size, 64), 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                if is_bf16_moe:
                    _dispatch_grain(
                        den_rec,
                        "swiglu_bf16",
                        grid=(_div_ceil(geometry.moe_intermediate_size, 256), moe_rows, 1),
                        bindings=(
                            SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                            SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                        ),
                    )
                _dispatch_grain(
                    den_rec,
                    down_kernel,
                    grid=(_div_ceil(geometry.moe_head_dim, 64), 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, slot_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )
                _dispatch_grain(
                    den_rec,
                    "moe_weighted_scatter_reduce_bf16",
                    grid=(_div_ceil(seq_len, 256), 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                        SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                    ),
                )

        # Unpatchify velocity prediction and advance flow-matching Euler step in STATE_ROWS.
        _dispatch_grain(
            den_rec,
            "diffusion_unpatchify_2d_bf16",
            grid=(_div_ceil(seq_len, 256), 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
                SymbolicArgBinding.buffer(1, adapters_alloc.id, 0),
                SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
            ),
        )
        last_denoise_op = _dispatch_grain(
            den_rec,
            "diffusion_euler_cfg_step_fp32",
            grid=(_div_ceil(v_tokens * geometry.video_z_dim, 256), 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, cont_alloc.id, state_layout.row_bytes),
                SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
                SymbolicArgBinding.buffer(2, scalars_alloc.id, 0),
            ),
        )
        den_rec.register_scratch_interval("block_activations", scratch_peak_bytes, 0, last_denoise_op)
        den_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.READ_WRITE,
        )
        catalog.add_program(den_rec.finalize())

        # 3. DIFFUSION_DECODE: 3D causal video VAE (Wan2.2_VAE) + 1D stereo audio VAE (EAR_VAE).
        dec_rec = ProgramRecorder(
            ProgramSignature(
                name=f"magi2_decode_{label}",
                kind=ProgramKind.DIFFUSION_DECODE,
                batch_capacity=active_slots,
                token_capacity=max(1, v_tokens),
                media_bucket_index=b_idx,
            )
        )
        bind_media_output_bytes(dec_rec, media_out_alloc.id, byte_offset=0)
        bind_audio_output_bytes(dec_rec, audio_out_alloc.id, byte_offset=0)

        # 3a. 3D causal video VAE (`grain#68` vae_3d_winograd_nax) -> RGB8 media_out
        for ep in MAGI2_VIDEO_VAE_KERNELS:
            out_buf = media_out_alloc.id if ep == "vae3d_pack_rgb8" else scratch_alloc.id
            _dispatch_grain(
                dec_rec,
                ep,
                grid=(_div_ceil(max(1, v_tokens), 64), 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, cont_alloc.id, state_layout.row_bytes),
                    SymbolicArgBinding.buffer(1, adapters_alloc.id, 0),
                    SymbolicArgBinding.buffer(2, out_buf, 0),
                ),
            )

        # 3b. 1D stereo audio VAE (`grain#68` vae_1d_audio_nax) -> PCM_F32LE audio_out
        last_dec_op = 0
        for ep in MAGI2_AUDIO_VAE_KERNELS:
            out_buf = audio_out_alloc.id if ep == "vae1d_audio_zero_guard_f32" else scratch_alloc.id
            last_dec_op = _dispatch_grain(
                dec_rec,
                ep,
                grid=(_div_ceil(max(1, a_tokens), 32), 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, cont_alloc.id, state_layout.row_bytes),
                    SymbolicArgBinding.buffer(1, adapters_alloc.id, 0),
                    SymbolicArgBinding.buffer(2, out_buf, 0),
                ),
            )
        dec_rec.register_scratch_interval("vae_decode_workspace", scratch_peak_bytes, 0, last_dec_op)
        dec_rec.record_state_access(
            cont_alloc.id,
            state_layout.row_bytes,
            active_slots * state_layout.row_bytes,
            state_layout.row_bytes,
            StateAccessKind.READ,
        )
        catalog.add_program(dec_rec.finalize())

    diffusion_contract = DiffusionDeliveryContract(
        modality=MediaModality.AUDIO_VIDEO,
        iterations=IterationBounds(
            min_steps=MAGI2_RECIPE.iteration_bounds.min_steps,
            default_steps=geometry.default_steps,
            max_steps=MAGI2_RECIPE.iteration_bounds.max_steps,
        ),
        buckets=tuple(spec for _, _, spec, _ in bucket_specs),
        pixel_format=MediaPixelFormat.RGB8,
        audio_format=AudioPcmFormat.PCM_F32LE,
        default_bucket_index=0,
        max_batch_outputs=active_slots,
        supports_edits=False,
        supports_mask=False,
        supports_negative_prompt=False,
        max_reference_media=0,
        max_reference_media_bytes=0,
        requires_text_encoder=True,
        supported_output_formats=("mp4",),
        default_output_format="mp4",
    )

    layer_slabs = tuple(
        TieredSlabDesc(
            id=s.slab_id,
            name=s.name,
            layer_index=s.layer_index,
            byte_length=s.byte_length,
            shard_filename=s.shard_filename,
            data_offset=s.data_offset,
            pin_resident=s.pin_resident,
        )
        for s in slab_plan.slabs
    )
    adapters_slab = TieredSlabDesc(
        id=adapters_slab_id,
        name=adapters_alloc.name,
        layer_index=adapters_slab_id,
        byte_length=slab_plan.adapters_bytes,
        shard_filename="adapters.safetensors",
        data_offset=0,
        pin_resident=True,
    )
    tiered_slabs = (*layer_slabs, adapters_slab)

    smelt_regions = tuple(
        StateRegion(r.name, r.offset_bytes, r.aligned_size_bytes)
        for r in state_layout.regions
    )
    continuation = ContinuationPoolLayout(
        total_rows=state_layout.total_rows,
        execution_rows=state_layout.execution_rows,
        row_bytes=state_layout.row_bytes,
        regions=smelt_regions,
    )
    contract = ServingContractSpec(
        model_id=MAGI2_RECIPE.canonical_model_id,
        identity=f"magi2-{arm.name}-apple10-v1",
        vocab=VocabContract(
            vocabulary=geometry.text_vocab_size,
            input_vocabulary=geometry.text_vocab_size,
            eos_token_ids=(geometry.text_eos_token_id,),
        ),
        sampling_defaults=None,
        vision=VisionCapacity(),
        frontend=FrontendContract(),
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name=cont_alloc.name,
            row_bytes=state_layout.row_bytes,
        ),
        continuation=continuation,
        max_active=active_slots,
        max_sequence_tokens=max_total_tokens,
        prefill_chunk_size=max_total_tokens,
        page_tokens=0,
        completion_token_capacity=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=reproduction_args
            or ("plan", "--recipe", "magi2", "--arm", arm.name, "--compact", compact),
            recipe_name=MAGI2_RECIPE.name,
            arm_name=arm.name,
            model_id=MAGI2_RECIPE.canonical_model_id,
            hardware_identity=hw_identity,
            compact=compact,
        ),
        model_contract_version=4,
        diffusion=diffusion_contract,
        tiered_slabs=tiered_slabs,
        slab_staging_allocation_ids=(staging_slot_0.id, staging_slot_1.id),
    )
    contract.validate(storage)

    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={},
        inspection_summary={
            "serving_residency_limit_bytes": working_set,
            "tiered_slab_plan": slab_plan.to_dict(),
            "adapters_slab": {
                "slab_id": adapters_slab.id,
                "allocation_name": adapters_alloc.name,
                "shard_filename": adapters_slab.shard_filename,
                "byte_length": adapters_slab.byte_length,
                "pin_resident": adapters_slab.pin_resident,
            },
            "state_layout": state_layout.to_dict(),
            "shared_bucket_token_counts": list(bucket_groups.keys()),
            "moe_kernels": [gate_up_kernel, down_kernel],
            "attention_kernel": attn_kernel,
        },
    )
