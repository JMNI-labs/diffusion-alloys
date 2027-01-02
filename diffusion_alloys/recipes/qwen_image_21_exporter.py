"""Contract-v4 ``smelt`` exporter and Metal 4 program builder for ``Qwen/Qwen-Image-2.1(-Turbo)``.

Pure Python/NumPy + ``smelt`` ABI implementation (zero ``torch``, ``diffusers``,
``transformers``, or ``alloys`` imports):

1. **``DIFFUSION_ENCODE``:** ``Qwen3-VL-8B`` 36L text encoder (pre-final-RMSNorm
   hidden state!) -> ``txt_in`` -> ``diffusion_philox_init_bf16`` latent init ->
   Step-0 prefix KV-cache prefill (``GRAIN_DIT_ATTN_MASK_HYBRID``).
2. **``DIFFUSION_DENOISE``:** 32L Single-Stream Block-Causal DiT using
   ``dit_adaln_rmsnorm_bf16`` (``LAYERNORM | NO_GAMMA | NO_SHIFT``), Tier-1
   ``fwht128_smooth_quant_int8_per_row_bf16`` + ``gemm_w8a8_int8_bf16_64x128``
   (or ``w8a8_two_rot`` / ``w8a8_g128`` / ``bf16``), automatic lossless BF16
   promotion on extreme activation-outlier sites (``rms_ratio > 100x``),
   ``dit_qk_norm_rope_nd_bf16``, ``dit_flash_attn_nax_bf16_d128`` (prefix KV
   cache), ``dit_gated_residual_add_bf16`` (``TANH``), ``swiglu_bf16``,
   ``norm_out``, ``proj_out``, and ``diffusion_euler_cfg_step_fp32``.
3. **``DIFFUSION_DECODE``:** Full ``AutoencoderKLQwenImage21`` 64ch 16x spatial
   RGBA VAE decoder emitting ``MediaPixelFormat.RGBA8`` directly into
   ``MEDIA_OUTPUT_BYTES``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.compact import (
    CompactMode,
)
from diffusion_alloys.components.rotated_w8a8 import (
    DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    DEFAULT_SMOOTHQUANT_ALPHA,
    compute_rms_smoothquant_scales_fp64,
    quantize_rotated_w8a8_tier1_fp64,
    quantize_rotated_w8a8_tier2_g128_fp64,
)
from diffusion_alloys.components.safetensors_io import (
    CheckpointTensorStore,
    f32_to_bf16_bytes,
)
from diffusion_alloys.components.state import (
    STATE_ROW_ALIGN_BYTES,
    DiffusionStateLayout,
    StateRegionSpec,
    build_diffusion_state_layout,
)
from diffusion_alloys.components.vae_qwen21 import (
    QWEN21_VAE_LATENTS_MEAN,
    QWEN21_VAE_LATENTS_STD,
    Qwen21VaeConfig,
    pack_conv2d_weight_for_im2col_bf16,
    plan_qwen21_vae_decoder_weights,
    record_qwen21_vae_decode_program,
)
from diffusion_alloys.recipes.qwen_image_21 import (
    QWEN21_AXES_DIMS_ROPE,
    QWEN21_FFN_SIZE,
    QWEN21_HEAD_DIM,
    QWEN21_HIDDEN_SIZE,
    QWEN21_LATENT_CHANNELS,
    QWEN21_NUM_HEADS,
    QWEN21_NUM_LAYERS,
    QWEN21_TURBO_SAMPLE_SIGMAS,
    QWEN21_VAE_OUT_CHANNELS,
    QWEN21_VAE_SCALE_FACTOR,
    build_qwen21_3d_pos_ids,
    build_qwen21_inv_freq,
    plan_qwen_image_21_dit_weights,
)

# Default Qwen3-VL-8B text encoder geometry (pre-final-RMSNorm embeddings).
QWEN3_VL_8B_VOCAB_SIZE: int = 151_936
QWEN3_VL_8B_EOS_TOKENS: tuple[int, ...] = (151_645, 151_643)
QWEN3_VL_8B_NUM_LAYERS: int = 36
QWEN3_VL_8B_HIDDEN_SIZE: int = 4096
QWEN3_VL_8B_FFN_SIZE: int = 12_288
QWEN3_VL_8B_NUM_Q_HEADS: int = 32
QWEN3_VL_8B_NUM_KV_HEADS: int = 8
QWEN3_VL_8B_HEAD_DIM: int = 128

DEFAULT_QWEN21_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1280, 768),
    (768, 1280),
    (512, 512),
)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True, slots=True)
class Qwen21ModelConfig:
    """Complete model geometry for ``Qwen-Image-2.1(-Turbo)`` (production or scaled test)."""

    dit_num_layers: int = QWEN21_NUM_LAYERS
    dit_hidden_size: int = QWEN21_HIDDEN_SIZE
    dit_ffn_size: int = QWEN21_FFN_SIZE
    dit_num_heads: int = QWEN21_NUM_HEADS
    dit_head_dim: int = QWEN21_HEAD_DIM
    latent_channels: int = QWEN21_LATENT_CHANNELS
    vae_scale_factor: int = QWEN21_VAE_SCALE_FACTOR
    vae_out_channels: int = QWEN21_VAE_OUT_CHANNELS
    text_num_layers: int = QWEN3_VL_8B_NUM_LAYERS
    text_hidden_size: int = QWEN3_VL_8B_HIDDEN_SIZE
    text_ffn_size: int = QWEN3_VL_8B_FFN_SIZE
    text_num_q_heads: int = QWEN3_VL_8B_NUM_Q_HEADS
    text_num_kv_heads: int = QWEN3_VL_8B_NUM_KV_HEADS
    text_head_dim: int = QWEN3_VL_8B_HEAD_DIM
    vocab_size: int = QWEN3_VL_8B_VOCAB_SIZE
    max_text_tokens: int = 512
    vae: Qwen21VaeConfig = Qwen21VaeConfig()


def build_qwen21_state_layout(
    cfg: Qwen21ModelConfig,
    *,
    max_latent_tokens: int,
    max_active: int = 1,
    num_steps: int = 8,
) -> DiffusionStateLayout:
    """Build the 256 B-aligned flat ``STATE_ROWS`` layout for one active generation slot."""
    lat_elems = max_latent_tokens * cfg.latent_channels
    prefix_kv_bytes = cfg.dit_num_layers * cfg.max_text_tokens * cfg.dit_hidden_size * 2
    txt_proj_bytes = cfg.max_text_tokens * cfg.dit_hidden_size * 2
    # (num_steps + 1) modulation tables x 4 x H BF16 (steps 0..N-1 + t=0 prefix modulation)
    mod_table_bytes = (num_steps + 1) * 4 * cfg.dit_hidden_size * 2
    regions = (
        StateRegionSpec("latent_f32", lat_elems * 4, "fp32", "FP32 flow-matching latent accumulator"),
        StateRegionSpec("latent_bf16", lat_elems * 2, "bf16", "BF16 latent mirror for DiT img_in"),
        StateRegionSpec("txt_proj_bf16", txt_proj_bytes, "bf16", "Qwen3-VL pre-norm -> txt_in embeddings"),
        StateRegionSpec("prefix_kv_k_bf16", prefix_kv_bytes, "bf16", "Cached Step-0 causal prefix K"),
        StateRegionSpec("prefix_kv_v_bf16", prefix_kv_bytes, "bf16", "Cached Step-0 causal prefix V"),
        StateRegionSpec("mod_tables_bf16", mod_table_bytes, "bf16", "Shared AdaLN modulation vectors"),
        StateRegionSpec("step_meta", 256, "u32", "Active prompt_len, seed, bucket & step metadata"),
    )
    return build_diffusion_state_layout(
        regions,
        max_active=max_active,
        alignment=STATE_ROW_ALIGN_BYTES,
    )


def _quant_prep_and_gemm_kernels(arm_name: str) -> tuple[str | None, str]:
    """Return ``(act_prep_kernel, gemm_kernel)`` matching ``grain`` MSL 4.1 entry points."""
    if arm_name == "bf16":
        return (None, "gemm_bf16_out_128x64")
    if arm_name == "w8a8_rot":
        return ("fwht128_smooth_quant_int8_per_row_bf16", "gemm_w8a8_int8_bf16_64x128")
    if arm_name == "w8a8_two_rot":
        return ("two_fwht128_signed_smooth_quant_int8_per_row_bf16", "gemm_w8a8_int8_bf16_64x128")
    if arm_name == "w8a8_g128":
        return ("fwht128_quant_int8_g128_bf16", "gemm_w8a8_int8_g128")
    raise ValueError(
        f"Unsupported Qwen-Image-2.1 export arm {arm_name!r}; "
        f"expected one of ('w8a8_rot', 'w8a8_two_rot', 'w8a8_g128', 'bf16')"
    )


def record_qwen21_encode_program(
    recorder: Any,
    *,
    cfg: Qwen21ModelConfig,
    width: int,
    height: int,
    state_layout: DiffusionStateLayout,
    state_alloc_id: int,
    scalars_alloc_id: int,
    text_weights_alloc_id: int,
    dit_weights_alloc_id: int,
    params_alloc_id: int,
    scratch_alloc_id: int,
) -> dict[str, int]:
    """Record ``DIFFUSION_ENCODE``: Qwen3-VL-8B (pre-final-RMSNorm) + ``txt_in`` + Philox init."""
    from smelt.preparation.diffusion import (
        bind_diffusion_bucket_index,
        bind_diffusion_dims,
        bind_diffusion_seed,
    )
    from smelt.preparation.programs import (
        BarrierKind,
        InputIndexingKind,
        SymbolicArgBinding,
        ValueSourceKind,
    )

    lat_h = height // cfg.vae_scale_factor
    lat_w = width // cfg.vae_scale_factor
    s_img = lat_h * lat_w
    s_txt = cfg.max_text_tokens
    h = cfg.text_hidden_size
    ffn = cfg.text_ffn_size

    # Bind Contract-v4 DIFFUSION_ENCODE scalar & prompt inputs
    bind_diffusion_seed(recorder, scalars_alloc_id, byte_offset=0)
    bind_diffusion_bucket_index(recorder, scalars_alloc_id, byte_offset=16)
    bind_diffusion_dims(recorder, scalars_alloc_id, byte_offset=32)
    recorder.bind_input(
        scalars_alloc_id,
        ValueSourceKind.QUERY_LENGTH,
        byte_offset=64,
        indexing=InputIndexingKind.SCALAR,
    )
    recorder.bind_input(
        scalars_alloc_id,
        ValueSourceKind.PROMPT_TOKEN,
        byte_offset=128,
        indexing=InputIndexingKind.PACKED_TOKEN,
    )

    # Scratch offsets for text encoder prefill
    hid_bytes = _align_up(s_txt * h * 2, 256)
    qkv_bytes = _align_up(s_txt * (h + 2 * cfg.text_num_kv_heads * cfg.text_head_dim) * 2, 256)
    gate_up_bytes = _align_up(s_txt * 2 * ffn * 2, 256)
    swiglu_bytes = _align_up(s_txt * ffn * 2, 256)
    slot_hid = 0
    slot_norm = hid_bytes
    slot_qkv = slot_norm + hid_bytes
    slot_attn = slot_qkv + qkv_bytes
    slot_gu = slot_attn + hid_bytes
    slot_sw = slot_gu + gate_up_bytes
    scratch_bytes = slot_sw + swiglu_bytes

    param_cursor = 0

    def _p(sz: int = 64) -> int:
        nonlocal param_cursor
        off = param_cursor
        param_cursor += _align_up(sz, 64)
        return off

    # 1. Embed lookup (gather_rows_bf16)
    recorder.dispatch(
        "gather_rows_bf16",
        "gather_rows_bf16",
        grid=(_div_ceil(s_txt * h, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, text_weights_alloc_id, 0, label="text_embed_tokens"),
            SymbolicArgBinding.buffer(1, scalars_alloc_id, 128, label="prompt_tokens"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="text_hidden"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="gather_p"),
        ),
        barrier_before=BarrierKind.NONE,
        label="text_encoder.embed_tokens",
    )

    # 2. 36L Qwen3-VL-8B transformer trunk (extracting PRE-final-RMSNorm hidden state!)
    for layer in range(cfg.text_num_layers):
        recorder.dispatch(
            "rmsnorm_bf16",
            "rmsnorm_bf16",
            grid=(s_txt, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_in"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.norm1"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="h_norm"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="rms_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.input_layernorm",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(h + 2 * cfg.text_num_kv_heads * cfg.text_head_dim, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="A"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.qkv"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_qkv, label="QKV"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="qkv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.qkv",
        )
        recorder.dispatch(
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax_bf16_d128",
            grid=(_div_ceil(s_txt, 64), cfg.text_num_q_heads, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_qkv, label="K"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_qkv, label="V"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(64), label="causal_attn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.causal_attn",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(h, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.o_proj"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="h_res"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="o_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.o_proj",
        )
        recorder.dispatch(
            "rmsnorm_bf16",
            "rmsnorm_bf16",
            grid=(s_txt, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_in"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.norm2"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="h_norm"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="rms2_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.post_attn_layernorm",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(2 * ffn, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="A"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.gate_up"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_gu, label="GU"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="gu_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.gate_up",
        )
        recorder.dispatch(
            "swiglu_bf16",
            "swiglu_bf16",
            grid=(_div_ceil(s_txt * ffn, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gu, label="GU"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_sw, label="SW"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="sw_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.swiglu",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(h, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_sw, label="SW"),
                SymbolicArgBinding.buffer(1, text_weights_alloc_id, 0, label=f"text.l{layer}.down"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="h_out"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="dn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.l{layer}.down_proj",
        )

    # 3. Project pre-final-RMSNorm text hidden states through DiT txt_in -> STATE_ROWS.txt_proj_bf16
    txt_proj_off = state_layout.region_by_name("txt_proj_bf16").offset_bytes
    recorder.dispatch(
        "rmsnorm_bf16",
        "rmsnorm_bf16",
        grid=(s_txt, 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="pre_norm_text"),
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="txt_in.text_norm_w_plus_1"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="txt_normed"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="txt_norm_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.text_norm",
    )
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(cfg.dit_hidden_size, 64), _div_ceil(s_txt, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="txt_normed"),
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="txt_in.out_layer"),
            SymbolicArgBinding.buffer(2, state_alloc_id, txt_proj_off, label="state.txt_proj_bf16"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="txt_proj_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.proj",
    )

    # 4. Stateless Philox-4x32-10 initial latent draw seeded from DIFFUSION_SEED
    lat_bf16_off = state_layout.region_by_name("latent_bf16").offset_bytes
    lat_elems = s_img * cfg.latent_channels
    recorder.dispatch(
        "diffusion_philox_init_bf16",
        "diffusion_philox_init_bf16",
        grid=(_div_ceil(lat_elems, 1024), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, lat_bf16_off, label="state.latent_bf16"),
            SymbolicArgBinding.buffer(1, scalars_alloc_id, 0, label="diffusion_seed"),
            SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="philox_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="diffusion.philox_init",
    )

    return {"scratch_bytes": scratch_bytes, "param_bytes": param_cursor}


def record_qwen21_denoise_program(
    recorder: Any,
    *,
    cfg: Qwen21ModelConfig,
    arm_name: str,
    width: int,
    height: int,
    state_layout: DiffusionStateLayout,
    state_alloc_id: int,
    scalars_alloc_id: int,
    dit_weights_alloc_id: int,
    params_alloc_id: int,
    scratch_alloc_id: int,
    outlier_promoted_sites: Sequence[str] = (),
    is_turbo: bool = True,
) -> dict[str, int]:
    """Record ``DIFFUSION_DENOISE`` for one 32L Single-Stream Block-Causal DiT step."""
    from smelt.preparation.diffusion import (
        bind_diffusion_bucket_index,
        bind_diffusion_dims,
        bind_diffusion_step_count,
        bind_diffusion_step_index,
    )
    from smelt.preparation.programs import (
        BarrierKind,
        InputIndexingKind,
        SymbolicArgBinding,
        ValueSourceKind,
    )

    lat_h = height // cfg.vae_scale_factor
    lat_w = width // cfg.vae_scale_factor
    s_img = lat_h * lat_w
    s_max = s_img + cfg.max_text_tokens
    h = cfg.dit_hidden_size
    ffn = cfg.dit_ffn_size

    # Bind Contract-v4 DIFFUSION_DENOISE scalar inputs
    bind_diffusion_step_index(recorder, scalars_alloc_id, byte_offset=0)
    bind_diffusion_step_count(recorder, scalars_alloc_id, byte_offset=16)
    bind_diffusion_bucket_index(recorder, scalars_alloc_id, byte_offset=32)
    bind_diffusion_dims(recorder, scalars_alloc_id, byte_offset=48)
    if not is_turbo:
        recorder.bind_input(
            scalars_alloc_id,
            ValueSourceKind.CORE_PARAMETER,
            byte_offset=80,
            indexing=InputIndexingKind.SCALAR,
            core_parameter_index=0,
        )

    act_prep_kernel, trunk_gemm_kernel = _quant_prep_and_gemm_kernels(arm_name)
    promoted = frozenset(outlier_promoted_sites)

    # Scratch layout mirroring verified qwen21_metal4_e2e.mm
    hid_bytes = _align_up(s_max * h * 2, 256)
    xq_bytes = _align_up(s_max * ffn * 1, 256)
    ascale_bytes = _align_up(s_max * (ffn // 128) * 4, 256)
    qkv_bytes = _align_up(s_max * 3 * h * 2, 256)
    gu_bytes = _align_up(s_max * 2 * ffn * 2, 256)
    sw_bytes = _align_up(s_max * ffn * 2, 256)
    vpred_bytes = _align_up(s_img * cfg.latent_channels * 2, 256)

    slot_hid = 0
    slot_norm = slot_hid + hid_bytes
    slot_xq = slot_norm + hid_bytes
    slot_ascale = slot_xq + xq_bytes
    slot_qkv = slot_ascale + ascale_bytes
    slot_attn = slot_qkv + qkv_bytes
    slot_gu = slot_attn + hid_bytes
    slot_sw = slot_gu + gu_bytes
    slot_branch = slot_sw + sw_bytes
    slot_vpred = slot_branch + hid_bytes
    scratch_bytes = slot_vpred + vpred_bytes

    lat_f32_off = state_layout.region_by_name("latent_f32").offset_bytes
    lat_bf16_off = state_layout.region_by_name("latent_bf16").offset_bytes
    mod_off = state_layout.region_by_name("mod_tables_bf16").offset_bytes

    param_cursor = 0

    def _p(sz: int = 64) -> int:
        nonlocal param_cursor
        off = param_cursor
        param_cursor += _align_up(sz, 64)
        return off

    # 1. img_in projection (always lossless BF16)
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(h, 64), _div_ceil(s_img, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, lat_bf16_off, label="latent_bf16"),
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="img_in.weight"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="hidden"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="img_in_p"),
        ),
        barrier_before=BarrierKind.NONE,
        label="dit.img_in",
    )

    def _emit_linear(site_id: str, in_slot: int, out_slot: int, n_out: int, k_in: int) -> None:
        if arm_name == "bf16" or site_id in promoted:
            recorder.dispatch(
                "gemm_bf16_out_128x64",
                "gemm_bf16_out_128x64",
                grid=(_div_ceil(n_out, 64), _div_ceil(s_max, 128), 1),
                tg=(128, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, in_slot, label="A_bf16"),
                    SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label=f"{site_id}.bf16"),
                    SymbolicArgBinding.buffer(2, scratch_alloc_id, out_slot, label="C_bf16"),
                    SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label=f"{site_id}.gemm_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.{site_id}.bf16",
            )
            return

        assert act_prep_kernel is not None
        prep_args = [
            SymbolicArgBinding.buffer(0, scratch_alloc_id, in_slot, label="X_bf16"),
            SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_xq, label="X_i8"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_ascale, label="X_scale"),
        ]
        if arm_name in ("w8a8_rot", "w8a8_two_rot"):
            prep_args.append(
                SymbolicArgBinding.buffer(3, dit_weights_alloc_id, 0, label=f"{site_id}.inv_smooth")
            )
            prep_args.append(
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(32), label=f"{site_id}.prep_p")
            )
        else:
            prep_args.append(
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label=f"{site_id}.prep_p")
            )

        recorder.dispatch(
            act_prep_kernel,
            act_prep_kernel,
            grid=(s_max, 1, 1),
            tg=(256, 1, 1),
            bindings=tuple(prep_args),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.{site_id}.act_prep",
        )
        recorder.dispatch(
            trunk_gemm_kernel,
            trunk_gemm_kernel,
            grid=(_div_ceil(n_out, 128), _div_ceil(s_max, 64), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_xq, label="A_i8"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label=f"{site_id}.w_i8"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_ascale, label="a_scale"),
                SymbolicArgBinding.buffer(3, dit_weights_alloc_id, 0, label=f"{site_id}.w_scale"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, out_slot, label="C_bf16"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(64), label=f"{site_id}.gemm_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.{site_id}.{arm_name}",
        )

    # 2. 32 Single-Stream Block-Causal DiT layers
    for b in range(cfg.dit_num_layers):
        # Attention branch: scale-only LayerNorm AdaLN -> fused QKV -> QK-RMSNorm + 3D RoPE -> FlashAttn -> out -> tanh gated residual
        recorder.dispatch(
            "dit_adaln_rmsnorm_bf16",
            "dit_adaln_rmsnorm_bf16",
            grid=(s_max, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="unused_gamma"),
                SymbolicArgBinding.buffer(2, state_alloc_id, mod_off, label="unused_shift"),
                SymbolicArgBinding.buffer(3, state_alloc_id, mod_off, label="scale1"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="normed"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="adaln1_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.adaln1",
        )
        _emit_linear(f"b{b}.qkv", slot_norm, slot_qkv, 3 * h, h)
        recorder.dispatch(
            "dit_qk_norm_rope_nd_bf16",
            "dit_qk_norm_rope_nd_bf16",
            grid=(_div_ceil(2 * cfg.dit_num_heads, 4), s_max, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_qkv, label="K"),
                SymbolicArgBinding.buffer(2, dit_weights_alloc_id, 0, label=f"b{b}.norm_q"),
                SymbolicArgBinding.buffer(3, dit_weights_alloc_id, 0, label=f"b{b}.norm_k"),
                SymbolicArgBinding.buffer(4, dit_weights_alloc_id, 0, label="pos_ids_3d"),
                SymbolicArgBinding.buffer(5, dit_weights_alloc_id, 0, label="inv_freq"),
                SymbolicArgBinding.buffer(6, params_alloc_id, _p(48), label="rope_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.qk_norm_rope",
        )
        recorder.dispatch(
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax_bf16_d128",
            grid=(_div_ceil(s_max, 64), cfg.dit_num_heads, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_qkv, label="K"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_qkv, label="V"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(64), label="attn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.flash_attn",
        )
        _emit_linear(f"b{b}.out", slot_attn, slot_branch, h, h)
        recorder.dispatch(
            "dit_gated_residual_add_bf16",
            "dit_gated_residual_add_bf16",
            grid=(_div_ceil(s_max * h, 1024), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="attn_branch"),
                SymbolicArgBinding.buffer(2, state_alloc_id, mod_off, label="gate1"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="gate1_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.gated_res_attn",
        )

        # FFN branch: AdaLN2 -> fused GateUp -> SwiGLU -> Down (auto-BF16 if outlier) -> tanh gated residual
        recorder.dispatch(
            "dit_adaln_rmsnorm_bf16",
            "dit_adaln_rmsnorm_bf16",
            grid=(s_max, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="unused_gamma"),
                SymbolicArgBinding.buffer(2, state_alloc_id, mod_off, label="unused_shift"),
                SymbolicArgBinding.buffer(3, state_alloc_id, mod_off, label="scale2"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="normed"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="adaln2_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.adaln2",
        )
        _emit_linear(f"b{b}.gate_up", slot_norm, slot_gu, 2 * ffn, h)
        recorder.dispatch(
            "swiglu_bf16",
            "swiglu_bf16",
            grid=(_div_ceil(s_max * ffn, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gu, label="gate_up"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_sw, label="swiglu_out"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="swiglu_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.swiglu",
        )
        _emit_linear(f"b{b}.down", slot_sw, slot_branch, h, ffn)
        recorder.dispatch(
            "dit_gated_residual_add_bf16",
            "dit_gated_residual_add_bf16",
            grid=(_div_ceil(s_max * h, 1024), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="mlp_branch"),
                SymbolicArgBinding.buffer(2, state_alloc_id, mod_off, label="gate2"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="gate2_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.gated_res_mlp",
        )

    # 3. norm_out -> proj_out (always lossless BF16) -> diffusion_euler_cfg_step_fp32 (writes BF16 mirror)
    recorder.dispatch(
        "dit_adaln_rmsnorm_bf16",
        "dit_adaln_rmsnorm_bf16",
        grid=(s_img, 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="img_hidden"),
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="unused_gamma"),
            SymbolicArgBinding.buffer(2, state_alloc_id, mod_off, label="unused_shift"),
            SymbolicArgBinding.buffer(3, state_alloc_id, mod_off, label="norm_out_scale"),
            SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="norm_out"),
            SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="norm_out_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.norm_out",
    )
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(cfg.latent_channels, 64), _div_ceil(s_img, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="norm_out"),
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, 0, label="proj_out.weight"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_vpred, label="v_pred"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="proj_out_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.proj_out",
    )
    lat_elems = s_img * cfg.latent_channels
    recorder.dispatch(
        "diffusion_euler_cfg_step_fp32",
        "diffusion_euler_cfg_step_fp32",
        grid=(_div_ceil(lat_elems, 1024), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, lat_f32_off, label="latent_f32"),
            SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_vpred, label="v_cond"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_vpred, label="v_uncond"),
            SymbolicArgBinding.buffer(3, dit_weights_alloc_id, 0, label="sigma_tbl"),
            SymbolicArgBinding.buffer(4, scalars_alloc_id, 0, label="step_idx"),
            SymbolicArgBinding.buffer(5, state_alloc_id, lat_bf16_off, label="latent_bf16_mirror"),
            SymbolicArgBinding.buffer(6, params_alloc_id, _p(32), label="euler_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="diffusion.euler_step",
    )

    return {"scratch_bytes": scratch_bytes, "param_bytes": param_cursor}


def pack_qwen21_checkpoint_weights(
    checkpoint_dir: str | Path,
    *,
    arm_name: str = "w8a8_rot",
    compact_mode: CompactMode | str = CompactMode.AUTO,
    act_rms_by_site: Mapping[str, NDArray[np.floating]] | None = None,
    outlier_rms_ratio_threshold: float = DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    smoothquant_alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
    config: Qwen21ModelConfig | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Pack real ``Qwen-Image-2.1(-Turbo)`` HF safetensors weights in pure NumPy (zero ``torch``).

    Reads ``transformer/`` and ``vae/`` safetensors shards, fuses QKV and GateUp
    weights, applies Tier-1 RMS-SmoothQuant + FWHT128/TwoH128 (or Tier-2 g128 /
    BF16) with automatic ``act_rms_ratio > 100x`` BF16 promotion, packs 128 B-aligned
    ``im2col`` BF16 VAE decoder weights, and emits static RoPE / sigma tables.
    """
    root = Path(checkpoint_dir)
    cfg = config or Qwen21ModelConfig()
    cm = CompactMode(compact_mode) if not isinstance(compact_mode, CompactMode) else compact_mode
    dit_plan = plan_qwen_image_21_dit_weights(
        arm_name,
        compact_mode=cm,
        act_rms_by_site=act_rms_by_site,
        outlier_rms_ratio_threshold=outlier_rms_ratio_threshold,
        num_layers=cfg.dit_num_layers,
    )
    vae_plan = plan_qwen21_vae_decoder_weights(cfg.vae, compact_mode=cm)

    payloads: dict[str, bytes] = {}
    summary: dict[str, Any] = {
        "arm": arm_name,
        "compact_mode": cm.value,
        "outlier_promoted_sites": list(dit_plan.outlier_promoted_sites),
        "packed_dit_tensors": 0,
        "packed_vae_tensors": 0,
    }

    # 1. Pack DiT transformer weights
    dit_dir = root / "transformer" if (root / "transformer").is_dir() else root
    dit_store = CheckpointTensorStore(dit_dir)
    for planned in dit_plan.tensors:
        if len(planned.source_keys) == 1:
            arr = dit_store.read_f32(planned.source_keys[0])
        else:
            parts = [dit_store.read_f32(k) for k in planned.source_keys]
            arr = np.concatenate(parts, axis=0)

        # Bake QwenImage21 ZeroCenterRMSNorm (`1 + weight`) directly for txt_in.text_norm.weight
        if planned.export_name == "txt_in.text_norm.weight":
            arr = arr + np.float32(1.0)

        if planned.precision == "bf16":
            if arr.ndim == 1:
                payloads[f"dit.{planned.export_name}"] = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            else:
                payloads[f"dit.{planned.export_name}"] = f32_to_bf16_bytes(arr)
        elif planned.precision in ("w8a8_rot", "w8a8_two_rot"):
            use_two = planned.precision == "w8a8_two_rot"
            # Determine site_id from export_name ("transformer_blocks.<b>.attn.qkv.weight" -> "b<b>.qkv")
            site_id = _export_name_to_site_id(planned.export_name)
            smooth_s: NDArray[np.float64] | None = None
            if act_rms_by_site is not None and site_id in act_rms_by_site:
                w_rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=0) + 1e-10)
                smooth_s = compute_rms_smoothquant_scales_fp64(
                    act_rms_by_site[site_id],
                    w_rms,
                    alpha=smoothquant_alpha,
                )
            packed = quantize_rotated_w8a8_tier1_fp64(arr, smooth_scales=smooth_s, use_two_stage=use_two)
            payloads[f"dit.{planned.export_name}.i8"] = packed.weight_i8.tobytes()
            payloads[f"dit.{planned.export_name}.row_scale"] = packed.row_scales_f32.astype("<f4").tobytes()
            inv_s = (1.0 / packed.smooth_scales_f32.astype(np.float64)).astype("<f4")
            payloads[f"dit.{planned.export_name}.inv_smooth"] = inv_s.tobytes()
        elif planned.precision == "w8a8_g128":
            packed_g = quantize_rotated_w8a8_tier2_g128_fp64(arr)
            payloads[f"dit.{planned.export_name}.i8"] = packed_g.weight_i8.tobytes()
            payloads[f"dit.{planned.export_name}.g128_scale"] = packed_g.group_scales_f16.astype("<f2").tobytes()
        else:
            raise ValueError(f"Unsupported planned precision: {planned.precision!r}")
        summary["packed_dit_tensors"] += 1

    # 2. Pack AutoencoderKLQwenImage21 decoder weights (if vae/ directory present)
    vae_dir = root / "vae"
    if vae_dir.is_dir():
        vae_store = CheckpointTensorStore(vae_dir)
        for v_ten in vae_plan.tensors:
            if v_ten.key not in vae_store:
                continue
            arr = vae_store.read_f32(v_ten.key)
            if v_ten.kind == "conv2d":
                payloads[f"vae.{v_ten.key}"] = pack_conv2d_weight_for_im2col_bf16(arr)
            else:
                payloads[f"vae.{v_ten.key}"] = np.ascontiguousarray(arr.reshape(-1), dtype="<f4").tobytes()
            summary["packed_vae_tensors"] += 1

    # 3. Static 3-axis RoPE inv_freq, native Turbo sigmas, and VAE latent stats
    payloads["dit.inv_freq_f32"] = build_qwen21_inv_freq(QWEN21_AXES_DIMS_ROPE).astype("<f4").tobytes()
    sigmas = np.array([*QWEN21_TURBO_SAMPLE_SIGMAS, 0.0], dtype="<f4")
    payloads["dit.turbo_sigmas_f32"] = sigmas.tobytes()
    payloads["vae.latents_mean_f32"] = np.array(QWEN21_VAE_LATENTS_MEAN[: cfg.latent_channels], dtype="<f4").tobytes()
    payloads["vae.latents_std_f32"] = np.array(QWEN21_VAE_LATENTS_STD[: cfg.latent_channels], dtype="<f4").tobytes()

    return payloads, summary


def _export_name_to_site_id(export_name: str) -> str:
    parts = export_name.split(".")
    if len(parts) >= 4 and parts[0] == "transformer_blocks":
        b = parts[1]
        sub = parts[2]
        leaf = parts[3]
        if sub == "attn" and leaf in ("qkv", "out"):
            return f"b{b}.{leaf}"
        if sub == "img_mlp" and leaf == "gate_up":
            return f"b{b}.gate_up"
        if sub == "img_mlp" and leaf == "out":
            return f"b{b}.down"
    return export_name


def build_prepared_artifacts(
    *,
    arm_name: str = "w8a8_rot",
    device: Any = None,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | Path | None = None,
    reproduction_args: tuple[str, ...] = (),
    compact: str | CompactMode = CompactMode.AUTO,
    is_turbo: bool = True,
    buckets: Sequence[tuple[int, int]] | None = None,
    act_rms_by_site: Mapping[str, NDArray[np.floating]] | None = None,
    outlier_rms_ratio_threshold: float = DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    config: Qwen21ModelConfig | None = None,
) -> Any:
    """``smelt.cli.main`` preparation hook returning validated Contract-v4 ``PreparedBuildArtifacts``."""
    from smelt.components.capacity import ProgramKind, VisionCapacity
    from smelt.preparation.diffusion import (
        AudioPcmFormat,
        DiffusionDeliveryContract,
        IterationBounds,
        MediaBucketSpec,
        MediaModality,
        MediaPixelFormat,
        bind_diffusion_dims,
        bind_media_output_bytes,
        expected_visual_output_bytes,
    )
    from smelt.components.state import ContinuationPoolLayout, StateRegion
    from smelt.preparation.contract import (
        CacheGeometryContract,
        CoreParameterSpec,
        FrontendContract,
        RebuildManifest,
        ServingContractSpec,
        VocabContract,
    )
    from smelt.preparation.core_storage import (
        CoreStorage,
        DynamicCapacityGroup,
        Sizing,
    )
    from smelt.preparation.programs import (
        ProgramCatalog,
        ProgramRecorder,
        ProgramSignature,
    )
    from smelt.preparation.runtime_core import PreparedBuildArtifacts

    _ = snapshot_rows  # Diffusion cores have no KV snapshot rows.
    cm = CompactMode(compact) if not isinstance(compact, CompactMode) else compact
    cfg = config or Qwen21ModelConfig()
    if context_limit is not None and context_limit > 0:
        cfg = Qwen21ModelConfig(
            dit_num_layers=cfg.dit_num_layers,
            dit_hidden_size=cfg.dit_hidden_size,
            dit_ffn_size=cfg.dit_ffn_size,
            dit_num_heads=cfg.dit_num_heads,
            dit_head_dim=cfg.dit_head_dim,
            latent_channels=cfg.latent_channels,
            vae_scale_factor=cfg.vae_scale_factor,
            vae_out_channels=cfg.vae_out_channels,
            text_num_layers=cfg.text_num_layers,
            text_hidden_size=cfg.text_hidden_size,
            text_ffn_size=cfg.text_ffn_size,
            text_num_q_heads=cfg.text_num_q_heads,
            text_num_kv_heads=cfg.text_num_kv_heads,
            text_head_dim=cfg.text_head_dim,
            vocab_size=cfg.vocab_size,
            max_text_tokens=int(context_limit),
            vae=cfg.vae,
        )

    eff_max_active = int(max_active) if max_active is not None and max_active > 0 else 1
    bucket_pairs = tuple(buckets) if buckets is not None else DEFAULT_QWEN21_BUCKETS
    if not bucket_pairs:
        raise ValueError("At least one (width, height) resolution bucket is required")

    dit_plan = plan_qwen_image_21_dit_weights(
        arm_name,
        compact_mode=cm,
        act_rms_by_site=act_rms_by_site,
        outlier_rms_ratio_threshold=outlier_rms_ratio_threshold,
        num_layers=cfg.dit_num_layers,
    )
    vae_plan = plan_qwen21_vae_decoder_weights(cfg.vae, compact_mode=cm)

    max_lat_tokens = max(
        (w // cfg.vae_scale_factor) * (h // cfg.vae_scale_factor)
        for (w, h) in bucket_pairs
    )
    default_steps = 8 if is_turbo else 28
    state_layout = build_qwen21_state_layout(
        cfg,
        max_latent_tokens=max_lat_tokens,
        max_active=eff_max_active,
        num_steps=default_steps,
    )

    storage = CoreStorage()
    state_alloc = storage.allocate_dynamic(
        "state.rows",
        Sizing(
            group=DynamicCapacityGroup.STATE_ROWS,
            unit_bytes=state_layout.row_bytes,
            maximum=state_layout.total_rows,
        ),
    )

    # Persistent 16 KiB-aligned weight arenas (DiT + RGBA VAE + Qwen3-VL-8B text encoder)
    dit_weight_bytes = max(16_384, dit_plan.estimated_dit_bytes)
    vae_weight_bytes = max(16_384, vae_plan.total_raw_bytes)
    # Conservative BF16/compact estimate for Qwen3-VL-8B text encoder trunk
    text_params = (
        cfg.vocab_size * cfg.text_hidden_size
        + cfg.text_num_layers
        * (
            cfg.text_hidden_size * (cfg.text_hidden_size + 2 * cfg.text_num_kv_heads * cfg.text_head_dim)
            + cfg.text_hidden_size * cfg.text_hidden_size
            + 3 * cfg.text_hidden_size * cfg.text_ffn_size
        )
    )
    text_weight_bytes = max(16_384, int(text_params * 1.4))  # ~11.2 bpw with BF16-ExpPairHuff-v2

    dit_weights_alloc = storage.allocate_persistent("weights.dit", dit_weight_bytes)
    vae_weights_alloc = storage.allocate_persistent("weights.vae_decoder", vae_weight_bytes)
    text_weights_alloc = storage.allocate_persistent("weights.text_encoder", text_weight_bytes)

    max_vis_bytes = max(
        expected_visual_output_bytes(MediaPixelFormat.RGBA8, w, h, 1)
        for (w, h) in bucket_pairs
    )
    scalars_alloc = storage.allocate_retained("abi.scalars", nbytes=4096, alignment=256)
    media_out_alloc = storage.allocate_retained("abi.media_out", nbytes=max_vis_bytes, alignment=256)
    params_alloc = storage.allocate_retained("abi.params", nbytes=2 * 1024 * 1024, alignment=256)
    scratch_arena = storage.allocate_scratch_arena()

    # Pre-assign deterministic offsets for VAE tensors inside `weights.vae_decoder`
    vae_offsets: dict[str, int] = {}
    vae_cursor = 0
    for vt in vae_plan.tensors:
        vae_offsets[vt.key] = vae_cursor
        vae_cursor += _align_up(vt.packed_bytes, 128)

    catalog = ProgramCatalog()
    bucket_specs: list[MediaBucketSpec] = []
    peak_scratch_bytes = 16_384
    peak_param_bytes = 4096

    lat_bf16_off = state_layout.region_by_name("latent_bf16").offset_bytes

    for idx, (w, h) in enumerate(bucket_pairs):
        if w % cfg.vae_scale_factor != 0 or h % cfg.vae_scale_factor != 0:
            raise ValueError(
                f"Bucket {w}x{h} must be divisible by VAE spatial factor {cfg.vae_scale_factor}"
            )
        lat_tokens = (w // cfg.vae_scale_factor) * (h // cfg.vae_scale_factor)
        vis_bytes = expected_visual_output_bytes(MediaPixelFormat.RGBA8, w, h, 1)
        label = f"{w}x{h}"

        # 1. DIFFUSION_ENCODE
        enc_rec = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_encode_{label}",
                kind=ProgramKind.DIFFUSION_ENCODE,
                batch_capacity=1,
                token_capacity=cfg.max_text_tokens,
                prefill_capacity=cfg.max_text_tokens,
                media_bucket_index=idx,
            )
        )
        enc_meta = record_qwen21_encode_program(
            enc_rec,
            cfg=cfg,
            width=w,
            height=h,
            state_layout=state_layout,
            state_alloc_id=state_alloc.id,
            scalars_alloc_id=scalars_alloc.id,
            text_weights_alloc_id=text_weights_alloc.id,
            dit_weights_alloc_id=dit_weights_alloc.id,
            params_alloc_id=params_alloc.id,
            scratch_alloc_id=scratch_arena.id,
        )
        catalog.add_program(enc_rec.finalize())

        # 2. DIFFUSION_DENOISE
        den_rec = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_denoise_{label}",
                kind=ProgramKind.DIFFUSION_DENOISE,
                batch_capacity=1,
                token_capacity=lat_tokens,
                media_bucket_index=idx,
            )
        )
        den_meta = record_qwen21_denoise_program(
            den_rec,
            cfg=cfg,
            arm_name=arm_name,
            width=w,
            height=h,
            state_layout=state_layout,
            state_alloc_id=state_alloc.id,
            scalars_alloc_id=scalars_alloc.id,
            dit_weights_alloc_id=dit_weights_alloc.id,
            params_alloc_id=params_alloc.id,
            scratch_alloc_id=scratch_arena.id,
            outlier_promoted_sites=dit_plan.outlier_promoted_sites,
            is_turbo=is_turbo,
        )
        catalog.add_program(den_rec.finalize())

        # 3. DIFFUSION_DECODE (AutoencoderKLQwenImage21 64ch 16x RGBA VAE)
        dec_rec = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_decode_{label}",
                kind=ProgramKind.DIFFUSION_DECODE,
                batch_capacity=1,
                token_capacity=lat_tokens,
                media_bucket_index=idx,
            )
        )
        bind_diffusion_dims(dec_rec, scalars_alloc.id, byte_offset=0)
        bind_media_output_bytes(dec_rec, media_out_alloc.id, byte_offset=0)
        dec_meta = record_qwen21_vae_decode_program(
            dec_rec,
            cfg=cfg.vae,
            width=w,
            height=h,
            state_alloc_id=state_alloc.id,
            latent_byte_offset=lat_bf16_off,
            weights_alloc_id=vae_weights_alloc.id,
            weight_offsets=vae_offsets,
            params_alloc_id=params_alloc.id,
            scratch_alloc_id=scratch_arena.id,
            media_out_alloc_id=media_out_alloc.id,
            scalars_alloc_id=scalars_alloc.id,
        )
        catalog.add_program(dec_rec.finalize())

        peak_scratch_bytes = max(
            peak_scratch_bytes,
            enc_meta["scratch_bytes"],
            den_meta["scratch_bytes"],
            dec_meta["scratch_bytes"],
        )
        peak_param_bytes = max(
            peak_param_bytes,
            enc_meta["param_bytes"],
            den_meta["param_bytes"],
            dec_meta["param_bytes"],
        )
        bucket_specs.append(
            MediaBucketSpec(
                bucket_index=idx,
                label=label,
                width=w,
                height=h,
                frames=1,
                visual_output_bytes=vis_bytes,
                required_state_row_bytes=state_layout.row_bytes,
            )
        )

    storage.update_scratch_arena_bytes(_align_up(peak_scratch_bytes, 16_384))

    iterations = (
        IterationBounds(min_steps=4, default_steps=8, max_steps=16)
        if is_turbo
        else IterationBounds(min_steps=12, default_steps=28, max_steps=50)
    )
    diffusion_contract = DiffusionDeliveryContract(
        modality=MediaModality.IMAGE,
        iterations=iterations,
        pixel_format=MediaPixelFormat.RGBA8,
        audio_format=AudioPcmFormat.UNSPECIFIED,
        default_bucket_index=0,
        buckets=tuple(bucket_specs),
        max_batch_outputs=1,
        supports_edits=False,
        supports_mask=False,
        supports_negative_prompt=not is_turbo,
        max_reference_media=0,
        max_reference_media_bytes=0,
        requires_text_encoder=True,
        supported_output_formats=("png", "webp", "jpeg"),
        default_output_format="png",
    )

    recipe_name = "qwen_image_21_turbo" if is_turbo else "qwen_image_21"
    model_id = "Qwen/Qwen-Image-2.1-Turbo" if is_turbo else "Qwen/Qwen-Image-2.1"
    hw_id = getattr(device, "hardware_identity", "apple10")

    core_parameters = (
        ()
        if is_turbo
        else (
            CoreParameterSpec(
                name="guidance_scale",
                default_value=4.0,
                min_value=1.0,
                max_value=12.0,
                affects_prefix_cache=False,
                parameter_index=0,
            ),
        )
    )

    contract = ServingContractSpec(
        model_id=model_id,
        identity=f"{recipe_name}-{arm_name}-c4",
        vocab=VocabContract(
            vocabulary=cfg.vocab_size,
            input_vocabulary=cfg.vocab_size,
            eos_token_ids=QWEN3_VL_8B_EOS_TOKENS,
        ),
        sampling_defaults=None,  # type: ignore[arg-type]
        vision=VisionCapacity(),
        frontend=FrontendContract(),
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name=state_alloc.name,
            row_bytes=state_layout.row_bytes,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=state_layout.total_rows,
            execution_rows=state_layout.execution_rows,
            row_bytes=state_layout.row_bytes,
            regions=tuple(
                StateRegion(r.name, r.offset_bytes, r.aligned_size_bytes)
                for r in state_layout.regions
            ),
        ),
        max_active=eff_max_active,
        max_sequence_tokens=cfg.max_text_tokens,
        prefill_chunk_size=cfg.max_text_tokens,
        page_tokens=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=tuple(reproduction_args) if reproduction_args else ("prepare",),
            recipe_name=recipe_name,
            arm_name=arm_name,
            model_id=model_id,
            hardware_identity=hw_id,
        ),
        model_contract_version=4,
        core_parameters=core_parameters,
        diffusion=diffusion_contract,
    )

    weight_payloads: dict[str, bytes] = {}
    pack_summary: dict[str, Any] = {"mode": "plan_only"}
    if checkpoint_path is not None:
        weight_payloads, pack_summary = pack_qwen21_checkpoint_weights(
            checkpoint_path,
            arm_name=arm_name,
            compact_mode=cm,
            act_rms_by_site=act_rms_by_site,
            outlier_rms_ratio_threshold=outlier_rms_ratio_threshold,
            config=cfg,
        )
    else:
        # Emit static RoPE + sigma + bucket 3D pos_id tables even in plan-only exports
        weight_payloads["dit.inv_freq_f32"] = build_qwen21_inv_freq(QWEN21_AXES_DIMS_ROPE).astype("<f4").tobytes()
        weight_payloads["dit.turbo_sigmas_f32"] = np.array(
            [*QWEN21_TURBO_SAMPLE_SIGMAS, 0.0], dtype="<f4"
        ).tobytes()
        for w, h in bucket_pairs:
            pos = build_qwen21_3d_pos_ids(
                0, h // cfg.vae_scale_factor, w // cfg.vae_scale_factor, cached_decode_only=True
            )
            weight_payloads[f"dit.pos_ids_{w}x{h}_i32"] = pos.astype("<i4").tobytes()

    inspection_summary = {
        "recipe": recipe_name,
        "arm": arm_name,
        "compact": cm.value,
        "dit_total_params": dit_plan.total_params,
        "dit_quantized_params": dit_plan.quantized_params,
        "dit_bf16_params": dit_plan.bf16_params,
        "outlier_promoted_sites": list(dit_plan.outlier_promoted_sites),
        "vae_conv_count": vae_plan.conv_count,
        "vae_raw_bytes": vae_plan.total_raw_bytes,
        "buckets": [b.label for b in bucket_specs],
        "peak_param_bytes": peak_param_bytes,
        "packing": pack_summary,
    }

    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads=weight_payloads,
        inspection_summary=inspection_summary,
    )


__all__ = [
    "DEFAULT_QWEN21_BUCKETS",
    "QWEN3_VL_8B_EOS_TOKENS",
    "QWEN3_VL_8B_VOCAB_SIZE",
    "Qwen21ModelConfig",
    "build_prepared_artifacts",
    "build_qwen21_state_layout",
    "pack_qwen21_checkpoint_weights",
    "record_qwen21_denoise_program",
    "record_qwen21_encode_program",
]
