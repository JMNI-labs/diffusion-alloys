"""Contract-v4 ``smelt`` exporter and Metal 4 program builder for ``Qwen/Qwen-Image-2.1(-Turbo)``.

Pure Python/NumPy + ``smelt`` ABI implementation (zero ``torch``, ``diffusers``,
``transformers``, or ``alloys`` imports):

1. **``DIFFUSION_ENCODE``:** ``Qwen3-VL-8B`` 36L text encoder (pre-final-RMSNorm
   hidden state!) -> ``txt_in`` (``text_norm`` -> ``in_layer`` -> ``SiLU`` ->
   ``out_layer`` -> ``STATE_ROWS.txt_proj_bf16``) -> 32L DiT causal text prefix
   KV-cache prefill (writing ``STATE_ROWS.prefix_kv_{k,v}_bf16``) ->
   ``diffusion_philox_init_bf16`` + ``diffusion_bf16_to_f32`` initializing both
   ``STATE_ROWS.latent_bf16`` and ``STATE_ROWS.latent_f32``.
2. **``DIFFUSION_DENOISE``:** 32L Single-Stream Block-Causal DiT using
   ``dit_adaln_rmsnorm_bf16`` (``LAYERNORM | NO_GAMMA | NO_SHIFT``) with distinct
   ``scale1``/``gate1``/``scale2``/``gate2`` offsets, Tier-1
   ``fwht128_smooth_quant_int8_per_row_bf16`` + ``gemm_w8a8_int8_bf16_64x128``
   (or ``w8a8_two_rot`` / ``w8a8_g128`` / ``bf16``), automatic lossless BF16
   promotion on extreme activation-outlier sites (``rms_ratio > 100x``),
   ``dit_split_qkv_bf16``, ``dit_qk_norm_rope_nd_bf16``, ``dit_concat_kv_bf16``
   (consuming ``STATE_ROWS.prefix_kv_{k,v}_bf16``),
   ``dit_flash_attn_nax_bf16_d128``, ``dit_gated_residual_add_bf16``
   (``TANH``), ``swiglu_bf16``, ``norm_out``, ``proj_out``, and
   ``diffusion_euler_cfg_step_fp32``.
3. **``DIFFUSION_DECODE``:** Full ``AutoencoderKLQwenImage21`` 64ch 16x spatial
   RGBA VAE decoder emitting ``MediaPixelFormat.RGBA8`` directly into
   ``MEDIA_OUTPUT_BYTES``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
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
    align_up,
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
    QwenImage21ExportPlan,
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
QWEN3_VL_8B_ROPE_THETA: float = 5_000_000.0

DEFAULT_QWEN21_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1280, 768),
    (768, 1280),
    (512, 512),
)

WEIGHT_ALIGN_BYTES: int = 256


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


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
    # Active step [scale1, gate1, scale2, gate2, norm_out_scale] + (num_steps + 1) tables
    mod_table_bytes = max(5, (num_steps + 1) * 4) * cfg.dit_hidden_size * 2
    regions = (
        StateRegionSpec("latent_f32", lat_elems * 4, "fp32", "FP32 flow-matching latent accumulator"),
        StateRegionSpec("latent_bf16", lat_elems * 2, "bf16", "BF16 latent mirror for DiT img_in"),
        StateRegionSpec("txt_proj_bf16", txt_proj_bytes, "bf16", "Qwen3-VL pre-norm -> txt_in embeddings"),
        StateRegionSpec("prefix_kv_k_bf16", prefix_kv_bytes, "bf16", "Cached causal prefix K"),
        StateRegionSpec("prefix_kv_v_bf16", prefix_kv_bytes, "bf16", "Cached causal prefix V"),
        StateRegionSpec("mod_tables_bf16", mod_table_bytes, "bf16", "Shared AdaLN modulation vectors"),
        StateRegionSpec("step_meta", 256, "u32", "Active prompt_len, seed, bucket & step metadata"),
    )
    return build_diffusion_state_layout(
        regions,
        max_active=max_active,
        alignment=STATE_ROW_ALIGN_BYTES,
    )


def build_qwen21_text_weight_layout(cfg: Qwen21ModelConfig) -> tuple[dict[str, int], int]:
    """Assign deterministic 256 B-aligned byte offsets inside ``weights.text_encoder``."""
    offsets: dict[str, int] = {}
    cursor = 0

    def _alloc(name: str, nbytes: int) -> None:
        nonlocal cursor
        offsets[name] = cursor
        cursor += align_up(max(nbytes, WEIGHT_ALIGN_BYTES), WEIGHT_ALIGN_BYTES)

    h = cfg.text_hidden_size
    ffn = cfg.text_ffn_size
    q_dim = cfg.text_num_q_heads * cfg.text_head_dim
    kv_dim = cfg.text_num_kv_heads * cfg.text_head_dim

    _alloc("embed_tokens.weight", cfg.vocab_size * h * 2)
    _alloc("rope_inv_freq_f32", (cfg.text_head_dim // 2) * 4)

    for layer in range(cfg.text_num_layers):
        p = f"l{layer}"
        _alloc(f"{p}.input_layernorm", h * 4)
        _alloc(f"{p}.qkv", (q_dim + 2 * kv_dim) * h * 2)
        _alloc(f"{p}.q_norm", cfg.text_head_dim * 4)
        _alloc(f"{p}.k_norm", cfg.text_head_dim * 4)
        _alloc(f"{p}.o_proj", h * q_dim * 2)
        _alloc(f"{p}.post_attention_layernorm", h * 4)
        _alloc(f"{p}.gate_up", 2 * ffn * h * 2)
        _alloc(f"{p}.down_proj", h * ffn * 2)

    return offsets, align_up(max(cursor, 16_384), 16_384)


def _site_id_to_export_name(site_id: str) -> str:
    """Map compact block site id (``b0.qkv``) to canonical DiT ``export_name``."""
    b_str, leaf = site_id.split(".", 1)
    b = b_str[1:]
    if leaf in ("qkv", "out"):
        return f"transformer_blocks.{b}.attn.{leaf}.weight"
    if leaf == "gate_up":
        return f"transformer_blocks.{b}.img_mlp.gate_up.weight"
    if leaf == "down":
        return f"transformer_blocks.{b}.img_mlp.out.weight"
    raise ValueError(f"Unknown DiT site_id: {site_id!r}")


def _build_qwen3_vl_rope_inv_freq(head_dim: int, theta: float = QWEN3_VL_8B_ROPE_THETA) -> NDArray[np.float32]:
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    return (1.0 / np.power(float(theta), idx / float(head_dim))).astype("<f4")


def _precompute_turbo_adaln_tables(
    *,
    linear_1: NDArray[np.floating],
    linear_2: NDArray[np.floating],
    modulation_1: NDArray[np.floating],
    norm_out_linear: NDArray[np.floating],
    sigmas: Sequence[float] = QWEN21_TURBO_SAMPLE_SIGMAS,
) -> tuple[bytes, bytes, bytes]:
    """FP64 precomputation of ``step_mods_bf16`` [N, 4*H], ``prefix_mod_t0_bf16`` [4*H], and ``norm_out_scales_bf16`` [N, H]."""
    ts = np.array([*sigmas, 0.0], dtype=np.float64) * 1000.0
    half = linear_1.shape[1] // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(0, half, dtype=np.float64) / float(half))
    args = ts[:, np.newaxis] * freqs[np.newaxis, :]
    t_proj = np.concatenate([np.cos(args), np.sin(args)], axis=-1)
    h1 = t_proj @ np.asarray(linear_1, dtype=np.float64).T
    h1 = h1 / (1.0 + np.exp(-h1))
    temb = h1 @ np.asarray(linear_2, dtype=np.float64).T
    temb_silu = temb / (1.0 + np.exp(-temb))
    all_mods = temb_silu @ np.asarray(modulation_1, dtype=np.float64).T  # [N+1, 4*H]
    step_mods = all_mods[:-1]  # [N, 4*H]
    prefix_mod_t0 = all_mods[-1]  # [4*H]
    norm_out_scales = temb_silu[:-1] @ np.asarray(norm_out_linear, dtype=np.float64).T  # [N, H]
    return f32_to_bf16_bytes(step_mods), f32_to_bf16_bytes(prefix_mod_t0), f32_to_bf16_bytes(norm_out_scales)


def build_qwen21_dit_weight_layout(
    cfg: Qwen21ModelConfig,
    dit_plan: QwenImage21ExportPlan,
    *,
    bucket_pairs: Sequence[tuple[int, int]],
    num_steps: int,
) -> tuple[dict[str, int], int]:
    """Assign deterministic 256 B-aligned byte offsets inside ``weights.dit``.

    Every key matches the ``dit.<key>`` payload emitted by
    ``pack_qwen21_checkpoint_weights`` / ``build_prepared_artifacts`` 1:1.
    """
    offsets: dict[str, int] = {}
    cursor = 0

    def _alloc(name: str, nbytes: int) -> None:
        nonlocal cursor
        offsets[name] = cursor
        cursor += align_up(max(nbytes, WEIGHT_ALIGN_BYTES), WEIGHT_ALIGN_BYTES)

    h = cfg.dit_hidden_size
    ffn = cfg.dit_ffn_size
    site_precision: dict[str, str] = {}
    for t in dit_plan.tensors:
        site_id = _export_name_to_site_id(t.export_name)
        site_precision[site_id] = t.precision

    # 1. Global sensitive BF16 weights
    _alloc("img_in.weight", h * cfg.latent_channels * 2)
    _alloc("txt_in.text_norm.weight", cfg.text_hidden_size * 4)
    _alloc("txt_in.in_layer.weight", h * cfg.text_hidden_size * 2)
    _alloc("txt_in.out_layer.weight", h * h * 2)
    _alloc("time_text_embed.timestep_embedder.linear_1.weight", h * 256 * 2)
    _alloc("time_text_embed.timestep_embedder.linear_2.weight", h * h * 2)
    _alloc("modulation.1.weight", 4 * h * h * 2)
    _alloc("norm_out.linear.weight", h * h * 2)
    _alloc("proj_out.weight", cfg.latent_channels * h * 2)

    # 2. Static tables & constant AdaLN helper vectors (distinct non-zero offsets)
    _alloc("inv_freq_f32", (cfg.dit_head_dim // 2) * 4)
    _alloc("turbo_sigmas_f32", (num_steps + 1) * 4)
    _alloc("txt_pos_ids_i32", cfg.max_text_tokens * 3 * 4)
    for w, hh in bucket_pairs:
        s_img = (w // cfg.vae_scale_factor) * (hh // cfg.vae_scale_factor)
        _alloc(f"pos_ids_{w}x{hh}_i32", s_img * 3 * 4)
    _alloc("step_mods_bf16", num_steps * 4 * h * 2)
    _alloc("prefix_mod_t0_bf16", 4 * h * 2)
    _alloc("norm_out_scales_bf16", num_steps * h * 2)
    _alloc("zero_shift_bf16", h * 2)
    _alloc("ones_gamma_bf16", h * 2)

    # 3. Per-block Q/K RMSNorm + 4 linear projection sites (canonical export_name keys)
    for b in range(cfg.dit_num_layers):
        _alloc(f"transformer_blocks.{b}.attn.norm_q.weight", cfg.dit_head_dim * 4)
        _alloc(f"transformer_blocks.{b}.attn.norm_k.weight", cfg.dit_head_dim * 4)
        for site_suffix, n_out, k_in in (
            ("qkv", 3 * h, h),
            ("out", h, h),
            ("gate_up", 2 * ffn, h),
            ("down", h, ffn),
        ):
            site_id = f"b{b}.{site_suffix}"
            exp_name = _site_id_to_export_name(site_id)
            prec = site_precision.get(site_id, dit_plan.arm)
            if prec == "bf16":
                _alloc(exp_name, n_out * k_in * 2)
            elif prec in ("w8a8_rot", "w8a8_two_rot"):
                _alloc(f"{exp_name}.i8", n_out * k_in)
                _alloc(f"{exp_name}.row_scale", n_out * 4)
                _alloc(f"{exp_name}.inv_smooth", k_in * 4)
            elif prec == "w8a8_g128":
                _alloc(f"{exp_name}.i8", n_out * k_in)
                _alloc(f"{exp_name}.g128_scale", n_out * (k_in // 128) * 2)
            else:
                raise ValueError(f"Unsupported planned precision {prec!r} for {site_id}")

    return offsets, align_up(max(cursor, 16_384), 16_384)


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


def _emit_dit_linear(
    recorder: Any,
    *,
    site_id: str,
    arm_name: str,
    promoted: frozenset[str],
    act_prep_kernel: str | None,
    trunk_gemm_kernel: str,
    dit_weights_alloc_id: int,
    dit_weight_offsets: Mapping[str, int],
    scratch_alloc_id: int,
    params_alloc_id: int,
    in_slot: int,
    out_slot: int,
    slot_xq: int,
    slot_ascale: int,
    m_tokens: int,
    n_out: int,
    next_param: Any,
    label_prefix: str,
) -> None:
    from smelt.preparation.programs import BarrierKind, SymbolicArgBinding

    exp_name = _site_id_to_export_name(site_id)
    if arm_name == "bf16" or site_id in promoted:
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(n_out, 64), _div_ceil(m_tokens, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, in_slot, label="A_bf16"),
                SymbolicArgBinding.buffer(
                    1, dit_weights_alloc_id, dit_weight_offsets[exp_name], label=exp_name
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, out_slot, label="C_bf16"),
                SymbolicArgBinding.buffer(3, params_alloc_id, next_param(64), label=f"{site_id}.gemm_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"{label_prefix}.{site_id}.bf16",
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
            SymbolicArgBinding.buffer(
                3,
                dit_weights_alloc_id,
                dit_weight_offsets[f"{exp_name}.inv_smooth"],
                label=f"{exp_name}.inv_smooth",
            )
        )
        prep_args.append(
            SymbolicArgBinding.buffer(4, params_alloc_id, next_param(32), label=f"{site_id}.prep_p")
        )
        w_scale_key = f"{exp_name}.row_scale"
    else:
        prep_args.append(
            SymbolicArgBinding.buffer(3, params_alloc_id, next_param(32), label=f"{site_id}.prep_p")
        )
        w_scale_key = f"{exp_name}.g128_scale"

    recorder.dispatch(
        act_prep_kernel,
        act_prep_kernel,
        grid=(m_tokens, 1, 1),
        tg=(256, 1, 1),
        bindings=tuple(prep_args),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label=f"{label_prefix}.{site_id}.act_prep",
    )
    recorder.dispatch(
        trunk_gemm_kernel,
        trunk_gemm_kernel,
        grid=(_div_ceil(n_out, 128), _div_ceil(m_tokens, 64), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_xq, label="A_i8"),
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets[f"{exp_name}.i8"], label=f"{exp_name}.i8"
            ),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_ascale, label="a_scale"),
            SymbolicArgBinding.buffer(
                3, dit_weights_alloc_id, dit_weight_offsets[w_scale_key], label=w_scale_key
            ),
            SymbolicArgBinding.buffer(4, scratch_alloc_id, out_slot, label="C_bf16"),
            SymbolicArgBinding.buffer(5, params_alloc_id, next_param(64), label=f"{site_id}.gemm_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label=f"{label_prefix}.{site_id}.{arm_name}",
    )


def record_qwen21_encode_program(
    recorder: Any,
    *,
    cfg: Qwen21ModelConfig,
    arm_name: str,
    width: int,
    height: int,
    state_layout: DiffusionStateLayout,
    state_alloc_id: int,
    scalars_alloc_id: int,
    text_weights_alloc_id: int,
    text_weight_offsets: Mapping[str, int],
    dit_weights_alloc_id: int,
    dit_weight_offsets: Mapping[str, int],
    params_alloc_id: int,
    scratch_alloc_id: int,
    outlier_promoted_sites: Sequence[str] = (),
) -> dict[str, int]:
    """Record ``DIFFUSION_ENCODE``: Qwen3-VL-8B + ``txt_in`` + 32L causal prefix KV prefill + Philox init."""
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
    th = cfg.text_hidden_size
    tffn = cfg.text_ffn_size
    tq_dim = cfg.text_num_q_heads * cfg.text_head_dim
    tkv_dim = cfg.text_num_kv_heads * cfg.text_head_dim
    dh = cfg.dit_hidden_size
    dffn = cfg.dit_ffn_size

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

    # Distinct, non-aliasing scratch slots sized for max(text_encoder, DiT prefix)
    hid_bytes = align_up(s_txt * max(th, dh) * 2, 256)
    qkv_bytes = align_up(s_txt * max(tq_dim + 2 * tkv_dim, 3 * dh) * 2, 256)
    q_bytes = align_up(s_txt * max(tq_dim, dh) * 2, 256)
    kv_bytes = align_up(s_txt * max(tkv_dim, dh) * 2, 256)
    gate_up_bytes = align_up(s_txt * 2 * max(tffn, dffn) * 2, 256)
    swiglu_bytes = align_up(s_txt * max(tffn, dffn) * 2, 256)
    xq_bytes = align_up(s_txt * max(dh, dffn), 256)
    ascale_bytes = align_up(s_txt * max(1, max(dh, dffn) // 128) * 4, 256)

    slot_hid = 0
    slot_norm = slot_hid + hid_bytes
    slot_qkv = slot_norm + hid_bytes
    slot_q = slot_qkv + qkv_bytes
    slot_k = slot_q + q_bytes
    slot_v = slot_k + kv_bytes
    slot_attn = slot_v + kv_bytes
    slot_branch = slot_attn + hid_bytes
    slot_gu = slot_branch + hid_bytes
    slot_sw = slot_gu + gate_up_bytes
    slot_xq = slot_sw + swiglu_bytes
    slot_ascale = slot_xq + xq_bytes
    scratch_bytes = slot_ascale + ascale_bytes

    param_cursor = 0

    def _p(sz: int = 64) -> int:
        nonlocal param_cursor
        off = param_cursor
        param_cursor += align_up(sz, 64)
        return off

    # 1. Text embedding lookup (gather_rows_bf16)
    recorder.dispatch(
        "gather_rows_bf16",
        "gather_rows_bf16",
        grid=(_div_ceil(s_txt * th, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(
                0, text_weights_alloc_id, text_weight_offsets["embed_tokens.weight"], label="text_embed_tokens"
            ),
            SymbolicArgBinding.buffer(1, scalars_alloc_id, 128, label="prompt_tokens"),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="text_hidden"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="gather_p"),
        ),
        barrier_before=BarrierKind.NONE,
        label="text_encoder.embed_tokens",
    )

    # 2. 36L Qwen3-VL-8B transformer trunk (extracting PRE-final-RMSNorm hidden state!)
    text_inv_freq_off = text_weight_offsets["rope_inv_freq_f32"]
    for layer in range(cfg.text_num_layers):
        lp = f"l{layer}"
        recorder.dispatch(
            "rmsnorm_bf16",
            "rmsnorm_bf16",
            grid=(s_txt, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_in"),
                SymbolicArgBinding.buffer(
                    1, text_weights_alloc_id, text_weight_offsets[f"{lp}.input_layernorm"], label=f"text.{lp}.norm1"
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="h_norm"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="rms_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.input_layernorm",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(tq_dim + 2 * tkv_dim, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="A"),
                SymbolicArgBinding.buffer(
                    1, text_weights_alloc_id, text_weight_offsets[f"{lp}.qkv"], label=f"text.{lp}.qkv"
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_qkv, label="QKV"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="qkv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.qkv",
        )
        recorder.dispatch(
            "dit_split_qkv_bf16",
            "dit_split_qkv_bf16",
            grid=(_div_ceil(s_txt * (tq_dim + 2 * tkv_dim), 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="QKV"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_k, label="K"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_v, label="V"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(32), label="split_qkv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.split_qkv",
        )
        recorder.dispatch(
            "dit_qk_norm_rope_nd_bf16",
            "dit_qk_norm_rope_nd_bf16",
            grid=(_div_ceil(cfg.text_num_q_heads + cfg.text_num_kv_heads, 4), s_txt, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_k, label="K"),
                SymbolicArgBinding.buffer(
                    2, text_weights_alloc_id, text_weight_offsets[f"{lp}.q_norm"], label=f"text.{lp}.q_norm"
                ),
                SymbolicArgBinding.buffer(
                    3, text_weights_alloc_id, text_weight_offsets[f"{lp}.k_norm"], label=f"text.{lp}.k_norm"
                ),
                SymbolicArgBinding.buffer(
                    4, dit_weights_alloc_id, dit_weight_offsets["txt_pos_ids_i32"], label="txt_pos_ids"
                ),
                SymbolicArgBinding.buffer(5, text_weights_alloc_id, text_inv_freq_off, label="text_inv_freq"),
                SymbolicArgBinding.buffer(6, params_alloc_id, _p(48), label="text_rope_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.qk_norm_rope",
        )
        recorder.dispatch(
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax_bf16_d128",
            grid=(_div_ceil(s_txt, 64), cfg.text_num_q_heads, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_k, label="K"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_v, label="V"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(64), label="causal_attn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.causal_attn",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(th, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(
                    1, text_weights_alloc_id, text_weight_offsets[f"{lp}.o_proj"], label=f"text.{lp}.o_proj"
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_branch, label="o_out"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="o_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.o_proj",
        )
        recorder.dispatch(
            "vae_add_inplace_bf16",
            "vae_add_inplace_bf16",
            grid=(_div_ceil(s_txt * th, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_res"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="o_out"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(16), label="res_attn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.res_attn",
        )
        recorder.dispatch(
            "rmsnorm_bf16",
            "rmsnorm_bf16",
            grid=(s_txt, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_in"),
                SymbolicArgBinding.buffer(
                    1,
                    text_weights_alloc_id,
                    text_weight_offsets[f"{lp}.post_attention_layernorm"],
                    label=f"text.{lp}.norm2",
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="h_norm"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="rms2_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.post_attn_layernorm",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(2 * tffn, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="A"),
                SymbolicArgBinding.buffer(
                    1, text_weights_alloc_id, text_weight_offsets[f"{lp}.gate_up"], label=f"text.{lp}.gate_up"
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_gu, label="GU"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="gu_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.gate_up",
        )
        recorder.dispatch(
            "swiglu_bf16",
            "swiglu_bf16",
            grid=(_div_ceil(s_txt * tffn, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gu, label="GU"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_sw, label="SW"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="sw_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.swiglu",
        )
        recorder.dispatch(
            "gemm_bf16_out_128x64",
            "gemm_bf16_out_128x64",
            grid=(_div_ceil(th, 64), _div_ceil(s_txt, 128), 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_sw, label="SW"),
                SymbolicArgBinding.buffer(
                    1, text_weights_alloc_id, text_weight_offsets[f"{lp}.down_proj"], label=f"text.{lp}.down"
                ),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_branch, label="dn_out"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="dn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.down_proj",
        )
        recorder.dispatch(
            "vae_add_inplace_bf16",
            "vae_add_inplace_bf16",
            grid=(_div_ceil(s_txt * th, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="h_res"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="dn_out"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(16), label="res_mlp_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"text_encoder.{lp}.res_mlp",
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
            SymbolicArgBinding.buffer(
                1,
                dit_weights_alloc_id,
                dit_weight_offsets["txt_in.text_norm.weight"],
                label="txt_in.text_norm_w_plus_1",
            ),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_norm, label="txt_normed"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="txt_norm_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.text_norm",
    )
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(dh, 64), _div_ceil(s_txt, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="txt_normed"),
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets["txt_in.in_layer.weight"], label="txt_in.in_layer"
            ),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_branch, label="txt_in_mid"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="txt_in_layer_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.in_layer",
    )
    recorder.dispatch(
        "dit_silu_bf16",
        "dit_silu_bf16",
        grid=(_div_ceil(s_txt * dh, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_branch, label="txt_in_mid"),
            SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_norm, label="txt_in_silu"),
            SymbolicArgBinding.buffer(2, params_alloc_id, _p(16), label="txt_in_silu_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.silu",
    )
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(dh, 64), _div_ceil(s_txt, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_norm, label="txt_in_silu"),
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets["txt_in.out_layer.weight"], label="txt_in.out_layer"
            ),
            SymbolicArgBinding.buffer(2, state_alloc_id, txt_proj_off, label="state.txt_proj_bf16"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="txt_out_layer_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.txt_in.out_layer",
    )

    # 4. 32L DiT causal text prefix KV prefill (reads state.txt_proj_bf16 -> writes prefix_kv_{k,v}_bf16)
    prefix_k_base = state_layout.region_by_name("prefix_kv_k_bf16").offset_bytes
    prefix_v_base = state_layout.region_by_name("prefix_kv_v_bf16").offset_bytes
    layer_kv_bytes = s_txt * dh * 2
    act_prep_kernel, trunk_gemm_kernel = _quant_prep_and_gemm_kernels(arm_name)
    promoted = frozenset(outlier_promoted_sites)

    t0_mod_base = dit_weight_offsets["prefix_mod_t0_bf16"]
    t0_scale1_off = t0_mod_base + 0 * dh * 2
    t0_gate1_off = t0_mod_base + 1 * dh * 2
    t0_scale2_off = t0_mod_base + 2 * dh * 2
    t0_gate2_off = t0_mod_base + 3 * dh * 2
    zero_shift_off = dit_weight_offsets["zero_shift_bf16"]
    ones_gamma_off = dit_weight_offsets["ones_gamma_bf16"]
    txt_pos_off = dit_weight_offsets["txt_pos_ids_i32"]
    inv_freq_off = dit_weight_offsets["inv_freq_f32"]

    recorder.buffer_copy(
        SymbolicArgBinding.buffer(0, state_alloc_id, txt_proj_off, label="state.txt_proj_bf16"),
        SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_hid, label="prefix_hidden"),
        nbytes=s_txt * dh * 2,
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.prefix.load_txt_proj",
    )

    for b in range(cfg.dit_num_layers):
        k_cache_off = prefix_k_base + b * layer_kv_bytes
        v_cache_off = prefix_v_base + b * layer_kv_bytes
        recorder.dispatch(
            "dit_adaln_rmsnorm_bf16",
            "dit_adaln_rmsnorm_bf16",
            grid=(s_txt, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="prefix_hidden"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, ones_gamma_off, label="ones_gamma"),
                SymbolicArgBinding.buffer(2, dit_weights_alloc_id, zero_shift_off, label="zero_shift"),
                SymbolicArgBinding.buffer(3, dit_weights_alloc_id, t0_scale1_off, label="t0_scale1"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="prefix_normed"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="prefix_adaln1_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.prefix.b{b}.adaln1",
        )
        _emit_dit_linear(
            recorder,
            site_id=f"b{b}.qkv",
            arm_name=arm_name,
            promoted=promoted,
            act_prep_kernel=act_prep_kernel,
            trunk_gemm_kernel=trunk_gemm_kernel,
            dit_weights_alloc_id=dit_weights_alloc_id,
            dit_weight_offsets=dit_weight_offsets,
            scratch_alloc_id=scratch_alloc_id,
            params_alloc_id=params_alloc_id,
            in_slot=slot_norm,
            out_slot=slot_qkv,
            slot_xq=slot_xq,
            slot_ascale=slot_ascale,
            m_tokens=s_txt,
            n_out=3 * dh,
            next_param=_p,
            label_prefix="dit.prefix",
        )
        recorder.dispatch(
            "dit_split_qkv_bf16",
            "dit_split_qkv_bf16",
            grid=(_div_ceil(s_txt * 3 * dh, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="QKV"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(2, state_alloc_id, k_cache_off, label=f"prefix_kv_k.b{b}"),
                SymbolicArgBinding.buffer(3, state_alloc_id, v_cache_off, label=f"prefix_kv_v.b{b}"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(32), label="prefix_split_qkv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.prefix.b{b}.split_qkv_cache",
        )
        recorder.dispatch(
            "dit_qk_norm_rope_nd_bf16",
            "dit_qk_norm_rope_nd_bf16",
            grid=(_div_ceil(2 * cfg.dit_num_heads, 4), s_txt, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(1, state_alloc_id, k_cache_off, label=f"prefix_kv_k.b{b}"),
                SymbolicArgBinding.buffer(
                    2,
                    dit_weights_alloc_id,
                    dit_weight_offsets[f"transformer_blocks.{b}.attn.norm_q.weight"],
                    label=f"transformer_blocks.{b}.attn.norm_q.weight",
                ),
                SymbolicArgBinding.buffer(
                    3,
                    dit_weights_alloc_id,
                    dit_weight_offsets[f"transformer_blocks.{b}.attn.norm_k.weight"],
                    label=f"transformer_blocks.{b}.attn.norm_k.weight",
                ),
                SymbolicArgBinding.buffer(4, dit_weights_alloc_id, txt_pos_off, label="txt_pos_ids"),
                SymbolicArgBinding.buffer(5, dit_weights_alloc_id, inv_freq_off, label="inv_freq"),
                SymbolicArgBinding.buffer(6, params_alloc_id, _p(48), label="prefix_rope_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.prefix.b{b}.qk_norm_rope",
        )
        if b < cfg.dit_num_layers - 1:
            recorder.dispatch(
                "dit_flash_attn_nax_bf16_d128",
                "dit_flash_attn_nax_bf16_d128",
                grid=(_div_ceil(s_txt, 64), cfg.dit_num_heads, 1),
                tg=(128, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                    SymbolicArgBinding.buffer(1, state_alloc_id, k_cache_off, label=f"prefix_kv_k.b{b}"),
                    SymbolicArgBinding.buffer(2, state_alloc_id, v_cache_off, label=f"prefix_kv_v.b{b}"),
                    SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_attn, label="O"),
                    SymbolicArgBinding.buffer(4, params_alloc_id, _p(64), label="prefix_attn_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.prefix.b{b}.causal_attn",
            )
            _emit_dit_linear(
                recorder,
                site_id=f"b{b}.out",
                arm_name=arm_name,
                promoted=promoted,
                act_prep_kernel=act_prep_kernel,
                trunk_gemm_kernel=trunk_gemm_kernel,
                dit_weights_alloc_id=dit_weights_alloc_id,
                dit_weight_offsets=dit_weight_offsets,
                scratch_alloc_id=scratch_alloc_id,
                params_alloc_id=params_alloc_id,
                in_slot=slot_attn,
                out_slot=slot_branch,
                slot_xq=slot_xq,
                slot_ascale=slot_ascale,
                m_tokens=s_txt,
                n_out=dh,
                next_param=_p,
                label_prefix="dit.prefix",
            )
            recorder.dispatch(
                "dit_gated_residual_add_bf16",
                "dit_gated_residual_add_bf16",
                grid=(_div_ceil(s_txt * dh, 1024), 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="prefix_hidden"),
                    SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="attn_branch"),
                    SymbolicArgBinding.buffer(2, dit_weights_alloc_id, t0_gate1_off, label="t0_gate1"),
                    SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="prefix_gate1_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.prefix.b{b}.gated_res_attn",
            )
            recorder.dispatch(
                "dit_adaln_rmsnorm_bf16",
                "dit_adaln_rmsnorm_bf16",
                grid=(s_txt, 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="prefix_hidden"),
                    SymbolicArgBinding.buffer(1, dit_weights_alloc_id, ones_gamma_off, label="ones_gamma"),
                    SymbolicArgBinding.buffer(2, dit_weights_alloc_id, zero_shift_off, label="zero_shift"),
                    SymbolicArgBinding.buffer(3, dit_weights_alloc_id, t0_scale2_off, label="t0_scale2"),
                    SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="prefix_normed"),
                    SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="prefix_adaln2_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.prefix.b{b}.adaln2",
            )
            _emit_dit_linear(
                recorder,
                site_id=f"b{b}.gate_up",
                arm_name=arm_name,
                promoted=promoted,
                act_prep_kernel=act_prep_kernel,
                trunk_gemm_kernel=trunk_gemm_kernel,
                dit_weights_alloc_id=dit_weights_alloc_id,
                dit_weight_offsets=dit_weight_offsets,
                scratch_alloc_id=scratch_alloc_id,
                params_alloc_id=params_alloc_id,
                in_slot=slot_norm,
                out_slot=slot_gu,
                slot_xq=slot_xq,
                slot_ascale=slot_ascale,
                m_tokens=s_txt,
                n_out=2 * dffn,
                next_param=_p,
                label_prefix="dit.prefix",
            )
            recorder.dispatch(
                "swiglu_bf16",
                "swiglu_bf16",
                grid=(_div_ceil(s_txt * dffn, 256), 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gu, label="gate_up"),
                    SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_sw, label="swiglu_out"),
                    SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="prefix_sw_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.prefix.b{b}.swiglu",
            )
            _emit_dit_linear(
                recorder,
                site_id=f"b{b}.down",
                arm_name=arm_name,
                promoted=promoted,
                act_prep_kernel=act_prep_kernel,
                trunk_gemm_kernel=trunk_gemm_kernel,
                dit_weights_alloc_id=dit_weights_alloc_id,
                dit_weight_offsets=dit_weight_offsets,
                scratch_alloc_id=scratch_alloc_id,
                params_alloc_id=params_alloc_id,
                in_slot=slot_sw,
                out_slot=slot_branch,
                slot_xq=slot_xq,
                slot_ascale=slot_ascale,
                m_tokens=s_txt,
                n_out=dh,
                next_param=_p,
                label_prefix="dit.prefix",
            )
            recorder.dispatch(
                "dit_gated_residual_add_bf16",
                "dit_gated_residual_add_bf16",
                grid=(_div_ceil(s_txt * dh, 1024), 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="prefix_hidden"),
                    SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="mlp_branch"),
                    SymbolicArgBinding.buffer(2, dit_weights_alloc_id, t0_gate2_off, label="t0_gate2"),
                    SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="prefix_gate2_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"dit.prefix.b{b}.gated_res_mlp",
            )

    # 5. Stateless Philox-4x32-10 initial latent draw -> BOTH latent_bf16 AND latent_f32
    lat_f32_off = state_layout.region_by_name("latent_f32").offset_bytes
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
    recorder.dispatch(
        "diffusion_bf16_to_f32",
        "diffusion_bf16_to_f32",
        grid=(_div_ceil(lat_elems, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, lat_bf16_off, label="state.latent_bf16"),
            SymbolicArgBinding.buffer(1, state_alloc_id, lat_f32_off, label="state.latent_f32"),
            SymbolicArgBinding.buffer(2, params_alloc_id, _p(16), label="bf16_to_f32_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="diffusion.init_latent_f32",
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
    dit_weight_offsets: Mapping[str, int],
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
    s_txt = cfg.max_text_tokens
    s_total = s_txt + s_img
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

    # Distinct, non-aliasing scratch layout with separate Q, K, V and prefix+image KV concat buffers
    hid_bytes = align_up(s_img * h * 2, 256)
    xq_bytes = align_up(s_img * ffn * 1, 256)
    ascale_bytes = align_up(s_img * (ffn // 128) * 4, 256)
    qkv_bytes = align_up(s_img * 3 * h * 2, 256)
    kv_cat_bytes = align_up(s_total * h * 2, 256)
    gu_bytes = align_up(s_img * 2 * ffn * 2, 256)
    sw_bytes = align_up(s_img * ffn * 2, 256)
    vpred_bytes = align_up(s_img * cfg.latent_channels * 2, 256)

    slot_hid = 0
    slot_norm = slot_hid + hid_bytes
    slot_xq = slot_norm + hid_bytes
    slot_ascale = slot_xq + xq_bytes
    slot_qkv = slot_ascale + ascale_bytes
    slot_q = slot_qkv + qkv_bytes
    slot_k = slot_q + hid_bytes
    slot_v = slot_k + hid_bytes
    slot_k_cat = slot_v + hid_bytes
    slot_v_cat = slot_k_cat + kv_cat_bytes
    slot_attn = slot_v_cat + kv_cat_bytes
    slot_gu = slot_attn + hid_bytes
    slot_sw = slot_gu + gu_bytes
    slot_branch = slot_sw + sw_bytes
    slot_vpred = slot_branch + hid_bytes
    scratch_bytes = slot_vpred + vpred_bytes

    lat_f32_off = state_layout.region_by_name("latent_f32").offset_bytes
    lat_bf16_off = state_layout.region_by_name("latent_bf16").offset_bytes
    prefix_k_base = state_layout.region_by_name("prefix_kv_k_bf16").offset_bytes
    prefix_v_base = state_layout.region_by_name("prefix_kv_v_bf16").offset_bytes
    mod_off = state_layout.region_by_name("mod_tables_bf16").offset_bytes
    layer_kv_bytes = s_txt * h * 2

    # Distinct per-role AdaLN modulation offsets inside STATE_ROWS.mod_tables_bf16
    # Populated per step at the top of DIFFUSION_DENOISE via dit_select_step_mod_bf16.
    scale1_off = mod_off + 0 * h * 2
    gate1_off = mod_off + 1 * h * 2
    scale2_off = mod_off + 2 * h * 2
    gate2_off = mod_off + 3 * h * 2
    norm_out_scale_off = mod_off + 4 * h * 2

    zero_shift_off = dit_weight_offsets["zero_shift_bf16"]
    ones_gamma_off = dit_weight_offsets["ones_gamma_bf16"]
    pos_ids_off = dit_weight_offsets[f"pos_ids_{width}x{height}_i32"]
    inv_freq_off = dit_weight_offsets["inv_freq_f32"]

    param_cursor = 0

    def _p(sz: int = 64) -> int:
        nonlocal param_cursor
        off = param_cursor
        param_cursor += align_up(sz, 64)
        return off

    # 0. Select active step's [scale1, gate1, scale2, gate2, norm_out_scale] via DIFFUSION_STEP_INDEX
    recorder.dispatch(
        "dit_select_step_mod_bf16",
        "dit_select_step_mod_bf16",
        grid=(_div_ceil(5 * h, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scalars_alloc_id, 0, label="step_idx"),
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets["step_mods_bf16"], label="step_mods_bf16"
            ),
            SymbolicArgBinding.buffer(
                2, dit_weights_alloc_id, dit_weight_offsets["norm_out_scales_bf16"], label="norm_out_scales_bf16"
            ),
            SymbolicArgBinding.buffer(3, state_alloc_id, mod_off, label="state.active_step_mod"),
            SymbolicArgBinding.buffer(4, params_alloc_id, _p(16), label="select_mod_p"),
        ),
        barrier_before=BarrierKind.NONE,
        label="dit.select_step_mod",
    )

    # 1. img_in projection (always lossless BF16)
    recorder.dispatch(
        "gemm_bf16_out_128x64",
        "gemm_bf16_out_128x64",
        grid=(_div_ceil(h, 64), _div_ceil(s_img, 128), 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, lat_bf16_off, label="latent_bf16"),
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets["img_in.weight"], label="img_in.weight"
            ),
            SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_hid, label="hidden"),
            SymbolicArgBinding.buffer(3, params_alloc_id, _p(64), label="img_in_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="dit.img_in",
    )

    # 2. 32 Single-Stream Block-Causal DiT layers consuming cached prefix KV from DIFFUSION_ENCODE
    for b in range(cfg.dit_num_layers):
        k_cache_off = prefix_k_base + b * layer_kv_bytes
        v_cache_off = prefix_v_base + b * layer_kv_bytes

        recorder.dispatch(
            "dit_adaln_rmsnorm_bf16",
            "dit_adaln_rmsnorm_bf16",
            grid=(s_img, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, ones_gamma_off, label="ones_gamma"),
                SymbolicArgBinding.buffer(2, dit_weights_alloc_id, zero_shift_off, label="zero_shift"),
                SymbolicArgBinding.buffer(3, state_alloc_id, scale1_off, label="scale1"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="normed"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="adaln1_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.adaln1",
        )
        _emit_dit_linear(
            recorder,
            site_id=f"b{b}.qkv",
            arm_name=arm_name,
            promoted=promoted,
            act_prep_kernel=act_prep_kernel,
            trunk_gemm_kernel=trunk_gemm_kernel,
            dit_weights_alloc_id=dit_weights_alloc_id,
            dit_weight_offsets=dit_weight_offsets,
            scratch_alloc_id=scratch_alloc_id,
            params_alloc_id=params_alloc_id,
            in_slot=slot_norm,
            out_slot=slot_qkv,
            slot_xq=slot_xq,
            slot_ascale=slot_ascale,
            m_tokens=s_img,
            n_out=3 * h,
            next_param=_p,
            label_prefix="dit",
        )
        recorder.dispatch(
            "dit_split_qkv_bf16",
            "dit_split_qkv_bf16",
            grid=(_div_ceil(s_img * 3 * h, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_qkv, label="QKV"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_k, label="K"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_v, label="V"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(32), label="split_qkv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.split_qkv",
        )
        recorder.dispatch(
            "dit_qk_norm_rope_nd_bf16",
            "dit_qk_norm_rope_nd_bf16",
            grid=(_div_ceil(2 * cfg.dit_num_heads, 4), s_img, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_k, label="K"),
                SymbolicArgBinding.buffer(
                    2,
                    dit_weights_alloc_id,
                    dit_weight_offsets[f"transformer_blocks.{b}.attn.norm_q.weight"],
                    label=f"transformer_blocks.{b}.attn.norm_q.weight",
                ),
                SymbolicArgBinding.buffer(
                    3,
                    dit_weights_alloc_id,
                    dit_weight_offsets[f"transformer_blocks.{b}.attn.norm_k.weight"],
                    label=f"transformer_blocks.{b}.attn.norm_k.weight",
                ),
                SymbolicArgBinding.buffer(4, dit_weights_alloc_id, pos_ids_off, label="pos_ids_3d"),
                SymbolicArgBinding.buffer(5, dit_weights_alloc_id, inv_freq_off, label="inv_freq"),
                SymbolicArgBinding.buffer(6, params_alloc_id, _p(48), label="rope_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.qk_norm_rope",
        )
        # Concatenate cached text prefix KV [S_txt, H] + current image KV [S_img, H] -> [S_total, H]
        recorder.dispatch(
            "dit_concat_kv_bf16",
            "dit_concat_kv_bf16",
            grid=(_div_ceil(s_total * h, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, state_alloc_id, k_cache_off, label=f"prefix_kv_k.b{b}"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_k, label="img_k"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_k_cat, label="k_cat"),
                SymbolicArgBinding.buffer(3, state_alloc_id, v_cache_off, label=f"prefix_kv_v.b{b}"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_v, label="img_v"),
                SymbolicArgBinding.buffer(5, scratch_alloc_id, slot_v_cat, label="v_cat"),
                SymbolicArgBinding.buffer(6, params_alloc_id, _p(32), label="concat_kv_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.concat_prefix_kv",
        )
        recorder.dispatch(
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax_bf16_d128",
            grid=(_div_ceil(s_img, 64), cfg.dit_num_heads, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_q, label="Q"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_k_cat, label="K_cat"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_v_cat, label="V_cat"),
                SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_attn, label="O"),
                SymbolicArgBinding.buffer(4, params_alloc_id, _p(64), label="attn_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.flash_attn",
        )
        _emit_dit_linear(
            recorder,
            site_id=f"b{b}.out",
            arm_name=arm_name,
            promoted=promoted,
            act_prep_kernel=act_prep_kernel,
            trunk_gemm_kernel=trunk_gemm_kernel,
            dit_weights_alloc_id=dit_weights_alloc_id,
            dit_weight_offsets=dit_weight_offsets,
            scratch_alloc_id=scratch_alloc_id,
            params_alloc_id=params_alloc_id,
            in_slot=slot_attn,
            out_slot=slot_branch,
            slot_xq=slot_xq,
            slot_ascale=slot_ascale,
            m_tokens=s_img,
            n_out=h,
            next_param=_p,
            label_prefix="dit",
        )
        recorder.dispatch(
            "dit_gated_residual_add_bf16",
            "dit_gated_residual_add_bf16",
            grid=(_div_ceil(s_img * h, 1024), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="attn_branch"),
                SymbolicArgBinding.buffer(2, state_alloc_id, gate1_off, label="gate1"),
                SymbolicArgBinding.buffer(3, params_alloc_id, _p(32), label="gate1_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.gated_res_attn",
        )

        # FFN branch: AdaLN2 -> fused GateUp -> SwiGLU -> Down (auto-BF16 if outlier) -> tanh gated residual
        recorder.dispatch(
            "dit_adaln_rmsnorm_bf16",
            "dit_adaln_rmsnorm_bf16",
            grid=(s_img, 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, dit_weights_alloc_id, ones_gamma_off, label="ones_gamma"),
                SymbolicArgBinding.buffer(2, dit_weights_alloc_id, zero_shift_off, label="zero_shift"),
                SymbolicArgBinding.buffer(3, state_alloc_id, scale2_off, label="scale2"),
                SymbolicArgBinding.buffer(4, scratch_alloc_id, slot_norm, label="normed"),
                SymbolicArgBinding.buffer(5, params_alloc_id, _p(32), label="adaln2_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.adaln2",
        )
        _emit_dit_linear(
            recorder,
            site_id=f"b{b}.gate_up",
            arm_name=arm_name,
            promoted=promoted,
            act_prep_kernel=act_prep_kernel,
            trunk_gemm_kernel=trunk_gemm_kernel,
            dit_weights_alloc_id=dit_weights_alloc_id,
            dit_weight_offsets=dit_weight_offsets,
            scratch_alloc_id=scratch_alloc_id,
            params_alloc_id=params_alloc_id,
            in_slot=slot_norm,
            out_slot=slot_gu,
            slot_xq=slot_xq,
            slot_ascale=slot_ascale,
            m_tokens=s_img,
            n_out=2 * ffn,
            next_param=_p,
            label_prefix="dit",
        )
        recorder.dispatch(
            "swiglu_bf16",
            "swiglu_bf16",
            grid=(_div_ceil(s_img * ffn, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gu, label="gate_up"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_sw, label="swiglu_out"),
                SymbolicArgBinding.buffer(2, params_alloc_id, _p(32), label="swiglu_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"dit.b{b}.swiglu",
        )
        _emit_dit_linear(
            recorder,
            site_id=f"b{b}.down",
            arm_name=arm_name,
            promoted=promoted,
            act_prep_kernel=act_prep_kernel,
            trunk_gemm_kernel=trunk_gemm_kernel,
            dit_weights_alloc_id=dit_weights_alloc_id,
            dit_weight_offsets=dit_weight_offsets,
            scratch_alloc_id=scratch_alloc_id,
            params_alloc_id=params_alloc_id,
            in_slot=slot_sw,
            out_slot=slot_branch,
            slot_xq=slot_xq,
            slot_ascale=slot_ascale,
            m_tokens=s_img,
            n_out=h,
            next_param=_p,
            label_prefix="dit",
        )
        recorder.dispatch(
            "dit_gated_residual_add_bf16",
            "dit_gated_residual_add_bf16",
            grid=(_div_ceil(s_img * h, 1024), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_hid, label="hidden"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_branch, label="mlp_branch"),
                SymbolicArgBinding.buffer(2, state_alloc_id, gate2_off, label="gate2"),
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
            SymbolicArgBinding.buffer(1, dit_weights_alloc_id, ones_gamma_off, label="ones_gamma"),
            SymbolicArgBinding.buffer(2, dit_weights_alloc_id, zero_shift_off, label="zero_shift"),
            SymbolicArgBinding.buffer(3, state_alloc_id, norm_out_scale_off, label="norm_out_scale"),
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
            SymbolicArgBinding.buffer(
                1, dit_weights_alloc_id, dit_weight_offsets["proj_out.weight"], label="proj_out.weight"
            ),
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
            SymbolicArgBinding.buffer(
                3, dit_weights_alloc_id, dit_weight_offsets["turbo_sigmas_f32"], label="sigma_tbl"
            ),
            SymbolicArgBinding.buffer(4, scalars_alloc_id, 0, label="step_idx"),
            SymbolicArgBinding.buffer(5, state_alloc_id, lat_bf16_off, label="latent_bf16_mirror"),
            SymbolicArgBinding.buffer(6, params_alloc_id, _p(32), label="euler_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="diffusion.euler_step",
    )

    return {"scratch_bytes": scratch_bytes, "param_bytes": param_cursor}


def _emit_static_constant_payloads(
    payloads: dict[str, bytes],
    cfg: Qwen21ModelConfig,
    bucket_pairs: Sequence[tuple[int, int]],
    num_steps: int,
    *,
    step_mods_bf16: bytes | None = None,
    prefix_mod_t0_bf16: bytes | None = None,
    norm_out_scales_bf16: bytes | None = None,
) -> None:
    """Emit all RoPE, sigma, AdaLN, and VAE constant tables bound by recorded programs."""
    t_idx = np.arange(cfg.max_text_tokens, dtype=np.int32)
    txt_pos = np.stack([t_idx, t_idx, t_idx], axis=-1)

    payloads["text.rope_inv_freq_f32"] = _build_qwen3_vl_rope_inv_freq(cfg.text_head_dim).tobytes()
    payloads["dit.inv_freq_f32"] = build_qwen21_inv_freq(QWEN21_AXES_DIMS_ROPE).astype("<f4").tobytes()
    payloads["dit.turbo_sigmas_f32"] = np.array([*QWEN21_TURBO_SAMPLE_SIGMAS, 0.0], dtype="<f4").tobytes()
    payloads["dit.txt_pos_ids_i32"] = txt_pos.astype("<i4").tobytes()
    for w, hh in bucket_pairs:
        pos = build_qwen21_3d_pos_ids(
            cfg.max_text_tokens,
            hh // cfg.vae_scale_factor,
            w // cfg.vae_scale_factor,
            cached_decode_only=True,
        )
        payloads[f"dit.pos_ids_{w}x{hh}_i32"] = pos.astype("<i4").tobytes()

    payloads["dit.step_mods_bf16"] = (
        step_mods_bf16
        if step_mods_bf16 is not None
        else f32_to_bf16_bytes(np.zeros((num_steps, 4 * cfg.dit_hidden_size), dtype=np.float32))
    )
    payloads["dit.prefix_mod_t0_bf16"] = (
        prefix_mod_t0_bf16
        if prefix_mod_t0_bf16 is not None
        else f32_to_bf16_bytes(np.zeros((4 * cfg.dit_hidden_size,), dtype=np.float32))
    )
    payloads["dit.norm_out_scales_bf16"] = (
        norm_out_scales_bf16
        if norm_out_scales_bf16 is not None
        else f32_to_bf16_bytes(np.zeros((num_steps, cfg.dit_hidden_size), dtype=np.float32))
    )
    payloads["dit.zero_shift_bf16"] = f32_to_bf16_bytes(np.zeros((cfg.dit_hidden_size,), dtype=np.float32))
    payloads["dit.ones_gamma_bf16"] = f32_to_bf16_bytes(np.ones((cfg.dit_hidden_size,), dtype=np.float32))
    payloads["vae.latents_mean_f32"] = np.array(
        QWEN21_VAE_LATENTS_MEAN[: cfg.latent_channels], dtype="<f4"
    ).tobytes()
    payloads["vae.latents_std_f32"] = np.array(
        QWEN21_VAE_LATENTS_STD[: cfg.latent_channels], dtype="<f4"
    ).tobytes()


def pack_qwen21_checkpoint_weights(
    checkpoint_dir: str | Path,
    *,
    arm_name: str = "w8a8_rot",
    compact_mode: CompactMode | str = CompactMode.AUTO,
    act_rms_by_site: Mapping[str, NDArray[np.floating]] | None = None,
    outlier_rms_ratio_threshold: float = DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    smoothquant_alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
    config: Qwen21ModelConfig | None = None,
    buckets: Sequence[tuple[int, int]] = DEFAULT_QWEN21_BUCKETS,
    num_steps: int = 8,
    require_all_components: bool = False,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Pack real ``Qwen-Image-2.1(-Turbo)`` HF safetensors weights in pure NumPy (zero ``torch``).

    Reads ``transformer/``, ``text_encoder/``, and ``vae/`` safetensors shards,
    fuses QKV and GateUp weights, applies Tier-1 RMS-SmoothQuant + FWHT128/TwoH128
    (or Tier-2 g128 / BF16) with automatic ``act_rms_ratio > 100x`` BF16 promotion,
    packs 128 B-aligned ``im2col`` BF16 VAE decoder weights, precomputes FP64
    AdaLN modulation tables, and emits all RoPE / sigma / constant tables.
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
        "packed_text_tensors": 0,
        "packed_vae_tensors": 0,
    }

    # 1. Pack DiT transformer weights & precompute FP64 AdaLN tables
    dit_dir = root / "transformer" if (root / "transformer").is_dir() else root
    dit_store = CheckpointTensorStore(dit_dir)
    adaln_sources: dict[str, NDArray[np.float32]] = {}
    for planned in dit_plan.tensors:
        if len(planned.source_keys) == 1:
            arr = dit_store.read_f32(planned.source_keys[0])
        else:
            parts = [dit_store.read_f32(k) for k in planned.source_keys]
            arr = np.concatenate(parts, axis=0)

        if planned.export_name in (
            "time_text_embed.timestep_embedder.linear_1.weight",
            "time_text_embed.timestep_embedder.linear_2.weight",
            "modulation.1.weight",
            "norm_out.linear.weight",
        ):
            adaln_sources[planned.export_name] = arr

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

    # 2. Pack Qwen3-VL-8B text encoder weights keyed by build_qwen21_text_weight_layout
    text_dir = root / "text_encoder"
    if require_all_components and not text_dir.is_dir():
        raise FileNotFoundError(f"Required text_encoder/ checkpoint directory not found under {root}")
    if text_dir.is_dir():
        text_store = CheckpointTensorStore(text_dir)
        payloads["text.embed_tokens.weight"] = f32_to_bf16_bytes(
            text_store.read_f32("model.language_model.embed_tokens.weight")
        )
        summary["packed_text_tensors"] += 1
        for layer in range(cfg.text_num_layers):
            src_p = f"model.language_model.layers.{layer}"
            lp = f"l{layer}"
            payloads[f"text.{lp}.input_layernorm"] = np.ascontiguousarray(
                text_store.read_f32(f"{src_p}.input_layernorm.weight"), dtype="<f4"
            ).tobytes()
            qkv = np.concatenate(
                [
                    text_store.read_f32(f"{src_p}.self_attn.q_proj.weight"),
                    text_store.read_f32(f"{src_p}.self_attn.k_proj.weight"),
                    text_store.read_f32(f"{src_p}.self_attn.v_proj.weight"),
                ],
                axis=0,
            )
            payloads[f"text.{lp}.qkv"] = f32_to_bf16_bytes(qkv)
            payloads[f"text.{lp}.q_norm"] = np.ascontiguousarray(
                text_store.read_f32(f"{src_p}.self_attn.q_norm.weight"), dtype="<f4"
            ).tobytes()
            payloads[f"text.{lp}.k_norm"] = np.ascontiguousarray(
                text_store.read_f32(f"{src_p}.self_attn.k_norm.weight"), dtype="<f4"
            ).tobytes()
            payloads[f"text.{lp}.o_proj"] = f32_to_bf16_bytes(
                text_store.read_f32(f"{src_p}.self_attn.o_proj.weight")
            )
            payloads[f"text.{lp}.post_attention_layernorm"] = np.ascontiguousarray(
                text_store.read_f32(f"{src_p}.post_attention_layernorm.weight"), dtype="<f4"
            ).tobytes()
            gu = np.concatenate(
                [
                    text_store.read_f32(f"{src_p}.mlp.gate_proj.weight"),
                    text_store.read_f32(f"{src_p}.mlp.up_proj.weight"),
                ],
                axis=0,
            )
            payloads[f"text.{lp}.gate_up"] = f32_to_bf16_bytes(gu)
            payloads[f"text.{lp}.down_proj"] = f32_to_bf16_bytes(
                text_store.read_f32(f"{src_p}.mlp.down_proj.weight")
            )
            summary["packed_text_tensors"] += 8

    # 3. Pack AutoencoderKLQwenImage21 decoder weights
    vae_dir = root / "vae"
    if require_all_components and not vae_dir.is_dir():
        raise FileNotFoundError(f"Required vae/ checkpoint directory not found under {root}")
    if vae_dir.is_dir():
        vae_store = CheckpointTensorStore(vae_dir)
        for v_ten in vae_plan.tensors:
            if v_ten.key not in vae_store:
                if v_ten.kind == "bias":
                    payloads[f"vae.{v_ten.key}"] = np.zeros(v_ten.source_shape, dtype="<f4").tobytes()
                    summary["packed_vae_tensors"] += 1
                    continue
                raise KeyError(
                    f"Missing required VAE checkpoint tensor {v_ten.key!r} "
                    f"(kind={v_ten.kind}) in {vae_dir}"
                )
            arr = vae_store.read_f32(v_ten.key)
            if v_ten.kind == "conv2d":
                payloads[f"vae.{v_ten.key}"] = pack_conv2d_weight_for_im2col_bf16(arr)
            else:
                payloads[f"vae.{v_ten.key}"] = np.ascontiguousarray(arr.reshape(-1), dtype="<f4").tobytes()
            summary["packed_vae_tensors"] += 1

    # 4. Precomputed AdaLN tables + static RoPE / sigma / VAE constant tables
    step_mods_bf16, prefix_mod_t0_bf16, norm_out_scales_bf16 = _precompute_turbo_adaln_tables(
        linear_1=adaln_sources["time_text_embed.timestep_embedder.linear_1.weight"],
        linear_2=adaln_sources["time_text_embed.timestep_embedder.linear_2.weight"],
        modulation_1=adaln_sources["modulation.1.weight"],
        norm_out_linear=adaln_sources["norm_out.linear.weight"],
    )
    _emit_static_constant_payloads(
        payloads,
        cfg,
        buckets,
        num_steps,
        step_mods_bf16=step_mods_bf16,
        prefix_mod_t0_bf16=prefix_mod_t0_bf16,
        norm_out_scales_bf16=norm_out_scales_bf16,
    )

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
        cfg = replace(cfg, max_text_tokens=int(context_limit))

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

    # Deterministic per-tensor byte layouts for all 3 persistent weight arenas
    text_weight_offsets, text_weight_bytes = build_qwen21_text_weight_layout(cfg)
    dit_weight_offsets, dit_weight_bytes = build_qwen21_dit_weight_layout(
        cfg,
        dit_plan,
        bucket_pairs=bucket_pairs,
        num_steps=default_steps,
    )

    vae_offsets: dict[str, int] = {}
    vae_cursor = 0
    for vt in vae_plan.tensors:
        vae_offsets[vt.key] = vae_cursor
        vae_cursor += align_up(vt.packed_bytes, 128)
    vae_offsets["vae.latents_mean_f32"] = vae_cursor
    vae_cursor += align_up(cfg.latent_channels * 4, 128)
    vae_offsets["vae.latents_std_f32"] = vae_cursor
    vae_cursor += align_up(cfg.latent_channels * 4, 128)
    vae_weight_bytes = align_up(max(16_384, vae_cursor), 16_384)

    dit_weights_alloc = storage.allocate_persistent("weights.dit", dit_weight_bytes)
    vae_weights_alloc = storage.allocate_persistent("weights.vae_decoder", vae_weight_bytes)
    text_weights_alloc = storage.allocate_persistent("weights.text_encoder", text_weight_bytes)

    max_vis_bytes = max(
        expected_visual_output_bytes(MediaPixelFormat.RGBA8, w, h, 1)
        for (w, h) in bucket_pairs
    )
    scalars_alloc = storage.allocate_retained("abi.scalars", nbytes=4096, alignment=256)
    media_out_alloc = storage.allocate_retained("abi.media_out", nbytes=max_vis_bytes, alignment=256)
    params_alloc = storage.allocate_retained("abi.params", nbytes=4 * 1024 * 1024, alignment=256)
    scratch_arena = storage.allocate_scratch_arena()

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
            arm_name=arm_name,
            width=w,
            height=h,
            state_layout=state_layout,
            state_alloc_id=state_alloc.id,
            scalars_alloc_id=scalars_alloc.id,
            text_weights_alloc_id=text_weights_alloc.id,
            text_weight_offsets=text_weight_offsets,
            dit_weights_alloc_id=dit_weights_alloc.id,
            dit_weight_offsets=dit_weight_offsets,
            params_alloc_id=params_alloc.id,
            scratch_alloc_id=scratch_arena.id,
            outlier_promoted_sites=dit_plan.outlier_promoted_sites,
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
            dit_weight_offsets=dit_weight_offsets,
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

    storage.update_scratch_arena_bytes(align_up(peak_scratch_bytes, 16_384))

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
            buckets=bucket_pairs,
            num_steps=default_steps,
            require_all_components=True,
        )
    else:
        _emit_static_constant_payloads(weight_payloads, cfg, bucket_pairs, default_steps)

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
    "build_qwen21_dit_weight_layout",
    "build_qwen21_state_layout",
    "build_qwen21_text_weight_layout",
    "pack_qwen21_checkpoint_weights",
    "record_qwen21_denoise_program",
    "record_qwen21_encode_program",
]
