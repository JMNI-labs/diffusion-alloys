"""Qwen-Image-2.1 / Qwen-Image-2.1-Turbo recipe contract & offline export planner.

Pure Python/NumPy specification derived directly from the real
``Qwen/Qwen-Image-2.1-Turbo`` checkpoint (zero ``torch``, ``diffusers``, or
``alloys`` imports):

- **DiT (`QwenImage21Transformer2DModel`, 7.115B params, 32L):**
  Single-stream block-causal Transformer (`H=4096`, `FFN=12288`, `32x128` MHA,
  `axes_dims_rope=(16, 56, 56)`, `in_channels=out_channels=64`, `patch_size=1`,
  zero biases anywhere, shared single `modulation.1` `[16384, 4096]` across all
  32 blocks, `tanh(gate)` gated residual, scale-only LayerNorm AdaLN, prefix KV
  cache via `causal_condition=True`).
- **Text Encoder (`Qwen3VLForConditionalGeneration`, 8.767B params, 36L):**
  Embeddings MUST be extracted from the last decoder layer BEFORE
  `text_model.norm` (pre-final-RMSNorm), using the raw T2I template with the
  leading system tokens dropped.
- **VAE (`AutoencoderKLQwenImage21`, 0.338B params):**
  64-channel latent, 16x spatial compression, 4-channel RGBA output (`decoder_base_dim=144`,
  `dim_mult=(1, 2, 4, 8, 8)`, `is_residual=True`, channel-first per-pixel RMSNorm,
  `DupUp3D` shortcut upsampling, single-head `dim=1152` mid-block attention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.compact import (
    CODEC_BF16_EXP_PAIR_HUFF_V2,
    CODEC_RAW,
    CompactMode,
    resolve_tensor_codec,
)
from diffusion_alloys.components.rotated_w8a8 import (
    DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    should_keep_bf16_for_outliers,
    should_keep_bf16_sensitive,
)

QWEN21_NUM_LAYERS: int = 32
QWEN21_HIDDEN_SIZE: int = 4096
QWEN21_FFN_SIZE: int = 12288
QWEN21_NUM_HEADS: int = 32
QWEN21_HEAD_DIM: int = 128
QWEN21_LATENT_CHANNELS: int = 64
QWEN21_VAE_SCALE_FACTOR: int = 16
QWEN21_VAE_OUT_CHANNELS: int = 4
QWEN21_AXES_DIMS_ROPE: tuple[int, int, int] = (16, 56, 56)
QWEN21_ROPE_THETA: float = 10000.0
QWEN21_NORM_EPS: float = 1e-6

# Native 8-step Turbo schedule from Qwen/Qwen-Image-2.1-Turbo/model_index.json (CFG=1.0).
QWEN21_TURBO_SAMPLE_SIGMAS: tuple[float, ...] = (
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
)

QWEN21_SYS_PROMPT: str = "Comprehend and analyze the provided prompt."
QWEN21_PROMPT_TEMPLATE_T2I: str = (
    f"<|im_start|>system\n{QWEN21_SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# 9 global DiT tensors always kept in lossless BF16 (BF16-ExpPairHuff-v2 when compacted).
QWEN21_SENSITIVE_GLOBAL_TENSORS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("img_in.weight", (4096, 64)),
    ("txt_in.text_norm.weight", (4096,)),
    ("txt_in.in_layer.weight", (4096, 4096)),
    ("txt_in.out_layer.weight", (4096, 4096)),
    ("time_text_embed.timestep_embedder.linear_1.weight", (4096, 256)),
    ("time_text_embed.timestep_embedder.linear_2.weight", (4096, 4096)),
    ("modulation.1.weight", (16384, 4096)),
    ("norm_out.linear.weight", (4096, 4096)),
    ("proj_out.weight", (64, 4096)),
)


@dataclass(frozen=True, slots=True)
class PlannedDitTensor:
    """Single logical exported DiT tensor in a Qwen-Image-2.1 export plan."""

    export_name: str
    source_keys: tuple[str, ...]
    shape: tuple[int, ...]
    precision: str  # "bf16" | "w8a8_rot" | "w8a8_two_rot" | "w8a8_g128"
    codec: str
    reason: str
    outlier_rms_ratio: float | None = None

    @property
    def num_params(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True, slots=True)
class QwenImage21ExportPlan:
    """Complete deterministic export plan for Qwen-Image-2.1 / 2.1-Turbo DiT."""

    arm: str
    compact_mode: CompactMode
    tensors: tuple[PlannedDitTensor, ...]
    outlier_promoted_sites: tuple[str, ...]
    total_params: int
    quantized_params: int
    bf16_params: int
    estimated_dit_bytes: int


def build_qwen21_inv_freq(
    axes_dims: tuple[int, int, int] = QWEN21_AXES_DIMS_ROPE,
    theta: float = QWEN21_ROPE_THETA,
) -> NDArray[np.float32]:
    """Build per-pair inverse frequencies ``[sum(axes_dims)//2]`` for 3-axis RoPE.

    Matches ``QwenImage21Rope.rope_params`` and ``grain``'s
    ``dit_qk_norm_rope_nd_bf16`` buffer(5) ``inv_freq`` layout bit-for-bit.
    """
    parts: list[NDArray[np.float64]] = []
    for dim in axes_dims:
        if dim <= 0 or (dim % 2) != 0:
            raise ValueError(f"Each RoPE axis dim must be a positive even int, got {axes_dims}")
        idx = np.arange(0, dim, 2, dtype=np.float64)
        parts.append(1.0 / np.power(float(theta), idx / float(dim)))
    return np.concatenate(parts, axis=0).astype(np.float32)


def build_qwen21_3d_pos_ids(
    prefix_len: int,
    height_lat: int,
    width_lat: int,
    *,
    cached_decode_only: bool = False,
) -> NDArray[np.int32]:
    """Build exact ``int32`` ``[S, 3]`` ``(frame, height, width)`` coordinates for T2I.

    Matches ``QwenImage21Rope.forward`` bit-for-bit:
    - Text tokens ``0..prefix_len-1`` share ``(p, p, p)``.
    - Target image tokens freeze ``frame = prefix_len`` and center spatial coordinates
      at zero: ``h in [-(H - H//2), H//2)``, ``w in [-(W - W//2), W//2)``.
    - When ``cached_decode_only=True`` (steps 1..7 with prefix KV cache), returns
      only the ``height_lat * width_lat`` target-image rows.
    """
    if prefix_len < 0 or height_lat <= 0 or width_lat <= 0:
        raise ValueError(
            f"Invalid shapes: prefix_len={prefix_len}, height_lat={height_lat}, width_lat={width_lat}"
        )
    num_img = height_lat * width_lat
    h_coords = np.arange(-(height_lat - height_lat // 2), height_lat // 2, dtype=np.int32)
    w_coords = np.arange(-(width_lat - width_lat // 2), width_lat // 2, dtype=np.int32)
    hh, ww = np.meshgrid(h_coords, w_coords, indexing="ij")
    img_pos = np.stack(
        [
            np.full((num_img,), prefix_len, dtype=np.int32),
            hh.reshape(-1),
            ww.reshape(-1),
        ],
        axis=-1,
    )
    if cached_decode_only or prefix_len == 0:
        return img_pos

    t_idx = np.arange(prefix_len, dtype=np.int32)
    txt_pos = np.stack([t_idx, t_idx, t_idx], axis=-1)
    return np.concatenate([txt_pos, img_pos], axis=0)


def plan_qwen_image_21_dit_weights(
    arm: str = "w8a8_rot",
    *,
    compact_mode: CompactMode | str = CompactMode.AUTO,
    act_rms_by_site: Mapping[str, NDArray[np.floating]] | None = None,
    outlier_rms_ratio_threshold: float = DEFAULT_EXTREME_OUTLIER_RMS_RATIO,
    num_layers: int = QWEN21_NUM_LAYERS,
) -> QwenImage21ExportPlan:
    """Build the complete fused DiT export plan for ``Qwen-Image-2.1(-Turbo)``.

    Enforces:
    1. All 9 global DiT tensors + per-block Q/K RMSNorm weights stay lossless BF16
       (compressed with ``BF16-ExpPairHuff-v2`` when ``compact_mode != off``).
    2. Fused QKV ``[12288, 4096]`` and fused GateUp ``[24576, 4096]`` projections
       share one activation transform per block site.
    3. Automatic extreme-outlier guard: any trunk linear whose calibrated
       ``act_rms`` exhibits ``max / median > outlier_rms_ratio_threshold``
       (default ``100.0``) is automatically promoted to lossless BF16.
    4. INT8 payloads are never entropy-coded (``CODEC_RAW``).
    """
    valid_arms = ("bf16", "w8a8_rot", "w8a8_two_rot", "w8a8_g128")
    if arm not in valid_arms:
        raise ValueError(f"Unsupported Qwen-Image-2.1 arm {arm!r}; expected one of {valid_arms}")
    cm = CompactMode(compact_mode) if not isinstance(compact_mode, CompactMode) else compact_mode
    bf16_choice = resolve_tensor_codec("dit_weight", "bf16", cm)

    planned: list[PlannedDitTensor] = []
    promoted: list[str] = []

    # 1. Global sensitive tensors (always BF16)
    for key, shape in QWEN21_SENSITIVE_GLOBAL_TENSORS:
        assert should_keep_bf16_sensitive(key, in_features=shape[-1])
        is_2d = len(shape) == 2
        codec = bf16_choice.codec if is_2d else CODEC_RAW
        planned.append(
            PlannedDitTensor(
                export_name=key,
                source_keys=(key,),
                shape=shape,
                precision="bf16",
                codec=codec,
                reason="sensitive_global",
            )
        )

    # 2. 32 single-stream blocks
    for b in range(num_layers):
        prefix = f"transformer_blocks.{b}"
        # Q/K per-head RMSNorm weights (128 floats, always BF16/FP32 raw)
        for nk in ("attn.norm_q.weight", "attn.norm_k.weight"):
            planned.append(
                PlannedDitTensor(
                    export_name=f"{prefix}.{nk}",
                    source_keys=(f"{prefix}.{nk}",),
                    shape=(QWEN21_HEAD_DIM,),
                    precision="bf16",
                    codec=CODEC_RAW,
                    reason="norm_weight",
                )
            )

        block_linears = (
            (
                f"b{b}.qkv",
                f"{prefix}.attn.qkv.weight",
                (
                    f"{prefix}.attn.to_q.weight",
                    f"{prefix}.attn.to_k.weight",
                    f"{prefix}.attn.to_v.weight",
                ),
                (3 * QWEN21_HIDDEN_SIZE, QWEN21_HIDDEN_SIZE),
            ),
            (
                f"b{b}.out",
                f"{prefix}.attn.out.weight",
                (f"{prefix}.attn.to_out.0.weight",),
                (QWEN21_HIDDEN_SIZE, QWEN21_HIDDEN_SIZE),
            ),
            (
                f"b{b}.gate_up",
                f"{prefix}.img_mlp.gate_up.weight",
                (
                    f"{prefix}.img_mlp.gate_layer.weight",
                    f"{prefix}.img_mlp.proj.weight",
                ),
                (2 * QWEN21_FFN_SIZE, QWEN21_HIDDEN_SIZE),
            ),
            (
                f"b{b}.down",
                f"{prefix}.img_mlp.out.weight",
                (f"{prefix}.img_mlp.out.weight",),
                (QWEN21_HIDDEN_SIZE, QWEN21_FFN_SIZE),
            ),
        )

        for site_id, export_name, src_keys, shape in block_linears:
            if arm == "bf16":
                planned.append(
                    PlannedDitTensor(
                        export_name=export_name,
                        source_keys=src_keys,
                        shape=shape,
                        precision="bf16",
                        codec=bf16_choice.codec,
                        reason="bf16_arm",
                    )
                )
                continue

            rms_ratio: float | None = None
            keep_bf16 = False
            if act_rms_by_site is not None and site_id in act_rms_by_site:
                keep_bf16, rms_ratio = should_keep_bf16_for_outliers(
                    act_rms_by_site[site_id],
                    rms_ratio_threshold=outlier_rms_ratio_threshold,
                )

            if keep_bf16:
                promoted.append(site_id)
                planned.append(
                    PlannedDitTensor(
                        export_name=export_name,
                        source_keys=src_keys,
                        shape=shape,
                        precision="bf16",
                        codec=bf16_choice.codec,
                        reason="extreme_activation_outlier",
                        outlier_rms_ratio=round(rms_ratio, 3) if rms_ratio is not None else None,
                    )
                )
            else:
                planned.append(
                    PlannedDitTensor(
                        export_name=export_name,
                        source_keys=src_keys,
                        shape=shape,
                        precision=arm,
                        codec=CODEC_RAW,
                        reason="quantized_trunk",
                        outlier_rms_ratio=round(rms_ratio, 3) if rms_ratio is not None else None,
                    )
                )

    total_params = sum(t.num_params for t in planned)
    bf16_params = sum(t.num_params for t in planned if t.precision == "bf16")
    quantized_params = total_params - bf16_params

    # Conservative size estimate using empirical 11.1 bpw for BF16-ExpPairHuff-v2
    est_bytes = 0
    for t in planned:
        if t.precision == "bf16":
            bpw = 11.1 if t.codec == CODEC_BF16_EXP_PAIR_HUFF_V2 else 16.0
            est_bytes += int(round(t.num_params * bpw / 8.0))
        elif t.precision == "w8a8_g128":
            est_bytes += t.num_params + (t.num_params // 128) * 2
        else:
            # Per-row int8 + fp32 row scale + optional fp32 inv_smooth
            est_bytes += t.num_params + t.shape[0] * 4 + t.shape[-1] * 4

    return QwenImage21ExportPlan(
        arm=arm,
        compact_mode=cm,
        tensors=tuple(planned),
        outlier_promoted_sites=tuple(promoted),
        total_params=total_params,
        quantized_params=quantized_params,
        bf16_params=bf16_params,
        estimated_dit_bytes=est_bytes,
    )


def build_prepared_artifacts(*args, **kwargs):
    """Forward to the Contract-v4 ``smelt`` exporter hook (keeps offline imports light)."""
    from diffusion_alloys.recipes.qwen_image_21_exporter import (
        build_prepared_artifacts as _impl,
    )

    return _impl(*args, **kwargs)


__all__ = [
    "PlannedDitTensor",
    "QWEN21_AXES_DIMS_ROPE",
    "QWEN21_FFN_SIZE",
    "QWEN21_HEAD_DIM",
    "QWEN21_HIDDEN_SIZE",
    "QWEN21_LATENT_CHANNELS",
    "QWEN21_NORM_EPS",
    "QWEN21_NUM_HEADS",
    "QWEN21_NUM_LAYERS",
    "QWEN21_PROMPT_TEMPLATE_T2I",
    "QWEN21_ROPE_THETA",
    "QWEN21_SENSITIVE_GLOBAL_TENSORS",
    "QWEN21_SYS_PROMPT",
    "QWEN21_TURBO_SAMPLE_SIGMAS",
    "QWEN21_VAE_OUT_CHANNELS",
    "QWEN21_VAE_SCALE_FACTOR",
    "QwenImage21ExportPlan",
    "build_prepared_artifacts",
    "build_qwen21_3d_pos_ids",
    "build_qwen21_inv_freq",
    "plan_qwen_image_21_dit_weights",
]
