"""``AutoencoderKLQwenImage21`` (64ch, 16x spatial, RGBA) VAE reference, packer & Metal 4 recorder.

Pure Python/NumPy implementation (zero ``torch``, ``diffusers``, ``transformers``,
or ``alloys`` imports) matching ``AutoencoderKLQwenImage21`` bit-for-bit for
single-frame image decoding (``T=1, first_chunk=True``):

- **Decoder topology (default production config):**
  ``decoder_base_dim=144``, ``dim_mult=(1, 2, 4, 8, 8)``, ``z_dim=64``,
  ``out_channels=4`` (RGBA), ``num_res_blocks=2`` (3 resnets per up-block),
  ``is_residual=True``, ``temperal_upsample=(True, True, True, False)``.
  Channel ladder: ``dims = [1152, 1152, 1152, 576, 288, 144]``.
- **Metal 4 kernel mapping (``grain/kernels/vae/vae_2d.metal`` + ``gemm_bf16.metal``):**
  - ``vae_rmsnorm_silu_2d_bf16``: channel-first per-pixel RMSNorm + optional SiLU
    (``F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma[c]``).
  - ``vae_im2col_2d_bf16`` + ``gemm_bf16_out_128x64``: every 2D convolution
    (``post_quant_conv``, ``conv_in``, resnet ``conv1``/``conv2``/``conv_shortcut``,
    upsampler ``3x3``, ``conv_out``) uses 128-byte aligned ``[C_out, K_aligned]``
    BF16 weights (losslessly compacted with ``BF16-ExpPairHuff-v2`` in ``auto``/``max``).
  - ``vae_upsample2x_2d_bf16``: exact ``nearest-exact`` 2x spatial upsampling.
  - ``vae_dup_up2x_2d_bf16``: single-frame ``DupUp3D`` residual shortcut
    (``factor_t=2`` on up-blocks 0..2, ``factor_t=1`` on up-block 3, ``add_to_dst=1``).
  - ``vae_rgb8_pack_clamped_u8``: ``C=4`` RGBA8 packing with ``scale=127.5, bias=127.5``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.compact import (
    CODEC_RAW,
    CompactMode,
    resolve_tensor_codec,
)
from diffusion_alloys.components.safetensors_io import f32_to_bf16_bytes

if TYPE_CHECKING:
    from smelt.preparation.programs import ProgramRecorder

# Exact 64-channel latent normalization constants from Qwen/Qwen-Image-2.1-Turbo/vae/config.json.
QWEN21_VAE_LATENTS_MEAN: tuple[float, ...] = (
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
)

QWEN21_VAE_LATENTS_STD: tuple[float, ...] = (
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
)

# 128-byte Metal 4 stride alignment for BF16 rows = 64 BF16 elements.
BF16_ROW_ALIGN_ELEMS: int = 64


def align_up_elems(n: int, align: int = BF16_ROW_ALIGN_ELEMS) -> int:
    """Round element count up to an exact multiple of ``align`` (default 64 BF16 = 128 B)."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    return ((n + align - 1) // align) * align


@dataclass(frozen=True, slots=True)
class Qwen21VaeConfig:
    """Geometry for ``AutoencoderKLQwenImage21`` encoder + decoder."""

    decoder_base_dim: int = 144
    encoder_base_dim: int = 96
    z_dim: int = 64
    in_channels: int = 4
    out_channels: int = 4
    dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8)
    num_res_blocks: int = 2
    temperal_upsample: tuple[bool, ...] = (True, True, True, False)
    temperal_downsample: tuple[bool, ...] | None = None
    is_residual: bool = True
    scale_factor_spatial: int = 16
    rms_eps: float = 1e-12

    def __post_init__(self) -> None:
        if (
            self.decoder_base_dim <= 0
            or self.encoder_base_dim <= 0
            or self.z_dim <= 0
            or self.in_channels not in (3, 4)
            or self.out_channels not in (3, 4)
        ):
            raise ValueError(f"Invalid Qwen21VaeConfig dims: {self}")
        if len(self.dim_mult) < 2:
            raise ValueError("dim_mult must have at least 2 entries")
        expected_ups = len(self.dim_mult) - 1
        if len(self.temperal_upsample) != expected_ups:
            raise ValueError(
                f"temperal_upsample length ({len(self.temperal_upsample)}) must equal "
                f"len(dim_mult) - 1 ({expected_ups})"
            )
        td = (
            tuple(reversed(self.temperal_upsample))
            if self.temperal_downsample is None
            else tuple(self.temperal_downsample)
        )
        if len(td) != expected_ups:
            raise ValueError(
                f"temperal_downsample length ({len(td)}) must equal "
                f"len(dim_mult) - 1 ({expected_ups})"
            )
        object.__setattr__(self, "temperal_downsample", td)
        if self.scale_factor_spatial != (1 << expected_ups):
            raise ValueError(
                f"scale_factor_spatial ({self.scale_factor_spatial}) must equal "
                f"2^(len(dim_mult)-1) ({1 << expected_ups})"
            )

    @property
    def decoder_dims(self) -> tuple[int, ...]:
        """Exact channel ladder ``[dims[0], ..., dims[-1]]`` matching ``QwenImage21Decoder3d``."""
        return tuple(self.decoder_base_dim * u for u in (self.dim_mult[-1], *reversed(self.dim_mult)))

    @property
    def encoder_dims(self) -> tuple[int, ...]:
        """Exact channel ladder ``[dims[0], ..., dims[-1]]`` matching ``QwenImage21Encoder3d``."""
        return tuple(self.encoder_base_dim * u for u in (1, *self.dim_mult))


@dataclass(frozen=True, slots=True)
class PlannedVaeTensor:
    """Single planned VAE decoder tensor (always lossless BF16 or FP32 norm/bias)."""

    key: str
    kind: str  # "conv2d" | "norm_gamma" | "bias"
    source_shape: tuple[int, ...]
    packed_shape: tuple[int, ...]
    dtype: str  # "bf16" | "fp32"
    codec: str

    @property
    def packed_bytes(self) -> int:
        numel = 1
        for d in self.packed_shape:
            numel *= d
        return numel * (2 if self.dtype == "bf16" else 4)


@dataclass(frozen=True, slots=True)
class Qwen21VaeDecoderPlan:
    """Complete deterministic plan for ``AutoencoderKLQwenImage21`` decoder tensors."""

    config: Qwen21VaeConfig
    compact_mode: CompactMode
    tensors: tuple[PlannedVaeTensor, ...]
    conv_count: int
    total_raw_bytes: int


def plan_qwen21_vae_decoder_weights(
    cfg: Qwen21VaeConfig | None = None,
    *,
    compact_mode: CompactMode | str = CompactMode.AUTO,
) -> Qwen21VaeDecoderPlan:
    """Enumerate every decoder tensor in ``AutoencoderKLQwenImage21`` in exact execution order."""
    c = cfg or Qwen21VaeConfig()
    cm = CompactMode(compact_mode) if not isinstance(compact_mode, CompactMode) else compact_mode
    bf16_choice = resolve_tensor_codec("vae", "bf16", cm)
    dims = c.decoder_dims

    tensors: list[PlannedVaeTensor] = []
    conv_count = 0

    def _add_conv(prefix: str, c_out: int, c_in: int, kh: int, kw: int) -> None:
        nonlocal conv_count
        conv_count += 1
        k_flat = c_in * kh * kw
        k_aligned = align_up_elems(k_flat, BF16_ROW_ALIGN_ELEMS)
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.weight",
                kind="conv2d",
                source_shape=(c_out, c_in, kh, kw),
                packed_shape=(c_out, k_aligned),
                dtype="bf16",
                codec=bf16_choice.codec,
            )
        )
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.bias",
                kind="bias",
                source_shape=(c_out,),
                packed_shape=(c_out,),
                dtype="fp32",
                codec=CODEC_RAW,
            )
        )

    def _add_norm(prefix: str, channels: int) -> None:
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.gamma",
                kind="norm_gamma",
                source_shape=(channels,),
                packed_shape=(channels,),
                dtype="fp32",
                codec=CODEC_RAW,
            )
        )

    def _add_resblock(prefix: str, in_dim: int, out_dim: int) -> None:
        _add_norm(f"{prefix}.norm1", in_dim)
        _add_conv(f"{prefix}.conv1", out_dim, in_dim, 3, 3)
        _add_norm(f"{prefix}.norm2", out_dim)
        _add_conv(f"{prefix}.conv2", out_dim, out_dim, 3, 3)
        if in_dim != out_dim:
            _add_conv(f"{prefix}.conv_shortcut", out_dim, in_dim, 1, 1)

    # 1. post_quant_conv + decoder.conv_in
    _add_conv("post_quant_conv", c.z_dim, c.z_dim, 1, 1)
    _add_conv("decoder.conv_in", dims[0], c.z_dim, 3, 3)

    # 2. decoder.mid_block (resnets[0], attentions[0], resnets[1])
    _add_resblock("decoder.mid_block.resnets.0", dims[0], dims[0])
    _add_norm("decoder.mid_block.attentions.0.norm", dims[0])
    _add_conv("decoder.mid_block.attentions.0.to_qkv", 3 * dims[0], dims[0], 1, 1)
    _add_conv("decoder.mid_block.attentions.0.proj", dims[0], dims[0], 1, 1)
    _add_resblock("decoder.mid_block.resnets.1", dims[0], dims[0])

    # 3. decoder.up_blocks (len(dim_mult) blocks, 3 resnets each + optional 2x upsampler)
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        cur_in = in_dim
        for r in range(c.num_res_blocks + 1):
            _add_resblock(f"decoder.up_blocks.{i}.resnets.{r}", cur_in, out_dim)
            cur_in = out_dim
        up_flag = i != len(c.dim_mult) - 1
        if up_flag:
            _add_conv(f"decoder.up_blocks.{i}.upsampler.resample.1", out_dim, out_dim, 3, 3)

    # 4. decoder.norm_out + decoder.conv_out
    _add_norm("decoder.norm_out", dims[-1])
    _add_conv("decoder.conv_out", c.out_channels, dims[-1], 3, 3)

    total_raw = sum(t.packed_bytes for t in tensors)
    return Qwen21VaeDecoderPlan(
        config=c,
        compact_mode=cm,
        tensors=tuple(tensors),
        conv_count=conv_count,
        total_raw_bytes=total_raw,
    )


def plan_qwen21_vae_encoder_weights(
    cfg: Qwen21VaeConfig | None = None,
    *,
    compact_mode: CompactMode | str = CompactMode.AUTO,
) -> Qwen21VaeDecoderPlan:
    """Enumerate every encoder + ``quant_conv`` tensor in ``AutoencoderKLQwenImage21`` (single-frame T=1)."""
    c = cfg or Qwen21VaeConfig()
    cm = CompactMode(compact_mode) if not isinstance(compact_mode, CompactMode) else compact_mode
    bf16_choice = resolve_tensor_codec("vae", "bf16", cm)
    dims = c.encoder_dims

    tensors: list[PlannedVaeTensor] = []
    conv_count = 0

    def _add_conv(prefix: str, c_out: int, c_in: int, kh: int, kw: int) -> None:
        nonlocal conv_count
        conv_count += 1
        k_flat = c_in * kh * kw
        k_aligned = align_up_elems(k_flat, BF16_ROW_ALIGN_ELEMS)
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.weight",
                kind="conv2d",
                source_shape=(c_out, c_in, kh, kw),
                packed_shape=(c_out, k_aligned),
                dtype="bf16",
                codec=bf16_choice.codec,
            )
        )
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.bias",
                kind="bias",
                source_shape=(c_out,),
                packed_shape=(c_out,),
                dtype="fp32",
                codec=CODEC_RAW,
            )
        )

    def _add_norm(prefix: str, channels: int) -> None:
        tensors.append(
            PlannedVaeTensor(
                key=f"{prefix}.gamma",
                kind="norm_gamma",
                source_shape=(channels,),
                packed_shape=(channels,),
                dtype="fp32",
                codec=CODEC_RAW,
            )
        )

    def _add_resblock(prefix: str, in_dim: int, out_dim: int) -> None:
        _add_norm(f"{prefix}.norm1", in_dim)
        _add_conv(f"{prefix}.conv1", out_dim, in_dim, 3, 3)
        _add_norm(f"{prefix}.norm2", out_dim)
        _add_conv(f"{prefix}.conv2", out_dim, out_dim, 3, 3)
        if in_dim != out_dim:
            _add_conv(f"{prefix}.conv_shortcut", out_dim, in_dim, 1, 1)

    # 1. encoder.conv_in
    _add_conv("encoder.conv_in", dims[0], c.in_channels, 3, 3)

    # 2. encoder.down_blocks (len(dim_mult) blocks, num_res_blocks resnets each + optional stride-2 downsampler)
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        cur_in = in_dim
        for r in range(c.num_res_blocks):
            _add_resblock(f"encoder.down_blocks.{i}.resnets.{r}", cur_in, out_dim)
            cur_in = out_dim
        down_flag = i != len(c.dim_mult) - 1
        if down_flag:
            _add_conv(f"encoder.down_blocks.{i}.downsampler.resample.1", out_dim, out_dim, 3, 3)

    # 3. encoder.mid_block
    _add_resblock("encoder.mid_block.resnets.0", dims[-1], dims[-1])
    _add_norm("encoder.mid_block.attentions.0.norm", dims[-1])
    _add_conv("encoder.mid_block.attentions.0.to_qkv", 3 * dims[-1], dims[-1], 1, 1)
    _add_conv("encoder.mid_block.attentions.0.proj", dims[-1], dims[-1], 1, 1)
    _add_resblock("encoder.mid_block.resnets.1", dims[-1], dims[-1])

    # 4. encoder.norm_out + encoder.conv_out + quant_conv
    _add_norm("encoder.norm_out", dims[-1])
    _add_conv("encoder.conv_out", 2 * c.z_dim, dims[-1], 3, 3)
    _add_conv("quant_conv", 2 * c.z_dim, 2 * c.z_dim, 1, 1)

    total_raw = sum(t.packed_bytes for t in tensors)
    return Qwen21VaeDecoderPlan(
        config=c,
        compact_mode=cm,
        tensors=tuple(tensors),
        conv_count=conv_count,
        total_raw_bytes=total_raw,
    )


def pack_conv2d_weight_for_im2col_bf16(weight_oihw: NDArray[np.floating]) -> bytes:
    """Pack a ``[C_out, C_in, kH, kW]`` conv weight into 128 B-aligned ``[C_out, K_aligned]`` BF16.

    Matches ``grain``'s ``vae_im2col_2d_bf16`` column layout
    ``col = (c * kH + kh) * kW + kw`` zero-padded to ``align_up(C_in * kH * kW, 64)``
    so ``gemm_bf16_out_128x64`` runs directly at peak Apple10 BF16 NAX throughput.
    """
    arr = np.asarray(weight_oihw, dtype=np.float32)
    if arr.ndim == 5 and arr.shape[2] == 1:
        arr = arr[:, :, 0, :, :]
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D [C_out, C_in, kH, kW] conv weight, got shape {arr.shape}")
    c_out, c_in, kh, kw = arr.shape
    k_flat = c_in * kh * kw
    k_aligned = align_up_elems(k_flat, BF16_ROW_ALIGN_ELEMS)
    mat = np.zeros((c_out, k_aligned), dtype=np.float32)
    mat[:, :k_flat] = arr.reshape(c_out, k_flat)
    return f32_to_bf16_bytes(mat)


# ---------------------------------------------------------------------------
# Pure-NumPy exact FP64 reference ops matching grain MSL 4.1 VAE kernels
# ---------------------------------------------------------------------------


def vae_unpack_latents_fp64(
    latents_nchw: NDArray[np.floating],
    *,
    latents_mean: tuple[float, ...] | NDArray[np.floating] = QWEN21_VAE_LATENTS_MEAN,
    latents_std: tuple[float, ...] | NDArray[np.floating] = QWEN21_VAE_LATENTS_STD,
) -> NDArray[np.float64]:
    """Unpack normalized DiT latents ``[B, C, H, W]`` via ``z * std + mean``."""
    z = np.asarray(latents_nchw, dtype=np.float64)
    if z.ndim != 4:
        raise ValueError(f"Expected 4D NCHW latents, got shape {z.shape}")
    c = z.shape[1]
    mean = np.asarray(latents_mean, dtype=np.float64).reshape(1, c, 1, 1)
    std = np.asarray(latents_std, dtype=np.float64).reshape(1, c, 1, 1)
    return z * std + mean


def vae_rmsnorm_2d_fp64(
    x_nchw: NDArray[np.floating],
    gamma: NDArray[np.floating],
    *,
    apply_silu: bool = False,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """Exact channel-first per-pixel RMSNorm (+ optional SiLU) matching ``vae_rmsnorm_silu_2d_bf16``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64).reshape(1, -1, 1, 1)
    c = x.shape[1]
    l2 = np.maximum(np.sqrt(np.sum(x * x, axis=1, keepdims=True)), eps)
    y = (x / l2) * np.sqrt(float(c)) * g
    if apply_silu:
        y = y / (1.0 + np.exp(-y))
    return y


def vae_upsample2x_2d_fp64(x_nchw: NDArray[np.floating]) -> NDArray[np.float64]:
    """Exact 2x nearest-neighbor spatial upsample matching ``vae_upsample2x_2d_bf16``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)


def vae_dup_up2x_2d_fp64(
    x_nchw: NDArray[np.floating],
    *,
    out_channels: int,
    factor_t: int,
) -> NDArray[np.float64]:
    """Exact single-frame (``T=1, first_chunk=True``) ``DupUp3D`` matching ``vae_dup_up2x_2d_bf16``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    b, c_in, h_in, w_in = x.shape
    total_factor = factor_t * 4
    if (out_channels * total_factor) % c_in != 0:
        raise ValueError(
            f"out_channels ({out_channels}) * factor_t*4 ({total_factor}) must be divisible by c_in ({c_in})"
        )
    repeats = (out_channels * total_factor) // c_in
    # Exact same indexing formula as grain's `vae_dup_up2x_2d_bf16`:
    # k = (((c_out * factor_t + (factor_t - 1)) * 2 + (oh & 1)) * 2 + (ow & 1))
    # src_c = k // repeats
    out = np.empty((b, out_channels, h_in * 2, w_in * 2), dtype=np.float64)
    t_slice = factor_t - 1
    for c_out in range(out_channels):
        for sh in range(2):
            for sw in range(2):
                k = (((c_out * factor_t + t_slice) * 2 + sh) * 2 + sw)
                src_c = k // repeats
                out[:, c_out, sh::2, sw::2] = x[:, src_c, :, :]
    return out


def vae_im2col_conv2d_fp64(
    x_nchw: NDArray[np.floating],
    weight_oihw: NDArray[np.floating],
    bias: NDArray[np.floating] | None = None,
    *,
    pad: int = 1,
) -> NDArray[np.float64]:
    """Exact 2D conv via ``im2col + GEMM`` matching ``vae_im2col_2d_bf16`` + ``gemm_bf16_out_128x64``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    w = np.asarray(weight_oihw, dtype=np.float64)
    if w.ndim == 5 and w.shape[2] == 1:
        w = w[:, :, 0, :, :]
    b, c_in, h_in, w_in = x.shape
    c_out, c_in_w, kh, kw = w.shape
    if c_in != c_in_w:
        raise ValueError(f"Channel mismatch: x has {c_in}, weight expects {c_in_w}")
    h_out = h_in + 2 * pad - kh + 1
    w_out = w_in + 2 * pad - kw + 1

    if pad > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    else:
        x_pad = x

    # Build im2col matrix [B * H_out * W_out, C_in * kH * kW]
    cols = np.empty((b, h_out, w_out, c_in, kh, kw), dtype=np.float64)
    for ih in range(kh):
        for iw in range(kw):
            cols[:, :, :, :, ih, iw] = np.transpose(
                x_pad[:, :, ih : ih + h_out, iw : iw + w_out], (0, 2, 3, 1)
            )
    col_mat = cols.reshape(b * h_out * w_out, c_in * kh * kw)
    w_mat = w.reshape(c_out, c_in * kh * kw)
    y_mat = col_mat @ w_mat.T  # [B*H*W, C_out]
    if bias is not None:
        y_mat = y_mat + np.asarray(bias, dtype=np.float64)[np.newaxis, :]
    y = y_mat.reshape(b, h_out, w_out, c_out)
    return np.transpose(y, (0, 3, 1, 2))


def vae_mid_attention_fp64(
    x_nchw: NDArray[np.floating],
    norm_gamma: NDArray[np.floating],
    qkv_weight: NDArray[np.floating],
    qkv_bias: NDArray[np.floating] | None,
    proj_weight: NDArray[np.floating],
    proj_bias: NDArray[np.floating] | None,
    *,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """Exact single-head mid-block spatial self-attention (``QwenImage21AttentionBlock``)."""
    identity = np.asarray(x_nchw, dtype=np.float64)
    b, c, h, w = identity.shape
    hw = h * w
    xn = vae_rmsnorm_2d_fp64(identity, norm_gamma, apply_silu=False, eps=eps)
    qkv = vae_im2col_conv2d_fp64(xn, qkv_weight, qkv_bias, pad=0)  # [B, 3C, H, W]
    qkv_seq = qkv.reshape(b, 3 * c, hw).transpose(0, 2, 1)  # [B, HW, 3C]
    q, k, v = np.split(qkv_seq, 3, axis=-1)  # each [B, HW, C]

    scale = 1.0 / np.sqrt(float(c))
    logits = np.matmul(q, np.swapaxes(k, -1, -2)) * scale  # [B, HW, HW]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn = np.matmul(probs, v)  # [B, HW, C]

    attn_nchw = attn.transpose(0, 2, 1).reshape(b, c, h, w)
    out = vae_im2col_conv2d_fp64(attn_nchw, proj_weight, proj_bias, pad=0)
    return out + identity


def vae_pack_rgba8_u8(x_nchw: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Clamp ``[-1, 1]`` NCHW ``[B, C, H, W]`` -> packed NHWC ``[B, H, W, C]`` ``uint8``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    if x.ndim != 4 or x.shape[1] not in (3, 4):
        raise ValueError(f"Expected [B, 3|4, H, W], got shape {x.shape}")
    nhwc = np.transpose(x, (0, 2, 3, 1))
    scaled = np.clip(nhwc * 127.5 + 127.5, 0.0, 255.0)
    return np.rint(scaled).astype(np.uint8)


def vae_decoder_forward_fp64(
    latents_nchw: NDArray[np.floating],
    weights: Mapping[str, NDArray[np.floating]],
    cfg: Qwen21VaeConfig | None = None,
    *,
    unpack_stats: bool = True,
    latents_mean: tuple[float, ...] | NDArray[np.floating] | None = None,
    latents_std: tuple[float, ...] | NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Run exact end-to-end ``AutoencoderKLQwenImage21`` single-frame decode in FP64.

    Returns ``(decoded_nchw_f64_clamped, packed_nhwc_u8)``.
    """
    c = cfg or Qwen21VaeConfig()
    dims = c.decoder_dims

    z = np.asarray(latents_nchw, dtype=np.float64)
    if unpack_stats:
        mean_v = latents_mean if latents_mean is not None else QWEN21_VAE_LATENTS_MEAN[: c.z_dim]
        std_v = latents_std if latents_std is not None else QWEN21_VAE_LATENTS_STD[: c.z_dim]
        z = vae_unpack_latents_fp64(z, latents_mean=mean_v, latents_std=std_v)

    def _run_resblock(x_in: NDArray[np.float64], prefix: str, in_d: int, out_d: int) -> NDArray[np.float64]:
        if in_d != out_d:
            h = vae_im2col_conv2d_fp64(
                x_in,
                weights[f"{prefix}.conv_shortcut.weight"],
                weights.get(f"{prefix}.conv_shortcut.bias"),
                pad=0,
            )
        else:
            h = x_in
        y = vae_rmsnorm_2d_fp64(x_in, weights[f"{prefix}.norm1.gamma"], apply_silu=True, eps=c.rms_eps)
        y = vae_im2col_conv2d_fp64(y, weights[f"{prefix}.conv1.weight"], weights.get(f"{prefix}.conv1.bias"), pad=1)
        y = vae_rmsnorm_2d_fp64(y, weights[f"{prefix}.norm2.gamma"], apply_silu=True, eps=c.rms_eps)
        y = vae_im2col_conv2d_fp64(y, weights[f"{prefix}.conv2.weight"], weights.get(f"{prefix}.conv2.bias"), pad=1)
        return y + h

    # post_quant_conv -> conv_in
    x = vae_im2col_conv2d_fp64(
        z, weights["post_quant_conv.weight"], weights.get("post_quant_conv.bias"), pad=0
    )
    x = vae_im2col_conv2d_fp64(
        x, weights["decoder.conv_in.weight"], weights.get("decoder.conv_in.bias"), pad=1
    )

    # mid_block
    x = _run_resblock(x, "decoder.mid_block.resnets.0", dims[0], dims[0])
    x = vae_mid_attention_fp64(
        x,
        weights["decoder.mid_block.attentions.0.norm.gamma"],
        weights["decoder.mid_block.attentions.0.to_qkv.weight"],
        weights.get("decoder.mid_block.attentions.0.to_qkv.bias"),
        weights["decoder.mid_block.attentions.0.proj.weight"],
        weights.get("decoder.mid_block.attentions.0.proj.bias"),
        eps=c.rms_eps,
    )
    x = _run_resblock(x, "decoder.mid_block.resnets.1", dims[0], dims[0])

    # up_blocks
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        x_copy = x
        cur_in = in_dim
        for r in range(c.num_res_blocks + 1):
            x = _run_resblock(x, f"decoder.up_blocks.{i}.resnets.{r}", cur_in, out_dim)
            cur_in = out_dim
        up_flag = i != len(c.dim_mult) - 1
        if up_flag:
            x = vae_upsample2x_2d_fp64(x)
            x = vae_im2col_conv2d_fp64(
                x,
                weights[f"decoder.up_blocks.{i}.upsampler.resample.1.weight"],
                weights.get(f"decoder.up_blocks.{i}.upsampler.resample.1.bias"),
                pad=1,
            )
            if c.is_residual:
                factor_t = 2 if c.temperal_upsample[i] else 1
                x = x + vae_dup_up2x_2d_fp64(x_copy, out_channels=out_dim, factor_t=factor_t)

    # norm_out -> conv_out -> clamp [-1, 1] -> RGBA8
    x = vae_rmsnorm_2d_fp64(x, weights["decoder.norm_out.gamma"], apply_silu=True, eps=c.rms_eps)
    x = vae_im2col_conv2d_fp64(
        x, weights["decoder.conv_out.weight"], weights.get("decoder.conv_out.bias"), pad=1
    )
    x = np.clip(x, -1.0, 1.0)
    return x, vae_pack_rgba8_u8(x)


def vae_pack_latents_fp64(
    latents_nchw: NDArray[np.floating],
    *,
    latents_mean: tuple[float, ...] | NDArray[np.floating] = QWEN21_VAE_LATENTS_MEAN,
    latents_std: tuple[float, ...] | NDArray[np.floating] = QWEN21_VAE_LATENTS_STD,
) -> NDArray[np.float64]:
    """Normalize raw VAE posterior mean ``[B, C, H, W]`` via ``(z - mean) / std``."""
    z = np.asarray(latents_nchw, dtype=np.float64)
    if z.ndim != 4:
        raise ValueError(f"Expected 4D NCHW latents, got shape {z.shape}")
    c = z.shape[1]
    mean = np.asarray(latents_mean, dtype=np.float64).reshape(1, c, 1, 1)
    std = np.asarray(latents_std, dtype=np.float64).reshape(1, c, 1, 1)
    return (z - mean) / std


def vae_avg_down3d_2d_fp64(
    x_nchw: NDArray[np.floating],
    *,
    out_channels: int,
    factor_t: int,
    factor_s: int,
) -> NDArray[np.float64]:
    """Exact single-frame (``T=1``) ``QwenImage21AvgDown3D`` residual downsampling shortcut.

    Matches ``F.pad(x, (0,0,0,0, factor_t-1, 0))`` + ``view`` + ``permute(0,1,3,5,7,2,4,6)``
    + ``view(B, out_channels, group_size, ...)`` + ``mean(dim=2)`` bit-for-bit.
    """
    x = np.asarray(x_nchw, dtype=np.float64)
    b, c_in, h_in, w_in = x.shape
    if (h_in % factor_s) != 0 or (w_in % factor_s) != 0:
        raise ValueError(f"H ({h_in}) and W ({w_in}) must be divisible by factor_s ({factor_s})")
    total_factor = factor_t * factor_s * factor_s
    if (c_in * total_factor) % out_channels != 0:
        raise ValueError(
            f"c_in ({c_in}) * factor ({total_factor}) must be divisible by out_channels ({out_channels})"
        )
    group_size = (c_in * total_factor) // out_channels
    h_out = h_in // factor_s
    w_out = w_in // factor_s
    out = np.zeros((b, out_channels, h_out, w_out), dtype=np.float64)
    t_real = factor_t - 1
    s2 = factor_s * factor_s
    inv_g = 1.0 / float(group_size)
    for c_out in range(out_channels):
        acc = np.zeros((b, h_out, w_out), dtype=np.float64)
        for g in range(group_size):
            k = c_out * group_size + g
            sw = k % factor_s
            sh = (k // factor_s) % factor_s
            t_idx = (k // s2) % factor_t
            if t_idx == t_real:
                src_c = k // total_factor
                acc += x[:, src_c, sh::factor_s, sw::factor_s]
        out[:, c_out, :, :] = acc * inv_g
    return out


def vae_downsample_conv2d_fp64(
    x_nchw: NDArray[np.floating],
    weight_oihw: NDArray[np.floating],
    bias: NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """Exact ``ZeroPad2d((0, 1, 0, 1))`` + ``Conv2d(3x3, stride=2)`` matching ``QwenImage21Resample``."""
    x = np.asarray(x_nchw, dtype=np.float64)
    w = np.asarray(weight_oihw, dtype=np.float64)
    if w.ndim == 5 and w.shape[2] == 1:
        w = w[:, :, 0, :, :]
    b, c_in, h_in, w_in = x.shape
    c_out, c_in_w, kh, kw = w.shape
    if c_in != c_in_w or kh != 3 or kw != 3:
        raise ValueError(f"Expected 3x3 conv with c_in={c_in}, got weight shape {w.shape}")
    if (h_in % 2) != 0 or (w_in % 2) != 0:
        raise ValueError(f"Downsample conv requires even H ({h_in}) and W ({w_in})")
    h_out = h_in // 2
    w_out = w_in // 2
    # ZeroPad2d((left=0, right=1, top=0, bottom=1))
    x_pad = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)), mode="constant")
    cols = np.empty((b, h_out, w_out, c_in, 3, 3), dtype=np.float64)
    for ih in range(3):
        for iw in range(3):
            cols[:, :, :, :, ih, iw] = np.transpose(
                x_pad[:, :, ih : ih + 2 * h_out : 2, iw : iw + 2 * w_out : 2], (0, 2, 3, 1)
            )
    col_mat = cols.reshape(b * h_out * w_out, c_in * 9)
    w_mat = w.reshape(c_out, c_in * 9)
    y_mat = col_mat @ w_mat.T
    if bias is not None:
        y_mat = y_mat + np.asarray(bias, dtype=np.float64)[np.newaxis, :]
    return np.transpose(y_mat.reshape(b, h_out, w_out, c_out), (0, 3, 1, 2))


def vae_encoder_forward_fp64(
    rgba_nchw: NDArray[np.floating],
    weights: Mapping[str, NDArray[np.floating]],
    cfg: Qwen21VaeConfig | None = None,
    *,
    normalize_stats: bool = True,
    latents_mean: tuple[float, ...] | NDArray[np.floating] | None = None,
    latents_std: tuple[float, ...] | NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """Run exact end-to-end ``AutoencoderKLQwenImage21`` single-frame encode (``argmax`` mean) in FP64.

    Takes ``[B, in_channels, H, W]`` in ``[-1, 1]`` and returns ``[B, z_dim, H//16, W//16]``
    normalized latents ``(mean - latents_mean) / latents_std`` when ``normalize_stats=True``.
    """
    c = cfg or Qwen21VaeConfig()
    dims = c.encoder_dims
    x = np.asarray(rgba_nchw, dtype=np.float64)
    if x.ndim != 4 or x.shape[1] != c.in_channels:
        raise ValueError(f"Expected [B, {c.in_channels}, H, W], got shape {x.shape}")

    def _run_resblock(x_in: NDArray[np.float64], prefix: str, in_d: int, out_d: int) -> NDArray[np.float64]:
        if in_d != out_d:
            h = vae_im2col_conv2d_fp64(
                x_in,
                weights[f"{prefix}.conv_shortcut.weight"],
                weights.get(f"{prefix}.conv_shortcut.bias"),
                pad=0,
            )
        else:
            h = x_in
        y = vae_rmsnorm_2d_fp64(x_in, weights[f"{prefix}.norm1.gamma"], apply_silu=True, eps=c.rms_eps)
        y = vae_im2col_conv2d_fp64(y, weights[f"{prefix}.conv1.weight"], weights.get(f"{prefix}.conv1.bias"), pad=1)
        y = vae_rmsnorm_2d_fp64(y, weights[f"{prefix}.norm2.gamma"], apply_silu=True, eps=c.rms_eps)
        y = vae_im2col_conv2d_fp64(y, weights[f"{prefix}.conv2.weight"], weights.get(f"{prefix}.conv2.bias"), pad=1)
        return y + h

    # 1. conv_in
    x = vae_im2col_conv2d_fp64(
        x, weights["encoder.conv_in.weight"], weights.get("encoder.conv_in.bias"), pad=1
    )

    # 2. down_blocks
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        x_copy = x
        cur_in = in_dim
        for r in range(c.num_res_blocks):
            x = _run_resblock(x, f"encoder.down_blocks.{i}.resnets.{r}", cur_in, out_dim)
            cur_in = out_dim
        down_flag = i != len(c.dim_mult) - 1
        if down_flag:
            x = vae_downsample_conv2d_fp64(
                x,
                weights[f"encoder.down_blocks.{i}.downsampler.resample.1.weight"],
                weights.get(f"encoder.down_blocks.{i}.downsampler.resample.1.bias"),
            )
        if c.is_residual:
            factor_t = 2 if (down_flag and c.temperal_downsample[i]) else 1
            factor_s = 2 if down_flag else 1
            x = x + vae_avg_down3d_2d_fp64(
                x_copy, out_channels=out_dim, factor_t=factor_t, factor_s=factor_s
            )

    # 3. mid_block
    x = _run_resblock(x, "encoder.mid_block.resnets.0", dims[-1], dims[-1])
    x = vae_mid_attention_fp64(
        x,
        weights["encoder.mid_block.attentions.0.norm.gamma"],
        weights["encoder.mid_block.attentions.0.to_qkv.weight"],
        weights.get("encoder.mid_block.attentions.0.to_qkv.bias"),
        weights["encoder.mid_block.attentions.0.proj.weight"],
        weights.get("encoder.mid_block.attentions.0.proj.bias"),
        eps=c.rms_eps,
    )
    x = _run_resblock(x, "encoder.mid_block.resnets.1", dims[-1], dims[-1])

    # 4. norm_out -> conv_out -> quant_conv -> posterior mean (first z_dim channels)
    x = vae_rmsnorm_2d_fp64(x, weights["encoder.norm_out.gamma"], apply_silu=True, eps=c.rms_eps)
    x = vae_im2col_conv2d_fp64(
        x, weights["encoder.conv_out.weight"], weights.get("encoder.conv_out.bias"), pad=1
    )
    x = vae_im2col_conv2d_fp64(
        x, weights["quant_conv.weight"], weights.get("quant_conv.bias"), pad=0
    )
    mean = x[:, : c.z_dim, :, :]
    if normalize_stats:
        mean_v = latents_mean if latents_mean is not None else QWEN21_VAE_LATENTS_MEAN[: c.z_dim]
        std_v = latents_std if latents_std is not None else QWEN21_VAE_LATENTS_STD[: c.z_dim]
        mean = vae_pack_latents_fp64(mean, latents_mean=mean_v, latents_std=std_v)
    return mean


VAE_IM2COL_STRIP_ROWS: int = 128


def record_qwen21_vae_decode_program(
    recorder: ProgramRecorder,
    *,
    cfg: Qwen21VaeConfig,
    width: int,
    height: int,
    state_alloc_id: int,
    latent_byte_offset: int,
    weights_alloc_id: int,
    weight_offsets: Mapping[str, int],
    params_alloc_id: int,
    scratch_alloc_id: int,
    media_out_alloc_id: int,
) -> dict[str, Any]:
    """Record the complete symbolic Metal 4 ``DIFFUSION_DECODE`` program for ``AutoencoderKLQwenImage21``.

    Matches ``vae_decoder_forward_fp64`` operation-for-operation:
    - Latent unpack & denormalization (``vae_latent_unscale_pack_bf16``)
    - Channel-first per-pixel RMSNorm + SiLU (``vae_rmsnorm_silu_2d_bf16``)
    - Exact 128-row horizontal striped im2col + BF16 NAX GEMM + bias/NCHW scatter
      (``vae_im2col_strip_2d_bf16`` -> ``gemm_bf16_out_128x64`` -> ``vae_scatter_strip_bias_bf16``)
      so ``M * K_aligned`` stays bounded below ``INT32_MAX`` at ``1024x1024``
    - ResBlock residual additions (``vae_add_inplace_bf16``)
    - Mid-block single-head self-attention (``vae_mid_attn_bf16``) + residual add
    - Residual upsampling (``vae_upsample2x_2d_bf16`` + ``vae_dup_up2x_2d_bf16`` with ``add_to_dst=1``)
    - Final RGBA8 clamp & pack (``vae_rgb8_pack_clamped_u8``, ``C=4``)
    """
    from smelt.preparation.programs import (
        BarrierKind,
        SymbolicArgBinding,
    )

    if width % cfg.scale_factor_spatial != 0 or height % cfg.scale_factor_spatial != 0:
        raise ValueError(
            f"Resolution {width}x{height} must be divisible by VAE spatial factor {cfg.scale_factor_spatial}"
        )

    lat_h = height // cfg.scale_factor_spatial
    lat_w = width // cfg.scale_factor_spatial
    dims = cfg.decoder_dims

    # Dynamically compute peak feature-map, striped im2col, and striped GEMM-out sizes
    # across every stage of the decoder topology (handles arbitrary dim_mult lengths
    # and post-upsample full-resolution stages such as up_blocks.3 -> up_blocks.4).
    max_feat_elems = max(
        cfg.z_dim * lat_h * lat_w,
        dims[0] * lat_h * lat_w,
        3 * dims[0] * lat_h * lat_w,  # mid_block.attentions.0.to_qkv
    )
    max_im2col_elems = max(
        align_up_elems(cfg.z_dim) * min(lat_h, VAE_IM2COL_STRIP_ROWS) * lat_w,
        align_up_elems(cfg.z_dim * 9) * min(lat_h, VAE_IM2COL_STRIP_ROWS) * lat_w,
        align_up_elems(dims[0] * 9) * min(lat_h, VAE_IM2COL_STRIP_ROWS) * lat_w,
    )
    max_gemm_out_elems = max(
        dims[0] * min(lat_h, VAE_IM2COL_STRIP_ROWS) * lat_w,
        (3 * dims[0]) * min(lat_h, VAE_IM2COL_STRIP_ROWS) * lat_w,
    )

    sim_h, sim_w = lat_h, lat_w
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        strip_h = min(sim_h, VAE_IM2COL_STRIP_ROWS)
        max_feat_elems = max(max_feat_elems, in_dim * sim_h * sim_w, out_dim * sim_h * sim_w)
        max_im2col_elems = max(
            max_im2col_elems,
            align_up_elems(in_dim * 9) * strip_h * sim_w,
            align_up_elems(out_dim * 9) * strip_h * sim_w,
        )
        max_gemm_out_elems = max(max_gemm_out_elems, out_dim * strip_h * sim_w)
        up_flag = i != len(cfg.dim_mult) - 1
        if up_flag:
            sim_h *= 2
            sim_w *= 2
            strip_up = min(sim_h, VAE_IM2COL_STRIP_ROWS)
            max_feat_elems = max(max_feat_elems, out_dim * sim_h * sim_w)
            max_im2col_elems = max(max_im2col_elems, align_up_elems(out_dim * 9) * strip_up * sim_w)
            max_gemm_out_elems = max(max_gemm_out_elems, out_dim * strip_up * sim_w)

    final_strip = min(sim_h, VAE_IM2COL_STRIP_ROWS)
    max_feat_elems = max(max_feat_elems, dims[-1] * sim_h * sim_w, cfg.out_channels * sim_h * sim_w)
    max_im2col_elems = max(max_im2col_elems, align_up_elems(dims[-1] * 9) * final_strip * sim_w)
    max_gemm_out_elems = max(max_gemm_out_elems, cfg.out_channels * final_strip * sim_w)

    feat_bytes = ((max_feat_elems * 2 + 255) // 256) * 256
    im2col_bytes = ((max_im2col_elems * 2 + 255) // 256) * 256
    gemm_out_bytes = ((max_gemm_out_elems * 2 + 255) // 256) * 256

    slot_a = 0
    slot_b = feat_bytes
    slot_res = feat_bytes * 2
    slot_work = feat_bytes * 3
    slot_skip = feat_bytes * 4
    slot_im2col = feat_bytes * 5
    slot_gemm_out = slot_im2col + im2col_bytes
    total_scratch_bytes = slot_gemm_out + gemm_out_bytes

    param_cursor = 0

    def _next_param(size: int = 64) -> int:
        nonlocal param_cursor
        off = param_cursor
        param_cursor += ((size + 63) // 64) * 64
        return off

    def _div_ceil(a: int, b: int) -> int:
        return (a + b - 1) // b

    def _emit_add_inplace(dst_slot: int, add_slot: int, elems: int, label: str) -> None:
        p_add = _next_param(16)
        recorder.dispatch(
            "vae_add_inplace_bf16",
            "vae_add_inplace_bf16",
            grid=(_div_ceil(elems, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, dst_slot, label="dst_nchw"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, add_slot, label="add_nchw"),
                SymbolicArgBinding.buffer(2, params_alloc_id, p_add, label=f"{label}.add_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=label,
        )

    def _emit_conv(
        prefix: str,
        in_alloc: int,
        in_off: int,
        out_alloc: int,
        out_off: int,
        c_in: int,
        c_out: int,
        h_cur: int,
        w_cur: int,
        k_size: int,
    ) -> None:
        k_aligned = align_up_elems(c_in * k_size * k_size, BF16_ROW_ALIGN_ELEMS)
        w_off = weight_offsets[f"{prefix}.weight"]
        b_off = weight_offsets[f"{prefix}.bias"]

        for y0 in range(0, h_cur, VAE_IM2COL_STRIP_ROWS):
            strip_h = min(VAE_IM2COL_STRIP_ROWS, h_cur - y0)
            m = strip_h * w_cur
            strip_suffix = f".s{y0}" if h_cur > VAE_IM2COL_STRIP_ROWS else ""

            # 1. Horizontal strip im2col reading true neighbor rows from full NCHW input
            p_im2col = _next_param(64)
            recorder.dispatch(
                "vae_im2col_strip_2d_bf16",
                "vae_im2col_strip_2d_bf16",
                grid=(_div_ceil(k_aligned, 256), m, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, in_alloc, in_off, label="in_nchw"),
                    SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_im2col, label="out_col"),
                    SymbolicArgBinding.buffer(
                        2, params_alloc_id, p_im2col, label=f"{prefix}{strip_suffix}.im2col_p"
                    ),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{prefix}{strip_suffix}.im2col",
            )
            # 2. BF16 NAX GEMM: [strip_m, K_aligned] @ [C_out, K_aligned]^T -> [strip_m, C_out]
            p_gemm = _next_param(64)
            recorder.dispatch(
                "gemm_bf16_out_128x64",
                "gemm_bf16_out_128x64",
                grid=(_div_ceil(c_out, 64), _div_ceil(m, 128), 1),
                tg=(128, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_im2col, label="A_col"),
                    SymbolicArgBinding.buffer(1, weights_alloc_id, w_off, label=f"{prefix}.weight"),
                    SymbolicArgBinding.buffer(2, scratch_alloc_id, slot_gemm_out, label="C_rowmajor"),
                    SymbolicArgBinding.buffer(
                        3, params_alloc_id, p_gemm, label=f"{prefix}{strip_suffix}.gemm_p"
                    ),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{prefix}{strip_suffix}.gemm",
            )
            # 3. Transpose [strip_m, C_out] -> NCHW rows [y0..y0+strip_h) with conv bias add
            p_scat = _next_param(32)
            recorder.dispatch(
                "vae_scatter_strip_bias_bf16",
                "vae_scatter_strip_bias_bf16",
                grid=(_div_ceil(c_out * m, 256), 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_gemm_out, label="C_rowmajor"),
                    SymbolicArgBinding.buffer(1, out_alloc, out_off, label="out_nchw"),
                    SymbolicArgBinding.buffer(2, weights_alloc_id, b_off, label=f"{prefix}.bias"),
                    SymbolicArgBinding.buffer(
                        3, params_alloc_id, p_scat, label=f"{prefix}{strip_suffix}.scatter_p"
                    ),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"{prefix}{strip_suffix}.scatter_bias",
            )

    def _emit_rmsnorm(prefix: str, in_off: int, out_off: int, channels: int, h_cur: int, w_cur: int) -> None:
        _ = channels
        p_norm = _next_param(32)
        g_off = weight_offsets[f"{prefix}.gamma"]
        recorder.dispatch(
            "vae_rmsnorm_silu_2d_bf16",
            "vae_rmsnorm_silu_2d_bf16",
            grid=(_div_ceil(h_cur * w_cur, 256), 1, 1),
            tg=(256, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, in_off, label="x_nchw"),
                SymbolicArgBinding.buffer(1, weights_alloc_id, g_off, label=f"{prefix}.gamma"),
                SymbolicArgBinding.buffer(2, scratch_alloc_id, out_off, label="y_nchw"),
                SymbolicArgBinding.buffer(3, params_alloc_id, p_norm, label=f"{prefix}.norm_p"),
            ),
            barrier_before=BarrierKind.DEVICE_FLUSH,
            label=f"{prefix}.rmsnorm_silu",
        )

    def _emit_resblock(prefix: str, cur_slot: int, in_d: int, out_d: int, h_cur: int, w_cur: int) -> int:
        if in_d != out_d:
            shortcut_slot = slot_a if cur_slot == slot_res else slot_res
            alt_slot = next(s for s in (slot_a, slot_b, slot_res) if s not in (cur_slot, shortcut_slot))
            _emit_conv(
                f"{prefix}.conv_shortcut",
                scratch_alloc_id,
                cur_slot,
                scratch_alloc_id,
                shortcut_slot,
                in_d,
                out_d,
                h_cur,
                w_cur,
                1,
            )
        else:
            shortcut_slot = cur_slot
            alt_slot = slot_b if cur_slot != slot_b else slot_a
        _emit_rmsnorm(f"{prefix}.norm1", cur_slot, alt_slot, in_d, h_cur, w_cur)
        _emit_conv(
            f"{prefix}.conv1",
            scratch_alloc_id,
            alt_slot,
            scratch_alloc_id,
            slot_work,
            in_d,
            out_d,
            h_cur,
            w_cur,
            3,
        )
        _emit_rmsnorm(f"{prefix}.norm2", slot_work, alt_slot, out_d, h_cur, w_cur)
        _emit_conv(
            f"{prefix}.conv2",
            scratch_alloc_id,
            alt_slot,
            scratch_alloc_id,
            slot_work,
            out_d,
            out_d,
            h_cur,
            w_cur,
            3,
        )
        _emit_add_inplace(shortcut_slot, slot_work, out_d * h_cur * w_cur, f"{prefix}.res_add")
        return shortcut_slot

    # 0. Unpack & denormalize [lat_h * lat_w, z_dim] state latent -> NCHW [1, z_dim, lat_h, lat_w]
    mean_off = weight_offsets["vae.latents_mean_f32"]
    std_off = weight_offsets["vae.latents_std_f32"]
    p_unscale = _next_param(32)
    recorder.dispatch(
        "vae_latent_unscale_pack_bf16",
        "vae_latent_unscale_pack_bf16",
        grid=(_div_ceil(cfg.z_dim * lat_h * lat_w, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, state_alloc_id, latent_byte_offset, label="state_latent_bf16"),
            SymbolicArgBinding.buffer(1, weights_alloc_id, mean_off, label="vae.latents_mean_f32"),
            SymbolicArgBinding.buffer(2, weights_alloc_id, std_off, label="vae.latents_std_f32"),
            SymbolicArgBinding.buffer(3, scratch_alloc_id, slot_a, label="latent_nchw_bf16"),
            SymbolicArgBinding.buffer(4, params_alloc_id, p_unscale, label="vae_unscale_p"),
        ),
        barrier_before=BarrierKind.NONE,
        label="decoder.latent_unscale_pack",
    )

    # 1. post_quant_conv (slot_a -> slot_b) -> conv_in (slot_b -> slot_a)
    _emit_conv(
        "post_quant_conv",
        scratch_alloc_id,
        slot_a,
        scratch_alloc_id,
        slot_b,
        cfg.z_dim,
        cfg.z_dim,
        lat_h,
        lat_w,
        1,
    )
    _emit_conv(
        "decoder.conv_in",
        scratch_alloc_id,
        slot_b,
        scratch_alloc_id,
        slot_a,
        cfg.z_dim,
        dims[0],
        lat_h,
        lat_w,
        3,
    )

    # 2. mid_block (resnets.0 -> single-head dim=dims[0] attention + residual -> resnets.1)
    h_cur, w_cur = lat_h, lat_w
    cur_slot = _emit_resblock("decoder.mid_block.resnets.0", slot_a, dims[0], dims[0], h_cur, w_cur)
    _emit_rmsnorm("decoder.mid_block.attentions.0.norm", cur_slot, slot_b, dims[0], h_cur, w_cur)
    _emit_conv(
        "decoder.mid_block.attentions.0.to_qkv",
        scratch_alloc_id,
        slot_b,
        scratch_alloc_id,
        slot_res,
        dims[0],
        3 * dims[0],
        h_cur,
        w_cur,
        1,
    )
    p_mid_attn = _next_param(32)
    recorder.dispatch(
        "vae_mid_attn_bf16",
        "vae_mid_attn_bf16",
        grid=(h_cur * w_cur, 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_res, label="mid_qkv_nchw"),
            SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_b, label="mid_attn_out_nchw"),
            SymbolicArgBinding.buffer(2, params_alloc_id, p_mid_attn, label="mid_attn_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="decoder.mid_block.attentions.0.sdpa",
    )
    _emit_conv(
        "decoder.mid_block.attentions.0.proj",
        scratch_alloc_id,
        slot_b,
        scratch_alloc_id,
        slot_res,
        dims[0],
        dims[0],
        h_cur,
        w_cur,
        1,
    )
    _emit_add_inplace(
        cur_slot,
        slot_res,
        dims[0] * h_cur * w_cur,
        "decoder.mid_block.attentions.0.res_add",
    )
    cur_slot = _emit_resblock("decoder.mid_block.resnets.1", cur_slot, dims[0], dims[0], h_cur, w_cur)

    # 3. Residual up_blocks with DupUp3D shortcuts
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        up_flag = i != len(cfg.dim_mult) - 1
        if up_flag and cfg.is_residual:
            recorder.buffer_copy(
                SymbolicArgBinding.buffer(0, scratch_alloc_id, cur_slot, label="up_copy_src"),
                SymbolicArgBinding.buffer(1, scratch_alloc_id, slot_skip, label="up_copy_dst"),
                nbytes=in_dim * h_cur * w_cur * 2,
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"up_block.{i}.save_skip",
            )
        cur_in = in_dim
        for r in range(cfg.num_res_blocks + 1):
            cur_slot = _emit_resblock(
                f"decoder.up_blocks.{i}.resnets.{r}",
                cur_slot,
                cur_in,
                out_dim,
                h_cur,
                w_cur,
            )
            cur_in = out_dim

        if up_flag:
            alt_slot = slot_b if cur_slot == slot_a else slot_a
            p_up = _next_param(16)
            recorder.dispatch(
                "vae_upsample2x_2d_bf16",
                "vae_upsample2x_2d_bf16",
                grid=(_div_ceil(out_dim * h_cur * w_cur, 256), 1, 1),
                tg=(256, 1, 1),
                bindings=(
                    SymbolicArgBinding.buffer(0, scratch_alloc_id, cur_slot, label="up_in"),
                    SymbolicArgBinding.buffer(1, scratch_alloc_id, alt_slot, label="up_out"),
                    SymbolicArgBinding.buffer(2, params_alloc_id, p_up, label=f"up_block.{i}.up2x_p"),
                ),
                barrier_before=BarrierKind.DEVICE_FLUSH,
                label=f"up_block.{i}.upsample2x",
            )
            h_cur *= 2
            w_cur *= 2
            _emit_conv(
                f"decoder.up_blocks.{i}.upsampler.resample.1",
                scratch_alloc_id,
                alt_slot,
                scratch_alloc_id,
                cur_slot,
                out_dim,
                out_dim,
                h_cur,
                w_cur,
                3,
            )
            if cfg.is_residual:
                p_dup = _next_param(32)
                recorder.dispatch(
                    "vae_dup_up2x_2d_bf16",
                    "vae_dup_up2x_2d_bf16",
                    grid=(_div_ceil(out_dim * h_cur * w_cur, 256), 1, 1),
                    tg=(256, 1, 1),
                    bindings=(
                        SymbolicArgBinding.buffer(0, scratch_alloc_id, slot_skip, label="dup_in"),
                        SymbolicArgBinding.buffer(1, scratch_alloc_id, cur_slot, label="dup_add_dst"),
                        SymbolicArgBinding.buffer(2, params_alloc_id, p_dup, label=f"up_block.{i}.dup_p"),
                    ),
                    barrier_before=BarrierKind.DEVICE_FLUSH,
                    label=f"up_block.{i}.dup_up2x_add",
                )

    # 4. norm_out -> conv_out -> vae_rgb8_pack_clamped_u8 (C=4 RGBA8 into MEDIA_OUTPUT_BYTES)
    alt_slot = slot_b if cur_slot == slot_a else slot_a
    _emit_rmsnorm("decoder.norm_out", cur_slot, alt_slot, dims[-1], h_cur, w_cur)
    _emit_conv(
        "decoder.conv_out",
        scratch_alloc_id,
        alt_slot,
        scratch_alloc_id,
        cur_slot,
        dims[-1],
        cfg.out_channels,
        h_cur,
        w_cur,
        3,
    )
    p_pack = _next_param(32)
    recorder.dispatch(
        "vae_rgb8_pack_clamped_u8",
        "vae_rgb8_pack_clamped_u8",
        grid=(_div_ceil(h_cur * w_cur, 256), 1, 1),
        tg=(256, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc_id, cur_slot, label="rgba_nchw_bf16"),
            SymbolicArgBinding.buffer(1, media_out_alloc_id, 0, label="media_out_rgba8"),
            SymbolicArgBinding.buffer(2, params_alloc_id, p_pack, label="vae_pack_u8_p"),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
        label="decoder.pack_rgba8",
    )

    return {
        "scratch_bytes": total_scratch_bytes,
        "param_bytes": param_cursor,
        "feat_bytes": feat_bytes,
        "im2col_bytes": im2col_bytes,
        "gemm_out_bytes": gemm_out_bytes,
        "output_width": w_cur,
        "output_height": h_cur,
        "output_channels": cfg.out_channels,
    }


__all__ = [
    "BF16_ROW_ALIGN_ELEMS",
    "PlannedVaeTensor",
    "QWEN21_VAE_LATENTS_MEAN",
    "QWEN21_VAE_LATENTS_STD",
    "Qwen21VaeConfig",
    "Qwen21VaeDecoderPlan",
    "VAE_IM2COL_STRIP_ROWS",
    "align_up_elems",
    "pack_conv2d_weight_for_im2col_bf16",
    "plan_qwen21_vae_decoder_weights",
    "plan_qwen21_vae_encoder_weights",
    "record_qwen21_vae_decode_program",
    "vae_avg_down3d_2d_fp64",
    "vae_decoder_forward_fp64",
    "vae_downsample_conv2d_fp64",
    "vae_dup_up2x_2d_fp64",
    "vae_encoder_forward_fp64",
    "vae_im2col_conv2d_fp64",
    "vae_mid_attention_fp64",
    "vae_pack_latents_fp64",
    "vae_pack_rgba8_u8",
    "vae_rmsnorm_2d_fp64",
    "vae_unpack_latents_fp64",
    "vae_upsample2x_2d_fp64",
]
