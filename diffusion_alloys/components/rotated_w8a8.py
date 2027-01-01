"""Offline FP64 math and policy helpers for Zero-Retrain Rotated W8A8 INT8 DiTs.

Implements both verified Apple10 rotated-W8A8 tiers (pure NumPy, zero
``torch`` / ``diffusers`` / ``alloys`` imports):

- **Tier 1 (Default — SmoothQuant ``alpha=0.50`` + ``FWHT128`` per-row INT8):**
  Calibrates per-channel smoothing scales ``s`` over 8–16 denoising steps,
  folds ``diag(s) @ H128`` offline into weights, and quantizes to per-row
  symmetric ``int8`` (``0`` extra bytes). At serve time, ``1/s`` folds into
  ``dit_adaln_rmsnorm_bf16`` or runs in 1-pass
  ``fwht128_smooth_quant_int8_per_row_bf16`` feeding unbroken
  ``gemm_w8a8_int8_bf16_64x128``.
- **Tier 2 (Zero-Calibration Fallback — ``FWHT128`` + ``g128`` INT8):**
  Folds ``H128`` offline into weights and quantizes per-128-element group with
  group-major FP16 scales (``+1.56%`` bytes), targeting
  ``gemm_w8a8_int8_g128``.
- **Sensitive-Layer Policy:** AdaLN modulation MLPs, patchify/unpatchify,
  final output heads, 2D/3D VAEs, and misaligned ``K % 128 != 0`` projections
  stay in BF16 (compressed losslessly with ``BF16-ExpPairHuff-v2``). INT8
  payloads are never entropy-coded.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

FWHT_BLOCK_SIZE: int = 128
DEFAULT_SMOOTHQUANT_ALPHA: float = 0.50
DEFAULT_SMOOTHQUANT_MIN_SCALE: float = 0.05
DEFAULT_SMOOTHQUANT_MAX_SCALE: float = 20.0
_INV_SQRT_128: float = 1.0 / float(np.sqrt(float(FWHT_BLOCK_SIZE)))

_SENSITIVE_LAYER_TOKENS: tuple[str, ...] = (
    "adaln",
    "ada_ln",
    "adaln_modulation",
    "modulation",
    "time_embed",
    "timestep_embed",
    "t_embedder",
    "y_embedder",
    "patchify",
    "unpatchify",
    "patch_embed",
    "x_embedder",
    "final_layer",
    "proj_out",
    "norm_out",
    "vae",
    "decoder.conv",
    "encoder.conv",
    "quant_conv",
    "post_quant_conv",
)


class RotatedW8A8Tier(StrEnum):
    """Verified rotated-W8A8 quantization tiers for diffusion DiT blocks."""

    TIER1_SMOOTH_FWHT128_PER_ROW = "w8a8_rot"
    TIER2_FWHT128_G128 = "w8a8_g128"


@dataclass(frozen=True, slots=True)
class RotatedW8A8PerRowWeight:
    """Offline-packed Tier-1 per-row INT8 weight (0 extra bytes over INT8)."""

    weight_i8: NDArray[np.int8]          # [N, K] symmetric int8 in [-127, 127]
    row_scales_f32: NDArray[np.float32]  # [N] per-row dequant scale
    smooth_scales_f32: NDArray[np.float32]  # [K] per-channel SmoothQuant s (1/s applied online)


@dataclass(frozen=True, slots=True)
class RotatedW8A8Group128Weight:
    """Offline-packed Tier-2 zero-calibration g128 INT8 weight (+1.56% FP16 scales)."""

    weight_i8: NDArray[np.int8]          # [N, K] symmetric int8 in [-127, 127]
    group_scales_f16: NDArray[np.float16]  # [K // 128, N] group-major FP16 scales


def should_keep_bf16_sensitive(tensor_name: str, *, in_features: int | None = None) -> bool:
    """Return True if a diffusion tensor must stay BF16 (never INT8).

    Enforces two hard rules:
    1. Sensitive layers (AdaLN modulation MLPs, patchify/unpatchify, final
       heads, 2D/3D VAEs, and time/conditioning embedders) always stay BF16
       (compressed losslessly with ``BF16-ExpPairHuff-v2``).
    2. Any projection whose input dimension ``K`` is not a multiple of 128
       cannot apply ``FWHT128`` without padding and stays BF16.
    """
    if in_features is not None and (in_features <= 0 or (in_features % FWHT_BLOCK_SIZE) != 0):
        return True
    name_l = tensor_name.strip().lower()
    return any(tok in name_l for tok in _SENSITIVE_LAYER_TOKENS)


def fwht128_blocks_fp64(x: NDArray[np.floating]) -> NDArray[np.float64]:
    """Apply exact orthonormal block-128 Walsh-Hadamard transform on the last axis.

    Parameters
    ----------
    x:
        Array whose last dimension ``K`` is a positive multiple of 128.

    Returns
    -------
    ``float64`` array with identical shape where every 128-wide slice ``v`` is
    replaced by ``(H128 @ v) / sqrt(128)``. Since ``H128 / sqrt(128)`` is
    symmetric and orthogonal, applying ``fwht128_blocks_fp64`` twice recovers
    ``x`` bit-for-bit up to FP64 rounding.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"fwht128_blocks_fp64 expects ndim >= 1, got {arr.ndim}")
    k = arr.shape[-1]
    if k <= 0 or (k % FWHT_BLOCK_SIZE) != 0:
        raise ValueError(
            f"fwht128_blocks_fp64 requires last dim to be a positive multiple of 128, got {k}"
        )

    orig_shape = arr.shape
    blocks = arr.reshape(-1, k // FWHT_BLOCK_SIZE, FWHT_BLOCK_SIZE).copy()
    step = 1
    while step < FWHT_BLOCK_SIZE:
        view = blocks.reshape(blocks.shape[0], blocks.shape[1], -1, 2, step)
        a = view[:, :, :, 0, :].copy()
        b = view[:, :, :, 1, :].copy()
        view[:, :, :, 0, :] = a + b
        view[:, :, :, 1, :] = a - b
        step <<= 1
    blocks *= _INV_SQRT_128
    return blocks.reshape(orig_shape)


def compute_smoothquant_scales_fp64(
    act_absmax: NDArray[np.floating],
    weight_absmax: NDArray[np.floating],
    *,
    alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
    eps: float = 1e-5,
    min_scale: float = DEFAULT_SMOOTHQUANT_MIN_SCALE,
    max_scale: float = DEFAULT_SMOOTHQUANT_MAX_SCALE,
    normalize_median: bool = True,
) -> NDArray[np.float64]:
    """Compute per-channel amax SmoothQuant migration vector ``s`` (``alpha=0.50`` default).

    When ``normalize_median=True`` (recommended), scales are normalized by
    ``max(median(s), eps)`` and clamped to ``[min_scale, max_scale]``
    (default ``[0.05, 20.0]``) to prevent quiet-column blow-up. Prefer
    :func:`compute_rms_smoothquant_scales_fp64` for ``FWHT128``-rotated DiT layers.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"SmoothQuant alpha must be in [0.0, 1.0], got {alpha}")
    a = np.asarray(act_absmax, dtype=np.float64)
    w = np.asarray(weight_absmax, dtype=np.float64)
    if a.ndim != 1 or w.ndim != 1 or a.shape != w.shape:
        raise ValueError(f"act_absmax {a.shape} and weight_absmax {w.shape} must be matching 1D arrays")
    a_safe = np.maximum(np.abs(a), eps)
    w_safe = np.maximum(np.abs(w), eps)
    scales = np.power(a_safe, alpha) / np.power(w_safe, 1.0 - alpha)
    if normalize_median:
        med = max(float(np.median(scales)), eps)
        scales = scales / med
    return np.clip(scales, min_scale, max_scale)


def compute_rms_smoothquant_scales_fp64(
    act_rms: NDArray[np.floating],
    weight_rms: NDArray[np.floating],
    *,
    alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
    eps: float = 1e-5,
    min_scale: float = DEFAULT_SMOOTHQUANT_MIN_SCALE,
    max_scale: float = DEFAULT_SMOOTHQUANT_MAX_SCALE,
) -> NDArray[np.float64]:
    """Compute H128-Optimal RMS-SmoothQuant migration vector ``s`` (Tier-1 default).

    Post-``FWHT128`` block maxima are governed by per-block L2 (RMS) energy
    rather than single-channel L_inf maxima. Computes:

        s = clamp((max(a_rms, eps)^alpha / max(w_rms, eps)^(1 - alpha)) / max(median, eps),
                  min_scale, max_scale)

    Strictly positive and 100% drop-in compatible with
    ``fwht128_smooth_quant_int8_per_row_bf16`` and ``gemm_w8a8_int8_bf16_64x128``
    (zero kernel changes).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"RMS-SmoothQuant alpha must be in [0.0, 1.0], got {alpha}")
    a = np.asarray(act_rms, dtype=np.float64)
    w = np.asarray(weight_rms, dtype=np.float64)
    if a.ndim != 1 or w.ndim != 1 or a.shape != w.shape:
        raise ValueError(f"act_rms {a.shape} and weight_rms {w.shape} must be matching 1D arrays")
    a_safe = np.maximum(np.abs(a), eps)
    w_safe = np.maximum(np.abs(w), eps)
    scales = np.power(a_safe, alpha) / np.power(w_safe, 1.0 - alpha)
    med = max(float(np.median(scales)), eps)
    return np.clip(scales / med, min_scale, max_scale)


def quantize_rotated_w8a8_tier1_fp64(
    weight: NDArray[np.floating],
    smooth_scales: NDArray[np.floating] | None = None,
) -> RotatedW8A8PerRowWeight:
    """Pack a ``[N, K]`` DiT weight into Tier-1 SmoothQuant + FWHT128 per-row INT8."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {w.shape}")
    n, k = w.shape
    if k <= 0 or (k % FWHT_BLOCK_SIZE) != 0:
        raise ValueError(f"Tier-1 rotated W8A8 requires K % 128 == 0, got K={k}")

    if smooth_scales is None:
        s = np.ones((k,), dtype=np.float64)
    else:
        s = np.asarray(smooth_scales, dtype=np.float64)
        if s.shape != (k,):
            raise ValueError(f"smooth_scales must have shape ({k},), got {s.shape}")
        if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            raise ValueError("smooth_scales must be strictly positive and finite")

    w_rot = fwht128_blocks_fp64(w * s[np.newaxis, :])
    row_max = np.max(np.abs(w_rot), axis=1)
    row_scales = np.where(row_max > 0.0, row_max / 127.0, 1.0)
    q = np.clip(np.rint(w_rot / row_scales[:, np.newaxis]), -127.0, 127.0).astype(np.int8)
    return RotatedW8A8PerRowWeight(
        weight_i8=q,
        row_scales_f32=row_scales.astype(np.float32),
        smooth_scales_f32=s.astype(np.float32),
    )


def quantize_rotated_w8a8_tier2_g128_fp64(
    weight: NDArray[np.floating],
) -> RotatedW8A8Group128Weight:
    """Pack a ``[N, K]`` DiT weight into Tier-2 zero-cal FWHT128 + g128 INT8.

    Stores FP16 group scales in group-major ``[K // 128, N]`` layout matching
    ``grain``'s barrier-free ``gemm_w8a8_int8_g128`` contract.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {w.shape}")
    n, k = w.shape
    if k <= 0 or (k % FWHT_BLOCK_SIZE) != 0:
        raise ValueError(f"Tier-2 g128 rotated W8A8 requires K % 128 == 0, got K={k}")

    num_groups = k // FWHT_BLOCK_SIZE
    w_rot = fwht128_blocks_fp64(w).reshape(n, num_groups, FWHT_BLOCK_SIZE)
    grp_max = np.max(np.abs(w_rot), axis=2)  # [N, G]
    grp_scales_f64 = np.where(grp_max > 0.0, grp_max / 127.0, 1.0)
    grp_scales_f16 = grp_scales_f64.astype(np.float16)
    # Quantize against the exact FP16 scale value that GPU kernels will read.
    grp_scales_exact = np.where(
        grp_scales_f16.astype(np.float64) > 0.0,
        grp_scales_f16.astype(np.float64),
        1.0,
    )
    q = np.clip(
        np.rint(w_rot / grp_scales_exact[:, :, np.newaxis]),
        -127.0,
        127.0,
    ).astype(np.int8).reshape(n, k)
    # Group-major [K // 128, N] layout for coalesced per-SG loads.
    group_major_scales = np.ascontiguousarray(grp_scales_f16.T)
    return RotatedW8A8Group128Weight(
        weight_i8=q,
        group_scales_f16=group_major_scales,
    )


def forward_rotated_w8a8_tier1_fp64(
    x: NDArray[np.floating],
    packed: RotatedW8A8PerRowWeight,
) -> NDArray[np.float64]:
    """FP64 reference for Tier-1 SmoothQuant + FWHT128 per-row W8A8 matmul."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {x_arr.shape}")
    s = packed.smooth_scales_f32.astype(np.float64)
    x_rot = fwht128_blocks_fp64(x_arr / s[np.newaxis, :])
    x_max = np.max(np.abs(x_rot), axis=1)
    x_sc = np.where(x_max > 0.0, x_max / 127.0, 1.0)
    x_q = np.clip(np.rint(x_rot / x_sc[:, np.newaxis]), -127.0, 127.0).astype(np.int64)
    w_q = packed.weight_i8.astype(np.int64)
    acc = (x_q @ w_q.T).astype(np.float64)
    return acc * x_sc[:, np.newaxis] * packed.row_scales_f32.astype(np.float64)[np.newaxis, :]


def forward_rotated_w8a8_tier2_g128_fp64(
    x: NDArray[np.floating],
    packed: RotatedW8A8Group128Weight,
) -> NDArray[np.float64]:
    """FP64 reference for Tier-2 FWHT128 + g128 W8A8 matmul (group-major FP16 scales)."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {x_arr.shape}")
    m, k = x_arr.shape
    n = packed.weight_i8.shape[0]
    num_groups = k // FWHT_BLOCK_SIZE

    x_rot = fwht128_blocks_fp64(x_arr).reshape(m, num_groups, FWHT_BLOCK_SIZE)
    x_grp_max = np.max(np.abs(x_rot), axis=2)  # [M, G]
    x_grp_sc = np.where(x_grp_max > 0.0, x_grp_max / 127.0, 1.0).astype(np.float16).astype(np.float64)
    x_grp_sc_safe = np.where(x_grp_sc > 0.0, x_grp_sc, 1.0)
    x_q = np.clip(
        np.rint(x_rot / x_grp_sc_safe[:, :, np.newaxis]),
        -127.0,
        127.0,
    ).astype(np.int64)  # [M, G, 128]

    w_q = packed.weight_i8.reshape(n, num_groups, FWHT_BLOCK_SIZE).astype(np.int64)
    w_sc = packed.group_scales_f16.astype(np.float64)  # [G, N]

    out = np.zeros((m, n), dtype=np.float64)
    for g in range(num_groups):
        dot = (x_q[:, g, :] @ w_q[:, g, :].T).astype(np.float64)
        out += dot * x_grp_sc_safe[:, g : g + 1] * w_sc[g : g + 1, :]
    return out
