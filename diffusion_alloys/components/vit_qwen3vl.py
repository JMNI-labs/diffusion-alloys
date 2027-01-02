"""Pure-NumPy ``Qwen3-VL`` Vision Encoder (27L ViT + DeepStack) & 3D M-RoPE reference.

Zero ``torch``, ``transformers``, ``diffusers``, or ``alloys`` dependencies.
Matches Hugging Face ``Qwen3VLVisionModel`` + ``Qwen3VLTextRotaryEmbedding`` bit-for-bit:

- **Input layout (exact ``superalloy/forge/src/frontend/vision.rs`` ABI):**
  ``ImagePreprocessorKind.PATCH_MERGE`` + ``ImageLayoutKind.MERGED_SPATIAL_2X2`` produces
  ``[P, patch_size, patch_size, 3]`` float32 normalized ``[-1.0, 1.0]`` in 2x2 merge-block
  order ``(by, bx, sub_y, sub_x)``, with ``grid_thw = [1, gh, gw, P]``.
- **Patch embedding weight folding:**
  Static images duplicate the single frame across ``temporal_patch_size=2``, so
  ``W_folded[d, dy, dx, c] = W[d, c, 0, dy, dx] + W[d, c, 1, dy, dx]`` folds ``Conv3d`` into
  a direct ``[P, 3*P*P] @ [D_v, 3*P*P]^T`` linear projection with zero permutation.
- **Learned ``pos_embed``:** ``48x48`` (``num_position_embeddings=2304``) resampled with
  exact ``align_corners=True`` bilinear interpolation per ``Qwen3VLVisionModel``.
- **2D Axial Vision RoPE:** ``inv_freq = 1 / (theta ** (2*i / (head_dim/2)))``, applied to
  ``(h, w)`` coordinates in 2x2 merge-block order via ``rotate_half``.
- **DeepStack mergers:** Intermediate hidden states after blocks ``(8, 16, 24)`` pass
  through ``deepstack_merger_list[0..2]`` (``use_postshuffle_norm=True``: LayerNorm on
  ``4*D_v=4608`` -> fc1 -> exact erf GELU -> fc2 -> ``4096``), then added into Qwen3-VL-8B
  decoder layers ``0, 1, 2`` at visual token positions.
- **Final merger:** ``use_postshuffle_norm=False`` (LayerNorm on ``D_v=1152`` -> reshape
  ``[P/4, 4608]`` -> fc1 -> exact erf GELU -> fc2 -> ``4096``).
- **Interleaved 3D M-RoPE:** ``mrope_section=(24, 20, 20)`` on ``head_dim=128``:
  pair ``p`` uses ``H`` when ``p % 3 == 1 and p < 60``, ``W`` when ``p % 3 == 2 and p < 60``,
  else ``T``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.safetensors_io import f32_to_bf16_bytes


@dataclass(frozen=True, slots=True)
class Qwen3VlVisionConfig:
    """Geometry for ``Qwen3VLVisionModel`` inside ``Qwen/Qwen-Image-2.1-Turbo``."""

    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    intermediate_size: int = 4304
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 4096
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for 2D axial RoPE")
        g = int(round(math.sqrt(self.num_position_embeddings)))
        if g * g != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings ({self.num_position_embeddings}) must be a perfect square"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        return int(round(math.sqrt(self.num_position_embeddings)))

    @property
    def merged_hidden_size(self) -> int:
        return self.hidden_size * (self.spatial_merge_size * self.spatial_merge_size)

    @property
    def patch_flat_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size


def fold_qwen3vl_patch_embed_f32(weight_octpp: NDArray[np.floating]) -> NDArray[np.float32]:
    """Fold ``[D_v, C=3, T=2, P, P]`` static-image patch conv into ``[D_v, P*P*C]`` FP32.

    Matches ``forge/src/frontend/vision.rs`` patch layout ``[dy, dx, c]`` and static-image
    temporal duplication ``x[:, :, 0] == x[:, :, 1]``.
    """
    w = np.asarray(weight_octpp, dtype=np.float32)
    if w.ndim != 5:
        raise ValueError(f"Expected 5D [D_v, C, T, P, P] patch_embed weight, got shape {w.shape}")
    # Sum over temporal axis T (all static frames identical), then transpose [D_v, C, P, P] -> [D_v, P, P, C]
    w_sum = np.sum(w, axis=2)  # [D_v, C, P, P]
    return np.transpose(w_sum, (0, 2, 3, 1)).reshape(w.shape[0], -1).astype(np.float32, copy=False)


def fold_qwen3vl_patch_embed_bf16(weight_octpp: NDArray[np.floating]) -> bytes:
    """Fold ``model.visual.patch_embed.proj.weight`` to contiguous ``[D_v, 3*P*P]`` BF16 bytes."""
    return f32_to_bf16_bytes(fold_qwen3vl_patch_embed_f32(weight_octpp))


def unpatch_merge2x2_to_rgba_nchw_fp64(
    patches_p_hwc: NDArray[np.floating],
    gh: int,
    gw: int,
    *,
    patch_size: int = 16,
    alpha_value: float = 1.0,
) -> NDArray[np.float64]:
    """Unpatch ``forge``'s 2x2-merged ``[gh*gw, P, P, 3]`` RGB patches -> ``[1, 4, gh*P, gw*P]`` RGBA.

    Inverse of ``forge/src/frontend/vision.rs::pack_resized_image`` with ``merge_2x2=True``.
    """
    if (gh % 2) != 0 or (gw % 2) != 0:
        raise ValueError(f"gh ({gh}) and gw ({gw}) must be even for 2x2 merge layout")
    arr = np.asarray(patches_p_hwc, dtype=np.float64).reshape(gh * gw, patch_size, patch_size, 3)
    h_px = gh * patch_size
    w_px = gw * patch_size
    out = np.empty((1, 4, h_px, w_px), dtype=np.float64)
    out[0, 3, :, :] = alpha_value
    wm = gw // 2
    for row in range(gh * gw):
        blk = row >> 2
        sub = row & 3
        by = blk // wm
        bx = blk - by * wm
        py = (by << 1) + (sub >> 1)
        px = (bx << 1) + (sub & 1)
        y0 = py * patch_size
        x0 = px * patch_size
        patch = arr[row]  # [P, P, 3]
        out[0, 0, y0 : y0 + patch_size, x0 : x0 + patch_size] = patch[:, :, 0]
        out[0, 1, y0 : y0 + patch_size, x0 : x0 + patch_size] = patch[:, :, 1]
        out[0, 2, y0 : y0 + patch_size, x0 : x0 + patch_size] = patch[:, :, 2]
    return out


def _layernorm_fp64(
    x: NDArray[np.float64],
    weight: NDArray[np.floating],
    bias: NDArray[np.floating],
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    norm = (x - mean) / np.sqrt(var + eps)
    return norm * np.asarray(weight, dtype=np.float64) + np.asarray(bias, dtype=np.float64)


def _gelu_tanh_fp64(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact ``gelu_pytorch_tanh`` activation."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x * x * x))))


def _gelu_erf_fp64(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact ``nn.GELU()`` (erf GELU) activation."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    v_erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + v_erf(x * inv_sqrt2))


def qwen3vl_vision_pos_embed_interpolate_fp64(
    pos_embed_table: NDArray[np.floating],
    gh: int,
    gw: int,
    *,
    num_grid_per_side: int = 48,
    spatial_merge_size: int = 2,
) -> NDArray[np.float64]:
    """Exact ``align_corners=True`` bilinear interpolation of ``pos_embed`` in 2x2 merge order."""
    table = np.asarray(pos_embed_table, dtype=np.float64)
    g = num_grid_per_side
    if table.shape[0] != g * g:
        raise ValueError(f"Expected pos_embed rows == {g*g}, got {table.shape}")
    d = table.shape[1]
    p_count = gh * gw
    out = np.empty((p_count, d), dtype=np.float64)
    wm = gw // spatial_merge_size
    m2 = spatial_merge_size * spatial_merge_size

    for row in range(p_count):
        blk = row // m2
        sub = row % m2
        by = blk // wm
        bx = blk % wm
        py = by * spatial_merge_size + (sub // spatial_merge_size)
        px = bx * spatial_merge_size + (sub % spatial_merge_size)

        yc = (float(py) * float(g - 1) / float(gh - 1)) if gh > 1 else 0.0
        xc = (float(px) * float(g - 1) / float(gw - 1)) if gw > 1 else 0.0
        y0 = int(math.floor(yc))
        x0 = int(math.floor(xc))
        y1 = min(y0 + 1, g - 1)
        x1 = min(x0 + 1, g - 1)
        wy = yc - float(y0)
        wx = xc - float(x0)

        p00 = table[y0 * g + x0]
        p01 = table[y0 * g + x1]
        p10 = table[y1 * g + x0]
        p11 = table[y1 * g + x1]
        out[row] = (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11)
    return out


def qwen3vl_vision_rope_cos_sin_fp64(
    gh: int,
    gw: int,
    *,
    head_dim: int = 72,
    rope_theta: float = 10_000.0,
    spatial_merge_size: int = 2,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact 2D axial vision RoPE ``(cos, sin)`` of shape ``[gh*gw, head_dim]`` in 2x2 merge order."""
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, spatial_dim, 2, dtype=np.float64) / float(spatial_dim)))
    p_count = gh * gw
    wm = gw // spatial_merge_size
    m2 = spatial_merge_size * spatial_merge_size
    coords = np.empty((p_count, 2), dtype=np.float64)
    for row in range(p_count):
        blk = row // m2
        sub = row % m2
        by = blk // wm
        bx = blk % wm
        coords[row, 0] = float(by * spatial_merge_size + (sub // spatial_merge_size))
        coords[row, 1] = float(bx * spatial_merge_size + (sub % spatial_merge_size))
    freqs_h = coords[:, 0:1] * inv_freq[None, :]  # [P, head_dim/4]
    freqs_w = coords[:, 1:2] * inv_freq[None, :]  # [P, head_dim/4]
    freqs_half = np.concatenate([freqs_h, freqs_w], axis=-1)  # [P, head_dim/2]
    freqs_full = np.concatenate([freqs_half, freqs_half], axis=-1)  # [P, head_dim]
    return np.cos(freqs_full), np.sin(freqs_full)


def _apply_rotate_half_fp64(
    x: NDArray[np.float64],
    cos: NDArray[np.float64],
    sin: NDArray[np.float64],
) -> NDArray[np.float64]:
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rot * sin


def qwen3vl_vision_forward_fp64(
    patches_p_hwc: NDArray[np.floating],
    gh: int,
    gw: int,
    weights: Mapping[str, NDArray[np.floating]],
    cfg: Qwen3VlVisionConfig | None = None,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    """Run exact end-to-end ``Qwen3VLVisionModel`` in FP64.

    Returns ``(merged_features [P//4, out_hidden_size], deepstack_features tuple of [P//4, out_hidden_size])``.
    """
    c = cfg or Qwen3VlVisionConfig()
    p_count = gh * gw
    x_patches = np.asarray(patches_p_hwc, dtype=np.float64).reshape(p_count, c.patch_flat_dim)
    w_patch = fold_qwen3vl_patch_embed_f32(weights["model.visual.patch_embed.proj.weight"]).astype(np.float64)
    b_patch = np.asarray(weights["model.visual.patch_embed.proj.bias"], dtype=np.float64)

    hidden = x_patches @ w_patch.T + b_patch[None, :]
    hidden = hidden + qwen3vl_vision_pos_embed_interpolate_fp64(
        weights["model.visual.pos_embed.weight"],
        gh,
        gw,
        num_grid_per_side=c.num_grid_per_side,
        spatial_merge_size=c.spatial_merge_size,
    )

    cos, sin = qwen3vl_vision_rope_cos_sin_fp64(
        gh,
        gw,
        head_dim=c.head_dim,
        rope_theta=c.rope_theta,
        spatial_merge_size=c.spatial_merge_size,
    )
    cos_b = cos[:, None, :]  # [P, 1, D_h]
    sin_b = sin[:, None, :]  # [P, 1, D_h]
    scale = 1.0 / math.sqrt(float(c.head_dim))

    def _run_merger(h_in: NDArray[np.float64], prefix: str, postshuffle_norm: bool) -> NDArray[np.float64]:
        if postshuffle_norm:
            h_m = _layernorm_fp64(
                h_in.reshape(-1, c.merged_hidden_size),
                weights[f"{prefix}.norm.weight"],
                weights[f"{prefix}.norm.bias"],
                eps=c.norm_eps,
            )
        else:
            h_m = _layernorm_fp64(
                h_in,
                weights[f"{prefix}.norm.weight"],
                weights[f"{prefix}.norm.bias"],
                eps=c.norm_eps,
            ).reshape(-1, c.merged_hidden_size)
        h_m = h_m @ np.asarray(weights[f"{prefix}.linear_fc1.weight"], dtype=np.float64).T + np.asarray(
            weights[f"{prefix}.linear_fc1.bias"], dtype=np.float64
        )[None, :]
        h_m = _gelu_erf_fp64(h_m)
        return h_m @ np.asarray(weights[f"{prefix}.linear_fc2.weight"], dtype=np.float64).T + np.asarray(
            weights[f"{prefix}.linear_fc2.bias"], dtype=np.float64
        )[None, :]

    deepstack_outs: list[NDArray[np.float64]] = []
    for layer_idx in range(c.depth):
        pfx = f"model.visual.blocks.{layer_idx}"
        # Self-attention
        xn = _layernorm_fp64(
            hidden,
            weights[f"{pfx}.norm1.weight"],
            weights[f"{pfx}.norm1.bias"],
            eps=c.norm_eps,
        )
        qkv = xn @ np.asarray(weights[f"{pfx}.attn.qkv.weight"], dtype=np.float64).T + np.asarray(
            weights[f"{pfx}.attn.qkv.bias"], dtype=np.float64
        )[None, :]
        qkv = qkv.reshape(p_count, 3, c.num_heads, c.head_dim)
        q = _apply_rotate_half_fp64(qkv[:, 0], cos_b, sin_b)  # [P, H, D_h]
        k = _apply_rotate_half_fp64(qkv[:, 1], cos_b, sin_b)
        v = qkv[:, 2]

        qh = np.transpose(q, (1, 0, 2))  # [H, P, D_h]
        kh = np.transpose(k, (1, 0, 2))
        vh = np.transpose(v, (1, 0, 2))
        scores = np.matmul(qh, np.swapaxes(kh, -1, -2)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.transpose(np.matmul(probs, vh), (1, 0, 2)).reshape(p_count, c.hidden_size)
        attn_out = attn_out @ np.asarray(weights[f"{pfx}.attn.proj.weight"], dtype=np.float64).T + np.asarray(
            weights[f"{pfx}.attn.proj.bias"], dtype=np.float64
        )[None, :]
        hidden = hidden + attn_out

        # MLP (gelu_pytorch_tanh)
        xn2 = _layernorm_fp64(
            hidden,
            weights[f"{pfx}.norm2.weight"],
            weights[f"{pfx}.norm2.bias"],
            eps=c.norm_eps,
        )
        h_fc1 = xn2 @ np.asarray(weights[f"{pfx}.mlp.linear_fc1.weight"], dtype=np.float64).T + np.asarray(
            weights[f"{pfx}.mlp.linear_fc1.bias"], dtype=np.float64
        )[None, :]
        h_mlp = _gelu_tanh_fp64(h_fc1) @ np.asarray(
            weights[f"{pfx}.mlp.linear_fc2.weight"], dtype=np.float64
        ).T + np.asarray(weights[f"{pfx}.mlp.linear_fc2.bias"], dtype=np.float64)[None, :]
        hidden = hidden + h_mlp

        if layer_idx in c.deepstack_visual_indexes:
            ds_idx = c.deepstack_visual_indexes.index(layer_idx)
            deepstack_outs.append(
                _run_merger(hidden, f"model.visual.deepstack_merger_list.{ds_idx}", postshuffle_norm=True)
            )

    merged = _run_merger(hidden, "model.visual.merger", postshuffle_norm=False)
    return merged, tuple(deepstack_outs)


def qwen3vl_mrope_positions_ti2i(
    prefix_before_vis: int,
    hm: int,
    wm: int,
    suffix_after_vis: int,
) -> NDArray[np.int32]:
    """Build exact 3D ``[seq_len, 3]`` (T, H, W) M-RoPE coordinates for Qwen3-VL TI2I."""
    n_vis = hm * wm
    total = prefix_before_vis + n_vis + suffix_after_vis
    pos = np.empty((total, 3), dtype=np.int32)
    for i in range(prefix_before_vis):
        pos[i, :] = i
    if n_vis > 0:
        for idx in range(n_vis):
            r = idx // wm
            c = idx % wm
            pos[prefix_before_vis + idx, 0] = prefix_before_vis
            pos[prefix_before_vis + idx, 1] = prefix_before_vis + r
            pos[prefix_before_vis + idx, 2] = prefix_before_vis + c
        next_pos = prefix_before_vis + max(hm, wm)
    else:
        next_pos = prefix_before_vis
    for j in range(suffix_after_vis):
        pos[prefix_before_vis + n_vis + j, :] = next_pos + j
    return pos


def apply_qwen3vl_mrope_interleaved_fp64(
    x: NDArray[np.floating],
    pos_thw: NDArray[np.integer],
    *,
    rope_theta: float = 5_000_000.0,
    mrope_section: tuple[int, int, int] = (24, 20, 20),
) -> NDArray[np.float64]:
    """Apply exact Qwen3-VL interleaved 3D M-RoPE to ``x [S, H, head_dim]``."""
    arr = np.asarray(x, dtype=np.float64)
    pos = np.asarray(pos_thw, dtype=np.float64)  # [S, 3]
    head_dim = arr.shape[-1]
    n_pairs = head_dim // 2
    if sum(mrope_section) != n_pairs:
        raise ValueError(f"sum(mrope_section) ({sum(mrope_section)}) != head_dim//2 ({n_pairs})")
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))

    # Exact Qwen3VLTextRotaryEmbedding.recomposition_frequencies interleaved mapping:
    # pair p uses H when p % 3 == 1 and p < mrope_section[1]*3,
    #             W when p % 3 == 2 and p < mrope_section[2]*3,
    #             T otherwise.
    axis_for_pair = np.zeros(n_pairs, dtype=np.int32)
    h_lim = mrope_section[1] * 3
    w_lim = mrope_section[2] * 3
    for p in range(n_pairs):
        if (p % 3) == 1 and p < h_lim:
            axis_for_pair[p] = 1
        elif (p % 3) == 2 and p < w_lim:
            axis_for_pair[p] = 2
        else:
            axis_for_pair[p] = 0

    angles = pos[:, axis_for_pair] * inv_freq[None, :]  # [S, n_pairs]
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)[:, None, :]
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)[:, None, :]
    return _apply_rotate_half_fp64(arr, cos, sin)


__all__ = [
    "Qwen3VlVisionConfig",
    "apply_qwen3vl_mrope_interleaved_fp64",
    "fold_qwen3vl_patch_embed_bf16",
    "fold_qwen3vl_patch_embed_f32",
    "qwen3vl_mrope_positions_ti2i",
    "qwen3vl_vision_forward_fp64",
    "qwen3vl_vision_pos_embed_interpolate_fp64",
    "qwen3vl_vision_rope_cos_sin_fp64",
    "unpatch_merge2x2_to_rgba_nchw_fp64",
]
