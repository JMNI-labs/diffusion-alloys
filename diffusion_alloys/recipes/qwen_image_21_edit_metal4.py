"""Metal 4 / MSL 4.1 Vision Encoder (Qwen3-VL 27L ViT + 16x RGBA VAE Encoder) & TI2I Edit Kernels.

Pure Python/NumPy + ``smelt`` + ``grain`` implementation (zero ``torch``, ``diffusers``,
``transformers``, or ``alloys`` imports) extending ``qwen_image_21_metal4`` with native
image editing (``POST /v1/images/edits`` and multi-turn conversational edits in
``POST /v1/chat/completions``):

- **``ProgramKind.VISION`` (executed only when reference image(s) are provided):**
  1. Runs the 27-layer ``Qwen3-VL`` Vision Transformer (``model.visual.*``) on ``forge``'s
     staged ``ImageTensor`` (``[-1, 1]`` f32 RGB in 2x2 spatial-merge block order) with
     exact ``align_corners=True`` bilinear ``48x48`` ``pos_embed``, 2D axial Vision RoPE,
     bidirectional FP32-softmax FlashAttention (``head_dim=72``), ``gelu_pytorch_tanh``
     MLP, final 2x2 ``merger``, and all 3 ``deepstack_merger_list`` feature maps
     (blocks 8, 16, 24).
  2. Unpatches the same ``ImageTensor`` into 4-channel RGBA NCHW (``A=+1.0``) and runs
     ``AutoencoderKLQwenImage21`` 16x spatial VAE encoder (``encoder.*`` + ``quant_conv``,
     exact ``ZeroPad2d((0,1,0,1))`` stride-2 downsampling + single-frame ``AvgDown3D``
     residual shortcuts + mid-block self-attention) -> writes normalized 64-channel
     reference image latents ``[gh*gw, 64]`` into ``STATE_ROWS``.
- **TI2I ``DIFFUSION_ENCODE`` (zero overhead on T2I when ``grid_thw[3] == 0``):**
  - Splices ViT embeddings at ``<|image_pad|>`` slots, applies exact Qwen3-VL interleaved
    3D M-RoPE (``mrope_section=[24, 20, 20]``), injects DeepStack visual features after
    Qwen3-VL-8B decoder layers ``0, 1, 2``, interleaves ``[txt_before | ref_latents | txt_after]``
    into the 32L DiT prefix at ``t=0`` with exact block-causal attention (``HYBRID`` for
    ``[txt_before | ref_latents]`` + causal tail for ``txt_after``), and populates the
    prefix KV cache once for the unchanged 8-step ``DIFFUSION_DENOISE`` loop.
"""

from __future__ import annotations

import struct
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.safetensors_io import f32_to_bf16_bytes
from diffusion_alloys.components.state import align_up
from diffusion_alloys.components.vae_qwen21 import (
    BF16_ROW_ALIGN_ELEMS,
    Qwen21VaeConfig,
    align_up_elems,
    pack_conv2d_weight_for_im2col_bf16,
    plan_qwen21_vae_encoder_weights,
)
from diffusion_alloys.components.vit_qwen3vl import (
    Qwen3VlVisionConfig,
    fold_qwen3vl_patch_embed_bf16,
)

# Exact Qwen3-VL TI2I token IDs verified against Qwen/Qwen-Image-2.1-Turbo/processor/tokenizer.json:
# "<image1><|vision_start|>" -> [27, 1805, 16, 29, 151652] (5 tokens)
QWEN21_IMAGE1_TAG_TOKEN_IDS: tuple[int, ...] = (27, 1805, 16, 29, 151652)
QWEN21_IMAGE_PAD_TOKEN_ID: int = 151655
QWEN21_VISION_END_TOKEN_ID: int = 151653
QWEN21_MROPE_SECTIONS: tuple[int, int, int] = (24, 20, 20)

# Maximum horizontal strip height for high-res VAE encoder convs (bounds im2col scratch)
VAE_ENC_STRIP_MAX_H: int = 128

# ---------------------------------------------------------------------------
# Zero-warning MSL 4.1 Vision + VAE Encoder + TI2I Encode Kernels
# ---------------------------------------------------------------------------

QWEN21_EDIT_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/abi/diffusion.h"
#include "grain/abi/linear.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/state.h"

using namespace metal;

// Exact FP32 error function (Abramowitz & Stegun 7.1.26, max |err| < 1.5e-7).
GRAIN_INLINE float qwen21_erf_f32(float x) {
    const float ax = fabs(x);
    if (ax >= 6.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
         0.254829592f) * t;
    const float y = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

GRAIN_INLINE float qwen21_gelu_tanh_f32(float x) {
    const float k0 = 0.7978845608f; // sqrt(2/pi)
    const float arg = clamp(k0 * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(arg));
}

GRAIN_INLINE float qwen21_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + qwen21_erf_f32(x * 0.7071067811865475f));
}

struct Qwen21VisPrepParams {
    uint32_t max_patches;
    uint32_t patch_dim;
    uint32_t D_v;
    uint32_t MLP_v;
    uint32_t text_H;
    uint32_t patch_size;
    uint32_t vae_num_levels;   // len(dim_mult) (5 for 16x VAE)
    uint32_t num_vae_gemms;    // number of dynamic VAE encoder GEMM specs
    uint32_t vae_mid_c;        // dims[-1] (768 for prod)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen21VisPrepParams) == 48, "Qwen21VisPrepParams must be 48 bytes");

struct Qwen21VitElemParams {
    uint32_t max_rows;
    uint32_t dim;
    uint32_t aux0;   // e.g. G=48, num_heads, row_div_shift, act_mode
    uint32_t aux1;   // e.g. head_dim, add_res
    float    fparam; // e.g. eps, rope_theta, sm_scale
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen21VitElemParams) == 32, "Qwen21VitElemParams must be 32 bytes");

struct Qwen21VaeEncLevelParams {
    uint32_t level;
    uint32_t C_in;
    uint32_t C_out;
    uint32_t k_size;     // 1 or 3
    uint32_t pad_mode;   // 0=pad0/s1, 1=pad1/s1, 2=ZeroPad(0,1,0,1)/s2
    uint32_t y_start;    // output row start for strip
    uint32_t strip_max;  // max rows in this strip
    uint32_t out_stride; // K_aligned (im2col) or add_res (scatter)
    uint32_t level_out;  // output resolution level
    uint32_t factor_t;   // AvgDown3D factor_t (1 or 2)
    uint32_t factor_s;   // AvgDown3D factor_s (1 or 2)
    float    eps;
};
static_assert(sizeof(Qwen21VaeEncLevelParams) == 48, "Qwen21VaeEncLevelParams must be 48 bytes");

struct Qwen21Ti2iPrepParams {
    uint32_t max_vlm_toks;
    uint32_t max_prefix_toks;
    uint32_t max_txt_toks;        // s_txt (caps txt_dit_len & len_after <= s_txt)
    uint32_t prefix_tok_cnt;      // 17 (14 sys + 3 user\n)
    uint32_t img_tag_cnt;         // 5 (<image1><|vision_start|>)
    uint32_t suffix_tok_cnt;      // 5 (<|im_end|>\n<|im_start|>assistant\n)
    uint32_t drop_idx;            // 14
    uint32_t lat_h;
    uint32_t lat_w;
    uint32_t text_H;
    uint32_t text_FFN;
    uint32_t text_num_q_heads;
    uint32_t text_num_kv_heads;
    uint32_t text_head_dim;
    uint32_t dit_H;
    uint32_t dit_FFN;
    uint32_t dit_num_heads;
    uint32_t dit_head_dim;
    uint32_t axis_d0;
    uint32_t axis_d1;
    uint32_t axis_d2;
    float    dit_eps;
    uint32_t gemm_dn_flags;
    uint32_t max_patches;
    uint32_t latent_channels;
    int32_t  image_pad_token_id;  // QWEN21_IMAGE_PAD_TOKEN_ID (151655)
    int32_t  vision_end_token_id; // QWEN21_VISION_END_TOKEN_ID (151653)
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21Ti2iPrepParams) == 112, "Qwen21Ti2iPrepParams must be 112 bytes");

struct Qwen21MropeParams {
    uint32_t max_rows;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t q_stride;
    uint32_t k_stride;
    uint32_t h_lim;       // mrope_section[1] * 3 (60)
    uint32_t w_lim;       // mrope_section[2] * 3 (60)
    float    eps;
    float    rope_theta;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21MropeParams) == 48, "Qwen21MropeParams must be 48 bytes");

struct Qwen21SpliceParams {
    uint32_t max_vis_toks;
    uint32_t text_H;
    uint32_t insert_offset; // 22 (17 + 5)
    uint32_t add_mode;      // 0=replace (vision_features), 1=add in-place (deepstack)
};
static_assert(sizeof(Qwen21SpliceParams) == 16, "Qwen21SpliceParams must be 16 bytes");

struct Qwen21InterleaveParams {
    uint32_t max_prefix;
    uint32_t dit_H;
    uint32_t text_H;
    uint32_t drop_idx;
};
static_assert(sizeof(Qwen21InterleaveParams) == 16, "Qwen21InterleaveParams must be 16 bytes");

struct Qwen21TailAttnParams {
    uint32_t max_tail;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t dit_H;
    float    sm_scale;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen21TailAttnParams) == 32, "Qwen21TailAttnParams must be 32 bytes");

struct Qwen21EditFusedAdaLnParams {
    uint32_t M;
    uint32_t H;
    float    eps;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21EditFusedAdaLnParams) == 16, "Qwen21EditFusedAdaLnParams must be 16 bytes");

// ===========================================================================
// 1. ProgramKind.VISION Prep: patch ViT + dynamic VAE Encoder GEMM params
// ===========================================================================
// vae_gemm_specs: uint32_t[num_vae_gemms * 5] = (level_out, y_start, strip_max, N, K)
// enc_level_dims: uint32_t[8 * 4] = [H_l, W_l, H_l * W_l, 0] per level 0..vae_num_levels-1
// vis_runtime_params: 64 B per slot:
//   0: vit patch_embed [P, D_v, patch_dim]
//   1: vit qkv         [P, 3*D_v, D_v]
//   2: vit proj        [P, D_v, D_v]
//   3: vit fc1         [P, MLP_v, D_v]
//   4: vit fc2         [P, D_v, MLP_v]
//   5: vit merger fc1  [V, 4*D_v, 4*D_v]
//   6: vit merger fc2  [V, text_H, 4*D_v]
//   7: vae mid QK^T    [HW_last, HW_last, vae_mid_c]
//   8: vae mid PV      [HW_last, vae_mid_c, HW_last]
//   9 + i: dynamic VAE encoder conv GEMM i
[[kernel]] void qwen21_vit_prep_params(
    device const int32_t*      grid_thw           [[buffer(0)]], // [t, gh, gw, patch_count]
    device const uint32_t*     vae_gemm_specs     [[buffer(1)]],
    device uint32_t*           enc_level_dims     [[buffer(2)]], // [8 * 4]
    device uint8_t*            vis_runtime_params [[buffer(3)]], // [(9 + num_vae_gemms) * 64]
    constant Qwen21VisPrepParams& p               [[buffer(4)]],
    uint tid                                      [[thread_index_in_threadgroup]])
{
    const uint gh = (grid_thw[1] > 0) ? uint(grid_thw[1]) : 0u;
    const uint gw = (grid_thw[2] > 0) ? uint(grid_thw[2]) : 0u;
    const uint raw_pc = (grid_thw[3] > 0) ? uint(grid_thw[3]) : (gh * gw);
    const uint pc = min(raw_pc, p.max_patches);
    const uint vis_toks = pc >> 2u;
    const uint merged_D = p.D_v * 4u;

    // Level 0 = (gh * patch_size, gw * patch_size); each subsequent level halves H, W.
    if (tid == 0u) {
        uint h_cur = gh * p.patch_size;
        uint w_cur = gw * p.patch_size;
        for (uint l = 0u; l < 8u; ++l) {
            if (l < p.vae_num_levels) {
                enc_level_dims[l * 4u + 0u] = h_cur;
                enc_level_dims[l * 4u + 1u] = w_cur;
                enc_level_dims[l * 4u + 2u] = h_cur * w_cur;
                enc_level_dims[l * 4u + 3u] = 0u;
                h_cur = (h_cur > 1u) ? (h_cur >> 1u) : h_cur;
                w_cur = (w_cur > 1u) ? (w_cur >> 1u) : w_cur;
            } else {
                enc_level_dims[l * 4u + 0u] = 0u;
                enc_level_dims[l * 4u + 1u] = 0u;
                enc_level_dims[l * 4u + 2u] = 0u;
                enc_level_dims[l * 4u + 3u] = 0u;
            }
        }

        auto write_gemm = [&](uint slot, uint M, uint N, uint K) {
            auto* g = reinterpret_cast<device GrainGemmParams*>(vis_runtime_params + slot * 64u);
            g->M = M; g->N = N; g->K = K;
            g->A_stride = K; g->B_stride = K; g->C_stride = N;
            g->A_scale_stride = 0u; g->B_scale_stride = 0u;
        };
        write_gemm(0u, pc, p.D_v, p.patch_dim);
        write_gemm(1u, pc, 3u * p.D_v, p.D_v);
        write_gemm(2u, pc, p.D_v, p.D_v);
        write_gemm(3u, pc, p.MLP_v, p.D_v);
        write_gemm(4u, pc, p.D_v, p.MLP_v);
        write_gemm(5u, vis_toks, merged_D, merged_D);
        write_gemm(6u, vis_toks, p.text_H, merged_D);
        const uint last_l = (p.vae_num_levels > 0u) ? (p.vae_num_levels - 1u) : 0u;
        const uint hw_last = enc_level_dims[last_l * 4u + 2u];
        write_gemm(7u, hw_last, hw_last, p.vae_mid_c);
        write_gemm(8u, hw_last, p.vae_mid_c, hw_last);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint i = tid; i < p.num_vae_gemms; i += 256u) {
        const uint l_out = vae_gemm_specs[i * 5u + 0u];
        const uint y0 = vae_gemm_specs[i * 5u + 1u];
        const uint smax = vae_gemm_specs[i * 5u + 2u];
        const uint N = vae_gemm_specs[i * 5u + 3u];
        const uint K = vae_gemm_specs[i * 5u + 4u];
        const uint h_l = enc_level_dims[l_out * 4u + 0u];
        const uint w_l = enc_level_dims[l_out * 4u + 1u];
        const uint sh = (y0 < h_l) ? min(smax, h_l - y0) : 0u;
        const uint M = sh * w_l;
        auto* g = reinterpret_cast<device GrainGemmParams*>(vis_runtime_params + (9u + i) * 64u);
        g->M = M; g->N = N; g->K = K;
        g->A_stride = K; g->B_stride = K; g->C_stride = N;
        g->A_scale_stride = 0u; g->B_scale_stride = 0u;
    }
}

// ===========================================================================
// 2. Qwen3-VL ViT Kernels
// ===========================================================================
[[kernel]] void qwen21_vit_f32_to_bf16_patches(
    device const float*             image_tensor [[buffer(0)]],
    device const int32_t*           grid_thw     [[buffer(1)]],
    device bfloat*                  patches_bf16 [[buffer(2)]],
    constant Qwen21VitElemParams&   p            [[buffer(3)]], // max_rows=max_patches, dim=patch_dim
    uint gid                                     [[thread_position_in_grid]])
{
    const ulong total = ulong(p.max_rows) * ulong(p.dim);
    const ulong idx = ulong(gid);
    if (idx >= total || p.dim == 0u) return;
    const uint row = uint(idx / ulong(p.dim));
    const uint pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_rows) : 0u;
    patches_bf16[idx] = (row < pc) ? bfloat(image_tensor[idx]) : bfloat(0.0f);
}

// Add patch_embed bias + exact align_corners=True bilinear pos_embed in 2x2 merge order.
[[kernel]] void qwen21_vit_add_bias_pos_embed_bf16(
    device const bfloat*            patch_out  [[buffer(0)]],
    device const bfloat*            patch_bias [[buffer(1)]],
    device const bfloat*            pos_embed  [[buffer(2)]], // [G*G, D_v]
    device const int32_t*           grid_thw   [[buffer(3)]],
    device bfloat*                  x_out      [[buffer(4)]],
    constant Qwen21VitElemParams&   p          [[buffer(5)]], // max_rows=max_patches, dim=D_v, aux0=G
    uint2 gid                                  [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint row = gid.y;
    if (row >= p.max_rows || d >= p.dim) return;
    const int gh_i = grid_thw[1];
    const int gw_i = grid_thw[2];
    const uint pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_rows) : 0u;
    const ulong off = ulong(row) * ulong(p.dim) + ulong(d);
    if (row >= pc || gh_i < 2 || gw_i < 2 || p.aux0 == 0u) {
        x_out[off] = bfloat(0.0f);
        return;
    }
    const uint wm = uint(gw_i) >> 1u;
    const uint blk = row >> 2u;
    const uint sub = row & 3u;
    const uint by = blk / wm;
    const uint bx = blk - by * wm;
    const uint py = (by << 1u) + (sub >> 1u);
    const uint px = (bx << 1u) + (sub & 1u);

    const uint G = p.aux0;
    const float yc = (gh_i > 1) ? (float(py) * float(G - 1u) / float(gh_i - 1)) : 0.0f;
    const float xc = (gw_i > 1) ? (float(px) * float(G - 1u) / float(gw_i - 1)) : 0.0f;
    const uint y0 = min(uint(floor(yc)), G - 1u);
    const uint x0 = min(uint(floor(xc)), G - 1u);
    const uint y1 = min(y0 + 1u, G - 1u);
    const uint x1 = min(x0 + 1u, G - 1u);
    const float wy = yc - float(y0);
    const float wx = xc - float(x0);

    const float p00 = float(pos_embed[ulong(y0 * G + x0) * ulong(p.dim) + ulong(d)]);
    const float p01 = float(pos_embed[ulong(y0 * G + x1) * ulong(p.dim) + ulong(d)]);
    const float p10 = float(pos_embed[ulong(y1 * G + x0) * ulong(p.dim) + ulong(d)]);
    const float p11 = float(pos_embed[ulong(y1 * G + x1) * ulong(p.dim) + ulong(d)]);
    const float pe = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01)
                   + wy * ((1.0f - wx) * p10 + wx * p11);
    x_out[off] = bfloat(float(patch_out[off]) + float(patch_bias[d]) + pe);
}

// Two-pass FP32 LayerNorm (weight + bias); aux0 = row_div_shift (0 for P, 2 for P/4).
[[kernel]] void qwen21_vit_layernorm_bf16(
    device const bfloat*            x        [[buffer(0)]],
    device const bfloat*            weight   [[buffer(1)]],
    device const bfloat*            bias     [[buffer(2)]],
    device const int32_t*           grid_thw [[buffer(3)]],
    device bfloat*                  y        [[buffer(4)]],
    constant Qwen21VitElemParams&   p        [[buffer(5)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    const uint D = p.dim;
    if (row >= p.max_rows || D == 0u) return;
    const uint pc = (grid_thw[3] > 0) ? uint(grid_thw[3]) : 0u;
    const uint active = min(pc >> p.aux0, p.max_rows);
    const ulong base = ulong(row) * ulong(D);
    if (row >= active) {
        for (uint d = tid; d < D; d += 256u) y[base + d] = bfloat(0.0f);
        return;
    }

    threadgroup float tg_buf[8];
    float psum = 0.0f;
    for (uint d = tid; d < D; d += 256u) psum += float(x[base + d]);
    const float ssum = simd_sum(psum);
    if (lane == 0u) tg_buf[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tot = simd_sum((lane < 8u) ? tg_buf[lane] : 0.0f);
        if (lane == 0u) tg_buf[0] = tot / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_buf[0];

    float pvar = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float diff = float(x[base + d]) - mean;
        pvar = fma(diff, diff, pvar);
    }
    const float svar = simd_sum(pvar);
    if (lane == 0u) tg_buf[simd_id] = svar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float tot = simd_sum((lane < 8u) ? tg_buf[lane] : 0.0f);
        if (lane == 0u) tg_buf[0] = rsqrt(tot / float(D) + p.fparam);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_buf[0];

    for (uint d = tid; d < D; d += 256u) {
        const float norm = (float(x[base + d]) - mean) * inv_std;
        y[base + d] = bfloat(fma(norm, float(weight[d]), float(bias[d])));
    }
}

// Fused QKV bias + 2D axial Vision RoPE (rotate_half) on Q & K.
// Dispatch: grid = (div_ceil(D_v/2, 256), max_patches, 1), tg = (256, 1, 1)
[[kernel]] void qwen21_vit_qkv_bias_rope2d_bf16(
    device bfloat*                  qkv      [[buffer(0)]], // [max_patches, 3*D_v]
    device const bfloat*            bias     [[buffer(1)]], // [3*D_v]
    device const int32_t*           grid_thw [[buffer(2)]],
    constant Qwen21VitElemParams&   p        [[buffer(3)]], // max_rows, dim=D_v, aux0=H, aux1=head_dim, fparam=rope_theta
    uint2 gid                                [[thread_position_in_grid]])
{
    const uint half_d = p.aux1 >> 1u;
    const uint total_pairs = p.aux0 * half_d;
    const uint idx = gid.x;
    const uint row = gid.y;
    if (row >= p.max_rows || idx >= total_pairs || half_d < 2u) return;

    const int gw_i = grid_thw[2];
    const uint pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_rows) : 0u;
    if (row >= pc || gw_i < 2) return;

    const uint h = idx / half_d;
    const uint j = idx - h * half_d;
    const uint quarter = half_d >> 1u;

    const uint wm = uint(gw_i) >> 1u;
    const uint blk = row >> 2u;
    const uint sub = row & 3u;
    const uint by = blk / wm;
    const uint bx = blk - by * wm;
    const uint py = (by << 1u) + (sub >> 1u);
    const uint px = (bx << 1u) + (sub & 1u);

    const float coord = (j < quarter) ? float(py) : float(px);
    const uint pair_idx = (j < quarter) ? j : (j - quarter);
    const float inv_freq = pow(p.fparam, -2.0f * float(pair_idx) / float(half_d));
    const float angle = coord * inv_freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const uint D = p.dim;
    const ulong row_base = ulong(row) * ulong(3u * D);
    const uint hd_off = h * p.aux1;

    // Q
    {
        const ulong q_off = row_base + ulong(hd_off);
        const float q0 = float(qkv[q_off + j]) + float(bias[hd_off + j]);
        const float q1 = float(qkv[q_off + j + half_d]) + float(bias[hd_off + j + half_d]);
        qkv[q_off + j] = bfloat(q0 * c - q1 * s);
        qkv[q_off + j + half_d] = bfloat(q1 * c + q0 * s);
    }
    // K
    {
        const ulong k_off = row_base + ulong(D + hd_off);
        const uint kb_off = D + hd_off;
        const float k0 = float(qkv[k_off + j]) + float(bias[kb_off + j]);
        const float k1 = float(qkv[k_off + j + half_d]) + float(bias[kb_off + j + half_d]);
        qkv[k_off + j] = bfloat(k0 * c - k1 * s);
        qkv[k_off + j + half_d] = bfloat(k1 * c + k0 * s);
    }
    // V (bias only)
    {
        const ulong v_off = row_base + ulong(2u * D + hd_off);
        const uint vb_off = 2u * D + hd_off;
        qkv[v_off + j] = bfloat(float(qkv[v_off + j]) + float(bias[vb_off + j]));
        qkv[v_off + j + half_d] = bfloat(float(qkv[v_off + j + half_d]) + float(bias[vb_off + j + half_d]));
    }
}

// Bidirectional FP32-softmax FlashAttention for Vision (supports any head_dim <= 128, e.g. 72).
// Dispatch: grid = (num_heads, div_ceil(max_patches, 8), 1), tg = (256, 1, 1)
[[kernel]] void qwen21_vit_sdpa_bf16(
    device const bfloat*            qkv      [[buffer(0)]], // [max_patches, 3*D_v]
    device const int32_t*           grid_thw [[buffer(1)]],
    device bfloat*                  attn_out [[buffer(2)]], // [max_patches, D_v]
    constant Qwen21VitElemParams&   p        [[buffer(3)]], // max_rows, dim=D_v, aux0=H, aux1=head_dim, fparam=scale
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    constexpr uint kTileK = 32u;
    constexpr uint kMaxHd = 128u;
    const uint h = tgid.x;
    const uint num_heads = p.aux0;
    const uint head_dim = p.aux1;
    const uint D = p.dim;
    if (h >= num_heads || head_dim == 0u || head_dim > kMaxHd) return;

    const uint pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_rows) : 0u;
    const uint q_base = tgid.y * 8u;
    const uint q_idx = q_base + simd_id;
    const uint n_regs = (head_dim + 31u) >> 5u;

    if (q_base >= pc) {
        if (q_idx < p.max_rows) {
            const ulong out_row = ulong(q_idx) * ulong(D) + ulong(h * head_dim);
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = r * 32u + lane;
                if (d < head_dim) attn_out[out_row + d] = bfloat(0.0f);
            }
        }
        return;
    }

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool q_active = (q_idx < pc);
    if (q_active) {
        const ulong q_row = ulong(q_idx) * ulong(3u * D) + ulong(h * head_dim);
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = r * 32u + lane;
            if (d < head_dim) q_reg[r] = float(qkv[q_row + d]);
        }
    }

    threadgroup bfloat tg_k[kTileK * kMaxHd];
    threadgroup bfloat tg_v[kTileK * kMaxHd];
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint k0 = 0u; k0 < pc; k0 += kTileK) {
        const uint k_end = min(k0 + kTileK, pc);
        const uint k_len = k_end - k0;
        const uint tile_elems = k_len * head_dim;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            const uint kt = idx / head_dim;
            const uint kd = idx - kt * head_dim;
            const ulong kv_row = ulong(k0 + kt) * ulong(3u * D) + ulong(h * head_dim);
            tg_k[kt * kMaxHd + kd] = qkv[kv_row + D + kd];
            tg_v[kt * kMaxHd + kd] = qkv[kv_row + 2u * D + kd];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_active) {
            for (uint kt = 0u; kt < k_len; ++kt) {
                float p_dot = 0.0f;
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = r * 32u + lane;
                    if (d < head_dim) p_dot = fma(q_reg[r], float(tg_k[kt * kMaxHd + d]), p_dot);
                }
                const float score = simd_sum(p_dot) * p.fparam;
                const float new_m = max(m_i, score);
                const float alpha = isfinite(m_i) ? exp(m_i - new_m) : 0.0f;
                const float beta = exp(score - new_m);
                l_i = fma(l_i, alpha, beta);
                m_i = new_m;
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = r * 32u + lane;
                    if (d < head_dim) {
                        o_reg[r] = fma(o_reg[r], alpha, beta * float(tg_v[kt * kMaxHd + d]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < p.max_rows) {
        const ulong out_row = ulong(q_idx) * ulong(D) + ulong(h * head_dim);
        const float inv_l = (q_active && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = r * 32u + lane;
            if (d < head_dim) attn_out[out_row + d] = bfloat(o_reg[r] * inv_l);
        }
    }
}

// Fused bias + optional activation (0=none, 1=gelu_tanh, 2=gelu_erf) + optional residual add.
// aux0 = (act_mode & 3) | ((row_div_shift & 3) << 2); aux1 = add_res (0 or 1).
[[kernel]] void qwen21_vit_bias_act_res_bf16(
    device const bfloat*            src      [[buffer(0)]],
    device const bfloat*            bias     [[buffer(1)]],
    device const bfloat*            res      [[buffer(2)]],
    device const int32_t*           grid_thw [[buffer(3)]],
    device bfloat*                  dst      [[buffer(4)]],
    constant Qwen21VitElemParams&   p        [[buffer(5)]],
    uint2 gid                                [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint row = gid.y;
    if (row >= p.max_rows || d >= p.dim) return;
    const uint act_mode = p.aux0 & 3u;
    const uint div_shift = (p.aux0 >> 2u) & 3u;
    const uint pc = (grid_thw[3] > 0) ? uint(grid_thw[3]) : 0u;
    const uint active = min(pc >> div_shift, p.max_rows);
    const ulong off = ulong(row) * ulong(p.dim) + ulong(d);
    if (row >= active) {
        dst[off] = bfloat(0.0f);
        return;
    }
    float v = float(src[off]) + float(bias[d]);
    if (act_mode == 1u) v = qwen21_gelu_tanh_f32(v);
    else if (act_mode == 2u) v = qwen21_gelu_erf_f32(v);
    if (p.aux1 != 0u) v += float(res[off]);
    dst[off] = bfloat(v);
}

// ===========================================================================
// 3. Dynamic 16x RGBA VAE Encoder Kernels
// ===========================================================================
// Unpatch forge's 2x2-merged [P, ps, ps, 3] f32 [-1, 1] -> [4, H, W] NCHW BF16 (A=+1.0).
[[kernel]] void qwen21_unpatch_image_to_rgba_nchw_bf16(
    device const float*             image_tensor [[buffer(0)]],
    device const int32_t*           grid_thw     [[buffer(1)]],
    device bfloat*                  out_nchw     [[buffer(2)]],
    constant Qwen21VitElemParams&   p            [[buffer(3)]], // max_rows=max_patches, aux0=patch_size
    uint gid                                     [[thread_position_in_grid]])
{
    const uint ps = p.aux0;
    const uint gh = (grid_thw[1] > 0) ? uint(grid_thw[1]) : 0u;
    const uint gw = (grid_thw[2] > 0) ? uint(grid_thw[2]) : 0u;
    const uint pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_rows) : 0u;
    const uint pp = ps * ps;
    const ulong total_px = ulong(pc) * ulong(pp);
    const ulong idx = ulong(gid);
    if (idx >= total_px || gh < 2u || gw < 2u || ps == 0u) return;

    const uint row = uint(idx / ulong(pp));
    const uint pix = uint(idx - ulong(row) * ulong(pp));
    const uint dy = pix / ps;
    const uint dx = pix - dy * ps;

    const uint wm = gw >> 1u;
    const uint blk = row >> 2u;
    const uint sub = row & 3u;
    const uint by = blk / wm;
    const uint bx = blk - by * wm;
    const uint py = (by << 1u) + (sub >> 1u);
    const uint px = (bx << 1u) + (sub & 1u);

    const uint H = gh * ps;
    const uint W = gw * ps;
    const ulong HW = ulong(H) * ulong(W);
    const ulong dst_px = ulong(py * ps + dy) * ulong(W) + ulong(px * ps + dx);
    const ulong src_base = idx * 3ull;

    out_nchw[0ull * HW + dst_px] = bfloat(image_tensor[src_base + 0ull]);
    out_nchw[1ull * HW + dst_px] = bfloat(image_tensor[src_base + 1ull]);
    out_nchw[2ull * HW + dst_px] = bfloat(image_tensor[src_base + 2ull]);
    out_nchw[3ull * HW + dst_px] = bfloat(1.0f);
}

// Dynamic-HW channel-first RMSNorm (+ optional SiLU: out_stride == 1 -> SiLU) for VAE encoder.
[[kernel]] void qwen21_vae_enc_rmsnorm_silu_bf16(
    device const bfloat*             x              [[buffer(0)]],
    device const float*              gamma          [[buffer(1)]],
    device const uint32_t*           enc_level_dims [[buffer(2)]],
    device bfloat*                   y              [[buffer(3)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(4)]],
    uint gid                                        [[thread_position_in_grid]])
{
    const uint HW = enc_level_dims[p.level * 4u + 2u];
    if (gid >= HW || p.C_in == 0u) return;
    const uint C = p.C_in;
    float ss = 0.0f;
    for (uint c = 0u; c < C; ++c) {
        const float v = float(x[ulong(c) * ulong(HW) + ulong(gid)]);
        ss = fma(v, v, ss);
    }
    const float scale = sqrt(float(C)) / max(sqrt(ss), p.eps);
    const bool do_silu = (p.out_stride != 0u);
    for (uint c = 0u; c < C; ++c) {
        const ulong off = ulong(c) * ulong(HW) + ulong(gid);
        float v = float(x[off]) * scale * gamma[c];
        if (do_silu) v = v / (1.0f + exp(-v));
        y[off] = bfloat(v);
    }
}

// Dynamic-HW striped im2col for VAE encoder supporting pad0/s1 (1x1), pad1/s1 (3x3), and
// exact ZeroPad2d((0,1,0,1)) + stride=2 (3x3 downsample).
// Dispatch: grid = (div_ceil(out_stride, 256), strip_max * max_W_l, 1), tg = (256, 1, 1)
[[kernel]] void qwen21_vae_enc_im2col_strip_bf16(
    device const bfloat*             in_nchw        [[buffer(0)]],
    device const uint32_t*           enc_level_dims [[buffer(1)]],
    device bfloat*                   out_col        [[buffer(2)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(3)]],
    uint2 tgid                                      [[threadgroup_position_in_grid]],
    uint tid                                        [[thread_index_in_threadgroup]])
{
    const uint H_in = enc_level_dims[p.level * 4u + 0u];
    const uint W_in = enc_level_dims[p.level * 4u + 1u];
    const uint H_out = enc_level_dims[p.level_out * 4u + 0u];
    const uint W_out = enc_level_dims[p.level_out * 4u + 1u];
    if (p.y_start >= H_out || W_out == 0u) return;

    const uint sh = min(p.strip_max, H_out - p.y_start);
    const uint m_strip = sh * W_out;
    const uint row = tgid.y;
    const uint col = tgid.x * 256u + tid;
    if (row >= m_strip || col >= p.out_stride) return;

    const uint khw = p.k_size * p.k_size;
    const uint k_col = p.C_in * khw;
    const ulong dst_off = ulong(row) * ulong(p.out_stride) + ulong(col);
    if (col >= k_col) {
        out_col[dst_off] = bfloat(0.0f);
        return;
    }

    const uint local_y = row / W_out;
    const uint ox = row - local_y * W_out;
    const uint oy = p.y_start + local_y;

    const uint kw = col % p.k_size;
    const uint tmp = col / p.k_size;
    const uint kh = tmp % p.k_size;
    const uint c = tmp / p.k_size;

    int ih, iw;
    if (p.pad_mode == 2u) {
        // Exact ZeroPad2d((left=0, right=1, top=0, bottom=1)) + stride=2
        ih = int(oy * 2u + kh);
        iw = int(ox * 2u + kw);
    } else if (p.pad_mode == 1u) {
        ih = int(oy) - 1 + int(kh);
        iw = int(ox) - 1 + int(kw);
    } else {
        ih = int(oy) + int(kh);
        iw = int(ox) + int(kw);
    }

    bfloat val = bfloat(0.0f);
    if (ih >= 0 && ih < int(H_in) && iw >= 0 && iw < int(W_in)) {
        const ulong hw_in = ulong(H_in) * ulong(W_in);
        val = in_nchw[ulong(c) * hw_in + ulong(uint(ih)) * ulong(W_in) + ulong(uint(iw))];
    }
    out_col[dst_off] = val;
}

// Dynamic-HW scatter [strip_M, C_out] -> NCHW [C_out, H_out, W_out] + bias (+ optional add_res).
[[kernel]] void qwen21_vae_enc_nhwc_bias_to_nchw_bf16(
    device const bfloat*             in_nhwc        [[buffer(0)]],
    device const float*              bias           [[buffer(1)]],
    device const uint32_t*           enc_level_dims [[buffer(2)]],
    device bfloat*                   out_nchw       [[buffer(3)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(4)]], // out_stride = add_res
    uint gid                                        [[thread_position_in_grid]])
{
    const uint H_out = enc_level_dims[p.level_out * 4u + 0u];
    const uint W_out = enc_level_dims[p.level_out * 4u + 1u];
    const uint HW_out = enc_level_dims[p.level_out * 4u + 2u];
    if (p.y_start >= H_out || W_out == 0u || p.C_out == 0u) return;

    const uint sh = min(p.strip_max, H_out - p.y_start);
    const uint m_strip = sh * W_out;
    const ulong total = ulong(m_strip) * ulong(p.C_out);
    const ulong idx = ulong(gid);
    if (idx >= total) return;

    const uint c = uint(idx % ulong(p.C_out));
    const uint m = uint(idx / ulong(p.C_out));
    const ulong hw_pos = ulong(p.y_start) * ulong(W_out) + ulong(m);
    const ulong dst_off = ulong(c) * ulong(HW_out) + hw_pos;

    float v = float(in_nhwc[idx]) + bias[c];
    if (p.out_stride != 0u) v += float(out_nchw[dst_off]);
    out_nchw[dst_off] = bfloat(v);
}

// Exact single-frame (T=1) QwenImage21AvgDown3D shortcut added into dst_nchw.
[[kernel]] void qwen21_vae_enc_avg_down3d_add_bf16(
    device const bfloat*             in_nchw        [[buffer(0)]],
    device const uint32_t*           enc_level_dims [[buffer(1)]],
    device bfloat*                   dst_nchw       [[buffer(2)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(3)]],
    uint gid                                        [[thread_position_in_grid]])
{
    const uint H_in = enc_level_dims[p.level * 4u + 0u];
    const uint W_in = enc_level_dims[p.level * 4u + 1u];
    const uint HW_in = enc_level_dims[p.level * 4u + 2u];
    const uint H_out = enc_level_dims[p.level_out * 4u + 0u];
    const uint W_out = enc_level_dims[p.level_out * 4u + 1u];
    const uint HW_out = enc_level_dims[p.level_out * 4u + 2u];
    const ulong total = ulong(p.C_out) * ulong(HW_out);
    const ulong idx = ulong(gid);
    if (idx >= total || W_out == 0u || p.factor_s == 0u || p.factor_t == 0u) return;

    const uint c_out = uint(idx / ulong(HW_out));
    const uint hw_pos = uint(idx - ulong(c_out) * ulong(HW_out));
    const uint oy = hw_pos / W_out;
    const uint ox = hw_pos - oy * W_out;

    const uint s2 = p.factor_s * p.factor_s;
    const uint total_factor = p.factor_t * s2;
    const uint group_size = (p.C_in * total_factor) / p.C_out;
    const uint t_real = p.factor_t - 1u;

    float acc = 0.0f;
    for (uint g = 0u; g < group_size; ++g) {
        const uint k = c_out * group_size + g;
        const uint sw = k % p.factor_s;
        const uint sh = (k / p.factor_s) % p.factor_s;
        const uint t_idx = (k / s2) % p.factor_t;
        if (t_idx == t_real) {
            const uint src_c = k / total_factor;
            const uint iy = oy * p.factor_s + sh;
            const uint ix = ox * p.factor_s + sw;
            if (iy < H_in && ix < W_in) {
                acc += float(in_nchw[ulong(src_c) * ulong(HW_in) + ulong(iy) * ulong(W_in) + ulong(ix)]);
            }
        }
    }
    dst_nchw[idx] = bfloat(float(dst_nchw[idx]) + acc / float(group_size));
}

// Dynamic-HW mid-block QKV split: [3C, HW] -> Q[HW, C], K[HW, C], Vt[C, HW]
[[kernel]] void qwen21_vae_enc_mid_split_qkv_bf16(
    device const bfloat*             qkv_nchw       [[buffer(0)]],
    device const uint32_t*           enc_level_dims [[buffer(1)]],
    device bfloat*                   q_out          [[buffer(2)]],
    device bfloat*                   k_out          [[buffer(3)]],
    device bfloat*                   vt_out         [[buffer(4)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(5)]],
    uint gid                                        [[thread_position_in_grid]])
{
    const uint HW = enc_level_dims[p.level * 4u + 2u];
    const uint C = p.C_in;
    const ulong total = ulong(HW) * ulong(C);
    const ulong idx = ulong(gid);
    if (idx >= total || C == 0u || HW == 0u) return;

    const uint hw = uint(idx / ulong(C));
    const uint c = uint(idx - ulong(hw) * ulong(C));
    q_out[idx] = qkv_nchw[ulong(c) * ulong(HW) + ulong(hw)];
    k_out[idx] = qkv_nchw[ulong(C + c) * ulong(HW) + ulong(hw)];
    vt_out[ulong(c) * ulong(HW) + ulong(hw)] = qkv_nchw[ulong(2u * C + c) * ulong(HW) + ulong(hw)];
}

// Dynamic-HW row softmax over [HW, HW] in-place with scale = 1/sqrt(C)
[[kernel]] void qwen21_vae_enc_mid_softmax_bf16(
    device bfloat*                   scores         [[buffer(0)]],
    device const uint32_t*           enc_level_dims [[buffer(1)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(2)]], // eps = scale
    uint tgid                                       [[threadgroup_position_in_grid]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint simd_id                                    [[simdgroup_index_in_threadgroup]],
    uint lane                                       [[thread_index_in_simdgroup]])
{
    const uint HW = enc_level_dims[p.level * 4u + 2u];
    if (tgid >= HW || HW == 0u) return;
    const ulong base = ulong(tgid) * ulong(HW);

    threadgroup float tg_buf[8];
    float local_max = -INFINITY;
    for (uint j = tid; j < HW; j += 256u) {
        local_max = max(local_max, float(scores[base + j]) * p.eps);
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) tg_buf[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float mx = simd_max((lane < 8u) ? tg_buf[lane] : -INFINITY);
        if (lane == 0u) tg_buf[0] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = tg_buf[0];

    float local_sum = 0.0f;
    for (uint j = tid; j < HW; j += 256u) {
        local_sum += exp(float(scores[base + j]) * p.eps - row_max);
    }
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) tg_buf[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float sm = simd_sum((lane < 8u) ? tg_buf[lane] : 0.0f);
        if (lane == 0u) tg_buf[0] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = tg_buf[0];

    for (uint j = tid; j < HW; j += 256u) {
        scores[base + j] = bfloat(exp(float(scores[base + j]) * p.eps - row_max) * inv_sum);
    }
}

// Dynamic-HW transpose [HW, C] -> NCHW [C, HW]
[[kernel]] void qwen21_vae_enc_mid_attn_to_nchw_bf16(
    device const bfloat*             in_hw_c        [[buffer(0)]],
    device const uint32_t*           enc_level_dims [[buffer(1)]],
    device bfloat*                   out_nchw       [[buffer(2)]],
    constant Qwen21VaeEncLevelParams& p             [[buffer(3)]],
    uint gid                                        [[thread_position_in_grid]])
{
    const uint HW = enc_level_dims[p.level * 4u + 2u];
    const uint C = p.C_in;
    const ulong total = ulong(HW) * ulong(C);
    const ulong idx = ulong(gid);
    if (idx >= total || C == 0u || HW == 0u) return;
    const uint hw = uint(idx / ulong(C));
    const uint c = uint(idx - ulong(hw) * ulong(C));
    out_nchw[ulong(c) * ulong(HW) + ulong(hw)] = in_hw_c[idx];
}

// Extract first z_dim channels (posterior mean) from quant_conv [2*z_dim, HW], normalize
// (mean - latents_mean) / latents_std, and pack row-major [HW, z_dim] into state.ref_latents.
[[kernel]] void qwen21_vae_enc_pack_ref_latents_bf16(
    device const bfloat*             quant_nchw     [[buffer(0)]], // [2*z_dim, HW]
    device const float*              latents_mean   [[buffer(1)]], // [z_dim]
    device const float*              latents_std    [[buffer(2)]], // [z_dim]
    device const uint32_t*           enc_level_dims [[buffer(3)]],
    device bfloat*                   ref_latents    [[buffer(4)]], // [HW, z_dim]
    constant Qwen21VaeEncLevelParams& p             [[buffer(5)]], // level=last_l, C_out=z_dim
    uint gid                                        [[thread_position_in_grid]])
{
    const uint HW = enc_level_dims[p.level * 4u + 2u];
    const uint z_dim = p.C_out;
    const ulong total = ulong(HW) * ulong(z_dim);
    const ulong idx = ulong(gid);
    if (idx >= total || z_dim == 0u) return;
    const uint hw = uint(idx / ulong(z_dim));
    const uint c = uint(idx - ulong(hw) * ulong(z_dim));
    const float raw = float(quant_nchw[ulong(c) * ulong(HW) + ulong(hw)]);
    ref_latents[idx] = bfloat((raw - latents_mean[c]) / latents_std[c]);
}

// ===========================================================================
// 4. Unified T2I + TI2I DIFFUSION_ENCODE Prep & Execution Kernels
// ===========================================================================
// Patches 26 runtime_params slots (64 B stride):
//   0..15: DiT prefix + target runtime params (exact match with T2I slots 0..15)
//   16: te_rms_p          (M = vlm_len)
//   17: te_prep_h_p       (M = vlm_len, K = text_H)
//   18: te_prep_ffn_p     (M = vlm_len, K = text_FFN)
//   19: te_qkv_p          (M = vlm_len, N = text_H + 2*kv_dim, K = text_H)
//   20: te_o_p            (M = vlm_len, N = text_H, K = text_H)
//   21: te_gu_p           (M = vlm_len, N = 2*text_FFN, K = text_H)
//   22: te_dn_p           (M = vlm_len, N = text_H, K = text_FFN)
//   23: te_attn_p         (S_q = S_kv = vlm_len, CAUSAL)
//   24: te_swiglu_p       (M = vlm_len, I = text_FFN)
//   25: dit_img_in_ref_p  (M = S_ref, N = dit_H, K = latent_channels)
[[kernel]] void qwen21_prep_ti2i_and_pos(
    device const uint32_t*           query_len_buf  [[buffer(0)]],
    device const uint32_t*           prompt_toks    [[buffer(1)]],
    device const int32_t*            prefix_toks    [[buffer(2)]], // 17 T2I prefix toks
    device const int32_t*            img_tag_toks   [[buffer(3)]], // 5 "<image1><|vision_start|>"
    device const int32_t*            suffix_toks    [[buffer(4)]], // 5 suffix toks
    device const int32_t*            grid_thw       [[buffer(5)]], // [t, gh, gw, patch_count]
    device int32_t*                  full_toks_out  [[buffer(6)]], // [max_vlm_toks]
    device int32_t*                  pos_mrope_out  [[buffer(7)]], // [max_vlm_toks * 3]
    device int32_t*                  pos_3d_txt_out [[buffer(8)]], // [max_prefix_toks * 3]
    device int32_t*                  pos_3d_img_out [[buffer(9)]], // [S_img * 3]
    device uint32_t*                 step_meta_out  [[buffer(10)]],// [16]
    device uint8_t*                  runtime_params [[buffer(11)]],// [26 * 64]
    constant Qwen21Ti2iPrepParams&   p              [[buffer(12)]],
    uint tid                                        [[thread_index_in_threadgroup]])
{
    const uint raw_pc = (grid_thw[3] > 0) ? min(uint(grid_thw[3]), p.max_patches) : 0u;
    const uint gh = (raw_pc > 0u && grid_thw[1] > 0) ? uint(grid_thw[1]) : 0u;
    const uint gw = (raw_pc > 0u && grid_thw[2] > 0) ? uint(grid_thw[2]) : 0u;
    const bool is_edit = (raw_pc > 0u && gh >= 2u && gw >= 2u);
    const uint S_ref = is_edit ? (gh * gw) : 0u;
    const uint V = is_edit ? (S_ref >> 2u) : 0u;
    const uint hm = gh >> 1u;
    const uint wm = gw >> 1u;

    const uint pre_vis = is_edit ? (p.prefix_tok_cnt + p.img_tag_cnt) : p.prefix_tok_cnt;
    const uint vis_end_cnt = is_edit ? 1u : 0u;
    const uint fixed_vlm = pre_vis + V + vis_end_cnt + p.suffix_tok_cnt;
    const uint max_user_vlm = (p.max_vlm_toks > fixed_vlm) ? (p.max_vlm_toks - fixed_vlm) : 0u;
    const uint len_before = (pre_vis > p.drop_idx) ? (pre_vis - p.drop_idx) : 0u;
    const uint fixed_txt = len_before + vis_end_cnt + p.suffix_tok_cnt;
    const uint max_user_txt = (p.max_txt_toks > fixed_txt) ? (p.max_txt_toks - fixed_txt) : 0u;
    const uint fixed_dit = fixed_txt + S_ref;
    const uint max_user_dit = (p.max_prefix_toks > fixed_dit) ? (p.max_prefix_toks - fixed_dit) : 0u;
    const uint user_len = min(query_len_buf[0], min(max_user_txt, min(max_user_vlm, max_user_dit)));

    const uint vlm_len = pre_vis + V + vis_end_cnt + user_len + p.suffix_tok_cnt;
    const uint len_after = vis_end_cnt + user_len + p.suffix_tok_cnt;
    const uint txt_dit_len = is_edit ? (len_before + len_after) : ((vlm_len > p.drop_idx) ? (vlm_len - p.drop_idx) : 1u);
    const uint prefix_len = is_edit ? (len_before + S_ref + len_after) : txt_dit_len;
    const uint S_img = p.lat_h * p.lat_w;
    const uint next_mrope = is_edit ? (pre_vis + max(hm, wm)) : pre_vis;

    // 1. Build VLM tokens + exact 3D M-RoPE coordinates
    for (uint i = tid; i < p.max_vlm_toks; i += 256u) {
        int32_t tok = 0;
        int32_t pt = 0, ph = 0, pw = 0;
        if (i < p.prefix_tok_cnt) {
            tok = prefix_toks[i];
            pt = ph = pw = int32_t(i);
        } else if (is_edit && i < pre_vis) {
            tok = img_tag_toks[i - p.prefix_tok_cnt];
            pt = ph = pw = int32_t(i);
        } else if (is_edit && i < pre_vis + V) {
            tok = p.image_pad_token_id;
            const uint v_idx = i - pre_vis;
            const uint r = v_idx / wm;
            const uint c = v_idx - r * wm;
            pt = int32_t(pre_vis);
            ph = int32_t(pre_vis + r);
            pw = int32_t(pre_vis + c);
        } else if (is_edit && i == pre_vis + V) {
            tok = p.vision_end_token_id;
            pt = ph = pw = int32_t(next_mrope);
        } else if (i < pre_vis + V + vis_end_cnt + user_len) {
            const uint u = i - (pre_vis + V + vis_end_cnt);
            tok = int32_t(prompt_toks[u]);
            const int32_t pos_v = int32_t(next_mrope + vis_end_cnt + u);
            pt = ph = pw = pos_v;
        } else if (i < vlm_len) {
            const uint s_i = i - (pre_vis + V + vis_end_cnt + user_len);
            tok = suffix_toks[s_i];
            const int32_t pos_v = int32_t(next_mrope + vis_end_cnt + user_len + s_i);
            pt = ph = pw = pos_v;
        }
        full_toks_out[i] = tok;
        pos_mrope_out[i * 3u + 0u] = pt;
        pos_mrope_out[i * 3u + 1u] = ph;
        pos_mrope_out[i * 3u + 2u] = pw;
    }

    // 2. Build 3D DiT prefix RoPE coordinates [txt_before | ref_latents | txt_after]
    const int32_t ref_h_shift = is_edit ? (int32_t(gh) - int32_t(gh >> 1u)) : 0;
    const int32_t ref_w_shift = is_edit ? (int32_t(gw) - int32_t(gw >> 1u)) : 0;
    const uint after_pos_base = is_edit ? (len_before + max(gh, gw)) : 0u;
    for (uint i = tid; i < p.max_prefix_toks; i += 256u) {
        int32_t f = 0, h = 0, w = 0;
        if (!is_edit) {
            f = h = w = int32_t(i);
        } else if (i < len_before) {
            f = h = w = int32_t(i);
        } else if (i < len_before + S_ref) {
            const uint idx = i - len_before;
            const uint ih = idx / gw;
            const uint iw = idx - ih * gw;
            f = int32_t(len_before);
            h = int32_t(ih) - ref_h_shift;
            w = int32_t(iw) - ref_w_shift;
        } else {
            const uint j = i - (len_before + S_ref);
            f = h = w = int32_t(after_pos_base + j);
        }
        pos_3d_txt_out[i * 3u + 0u] = f;
        pos_3d_txt_out[i * 3u + 1u] = h;
        pos_3d_txt_out[i * 3u + 2u] = w;
    }

    // 3. Build 3D DiT target image RoPE coordinates
    const int32_t target_frame = is_edit ? int32_t(after_pos_base + len_after) : int32_t(prefix_len);
    const int32_t h_shift = int32_t(p.lat_h) - int32_t(p.lat_h >> 1u);
    const int32_t w_shift = int32_t(p.lat_w) - int32_t(p.lat_w >> 1u);
    for (uint idx = tid; idx < S_img; idx += 256u) {
        const uint ih = idx / p.lat_w;
        const uint iw = idx - ih * p.lat_w;
        pos_3d_img_out[idx * 3u + 0u] = target_frame;
        pos_3d_img_out[idx * 3u + 1u] = int32_t(ih) - h_shift;
        pos_3d_img_out[idx * 3u + 2u] = int32_t(iw) - w_shift;
    }

    if (tid == 0u) {
        step_meta_out[0] = vlm_len;
        step_meta_out[1] = prefix_len;
        step_meta_out[2] = prefix_len + S_img;
        step_meta_out[3] = S_img;
        step_meta_out[4] = V;
        step_meta_out[5] = S_ref;
        step_meta_out[6] = len_before;
        step_meta_out[7] = len_after;
        step_meta_out[8] = txt_dit_len;

        const uint H = p.dit_H;
        const uint FFN = p.dit_FFN;
        const float dit_sm_scale = 1.0f / sqrt(float(p.dit_head_dim));
        const float te_sm_scale = 1.0f / sqrt(float(p.text_head_dim));
        const uint te_kv_dim = p.text_num_kv_heads * p.text_head_dim;
        const uint te_qkv_dim = p.text_H + 2u * te_kv_dim;

        // Slots 0..15: exact DiT prefix + target params
        auto* s0 = reinterpret_cast<device GrainDitAdaLnParams*>(runtime_params + 0u * 64u);
        s0->S = prefix_len; s0->H = H; s0->x_stride = H; s0->out_stride = H;
        s0->eps = p.dit_eps; s0->broadcast_mod = 1u; s0->mode = GRAIN_DIT_NORM_LAYERNORM;
        s0->_pad0 = GRAIN_DIT_ADALN_FLAG_NO_GAMMA | GRAIN_DIT_ADALN_FLAG_NO_SHIFT;

        auto* s1 = reinterpret_cast<device GrainDitGatedResParams*>(runtime_params + 1u * 64u);
        s1->S = prefix_len; s1->H = H; s1->res_stride = H; s1->branch_stride = H;
        s1->broadcast_gate = 1u; s1->_pad[0] = GRAIN_DIT_GATED_RES_FLAG_TANH;
        s1->_pad[1] = 0u; s1->_pad[2] = 0u;

        auto* s2 = reinterpret_cast<device GrainDitRopeNdParams*>(runtime_params + 2u * 64u);
        s2->S = prefix_len; s2->num_q_heads = p.dit_num_heads; s2->num_kv_heads = p.dit_num_heads;
        s2->head_dim = p.dit_head_dim; s2->q_stride = 3u * H; s2->k_stride = 3u * H;
        s2->apply_qk_norm = 1u; s2->eps = p.dit_eps;
        s2->axis_dims[0] = p.axis_d0; s2->axis_dims[1] = p.axis_d1; s2->axis_dims[2] = p.axis_d2;
        s2->_pad0 = 0u;

        // Slot 3: DiT prefix attention:
        //   T2I:  CAUSAL over [0..prefix_len)
        //   TI2I: HYBRID over [0..len_before+S_ref) with causal_prefix_len = len_before
        //         (followed by qwen21_dit_attn_causal_tail_bf16 for [len_before+S_ref..prefix_len))
        auto* s3 = reinterpret_cast<device GrainDitFlashAttnParams*>(runtime_params + 3u * 64u);
        s3->B = 1u;
        s3->S_q = is_edit ? (len_before + S_ref) : prefix_len;
        s3->S_kv = is_edit ? (len_before + S_ref) : prefix_len;
        s3->num_q_heads = p.dit_num_heads; s3->num_kv_heads = p.dit_num_heads;
        s3->head_dim = p.dit_head_dim;
        s3->q_stride = 3u * H; s3->k_stride = 3u * H; s3->v_stride = 3u * H; s3->o_stride = H;
        s3->mask_mode = is_edit ? GRAIN_DIT_ATTN_MASK_HYBRID : GRAIN_DIT_ATTN_MASK_CAUSAL;
        s3->causal_prefix_len = is_edit ? len_before : prefix_len;
        s3->sm_scale = dit_sm_scale; s3->_pad[0] = 0u; s3->_pad[1] = 0u; s3->_pad[2] = 0u;

        const bool is_g128 = ((p.gemm_dn_flags & 1u) != 0u);
        const uint dn_no_swizzle = p.gemm_dn_flags & 0x80000000u;

        auto* s4 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 4u * 64u);
        s4->M = prefix_len; s4->K = H; s4->in_stride = H; s4->out_stride = H;
        s4->scale_stride = is_g128 ? prefix_len : 1u;
        s4->group_size = is_g128 ? 128u : 0u;
        s4->_pad0 = 0u; s4->_pad1 = 0u;

        auto* s5 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 5u * 64u);
        s5->M = prefix_len; s5->K = FFN; s5->in_stride = FFN; s5->out_stride = FFN;
        s5->scale_stride = is_g128 ? prefix_len : 1u;
        s5->group_size = is_g128 ? 128u : 0u;
        s5->_pad0 = 0u; s5->_pad1 = 0u;

        auto* s6 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 6u * 64u);
        s6->M = prefix_len; s6->N = 3u * H; s6->K = H;
        s6->A_stride = H; s6->B_stride = H; s6->C_stride = 3u * H;
        s6->A_scale_stride = is_g128 ? prefix_len : 0u;
        s6->B_scale_stride = is_g128 ? (3u * H) : 0u;

        auto* s7 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 7u * 64u);
        s7->M = prefix_len; s7->N = H; s7->K = H;
        s7->A_stride = H; s7->B_stride = H; s7->C_stride = H;
        s7->A_scale_stride = is_g128 ? prefix_len : 0u;
        s7->B_scale_stride = is_g128 ? H : 0u;

        auto* s8 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 8u * 64u);
        s8->M = prefix_len; s8->N = 2u * FFN; s8->K = H;
        s8->A_stride = H; s8->B_stride = H; s8->C_stride = 2u * FFN;
        s8->A_scale_stride = is_g128 ? prefix_len : 0u;
        s8->B_scale_stride = is_g128 ? (2u * FFN) : 0u;

        auto* s9 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 9u * 64u);
        s9->M = prefix_len; s9->N = H; s9->K = FFN;
        s9->A_stride = FFN; s9->B_stride = FFN; s9->C_stride = H;
        s9->A_scale_stride = (is_g128 ? prefix_len : 0u) | dn_no_swizzle;
        s9->B_scale_stride = is_g128 ? H : 0u;

        auto* s10 = reinterpret_cast<device GrainSwigluParams*>(runtime_params + 10u * 64u);
        s10->M = prefix_len; s10->I = FFN; s10->gate_stride = 2u * FFN;
        s10->up_stride = 2u * FFN; s10->out_stride = FFN; s10->layout = 1u;
        s10->_pad0 = 0u; s10->_pad1 = 0u;

        auto* s11 = reinterpret_cast<device GrainDitFlashAttnParams*>(runtime_params + 11u * 64u);
        s11->B = 1u; s11->S_q = S_img; s11->S_kv = prefix_len + S_img;
        s11->num_q_heads = p.dit_num_heads; s11->num_kv_heads = p.dit_num_heads;
        s11->head_dim = p.dit_head_dim;
        s11->q_stride = 3u * H; s11->k_stride = H; s11->v_stride = H; s11->o_stride = H;
        s11->mask_mode = GRAIN_DIT_ATTN_MASK_FULL; s11->causal_prefix_len = prefix_len;
        s11->sm_scale = dit_sm_scale; s11->_pad[0] = 0u; s11->_pad[1] = 0u; s11->_pad[2] = 0u;

        // Slots 12..14: txt_in operates on compact text-only rows (M = txt_dit_len)
        auto* s12 = reinterpret_cast<device GrainRmsNormParams*>(runtime_params + 12u * 64u);
        s12->M = txt_dit_len; s12->H = p.text_H; s12->in_stride = p.text_H;
        s12->out_stride = p.text_H; s12->res_stride = 0u; s12->eps = p.dit_eps;
        s12->_pad0 = 0u; s12->_pad1 = 0u;

        auto* s13 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 13u * 64u);
        s13->M = txt_dit_len; s13->N = H; s13->K = p.text_H;
        s13->A_stride = p.text_H; s13->B_stride = p.text_H; s13->C_stride = H;
        s13->A_scale_stride = 0u; s13->B_scale_stride = 0u;

        auto* s14 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 14u * 64u);
        s14->M = txt_dit_len; s14->N = H; s14->K = H;
        s14->A_stride = H; s14->B_stride = H; s14->C_stride = H;
        s14->A_scale_stride = 0u; s14->B_scale_stride = 0u;

        auto* s15 = reinterpret_cast<device Qwen21EditFusedAdaLnParams*>(runtime_params + 15u * 64u);
        s15->M = prefix_len; s15->H = H; s15->eps = p.dit_eps; s15->_pad0 = 0u;

        // Slots 16..24: dynamic Qwen3-VL-8B LLM params (M = vlm_len -> fast T2I + full TI2I!)
        auto* s16 = reinterpret_cast<device GrainRmsNormParams*>(runtime_params + 16u * 64u);
        s16->M = vlm_len; s16->H = p.text_H; s16->in_stride = p.text_H;
        s16->out_stride = p.text_H; s16->res_stride = 0u; s16->eps = p.dit_eps;
        s16->_pad0 = 0u; s16->_pad1 = 0u;

        auto* s17 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 17u * 64u);
        s17->M = vlm_len; s17->K = p.text_H; s17->in_stride = p.text_H; s17->out_stride = p.text_H;
        s17->scale_stride = 1u; s17->group_size = 0u; s17->_pad0 = 0u; s17->_pad1 = 0u;

        auto* s18 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 18u * 64u);
        s18->M = vlm_len; s18->K = p.text_FFN; s18->in_stride = p.text_FFN; s18->out_stride = p.text_FFN;
        s18->scale_stride = 1u; s18->group_size = 0u; s18->_pad0 = 0u; s18->_pad1 = 0u;

        auto* s19 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 19u * 64u);
        s19->M = vlm_len; s19->N = te_qkv_dim; s19->K = p.text_H;
        s19->A_stride = p.text_H; s19->B_stride = p.text_H; s19->C_stride = te_qkv_dim;
        s19->A_scale_stride = 0u; s19->B_scale_stride = 0u;

        auto* s20 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 20u * 64u);
        s20->M = vlm_len; s20->N = p.text_H; s20->K = p.text_H;
        s20->A_stride = p.text_H; s20->B_stride = p.text_H; s20->C_stride = p.text_H;
        s20->A_scale_stride = 0u; s20->B_scale_stride = 0u;

        auto* s21 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 21u * 64u);
        s21->M = vlm_len; s21->N = 2u * p.text_FFN; s21->K = p.text_H;
        s21->A_stride = p.text_H; s21->B_stride = p.text_H; s21->C_stride = 2u * p.text_FFN;
        s21->A_scale_stride = 0u; s21->B_scale_stride = 0u;

        auto* s22 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 22u * 64u);
        s22->M = vlm_len; s22->N = p.text_H; s22->K = p.text_FFN;
        s22->A_stride = p.text_FFN; s22->B_stride = p.text_FFN; s22->C_stride = p.text_H;
        s22->A_scale_stride = p.gemm_dn_flags; s22->B_scale_stride = 0u;

        auto* s23 = reinterpret_cast<device GrainDitFlashAttnParams*>(runtime_params + 23u * 64u);
        s23->B = 1u; s23->S_q = vlm_len; s23->S_kv = vlm_len;
        s23->num_q_heads = p.text_num_q_heads; s23->num_kv_heads = p.text_num_kv_heads;
        s23->head_dim = p.text_head_dim;
        s23->q_stride = te_qkv_dim; s23->k_stride = te_qkv_dim; s23->v_stride = te_qkv_dim; s23->o_stride = p.text_H;
        s23->mask_mode = GRAIN_DIT_ATTN_MASK_CAUSAL; s23->causal_prefix_len = vlm_len;
        s23->sm_scale = te_sm_scale; s23->_pad[0] = 0u; s23->_pad[1] = 0u; s23->_pad[2] = 0u;

        auto* s24 = reinterpret_cast<device GrainSwigluParams*>(runtime_params + 24u * 64u);
        s24->M = vlm_len; s24->I = p.text_FFN; s24->gate_stride = 2u * p.text_FFN;
        s24->up_stride = 2u * p.text_FFN; s24->out_stride = p.text_FFN; s24->layout = 1u;
        s24->_pad0 = 0u; s24->_pad1 = 0u;

        // Slot 25: img_in projection for reference VAE latents (M = S_ref, 0 on T2I!)
        auto* s25 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 25u * 64u);
        s25->M = S_ref; s25->N = H; s25->K = p.latent_channels;
        s25->A_stride = p.latent_channels; s25->B_stride = p.latent_channels; s25->C_stride = H;
        s25->A_scale_stride = 0u; s25->B_scale_stride = 0u;
    }
}

// Splice vision_features (add_mode=0) or add deepstack_features (add_mode=1) at insert_offset.
[[kernel]] void qwen21_splice_vision_embeds_bf16(
    device bfloat*                 te_hid     [[buffer(0)]],
    device const bfloat*           vis_feats  [[buffer(1)]],
    device const uint32_t*         step_meta  [[buffer(2)]],
    constant Qwen21SpliceParams&   p          [[buffer(3)]],
    uint gid                                  [[thread_position_in_grid]])
{
    const uint V = min(step_meta[4], p.max_vis_toks);
    if (V == 0u) return;
    const ulong total = ulong(V) * ulong(p.text_H);
    const ulong idx = ulong(gid);
    if (idx >= total) return;
    const ulong dst_off = ulong(p.insert_offset) * ulong(p.text_H) + idx;
    if (p.add_mode == 0u) {
        te_hid[dst_off] = vis_feats[idx];
    } else {
        te_hid[dst_off] = bfloat(float(te_hid[dst_off]) + float(vis_feats[idx]));
    }
}

// Qwen3-VL-8B Q/K RMSNorm + exact interleaved 3D M-RoPE (head_dim <= 128, even).
// Dispatch: grid = (div_ceil(num_q + num_kv, 4), max_vlm_len, 1), tg = (128, 1, 1)
[[kernel]] void qwen21_mrope_qk_norm_bf16(
    device bfloat*                 q_buf     [[buffer(0)]],
    device bfloat*                 k_buf     [[buffer(1)]],
    device const float*            q_norm_w  [[buffer(2)]],
    device const float*            k_norm_w  [[buffer(3)]],
    device const int32_t*          pos_mrope [[buffer(4)]], // [max_rows, 3]
    device const uint32_t*         step_meta [[buffer(5)]],
    constant Qwen21MropeParams&    p         [[buffer(6)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    const uint vlm_len = min(step_meta[0], p.max_rows);
    const uint head_global = tgid.x * 4u + simd_id;
    const uint total_heads = p.num_q_heads + p.num_kv_heads;
    if (row >= vlm_len || head_global >= total_heads || p.head_dim == 0u || p.head_dim > 128u) return;

    const bool is_q = (head_global < p.num_q_heads);
    const uint h = is_q ? head_global : (head_global - p.num_q_heads);
    device bfloat* vec = is_q
        ? (q_buf + ulong(row) * ulong(p.q_stride) + ulong(h * p.head_dim))
        : (k_buf + ulong(row) * ulong(p.k_stride) + ulong(h * p.head_dim));
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    const uint half_d = p.head_dim >> 1u;
    const uint n_pairs_per_lane = (half_d + 31u) >> 5u; // 2 for head_dim=128, 1 for <=64
    float lo[2] = {0.0f, 0.0f};
    float hi[2] = {0.0f, 0.0f};

    float ss = 0.0f;
    for (uint r = 0u; r < n_pairs_per_lane; ++r) {
        const uint d = r * 32u + lane;
        if (d < half_d) {
            lo[r] = float(vec[d]);
            hi[r] = float(vec[d + half_d]);
            ss = fma(lo[r], lo[r], ss);
            ss = fma(hi[r], hi[r], ss);
        }
    }
    const float inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);

    const int32_t pt = pos_mrope[row * 3u + 0u];
    const int32_t ph = pos_mrope[row * 3u + 1u];
    const int32_t pw = pos_mrope[row * 3u + 2u];

    for (uint r = 0u; r < n_pairs_per_lane; ++r) {
        const uint d = r * 32u + lane;
        if (d < half_d) {
            const float x0 = lo[r] * inv_rms * nw[d];
            const float x1 = hi[r] * inv_rms * nw[d + half_d];
            const uint mod3 = d % 3u;
            const int32_t coord = (mod3 == 1u && d < p.h_lim) ? ph
                                : ((mod3 == 2u && d < p.w_lim) ? pw : pt);
            const float inv_freq = pow(p.rope_theta, -2.0f * float(d) / float(p.head_dim));
            const float angle = float(coord) * inv_freq;
            const float c = cos(angle);
            const float s = sin(angle);
            vec[d] = bfloat(x0 * c - x1 * s);
            vec[d + half_d] = bfloat(x1 * c + x0 * s);
        }
    }
}

// Drop drop_idx=14 and compact non-vision text rows from te_hid -> txt_compact [txt_dit_len, text_H].
[[kernel]] void qwen21_gather_txt_for_dit_bf16(
    device const bfloat*            te_hid      [[buffer(0)]],
    device bfloat*                  txt_compact [[buffer(1)]],
    device const uint32_t*          step_meta   [[buffer(2)]],
    constant Qwen21InterleaveParams& p          [[buffer(3)]],
    uint gid                                    [[thread_position_in_grid]])
{
    const uint txt_dit_len = step_meta[8];
    const uint V = step_meta[4];
    const uint len_before = step_meta[6];
    const ulong total = ulong(txt_dit_len) * ulong(p.text_H);
    const ulong idx = ulong(gid);
    if (idx >= total || p.text_H == 0u) return;

    const uint dst_row = uint(idx / ulong(p.text_H));
    const uint d = uint(idx - ulong(dst_row) * ulong(p.text_H));
    const uint src_row = (V > 0u && dst_row >= len_before)
        ? (p.drop_idx + dst_row + V)
        : (p.drop_idx + dst_row);
    txt_compact[idx] = te_hid[ulong(src_row) * ulong(p.text_H) + ulong(d)];
}

// Interleave txt_in output ([len_before + len_after, dit_H]) and img_in(ref_latents) ([S_ref, dit_H])
// into enc_dit_hid [prefix_len, dit_H] = [txt_before | ref_latents | txt_after].
[[kernel]] void qwen21_interleave_dit_prefix_bf16(
    device const bfloat*            txt_in_out  [[buffer(0)]],
    device const bfloat*            ref_img_out [[buffer(1)]],
    device bfloat*                  dit_hid     [[buffer(2)]],
    device const uint32_t*          step_meta   [[buffer(3)]],
    constant Qwen21InterleaveParams& p          [[buffer(4)]],
    uint gid                                    [[thread_position_in_grid]])
{
    const uint prefix_len = min(step_meta[1], p.max_prefix);
    const uint S_ref = step_meta[5];
    const uint len_before = step_meta[6];
    const ulong total = ulong(prefix_len) * ulong(p.dit_H);
    const ulong idx = ulong(gid);
    if (idx >= total || p.dit_H == 0u) return;

    const uint row = uint(idx / ulong(p.dit_H));
    const uint d = uint(idx - ulong(row) * ulong(p.dit_H));
    if (S_ref == 0u) {
        dit_hid[idx] = txt_in_out[idx];
    } else if (row < len_before) {
        dit_hid[idx] = txt_in_out[ulong(row) * ulong(p.dit_H) + ulong(d)];
    } else if (row < len_before + S_ref) {
        dit_hid[idx] = ref_img_out[ulong(row - len_before) * ulong(p.dit_H) + ulong(d)];
    } else {
        const uint txt_row = row - S_ref;
        dit_hid[idx] = txt_in_out[ulong(txt_row) * ulong(p.dit_H) + ulong(d)];
    }
}

// Causal FlashAttention for the TI2I txt_after tail [len_before+S_ref .. prefix_len).
// Exits immediately in 0 cycles on T2I (S_ref == 0).
// Dispatch: grid = (num_heads, div_ceil(max_tail, 8), 1), tg = (256, 1, 1)
[[kernel]] void qwen21_dit_attn_causal_tail_bf16(
    device const bfloat*           qkv       [[buffer(0)]], // [prefix_len, 3*dit_H]
    device bfloat*                 attn_out  [[buffer(1)]], // [prefix_len, dit_H]
    device const uint32_t*         step_meta [[buffer(2)]],
    constant Qwen21TailAttnParams& p         [[buffer(3)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint S_ref = step_meta[5];
    if (S_ref == 0u) return;

    const uint q_start = step_meta[6] + S_ref;
    const uint S_tail = min(step_meta[7], p.max_tail);
    const uint q_base = tgid.y * 8u;
    if (q_base >= S_tail) return;

    constexpr uint kTileK = 32u;
    constexpr uint kMaxHd = 128u;
    const uint h = tgid.x;
    const uint head_dim = p.head_dim;
    const uint D = p.dit_H;
    if (h >= p.num_heads || head_dim == 0u || head_dim > kMaxHd) return;

    const uint q_local = q_base + simd_id;
    const bool q_active = (q_local < S_tail);
    const uint q_abs = q_start + q_local;
    const uint k_limit_tg = q_start + min(q_base + 8u, S_tail);
    const uint n_regs = (head_dim + 31u) >> 5u;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_active) {
        const ulong q_row = ulong(q_abs) * ulong(3u * D) + ulong(h * head_dim);
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = r * 32u + lane;
            if (d < head_dim) q_reg[r] = float(qkv[q_row + d]);
        }
    }

    threadgroup bfloat tg_k[kTileK * kMaxHd];
    threadgroup bfloat tg_v[kTileK * kMaxHd];
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint k0 = 0u; k0 < k_limit_tg; k0 += kTileK) {
        const uint k_end = min(k0 + kTileK, k_limit_tg);
        const uint k_len = k_end - k0;
        const uint tile_elems = k_len * head_dim;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            const uint kt = idx / head_dim;
            const uint kd = idx - kt * head_dim;
            const ulong kv_row = ulong(k0 + kt) * ulong(3u * D) + ulong(h * head_dim);
            tg_k[kt * kMaxHd + kd] = qkv[kv_row + D + kd];
            tg_v[kt * kMaxHd + kd] = qkv[kv_row + 2u * D + kd];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_active) {
            const uint valid_k = (q_abs + 1u > k0) ? min(k_len, q_abs + 1u - k0) : 0u;
            for (uint kt = 0u; kt < valid_k; ++kt) {
                float p_dot = 0.0f;
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = r * 32u + lane;
                    if (d < head_dim) p_dot = fma(q_reg[r], float(tg_k[kt * kMaxHd + d]), p_dot);
                }
                const float score = simd_sum(p_dot) * p.sm_scale;
                const float new_m = max(m_i, score);
                const float alpha = isfinite(m_i) ? exp(m_i - new_m) : 0.0f;
                const float beta = exp(score - new_m);
                l_i = fma(l_i, alpha, beta);
                m_i = new_m;
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = r * 32u + lane;
                    if (d < head_dim) {
                        o_reg[r] = fma(o_reg[r], alpha, beta * float(tg_v[kt * kMaxHd + d]));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_active) {
        const ulong out_row = ulong(q_abs) * ulong(D) + ulong(h * head_dim);
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = r * 32u + lane;
            if (d < head_dim) attn_out[out_row + d] = bfloat(o_reg[r] * inv_l);
        }
    }
}
"""

QWEN21_EDIT_KERNEL_SPECS: tuple[tuple[str, int], ...] = (
    ("qwen21_vit_prep_params", 256),
    ("qwen21_vit_f32_to_bf16_patches", 256),
    ("qwen21_vit_add_bias_pos_embed_bf16", 256),
    ("qwen21_vit_layernorm_bf16", 256),
    ("qwen21_vit_qkv_bias_rope2d_bf16", 256),
    ("qwen21_vit_sdpa_bf16", 256),
    ("qwen21_vit_bias_act_res_bf16", 256),
    ("qwen21_unpatch_image_to_rgba_nchw_bf16", 256),
    ("qwen21_vae_enc_rmsnorm_silu_bf16", 256),
    ("qwen21_vae_enc_im2col_strip_bf16", 256),
    ("qwen21_vae_enc_nhwc_bias_to_nchw_bf16", 256),
    ("qwen21_vae_enc_avg_down3d_add_bf16", 256),
    ("qwen21_vae_enc_mid_split_qkv_bf16", 256),
    ("qwen21_vae_enc_mid_softmax_bf16", 256),
    ("qwen21_vae_enc_mid_attn_to_nchw_bf16", 256),
    ("qwen21_vae_enc_pack_ref_latents_bf16", 256),
    ("qwen21_prep_ti2i_and_pos", 256),
    ("qwen21_splice_vision_embeds_bf16", 256),
    ("qwen21_mrope_qk_norm_bf16", 128),
    ("qwen21_gather_txt_for_dit_bf16", 256),
    ("qwen21_interleave_dit_prefix_bf16", 256),
    ("qwen21_dit_attn_causal_tail_bf16", 256),
)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def pack_qwen3vl_vit_arena(
    vcfg: Qwen3VlVisionConfig,
    get_tensor: Callable[[str, tuple[int, ...], bool], NDArray[np.float32]],
    arena_cls: type,
) -> tuple[bytes, dict[str, Any]]:
    """Pack all ``model.visual.*`` tensors (27L ViT + merger + 3x DeepStack) into one BF16 arena."""
    ar = arena_cls()
    offs: dict[str, Any] = {}

    w_patch = get_tensor(
        "model.visual.patch_embed.proj.weight",
        (vcfg.hidden_size, vcfg.in_channels, vcfg.temporal_patch_size, vcfg.patch_size, vcfg.patch_size),
        False,
    )
    offs["patch_w"] = ar.append(fold_qwen3vl_patch_embed_bf16(w_patch))
    offs["patch_b"] = ar.append(
        f32_to_bf16_bytes(get_tensor("model.visual.patch_embed.proj.bias", (vcfg.hidden_size,), False))
    )
    offs["pos_embed"] = ar.append(
        f32_to_bf16_bytes(
            get_tensor("model.visual.pos_embed.weight", (vcfg.num_position_embeddings, vcfg.hidden_size), False)
        )
    )

    blocks: list[dict[str, int]] = []
    for l in range(vcfg.depth):
        p = f"model.visual.blocks.{l}"
        blocks.append(
            {
                "norm1_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm1.weight", (vcfg.hidden_size,), True))),
                "norm1_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm1.bias", (vcfg.hidden_size,), False))),
                "qkv_w": ar.append(
                    f32_to_bf16_bytes(get_tensor(f"{p}.attn.qkv.weight", (3 * vcfg.hidden_size, vcfg.hidden_size), False))
                ),
                "qkv_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.attn.qkv.bias", (3 * vcfg.hidden_size,), False))),
                "proj_w": ar.append(
                    f32_to_bf16_bytes(get_tensor(f"{p}.attn.proj.weight", (vcfg.hidden_size, vcfg.hidden_size), False))
                ),
                "proj_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.attn.proj.bias", (vcfg.hidden_size,), False))),
                "norm2_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm2.weight", (vcfg.hidden_size,), True))),
                "norm2_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm2.bias", (vcfg.hidden_size,), False))),
                "fc1_w": ar.append(
                    f32_to_bf16_bytes(
                        get_tensor(f"{p}.mlp.linear_fc1.weight", (vcfg.intermediate_size, vcfg.hidden_size), False)
                    )
                ),
                "fc1_b": ar.append(
                    f32_to_bf16_bytes(get_tensor(f"{p}.mlp.linear_fc1.bias", (vcfg.intermediate_size,), False))
                ),
                "fc2_w": ar.append(
                    f32_to_bf16_bytes(
                        get_tensor(f"{p}.mlp.linear_fc2.weight", (vcfg.hidden_size, vcfg.intermediate_size), False)
                    )
                ),
                "fc2_b": ar.append(
                    f32_to_bf16_bytes(get_tensor(f"{p}.mlp.linear_fc2.bias", (vcfg.hidden_size,), False))
                ),
            }
        )
    offs["blocks"] = blocks

    md = vcfg.merged_hidden_size
    deepstack: list[dict[str, int]] = []
    for ds_idx in range(len(vcfg.deepstack_visual_indexes)):
        p = f"model.visual.deepstack_merger_list.{ds_idx}"
        deepstack.append(
            {
                "norm_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm.weight", (md,), True))),
                "norm_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.norm.bias", (md,), False))),
                "fc1_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.linear_fc1.weight", (md, md), False))),
                "fc1_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.linear_fc1.bias", (md,), False))),
                "fc2_w": ar.append(
                    f32_to_bf16_bytes(get_tensor(f"{p}.linear_fc2.weight", (vcfg.out_hidden_size, md), False))
                ),
                "fc2_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{p}.linear_fc2.bias", (vcfg.out_hidden_size,), False))),
            }
        )
    offs["deepstack"] = deepstack

    pm = "model.visual.merger"
    offs["merger"] = {
        "norm_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{pm}.norm.weight", (vcfg.hidden_size,), True))),
        "norm_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{pm}.norm.bias", (vcfg.hidden_size,), False))),
        "fc1_w": ar.append(f32_to_bf16_bytes(get_tensor(f"{pm}.linear_fc1.weight", (md, md), False))),
        "fc1_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{pm}.linear_fc1.bias", (md,), False))),
        "fc2_w": ar.append(
            f32_to_bf16_bytes(get_tensor(f"{pm}.linear_fc2.weight", (vcfg.out_hidden_size, md), False))
        ),
        "fc2_b": ar.append(f32_to_bf16_bytes(get_tensor(f"{pm}.linear_fc2.bias", (vcfg.out_hidden_size,), False))),
    }
    return ar.finalize(), offs


def pack_qwen21_vae_encoder_arena(
    vae_cfg: Qwen21VaeConfig,
    get_vae: Callable[[str, tuple[int, ...], str], NDArray[np.float32]],
    arena_cls: type,
) -> tuple[bytes, dict[str, int]]:
    """Pack all ``encoder.*`` + ``quant_conv.*`` tensors into one 128 B-aligned BF16 arena."""
    enc_plan = plan_qwen21_vae_encoder_weights(vae_cfg, compact_mode="off")
    ar = arena_cls()
    offs: dict[str, int] = {}
    for vt in enc_plan.tensors:
        arr = get_vae(vt.key, vt.source_shape, vt.kind)
        if vt.kind == "conv2d":
            offs[vt.key] = ar.append(pack_conv2d_weight_for_im2col_bf16(arr))
        else:
            offs[vt.key] = ar.append(np.ascontiguousarray(arr.reshape(-1), dtype="<f4").tobytes())
    return ar.finalize(), offs


def compute_vision_scratch_layout(
    vcfg: Qwen3VlVisionConfig,
    vae_cfg: Qwen21VaeConfig,
    max_patches: int,
) -> dict[str, int]:
    """Compute exact non-overlapping scratch offsets for ViT + 16x RGBA VAE Encoder."""
    max_vis_toks = max_patches // (vcfg.spatial_merge_size * vcfg.spatial_merge_size)
    md = vcfg.merged_hidden_size
    edims = vae_cfg.encoder_dims
    num_levels = len(vae_cfg.dim_mult)
    # Peak spatial size for max_patches patches of patch_size x patch_size:
    # A 1024x1024 image has max_patches=4096 (64x64) -> H0*W0 = 4096 * 256 = 1,048,576 pixels.
    side_p = int(round(max_patches ** 0.5))
    max_px_0 = max_patches * (vae_cfg.scale_factor_spatial * vae_cfg.scale_factor_spatial)

    # Phase 1 (ViT) scratch layout
    vit_level_dims = 0
    vit_rt_params = align_up(8 * 4 * 4, 256)
    # Reserve space for up to 512 dynamic GrainGemmParams slots (32 KiB)
    vit_patches = vit_rt_params + align_up(512 * 64, 256)
    vit_hid = vit_patches + align_up(max_patches * vcfg.patch_flat_dim * 2, 256)
    vit_norm = vit_hid + align_up(max_patches * vcfg.hidden_size * 2, 256)
    vit_qkv = vit_norm + align_up(max_patches * vcfg.hidden_size * 2, 256)
    vit_attn = vit_qkv + align_up(max_patches * 3 * vcfg.hidden_size * 2, 256)
    vit_mlp = vit_attn + align_up(max_patches * vcfg.hidden_size * 2, 256)
    vit_tmp = vit_mlp + align_up(max_patches * vcfg.intermediate_size * 2, 256)
    vit_merger_in = vit_tmp + align_up(max_patches * vcfg.hidden_size * 2, 256)
    vit_merger_mid = vit_merger_in + align_up(max_vis_toks * md * 2, 256)
    vit_end = vit_merger_mid + align_up(max_vis_toks * max(md, vcfg.out_hidden_size) * 2, 256)

    # Phase 2 (VAE Encoder) reuses scratch AFTER vit_rt_params (keeping enc_level_dims + rt_params intact!)
    vae_base = vit_patches
    max_feat_elems = max(
        vae_cfg.in_channels * max_px_0,
        edims[0] * max_px_0,
        edims[-1] * 3 * max_patches,  # mid_block to_qkv
        2 * vae_cfg.z_dim * max_patches,
    )
    # Check each level l=0..num_levels-1: pixel count = max_px_0 // (4**l)
    max_im2col_elems = align_up_elems(edims[0] * 9) * min(max_px_0, VAE_ENC_STRIP_MAX_H * max(2048, side_p * vae_cfg.scale_factor_spatial * 2))
    max_nhwc_elems = edims[0] * min(max_px_0, VAE_ENC_STRIP_MAX_H * max(2048, side_p * vae_cfg.scale_factor_spatial * 2))
    px_l = max_px_0
    max_w_l = max(side_p * 2 * vae_cfg.scale_factor_spatial, vae_cfg.scale_factor_spatial * 2)
    for i, (in_d, out_d) in enumerate(zip(edims[:-1], edims[1:])):
        strip_px = min(px_l, VAE_ENC_STRIP_MAX_H * max_w_l)
        max_feat_elems = max(max_feat_elems, in_d * px_l, out_d * px_l)
        max_im2col_elems = max(
            max_im2col_elems,
            align_up_elems(in_d * 9) * strip_px,
            align_up_elems(out_d * 9) * strip_px,
        )
        max_nhwc_elems = max(max_nhwc_elems, out_d * strip_px)
        if i != num_levels - 1:
            px_l = max(1, px_l // 4)
            max_w_l = max(1, max_w_l // 2)
            strip_px2 = min(px_l, VAE_ENC_STRIP_MAX_H * max_w_l)
            max_im2col_elems = max(max_im2col_elems, align_up_elems(out_d * 9) * strip_px2)
            max_nhwc_elems = max(max_nhwc_elems, out_d * strip_px2)

    # Also account for mid-block [max_patches, max_patches] attention score matrix
    max_im2col_elems = max(max_im2col_elems, max_patches * max_patches)

    feat_bytes = align_up(max_feat_elems * 2, 256)
    im2col_bytes = align_up(max_im2col_elems * 2, 256)
    nhwc_bytes = align_up(max_nhwc_elems * 2, 256)

    vae_slot_a = vae_base
    vae_slot_b = vae_slot_a + feat_bytes
    vae_slot_res = vae_slot_b + feat_bytes
    vae_slot_skip = vae_slot_res + feat_bytes
    vae_slot_nhwc = vae_slot_skip + feat_bytes
    vae_slot_q = vae_slot_nhwc + nhwc_bytes
    vae_slot_k = vae_slot_q + align_up(max_patches * edims[-1] * 2, 256)
    vae_slot_vt = vae_slot_k + align_up(max_patches * edims[-1] * 2, 256)
    vae_slot_im2col = vae_slot_vt + align_up(max_patches * edims[-1] * 2, 256)
    vae_end = vae_slot_im2col + im2col_bytes

    return {
        "vit_level_dims": vit_level_dims,
        "vit_rt_params": vit_rt_params,
        "vit_patches": vit_patches,
        "vit_hid": vit_hid,
        "vit_norm": vit_norm,
        "vit_qkv": vit_qkv,
        "vit_attn": vit_attn,
        "vit_mlp": vit_mlp,
        "vit_tmp": vit_tmp,
        "vit_merger_in": vit_merger_in,
        "vit_merger_mid": vit_merger_mid,
        "vae_slot_a": vae_slot_a,
        "vae_slot_b": vae_slot_b,
        "vae_slot_res": vae_slot_res,
        "vae_slot_skip": vae_slot_skip,
        "vae_slot_nhwc": vae_slot_nhwc,
        "vae_slot_q": vae_slot_q,
        "vae_slot_k": vae_slot_k,
        "vae_slot_vt": vae_slot_vt,
        "vae_slot_im2col": vae_slot_im2col,
        "vision_scratch_end": max(vit_end, vae_end),
    }


def record_qwen21_vision_program(
    *,
    vis: Any,
    vcfg: Qwen3VlVisionConfig,
    vae_cfg: Qwen21VaeConfig,
    max_patches: int,
    a_image_tensor_id: int,
    a_grid_thw_id: int,
    a_vit_w_id: int,
    vit_offs: Mapping[str, Any],
    a_vae_enc_w_id: int,
    vae_enc_offs: Mapping[str, int],
    a_dit_g_id: int,
    dit_g: Mapping[str, int],
    a_params_id: int,
    a_scratch_id: int,
    state_alloc_id: int,
    st_fn: Callable[[str], int],
    p_fn: Callable[[bytes], int],
    vis_scratch: Mapping[str, int],
) -> None:
    """Record ``ProgramKind.VISION``: 27L Qwen3-VL ViT + 3x DeepStack + 16x RGBA VAE Encoder."""
    max_vis_toks = max_patches // (vcfg.spatial_merge_size * vcfg.spatial_merge_size)
    md = vcfg.merged_hidden_size
    edims = vae_cfg.encoder_dims
    num_levels = len(vae_cfg.dim_mult)
    side_p = int(round(max_patches ** 0.5))
    # Max grid height/width per level (handles up to 2:1 aspect ratio, e.g. 1280x768 or 768x1280)
    max_h0 = max(side_p * 2, 16) * vae_cfg.scale_factor_spatial
    max_w0 = max_h0

    rt_base = vis_scratch["vit_rt_params"]
    lvl_dims_off = vis_scratch["vit_level_dims"]

    def _vrt(slot: int) -> int:
        return rt_base + slot * 64

    # Build VAE encoder GEMM spec list upfront so qwen21_vit_prep_params patches every slot once!
    vae_gemm_specs: list[tuple[int, int, int, int, int]] = []
    vae_gemm_cache: dict[tuple[int, int, int, int, int], int] = {}

    def _alloc_vae_gemm(level_out: int, y_start: int, strip_max: int, c_out: int, k_aligned: int) -> int:
        key = (level_out, y_start, strip_max, c_out, k_aligned)
        if key not in vae_gemm_cache:
            slot = 9 + len(vae_gemm_specs)
            vae_gemm_specs.append(key)
            vae_gemm_cache[key] = slot
        return vae_gemm_cache[key]

    # Pre-scan all conv calls to populate vae_gemm_specs before emitting prep dispatch
    def _max_hw_for_level(lvl: int) -> tuple[int, int]:
        return max(1, max_h0 >> lvl), max(1, max_w0 >> lvl)

    def _plan_conv_strips(level_out: int, c_in: int, c_out: int, k_size: int) -> None:
        h_max, _ = _max_hw_for_level(level_out)
        k_al = align_up_elems(c_in * k_size * k_size, BF16_ROW_ALIGN_ELEMS)
        for y0 in range(0, h_max, VAE_ENC_STRIP_MAX_H):
            _alloc_vae_gemm(level_out, y0, VAE_ENC_STRIP_MAX_H, c_out, k_al)

    _plan_conv_strips(0, vae_cfg.in_channels, edims[0], 3)
    for i, (in_d, out_d) in enumerate(zip(edims[:-1], edims[1:])):
        cur_in = in_d
        for _ in range(vae_cfg.num_res_blocks):
            if cur_in != out_d:
                _plan_conv_strips(i, cur_in, out_d, 1)
            _plan_conv_strips(i, cur_in, out_d, 3)
            _plan_conv_strips(i, out_d, out_d, 3)
            cur_in = out_d
        if i != num_levels - 1:
            _plan_conv_strips(i + 1, out_d, out_d, 3)
    last_l = num_levels - 1
    _plan_conv_strips(last_l, edims[-1], edims[-1], 3)
    _plan_conv_strips(last_l, edims[-1], 3 * edims[-1], 1)
    _plan_conv_strips(last_l, edims[-1], edims[-1], 1)
    _plan_conv_strips(last_l, edims[-1], 2 * vae_cfg.z_dim, 3)
    _plan_conv_strips(last_l, 2 * vae_cfg.z_dim, 2 * vae_cfg.z_dim, 1)

    assert 9 + len(vae_gemm_specs) <= 512, f"Too many VAE encoder GEMM slots: {9 + len(vae_gemm_specs)}"
    specs_flat = [v for tup in vae_gemm_specs for v in tup]
    p_vae_gemm_specs = p_fn(np.array(specs_flat, dtype="<u4").tobytes())
    p_vis_prep = p_fn(
        struct.pack(
            "<12I",
            max_patches,
            vcfg.patch_flat_dim,
            vcfg.hidden_size,
            vcfg.intermediate_size,
            vcfg.out_hidden_size,
            vcfg.patch_size,
            num_levels,
            len(vae_gemm_specs),
            edims[-1],
            0,
            0,
            0,
        )
    )

    # 0. Prep dynamic ViT + VAE Encoder params from grid_thw
    vis.dispatch(
        "qwen21_vit_prep_params",
        (1, 1, 1),
        (256, 1, 1),
        (
            (0, a_grid_thw_id, 0),
            (1, a_params_id, p_vae_gemm_specs),
            (2, a_scratch_id, lvl_dims_off),
            (3, a_scratch_id, rt_base),
            (4, a_params_id, p_vis_prep),
        ),
        barrier_before=0,
        label="vis.prep_params",
    )

    # ------------------------------------------------------------------
    # Part A: Qwen3-VL 27L ViT + 3x DeepStack Mergers + Final Merger
    # ------------------------------------------------------------------
    p_f32_to_bf16 = p_fn(struct.pack("<4If3I", max_patches, vcfg.patch_flat_dim, 0, 0, 0.0, 0, 0, 0))
    vis.dispatch(
        "qwen21_vit_f32_to_bf16_patches",
        (_div_ceil(max_patches * vcfg.patch_flat_dim, 256), 1, 1),
        (256, 1, 1),
        (
            (0, a_image_tensor_id, 0),
            (1, a_grid_thw_id, 0),
            (2, a_scratch_id, vis_scratch["vit_patches"]),
            (3, a_params_id, p_f32_to_bf16),
        ),
        label="vit.patches_bf16",
    )
    vis.dispatch(
        "gemm_bf16_out_128x64",
        (_div_ceil(vcfg.hidden_size, 64), _div_ceil(max_patches, 128), 1),
        (128, 1, 1),
        (
            (0, a_scratch_id, vis_scratch["vit_patches"]),
            (1, a_vit_w_id, vit_offs["patch_w"]),
            (2, a_scratch_id, vis_scratch["vit_tmp"]),
            (3, a_scratch_id, _vrt(0)),
        ),
        label="vit.patch_embed",
    )
    p_pos = p_fn(struct.pack("<4If3I", max_patches, vcfg.hidden_size, vcfg.num_grid_per_side, 0, 0.0, 0, 0, 0))
    vis.dispatch(
        "qwen21_vit_add_bias_pos_embed_bf16",
        (_div_ceil(vcfg.hidden_size, 256), max_patches, 1),
        (256, 1, 1),
        (
            (0, a_scratch_id, vis_scratch["vit_tmp"]),
            (1, a_vit_w_id, vit_offs["patch_b"]),
            (2, a_vit_w_id, vit_offs["pos_embed"]),
            (3, a_grid_thw_id, 0),
            (4, a_scratch_id, vis_scratch["vit_hid"]),
            (5, a_params_id, p_pos),
        ),
        label="vit.add_pos_embed",
    )

    p_ln_dv = p_fn(struct.pack("<4If3I", max_patches, vcfg.hidden_size, 0, 0, vcfg.norm_eps, 0, 0, 0))
    p_ln_md = p_fn(struct.pack("<4If3I", max_vis_toks, md, 2, 0, vcfg.norm_eps, 0, 0, 0))
    p_rope = p_fn(
        struct.pack("<4If3I", max_patches, vcfg.hidden_size, vcfg.num_heads, vcfg.head_dim, vcfg.rope_theta, 0, 0, 0)
    )
    p_sdpa = p_fn(
        struct.pack(
            "<4If3I",
            max_patches,
            vcfg.hidden_size,
            vcfg.num_heads,
            vcfg.head_dim,
            1.0 / (vcfg.head_dim ** 0.5),
            0,
            0,
            0,
        )
    )
    p_bias_res_dv = p_fn(struct.pack("<4If3I", max_patches, vcfg.hidden_size, 0, 1, 0.0, 0, 0, 0))
    p_bias_gelu_mlp = p_fn(struct.pack("<4If3I", max_patches, vcfg.intermediate_size, 1, 0, 0.0, 0, 0, 0))
    p_bias_gelu_merger = p_fn(struct.pack("<4If3I", max_vis_toks, md, (2 << 2) | 2, 0, 0.0, 0, 0, 0))
    p_bias_out_merger = p_fn(struct.pack("<4If3I", max_vis_toks, vcfg.out_hidden_size, (2 << 2) | 0, 0, 0.0, 0, 0, 0))

    def _emit_merger(m_offs: Mapping[str, int], postshuffle_norm: bool, dst_state_off: int, tag: str) -> None:
        if postshuffle_norm:
            vis.dispatch(
                "qwen21_vit_layernorm_bf16",
                (max_vis_toks, 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch_id, vis_scratch["vit_hid"]),
                    (1, a_vit_w_id, m_offs["norm_w"]),
                    (2, a_vit_w_id, m_offs["norm_b"]),
                    (3, a_grid_thw_id, 0),
                    (4, a_scratch_id, vis_scratch["vit_merger_in"]),
                    (5, a_params_id, p_ln_md),
                ),
                label=f"{tag}.norm",
            )
        else:
            vis.dispatch(
                "qwen21_vit_layernorm_bf16",
                (max_patches, 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch_id, vis_scratch["vit_hid"]),
                    (1, a_vit_w_id, m_offs["norm_w"]),
                    (2, a_vit_w_id, m_offs["norm_b"]),
                    (3, a_grid_thw_id, 0),
                    (4, a_scratch_id, vis_scratch["vit_merger_in"]),
                    (5, a_params_id, p_ln_dv),
                ),
                label=f"{tag}.norm",
            )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(md, 64), _div_ceil(max_vis_toks, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_merger_in"]),
                (1, a_vit_w_id, m_offs["fc1_w"]),
                (2, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (3, a_scratch_id, _vrt(5)),
            ),
            label=f"{tag}.fc1",
        )
        vis.dispatch(
            "qwen21_vit_bias_act_res_bf16",
            (_div_ceil(md, 256), max_vis_toks, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (1, a_vit_w_id, m_offs["fc1_b"]),
                (2, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_merger_in"]),
                (5, a_params_id, p_bias_gelu_merger),
            ),
            label=f"{tag}.gelu",
        )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(vcfg.out_hidden_size, 64), _div_ceil(max_vis_toks, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_merger_in"]),
                (1, a_vit_w_id, m_offs["fc2_w"]),
                (2, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (3, a_scratch_id, _vrt(6)),
            ),
            label=f"{tag}.fc2",
        )
        vis.dispatch(
            "qwen21_vit_bias_act_res_bf16",
            (_div_ceil(vcfg.out_hidden_size, 256), max_vis_toks, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (1, a_vit_w_id, m_offs["fc2_b"]),
                (2, a_scratch_id, vis_scratch["vit_merger_mid"]),
                (3, a_grid_thw_id, 0),
                (4, state_alloc_id, dst_state_off),
                (5, a_params_id, p_bias_out_merger),
            ),
            label=f"{tag}.bias_out",
        )

    ds_stride = max_vis_toks * vcfg.out_hidden_size * 2
    for l, bo in enumerate(vit_offs["blocks"]):
        vis.dispatch(
            "qwen21_vit_layernorm_bf16",
            (max_patches, 1, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_hid"]),
                (1, a_vit_w_id, bo["norm1_w"]),
                (2, a_vit_w_id, bo["norm1_b"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_norm"]),
                (5, a_params_id, p_ln_dv),
            ),
            label=f"vit.b{l}.norm1",
        )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(3 * vcfg.hidden_size, 64), _div_ceil(max_patches, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_norm"]),
                (1, a_vit_w_id, bo["qkv_w"]),
                (2, a_scratch_id, vis_scratch["vit_qkv"]),
                (3, a_scratch_id, _vrt(1)),
            ),
            label=f"vit.b{l}.qkv",
        )
        vis.dispatch(
            "qwen21_vit_qkv_bias_rope2d_bf16",
            (_div_ceil(vcfg.hidden_size // 2, 256), max_patches, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_qkv"]),
                (1, a_vit_w_id, bo["qkv_b"]),
                (2, a_grid_thw_id, 0),
                (3, a_params_id, p_rope),
            ),
            label=f"vit.b{l}.qkv_rope2d",
        )
        vis.dispatch(
            "qwen21_vit_sdpa_bf16",
            (vcfg.num_heads, _div_ceil(max_patches, 8), 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_qkv"]),
                (1, a_grid_thw_id, 0),
                (2, a_scratch_id, vis_scratch["vit_attn"]),
                (3, a_params_id, p_sdpa),
            ),
            label=f"vit.b{l}.sdpa",
        )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(vcfg.hidden_size, 64), _div_ceil(max_patches, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_attn"]),
                (1, a_vit_w_id, bo["proj_w"]),
                (2, a_scratch_id, vis_scratch["vit_tmp"]),
                (3, a_scratch_id, _vrt(2)),
            ),
            label=f"vit.b{l}.proj",
        )
        vis.dispatch(
            "qwen21_vit_bias_act_res_bf16",
            (_div_ceil(vcfg.hidden_size, 256), max_patches, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_tmp"]),
                (1, a_vit_w_id, bo["proj_b"]),
                (2, a_scratch_id, vis_scratch["vit_hid"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_hid"]),
                (5, a_params_id, p_bias_res_dv),
            ),
            label=f"vit.b{l}.res1",
        )
        vis.dispatch(
            "qwen21_vit_layernorm_bf16",
            (max_patches, 1, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_hid"]),
                (1, a_vit_w_id, bo["norm2_w"]),
                (2, a_vit_w_id, bo["norm2_b"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_norm"]),
                (5, a_params_id, p_ln_dv),
            ),
            label=f"vit.b{l}.norm2",
        )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(vcfg.intermediate_size, 64), _div_ceil(max_patches, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_norm"]),
                (1, a_vit_w_id, bo["fc1_w"]),
                (2, a_scratch_id, vis_scratch["vit_mlp"]),
                (3, a_scratch_id, _vrt(3)),
            ),
            label=f"vit.b{l}.fc1",
        )
        vis.dispatch(
            "qwen21_vit_bias_act_res_bf16",
            (_div_ceil(vcfg.intermediate_size, 256), max_patches, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_mlp"]),
                (1, a_vit_w_id, bo["fc1_b"]),
                (2, a_scratch_id, vis_scratch["vit_mlp"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_mlp"]),
                (5, a_params_id, p_bias_gelu_mlp),
            ),
            label=f"vit.b{l}.gelu",
        )
        vis.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(vcfg.hidden_size, 64), _div_ceil(max_patches, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_mlp"]),
                (1, a_vit_w_id, bo["fc2_w"]),
                (2, a_scratch_id, vis_scratch["vit_tmp"]),
                (3, a_scratch_id, _vrt(4)),
            ),
            label=f"vit.b{l}.fc2",
        )
        vis.dispatch(
            "qwen21_vit_bias_act_res_bf16",
            (_div_ceil(vcfg.hidden_size, 256), max_patches, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, vis_scratch["vit_tmp"]),
                (1, a_vit_w_id, bo["fc2_b"]),
                (2, a_scratch_id, vis_scratch["vit_hid"]),
                (3, a_grid_thw_id, 0),
                (4, a_scratch_id, vis_scratch["vit_hid"]),
                (5, a_params_id, p_bias_res_dv),
            ),
            label=f"vit.b{l}.res2",
        )
        if l in vcfg.deepstack_visual_indexes:
            ds_idx = vcfg.deepstack_visual_indexes.index(l)
            _emit_merger(
                vit_offs["deepstack"][ds_idx],
                postshuffle_norm=True,
                dst_state_off=st_fn("vision_deepstack") + ds_idx * ds_stride,
                tag=f"vit.deepstack.{ds_idx}",
            )

    _emit_merger(
        vit_offs["merger"],
        postshuffle_norm=False,
        dst_state_off=st_fn("vision_features"),
        tag="vit.merger",
    )

    # ------------------------------------------------------------------
    # Part B: 16x RGBA VAE Encoder (encoder.* + quant_conv -> state.ref_latents)
    # ------------------------------------------------------------------
    slot_a = vis_scratch["vae_slot_a"]
    slot_b = vis_scratch["vae_slot_b"]
    slot_res = vis_scratch["vae_slot_res"]
    slot_skip = vis_scratch["vae_slot_skip"]
    slot_nhwc = vis_scratch["vae_slot_nhwc"]
    slot_q = vis_scratch["vae_slot_q"]
    slot_k = vis_scratch["vae_slot_k"]
    slot_vt = vis_scratch["vae_slot_vt"]
    slot_im2col = vis_scratch["vae_slot_im2col"]

    max_px_0 = max_patches * (vae_cfg.scale_factor_spatial * vae_cfg.scale_factor_spatial)
    p_unpatch = p_fn(struct.pack("<4If3I", max_patches, 0, vcfg.patch_size, 0, 0.0, 0, 0, 0))
    vis.dispatch(
        "qwen21_unpatch_image_to_rgba_nchw_bf16",
        (_div_ceil(max_px_0, 256), 1, 1),
        (256, 1, 1),
        (
            (0, a_image_tensor_id, 0),
            (1, a_grid_thw_id, 0),
            (2, a_scratch_id, slot_a),
            (3, a_params_id, p_unpatch),
        ),
        label="vae_enc.unpatch_rgba",
    )

    def _emit_enc_norm(prefix: str, in_off: int, out_off: int, c_in: int, level: int, silu: int) -> None:
        max_px = max(1, max_px_0 >> (2 * level))
        pn = p_fn(struct.pack("<11If", level, c_in, c_in, 1, 0, 0, 0, silu, level, 1, 1, vae_cfg.rms_eps))
        vis.dispatch(
            "qwen21_vae_enc_rmsnorm_silu_bf16",
            (_div_ceil(max_px, 256), 1, 1),
            (256, 1, 1),
            (
                (0, a_scratch_id, in_off),
                (1, a_vae_enc_w_id, vae_enc_offs[f"{prefix}.gamma"]),
                (2, a_scratch_id, lvl_dims_off),
                (3, a_scratch_id, out_off),
                (4, a_params_id, pn),
            ),
            label=f"{prefix}.norm",
        )

    def _emit_enc_conv(
        prefix: str,
        in_off: int,
        out_off: int,
        c_in: int,
        c_out: int,
        level_in: int,
        level_out: int,
        k_size: int,
        pad_mode: int,
        add_res: int = 0,
    ) -> None:
        h_max, w_max = _max_hw_for_level(level_out)
        k_al = align_up_elems(c_in * k_size * k_size, BF16_ROW_ALIGN_ELEMS)
        for y0 in range(0, h_max, VAE_ENC_STRIP_MAX_H):
            strip_max = min(VAE_ENC_STRIP_MAX_H, h_max - y0)
            m_max = min(max(1, max_px_0 >> (2 * level_out)), strip_max * w_max)
            gemm_slot = _alloc_vae_gemm(level_out, y0, VAE_ENC_STRIP_MAX_H, c_out, k_al)
            p_im = p_fn(
                struct.pack(
                    "<11If",
                    level_in,
                    c_in,
                    c_out,
                    k_size,
                    pad_mode,
                    y0,
                    VAE_ENC_STRIP_MAX_H,
                    k_al,
                    level_out,
                    1,
                    1,
                    0.0,
                )
            )
            vis.dispatch(
                "qwen21_vae_enc_im2col_strip_bf16",
                (_div_ceil(k_al, 256), m_max, 1),
                (256, 1, 1),
                (
                    (0, a_scratch_id, in_off),
                    (1, a_scratch_id, lvl_dims_off),
                    (2, a_scratch_id, slot_im2col),
                    (3, a_params_id, p_im),
                ),
                label=f"{prefix}.s{y0}.im2col",
            )
            vis.dispatch(
                "gemm_bf16_out_128x64",
                (_div_ceil(c_out, 64), _div_ceil(m_max, 128), 1),
                (128, 1, 1),
                (
                    (0, a_scratch_id, slot_im2col),
                    (1, a_vae_enc_w_id, vae_enc_offs[f"{prefix}.weight"]),
                    (2, a_scratch_id, slot_nhwc),
                    (3, a_scratch_id, _vrt(gemm_slot)),
                ),
                label=f"{prefix}.s{y0}.gemm",
            )
            p_sc = p_fn(
                struct.pack(
                    "<11If",
                    level_in,
                    c_in,
                    c_out,
                    k_size,
                    pad_mode,
                    y0,
                    VAE_ENC_STRIP_MAX_H,
                    add_res,
                    level_out,
                    1,
                    1,
                    0.0,
                )
            )
            vis.dispatch(
                "qwen21_vae_enc_nhwc_bias_to_nchw_bf16",
                (_div_ceil(m_max * c_out, 256), 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch_id, slot_nhwc),
                    (1, a_vae_enc_w_id, vae_enc_offs[f"{prefix}.bias"]),
                    (2, a_scratch_id, lvl_dims_off),
                    (3, a_scratch_id, out_off),
                    (4, a_params_id, p_sc),
                ),
                label=f"{prefix}.s{y0}.scatter",
            )

    # Clean 4-slot register allocation for encoder resblocks (slot_a, slot_b, slot_res, slot_skip never overlap im2col)
    def _emit_enc_resblock_clean(prefix: str, cur_slot: int, in_d: int, out_d: int, level: int) -> int:
        work_slot = next(s for s in (slot_a, slot_b, slot_res) if s != cur_slot)
        if in_d != out_d:
            sc_slot = next(s for s in (slot_a, slot_b, slot_res) if s not in (cur_slot, work_slot))
            _emit_enc_conv(f"{prefix}.conv_shortcut", cur_slot, sc_slot, in_d, out_d, level, level, 1, 0, add_res=0)
        else:
            sc_slot = cur_slot
        _emit_enc_norm(f"{prefix}.norm1", cur_slot, work_slot, in_d, level, silu=1)
        # Store conv1 output into cur_slot if in_d != out_d (cur_slot is now dead!), else into third slot
        conv1_out = cur_slot if in_d != out_d else next(
            s for s in (slot_a, slot_b, slot_res) if s not in (sc_slot, work_slot)
        )
        _emit_enc_conv(f"{prefix}.conv1", work_slot, conv1_out, in_d, out_d, level, level, 3, 1, add_res=0)
        _emit_enc_norm(f"{prefix}.norm2", conv1_out, work_slot, out_d, level, silu=1)
        _emit_enc_conv(f"{prefix}.conv2", work_slot, sc_slot, out_d, out_d, level, level, 3, 1, add_res=1)
        return sc_slot

    # 1. encoder.conv_in (slot_a -> slot_b)
    _emit_enc_conv("encoder.conv_in", slot_a, slot_b, vae_cfg.in_channels, edims[0], 0, 0, 3, 1, add_res=0)
    cur_slot = slot_b

    # 2. encoder.down_blocks.0..num_levels-1
    for i, (in_d, out_d) in enumerate(zip(edims[:-1], edims[1:])):
        down_flag = i != num_levels - 1
        max_px_in = max(1, max_px_0 >> (2 * i))
        if vae_cfg.is_residual:
            vis.buffer_copy(
                a_scratch_id,
                cur_slot,
                a_scratch_id,
                slot_skip,
                in_d * max_px_in * 2,
                label=f"vae_enc.d{i}.save_skip",
            )
        cur_in = in_d
        for r in range(vae_cfg.num_res_blocks):
            cur_slot = _emit_enc_resblock_clean(f"encoder.down_blocks.{i}.resnets.{r}", cur_slot, cur_in, out_d, i)
            cur_in = out_d
        level_out = i + 1 if down_flag else i
        if down_flag:
            dst_slot = slot_a if cur_slot != slot_a else slot_b
            _emit_enc_conv(
                f"encoder.down_blocks.{i}.downsampler.resample.1",
                cur_slot,
                dst_slot,
                out_d,
                out_d,
                i,
                level_out,
                3,
                2,
                add_res=0,
            )
            cur_slot = dst_slot
        if vae_cfg.is_residual:
            ft = 2 if (down_flag and vae_cfg.temperal_downsample[i]) else 1
            fs = 2 if down_flag else 1
            max_px_out = max(1, max_px_0 >> (2 * level_out))
            p_avg = p_fn(struct.pack("<11If", i, in_d, out_d, 1, 0, 0, 0, 0, level_out, ft, fs, 0.0))
            vis.dispatch(
                "qwen21_vae_enc_avg_down3d_add_bf16",
                (_div_ceil(out_d * max_px_out, 256), 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch_id, slot_skip),
                    (1, a_scratch_id, lvl_dims_off),
                    (2, a_scratch_id, cur_slot),
                    (3, a_params_id, p_avg),
                ),
                label=f"vae_enc.d{i}.avg_down3d_add",
            )

    # 3. encoder.mid_block (at last_l, max_patches spatial tokens)
    c_mid = edims[-1]
    cur_slot = _emit_enc_resblock_clean("encoder.mid_block.resnets.0", cur_slot, c_mid, c_mid, last_l)
    work_mid = slot_b if cur_slot != slot_b else slot_a
    qkv_mid = next(s for s in (slot_a, slot_b, slot_res) if s not in (cur_slot, work_mid))
    _emit_enc_norm("encoder.mid_block.attentions.0.norm", cur_slot, work_mid, c_mid, last_l, silu=0)
    _emit_enc_conv(
        "encoder.mid_block.attentions.0.to_qkv", work_mid, qkv_mid, c_mid, 3 * c_mid, last_l, last_l, 1, 0, add_res=0
    )
    p_mid_s = p_fn(struct.pack("<11If", last_l, c_mid, c_mid, 1, 0, 0, 0, 0, last_l, 1, 1, 1.0 / (c_mid ** 0.5)))
    vis.dispatch(
        "qwen21_vae_enc_mid_split_qkv_bf16",
        (_div_ceil(max_patches * c_mid, 256), 1, 1),
        (256, 1, 1),
        (
            (0, a_scratch_id, qkv_mid),
            (1, a_scratch_id, lvl_dims_off),
            (2, a_scratch_id, slot_q),
            (3, a_scratch_id, slot_k),
            (4, a_scratch_id, slot_vt),
            (5, a_params_id, p_mid_s),
        ),
        label="vae_enc.mid.split_qkv",
    )
    vis.dispatch(
        "gemm_bf16_out_128x64",
        (_div_ceil(max_patches, 64), _div_ceil(max_patches, 128), 1),
        (128, 1, 1),
        (
            (0, a_scratch_id, slot_q),
            (1, a_scratch_id, slot_k),
            (2, a_scratch_id, slot_im2col),
            (3, a_scratch_id, _vrt(7)),
        ),
        label="vae_enc.mid.qk_gemm",
    )
    vis.dispatch(
        "qwen21_vae_enc_mid_softmax_bf16",
        (max_patches, 1, 1),
        (256, 1, 1),
        (
            (0, a_scratch_id, slot_im2col),
            (1, a_scratch_id, lvl_dims_off),
            (2, a_params_id, p_mid_s),
        ),
        label="vae_enc.mid.softmax",
    )
    vis.dispatch(
        "gemm_bf16_out_128x64",
        (_div_ceil(c_mid, 64), _div_ceil(max_patches, 128), 1),
        (128, 1, 1),
        (
            (0, a_scratch_id, slot_im2col),
            (1, a_scratch_id, slot_vt),
            (2, a_scratch_id, slot_q),
            (3, a_scratch_id, _vrt(8)),
        ),
        label="vae_enc.mid.pv_gemm",
    )
    vis.dispatch(
        "qwen21_vae_enc_mid_attn_to_nchw_bf16",
        (_div_ceil(max_patches * c_mid, 256), 1, 1),
        (256, 1, 1),
        (
            (0, a_scratch_id, slot_q),
            (1, a_scratch_id, lvl_dims_off),
            (2, a_scratch_id, work_mid),
            (3, a_params_id, p_mid_s),
        ),
        label="vae_enc.mid.to_nchw",
    )
    _emit_enc_conv(
        "encoder.mid_block.attentions.0.proj", work_mid, cur_slot, c_mid, c_mid, last_l, last_l, 1, 0, add_res=1
    )
    cur_slot = _emit_enc_resblock_clean("encoder.mid_block.resnets.1", cur_slot, c_mid, c_mid, last_l)

    # 4. encoder.norm_out -> encoder.conv_out -> quant_conv -> normalize & pack into state.ref_latents
    alt_end = slot_b if cur_slot != slot_b else slot_a
    _emit_enc_norm("encoder.norm_out", cur_slot, alt_end, c_mid, last_l, silu=1)
    _emit_enc_conv("encoder.conv_out", alt_end, cur_slot, c_mid, 2 * vae_cfg.z_dim, last_l, last_l, 3, 1, add_res=0)
    _emit_enc_conv("quant_conv", cur_slot, alt_end, 2 * vae_cfg.z_dim, 2 * vae_cfg.z_dim, last_l, last_l, 1, 0, add_res=0)

    p_pack_ref = p_fn(struct.pack("<11If", last_l, 2 * vae_cfg.z_dim, vae_cfg.z_dim, 1, 0, 0, 0, 0, last_l, 1, 1, 0.0))
    vis.dispatch(
        "qwen21_vae_enc_pack_ref_latents_bf16",
        (_div_ceil(max_patches * vae_cfg.z_dim, 256), 1, 1),
        (256, 1, 1),
        (
            (0, a_scratch_id, alt_end),
            (1, a_dit_g_id, dit_g["vae_mean"]),
            (2, a_dit_g_id, dit_g["vae_std"]),
            (3, a_scratch_id, lvl_dims_off),
            (4, state_alloc_id, st_fn("ref_latents")),
            (5, a_params_id, p_pack_ref),
        ),
        label="vae_enc.pack_ref_latents",
    )


__all__ = [
    "QWEN21_EDIT_KERNEL_SPECS",
    "QWEN21_EDIT_MSL",
    "QWEN21_IMAGE1_TAG_TOKEN_IDS",
    "QWEN21_IMAGE_PAD_TOKEN_ID",
    "QWEN21_MROPE_SECTIONS",
    "QWEN21_VISION_END_TOKEN_ID",
    "VAE_ENC_STRIP_MAX_H",
    "compute_vision_scratch_layout",
    "pack_qwen21_vae_encoder_arena",
    "pack_qwen3vl_vit_arena",
    "record_qwen21_vision_program",
]
