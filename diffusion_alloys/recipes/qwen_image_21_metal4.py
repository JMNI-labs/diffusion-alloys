"""Executable Metal 4 ``SerializedProgramBundle`` & signed ``ingot`` exporter for ``Qwen/Qwen-Image-2.1-Turbo``.

Pure Python/NumPy + ``smelt`` + ``grain`` implementation (zero ``torch``, ``diffusers``,
``transformers``, or ``alloys`` imports):

- Compiles ``grain``'s verified MSL 4.1 diffusion, linear, norm/RoPE, state, and 2D/RGBA
  VAE kernels alongside ``QWEN21_GLUE_MSL`` into a single fat ``[air64 + applegpu]``
  ``MTL4Archive`` via ``superalloy_crucible``.
- Emits concrete 64-bit symbolic ``SerializedProgramBundle`` ops across all configured
  multi-resolution buckets (sharing 100% of persistent weight arenas — zero weight
  duplication across resolutions) for all 3 Contract-v4 programs:
  - **``DIFFUSION_ENCODE``:** Prepends/appends exact ``Qwen3-VL-8B`` T2I template tokens
    on GPU, runs 36L ``Qwen3-VL-8B`` (in data-free ``w8a8_two_rot`` saving ~6.5 GiB or
    lossless ``bf16``, extracting **pre-final-RMSNorm** hidden states), slices off
    ``drop_idx=14`` system tokens, projects through ``txt_in`` (ZeroCenterRMSNorm +
    GELU-tanh), runs the 32L DiT causal text prefix **once** (``t=0`` modulation) to
    populate the prefix KV cache, and draws initial Philox-4x32-10 latents.
  - **``DIFFUSION_DENOISE``:** Uniform 32L Single-Stream DiT step across all 8 native
    Turbo steps using fused single-pass ``AdaLN+SmoothQuant+FWHT128+INT8`` and
    ``SwiGLU+SmoothQuant+FWHT128+INT8`` (eliminating 93 dispatches/barriers and ~9.7 GiB
    DRAM traffic per step), shape-optimal ``64x128`` / ``128x64`` (``NO_SWIZZLE``)
    Apple10 W8A8 NAX GEMMs, automatic ``act_rms_ratio > 100x`` BF16 outlier promotion,
    and FP32 Euler step with BF16 mirror.
  - **``DIFFUSION_DECODE``:** Full ``AutoencoderKLQwenImage21`` 64ch 16x spatial RGBA VAE
    using coalesced 16x16 TG-SRAM tiled striped im2col & NHWC->NCHW scatter kernels,
    emitting ``MediaPixelFormat.RGBA8`` directly into ``MEDIA_OUTPUT_BYTES``.
"""

from __future__ import annotations

import gc
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.compact import CompactMode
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
    StateRegionSpec,
    align_up,
    build_diffusion_state_layout,
)
from diffusion_alloys.components.vae_qwen21 import (
    BF16_ROW_ALIGN_ELEMS,
    QWEN21_VAE_LATENTS_MEAN,
    QWEN21_VAE_LATENTS_STD,
    align_up_elems,
    pack_conv2d_weight_for_im2col_bf16,
    plan_qwen21_vae_decoder_weights,
)
from diffusion_alloys.components.vit_qwen3vl import Qwen3VlVisionConfig
from diffusion_alloys.recipes.qwen_image_21 import (
    QWEN21_AXES_DIMS_ROPE,
    QWEN21_NORM_EPS,
    QWEN21_TURBO_SAMPLE_SIGMAS,
    build_qwen21_inv_freq,
    plan_qwen_image_21_dit_weights,
)
from diffusion_alloys.recipes.qwen_image_21_edit_metal4 import (
    QWEN21_EDIT_KERNEL_SPECS,
    QWEN21_EDIT_MSL,
    QWEN21_IMAGE1_TAG_TOKEN_IDS,
    QWEN21_IMAGE_PAD_TOKEN_ID,
    QWEN21_MROPE_SECTIONS,
    QWEN21_VISION_END_TOKEN_ID,
    compute_vision_scratch_layout,
    pack_qwen21_vae_encoder_arena,
    pack_qwen3vl_vit_arena,
    record_qwen21_vision_program,
)
from diffusion_alloys.recipes.qwen_image_21_exporter import (
    DEFAULT_QWEN21_BUCKETS,
    QWEN3_VL_8B_EOS_TOKENS,
    Qwen21ModelConfig,
)

# Exact Qwen3-VL BPE token IDs verified against Qwen/Qwen-Image-2.1-Turbo/processor/tokenizer.json:
# "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n" (14 tokens = drop_idx)
# + "<|im_start|>user\n" (3 tokens) -> 17 prefix tokens.
QWEN21_SYS_DROP_IDX: int = 14
QWEN21_PREFIX_TOKEN_IDS: tuple[int, ...] = (
    151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,
    151644, 872, 198,
)
# "<|im_end|>\n<|im_start|>assistant\n" (5 suffix tokens).
QWEN21_SUFFIX_TOKEN_IDS: tuple[int, ...] = (151645, 198, 151644, 77091, 198)

INGOT_PAGE_ALIGN: int = 16_384
ARENA_TENSOR_ALIGN: int = 256
PARAM_SLOT_BYTES: int = 64

# ---------------------------------------------------------------------------
# Zero-warning MSL 4.1 glue & fused kernels compiled into the same MTL4Archive
# ---------------------------------------------------------------------------

QWEN21_GLUE_MSL: str = r"""
#include <metal_stdlib>
#include "grain/common.h"
#include "grain/fwht128.h"
#include "grain/abi/diffusion.h"
#include "grain/abi/linear.h"
#include "grain/abi/norm_rope.h"
#include "grain/abi/state.h"

using namespace metal;

struct Qwen21PrepParams {
    uint32_t max_text_toks;
    uint32_t prefix_tok_cnt;
    uint32_t suffix_tok_cnt;
    uint32_t drop_idx;
    uint32_t lat_h;
    uint32_t lat_w;
    uint32_t text_H;
    uint32_t dit_H;
    uint32_t dit_FFN;
    uint32_t dit_num_heads;
    uint32_t dit_head_dim;
    uint32_t axis_d0;
    uint32_t axis_d1;
    uint32_t axis_d2;
    float    dit_eps;
    uint32_t gemm_dn_flags;
};
static_assert(sizeof(Qwen21PrepParams) == 64, "Qwen21PrepParams must be 64 bytes");

struct Qwen21ElemParams {
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen21ElemParams) == 16, "Qwen21ElemParams must be 16 bytes");

struct Qwen21SliceParams {
    uint32_t drop_idx;
    uint32_t max_rows;
    uint32_t H;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21SliceParams) == 16, "Qwen21SliceParams must be 16 bytes");

struct Qwen21KvParams {
    uint32_t H;
    uint32_t S_img;
    uint32_t max_prefix;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21KvParams) == 16, "Qwen21KvParams must be 16 bytes");

struct Qwen21SelectModParams {
    uint32_t H;
    uint32_t max_steps;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21SelectModParams) == 16, "Qwen21SelectModParams must be 16 bytes");

struct Qwen21FusedAdaLnParams {
    uint32_t M;
    uint32_t H;
    float    eps;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21FusedAdaLnParams) == 16, "Qwen21FusedAdaLnParams must be 16 bytes");

struct Qwen21FusedSwigluParams {
    uint32_t M;
    uint32_t FFN;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21FusedSwigluParams) == 16, "Qwen21FusedSwigluParams must be 16 bytes");

struct Qwen21VaeUnpackParams {
    uint32_t z_dim;
    uint32_t lat_hw;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21VaeUnpackParams) == 16, "Qwen21VaeUnpackParams must be 16 bytes");

struct Qwen21VaeBiasLayoutParams {
    uint32_t HW;        // full H * W of NCHW tensor
    uint32_t C_out;
    uint32_t add_res;
    uint32_t hw_offset; // starting pixel offset (y_start * W) for striped convs
    uint32_t strip_hw;  // pixels in this strip (0 -> HW)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(Qwen21VaeBiasLayoutParams) == 32, "Qwen21VaeBiasLayoutParams must be 32 bytes");

struct Qwen21VaeIm2colStripParams {
    uint32_t C_in;
    uint32_t H;
    uint32_t W;
    uint32_t kH;
    uint32_t kW;
    uint32_t pad_h;
    uint32_t pad_w;
    uint32_t y_start;
    uint32_t strip_h;
    uint32_t out_stride;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21VaeIm2colStripParams) == 48, "Qwen21VaeIm2colStripParams must be 48 bytes");

struct Qwen21VaeMidSplitParams {
    uint32_t HW;
    uint32_t C;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qwen21VaeMidSplitParams) == 16, "Qwen21VaeMidSplitParams must be 16 bytes");

struct Qwen21SoftmaxParams {
    uint32_t M;
    uint32_t N;
    float    scale;
    uint32_t _pad0;
};
static_assert(sizeof(Qwen21SoftmaxParams) == 16, "Qwen21SoftmaxParams must be 16 bytes");

// Single-threadgroup setup kernel at the top of DIFFUSION_ENCODE:
// Builds full prompt token IDs, 1D text positions, dynamic 3D DiT RoPE coordinates,
// step_meta, and patches all 16 dynamic runtime_params slots (64 B stride).
[[kernel]] void qwen21_prep_text_and_pos(
    device const uint32_t* query_len_buf   [[buffer(0)]],
    device const uint32_t* prompt_toks     [[buffer(1)]],
    device const int32_t*  prefix_toks     [[buffer(2)]],
    device const int32_t*  suffix_toks     [[buffer(3)]],
    device int32_t*        full_toks_out   [[buffer(4)]],
    device int32_t*        pos_1d_out      [[buffer(5)]],
    device int32_t*        pos_3d_txt_out  [[buffer(6)]],
    device int32_t*        pos_3d_img_out  [[buffer(7)]],
    device uint32_t*       step_meta_out   [[buffer(8)]],
    device uint8_t*        runtime_params  [[buffer(9)]],
    constant Qwen21PrepParams& p           [[buffer(10)]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const uint overhead = p.prefix_tok_cnt + p.suffix_tok_cnt;
    const uint max_user = (p.max_text_toks > overhead) ? (p.max_text_toks - overhead) : 0u;
    const uint raw_user = query_len_buf[0];
    const uint user_len = min(raw_user, max_user);
    const uint total_len = overhead + user_len;
    const uint prefix_len = (total_len > p.drop_idx) ? (total_len - p.drop_idx) : 1u;
    const uint S_img = p.lat_h * p.lat_w;

    for (uint i = tid; i < p.max_text_toks; i += 256u) {
        int32_t tok = 0;
        if (i < p.prefix_tok_cnt) {
            tok = prefix_toks[i];
        } else if (i < p.prefix_tok_cnt + user_len) {
            tok = int32_t(prompt_toks[i - p.prefix_tok_cnt]);
        } else if (i < total_len) {
            tok = suffix_toks[i - (p.prefix_tok_cnt + user_len)];
        }
        full_toks_out[i] = tok;
        pos_1d_out[i] = (i < total_len) ? int32_t(i) : -1;

        const int32_t c = int32_t(i);
        pos_3d_txt_out[i * 3u + 0u] = c;
        pos_3d_txt_out[i * 3u + 1u] = c;
        pos_3d_txt_out[i * 3u + 2u] = c;
    }

    const int32_t h_shift = int32_t(p.lat_h) - int32_t(p.lat_h >> 1u);
    const int32_t w_shift = int32_t(p.lat_w) - int32_t(p.lat_w >> 1u);
    for (uint idx = tid; idx < S_img; idx += 256u) {
        const uint ih = idx / p.lat_w;
        const uint iw = idx % p.lat_w;
        pos_3d_img_out[idx * 3u + 0u] = int32_t(prefix_len);
        pos_3d_img_out[idx * 3u + 1u] = int32_t(ih) - h_shift;
        pos_3d_img_out[idx * 3u + 2u] = int32_t(iw) - w_shift;
    }

    if (tid == 0u) {
        step_meta_out[0] = total_len;
        step_meta_out[1] = prefix_len;
        step_meta_out[2] = prefix_len + S_img;
        step_meta_out[3] = S_img;

        const uint H = p.dit_H;
        const uint FFN = p.dit_FFN;
        const float sm_scale = 1.0f / sqrt(float(p.dit_head_dim));

        // Slot 0: dit_prefix_adaln_p
        auto* s0 = reinterpret_cast<device GrainDitAdaLnParams*>(runtime_params + 0u * 64u);
        s0->S = prefix_len; s0->H = H; s0->x_stride = H; s0->out_stride = H;
        s0->eps = p.dit_eps; s0->broadcast_mod = 1u; s0->mode = GRAIN_DIT_NORM_LAYERNORM;
        s0->_pad0 = GRAIN_DIT_ADALN_FLAG_NO_GAMMA | GRAIN_DIT_ADALN_FLAG_NO_SHIFT;

        // Slot 1: dit_prefix_gate_p
        auto* s1 = reinterpret_cast<device GrainDitGatedResParams*>(runtime_params + 1u * 64u);
        s1->S = prefix_len; s1->H = H; s1->res_stride = H; s1->branch_stride = H;
        s1->broadcast_gate = 1u; s1->_pad[0] = GRAIN_DIT_GATED_RES_FLAG_TANH;
        s1->_pad[1] = 0u; s1->_pad[2] = 0u;

        // Slot 2: dit_prefix_rope_p
        auto* s2 = reinterpret_cast<device GrainDitRopeNdParams*>(runtime_params + 2u * 64u);
        s2->S = prefix_len; s2->num_q_heads = p.dit_num_heads; s2->num_kv_heads = p.dit_num_heads;
        s2->head_dim = p.dit_head_dim; s2->q_stride = 3u * H; s2->k_stride = 3u * H;
        s2->apply_qk_norm = 1u; s2->eps = p.dit_eps;
        s2->axis_dims[0] = p.axis_d0; s2->axis_dims[1] = p.axis_d1; s2->axis_dims[2] = p.axis_d2;
        s2->_pad0 = 0u;

        // Slot 3: dit_prefix_attn_p (causal prefix self-attention)
        auto* s3 = reinterpret_cast<device GrainDitFlashAttnParams*>(runtime_params + 3u * 64u);
        s3->B = 1u; s3->S_q = prefix_len; s3->S_kv = prefix_len;
        s3->num_q_heads = p.dit_num_heads; s3->num_kv_heads = p.dit_num_heads;
        s3->head_dim = p.dit_head_dim;
        s3->q_stride = 3u * H; s3->k_stride = 3u * H; s3->v_stride = 3u * H; s3->o_stride = H;
        s3->mask_mode = GRAIN_DIT_ATTN_MASK_CAUSAL; s3->causal_prefix_len = prefix_len;
        s3->sm_scale = sm_scale; s3->_pad[0] = 0u; s3->_pad[1] = 0u; s3->_pad[2] = 0u;

        const bool is_g128 = ((p.gemm_dn_flags & 1u) != 0u);
        const uint dn_no_swizzle = p.gemm_dn_flags & 0x80000000u;

        // Slot 4: dit_prefix_prep_h_p
        auto* s4 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 4u * 64u);
        s4->M = prefix_len; s4->K = H; s4->in_stride = H; s4->out_stride = H;
        s4->scale_stride = is_g128 ? prefix_len : 1u;
        s4->group_size = is_g128 ? 128u : 0u;
        s4->_pad0 = 0u; s4->_pad1 = 0u;

        // Slot 5: dit_prefix_prep_ffn_p
        auto* s5 = reinterpret_cast<device GrainActPrepParams*>(runtime_params + 5u * 64u);
        s5->M = prefix_len; s5->K = FFN; s5->in_stride = FFN; s5->out_stride = FFN;
        s5->scale_stride = is_g128 ? prefix_len : 1u;
        s5->group_size = is_g128 ? 128u : 0u;
        s5->_pad0 = 0u; s5->_pad1 = 0u;

        // Slot 6: dit_prefix_gemm_qkv_p
        auto* s6 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 6u * 64u);
        s6->M = prefix_len; s6->N = 3u * H; s6->K = H;
        s6->A_stride = H; s6->B_stride = H; s6->C_stride = 3u * H;
        s6->A_scale_stride = is_g128 ? prefix_len : 0u;
        s6->B_scale_stride = is_g128 ? (3u * H) : 0u;

        // Slot 7: dit_prefix_gemm_out_p
        auto* s7 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 7u * 64u);
        s7->M = prefix_len; s7->N = H; s7->K = H;
        s7->A_stride = H; s7->B_stride = H; s7->C_stride = H;
        s7->A_scale_stride = is_g128 ? prefix_len : 0u;
        s7->B_scale_stride = is_g128 ? H : 0u;

        // Slot 8: dit_prefix_gemm_gu_p
        auto* s8 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 8u * 64u);
        s8->M = prefix_len; s8->N = 2u * FFN; s8->K = H;
        s8->A_stride = H; s8->B_stride = H; s8->C_stride = 2u * FFN;
        s8->A_scale_stride = is_g128 ? prefix_len : 0u;
        s8->B_scale_stride = is_g128 ? (2u * FFN) : 0u;

        // Slot 9: dit_prefix_gemm_dn_p
        auto* s9 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 9u * 64u);
        s9->M = prefix_len; s9->N = H; s9->K = FFN;
        s9->A_stride = FFN; s9->B_stride = FFN; s9->C_stride = H;
        s9->A_scale_stride = (is_g128 ? prefix_len : 0u) | dn_no_swizzle;
        s9->B_scale_stride = is_g128 ? H : 0u;

        // Slot 10: dit_prefix_swiglu_p
        auto* s10 = reinterpret_cast<device GrainSwigluParams*>(runtime_params + 10u * 64u);
        s10->M = prefix_len; s10->I = FFN; s10->gate_stride = 2u * FFN;
        s10->up_stride = 2u * FFN; s10->out_stride = FFN; s10->layout = 1u;
        s10->_pad0 = 0u; s10->_pad1 = 0u;

        // Slot 11: dit_img_attn_p (image tokens attending to full [prefix_kv | img_kv])
        auto* s11 = reinterpret_cast<device GrainDitFlashAttnParams*>(runtime_params + 11u * 64u);
        s11->B = 1u; s11->S_q = S_img; s11->S_kv = prefix_len + S_img;
        s11->num_q_heads = p.dit_num_heads; s11->num_kv_heads = p.dit_num_heads;
        s11->head_dim = p.dit_head_dim;
        s11->q_stride = 3u * H; s11->k_stride = H; s11->v_stride = H; s11->o_stride = H;
        s11->mask_mode = GRAIN_DIT_ATTN_MASK_FULL; s11->causal_prefix_len = prefix_len;
        s11->sm_scale = sm_scale; s11->_pad[0] = 0u; s11->_pad[1] = 0u; s11->_pad[2] = 0u;

        // Slot 12: txt_in_norm_p
        auto* s12 = reinterpret_cast<device GrainRmsNormParams*>(runtime_params + 12u * 64u);
        s12->M = prefix_len; s12->H = p.text_H; s12->in_stride = p.text_H;
        s12->out_stride = p.text_H; s12->res_stride = 0u; s12->eps = p.dit_eps;
        s12->_pad0 = 0u; s12->_pad1 = 0u;

        // Slot 13: txt_in_gemm1_p (text_H -> dit_H)
        auto* s13 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 13u * 64u);
        s13->M = prefix_len; s13->N = H; s13->K = p.text_H;
        s13->A_stride = p.text_H; s13->B_stride = p.text_H; s13->C_stride = H;
        s13->A_scale_stride = 0u; s13->B_scale_stride = 0u;

        // Slot 14: txt_in_gemm2_p (dit_H -> dit_H)
        auto* s14 = reinterpret_cast<device GrainGemmParams*>(runtime_params + 14u * 64u);
        s14->M = prefix_len; s14->N = H; s14->K = H;
        s14->A_stride = H; s14->B_stride = H; s14->C_stride = H;
        s14->A_scale_stride = 0u; s14->B_scale_stride = 0u;

        // Slot 15: dit_prefix_fused_adaln_p (for fused AdaLN+FWHT128 on prefix tokens)
        auto* s15 = reinterpret_cast<device Qwen21FusedAdaLnParams*>(runtime_params + 15u * 64u);
        s15->M = prefix_len; s15->H = H; s15->eps = p.dit_eps; s15->_pad0 = 0u;
    }
}

// ===========================================================================
// Fused Single-Pass Scale-Only LayerNorm AdaLN + SmoothQuant + FWHT128 + INT8
// Eliminates the intermediate [S_img, H] BF16 norm buffer (64 dispatches, 64
// barriers, and 4.10 GiB DRAM R+W per 1024x1024 denoising step!).
// Supports H % 128 == 0, H <= 4096. Dispatch: grid=(M,1,1), tg=(256,1,1).
// ===========================================================================
[[kernel]] void qwen21_adaln_fwht128_smooth_quant_int8_bf16(
    device const bfloat*           X          [[buffer(0)]], // [M, H]
    device const bfloat*           scale_mod  [[buffer(1)]], // [H] broadcast scale
    device const float*            inv_smooth [[buffer(2)]], // [H]
    device int8_t*                 X_q        [[buffer(3)]], // [M, H]
    device float*                  A_scale    [[buffer(4)]], // [M]
    constant Qwen21FusedAdaLnParams& p        [[buffer(5)]],
    uint tgid_x                               [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint simd_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    const uint m = tgid_x;
    if (m >= p.M || p.H == 0u) return;

    const uint H = p.H;
    const uint num_blks = H >> 7u;
    const ulong row_off = ulong(m) * ulong(H);
    const uint base4 = lane * 4u;

    threadgroup float tg_red[8];
    threadgroup float tg_scalar;

    float4 xv[4];
    float partial_sum = 0.0f;
    GRAIN_UNROLL_FULL
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const ulong off = ulong(blk << 7u) + base4;
            const float4 v = float4(*reinterpret_cast<device const bfloat4*>(X + row_off + off));
            xv[bi] = v;
            partial_sum += (v.x + v.y) + (v.z + v.w);
        } else {
            xv[bi] = float4(0.0f);
        }
    }

    // Reduce mean across 8 simdgroups
    {
        const float sg = simd_sum(partial_sum);
        if (lane == 0u) tg_red[simd_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float tot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_scalar = tot / float(H);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = tg_scalar;

    // Centered variance in registers (zero catastrophic cancellation on outliers)
    float partial_var = 0.0f;
    GRAIN_UNROLL_FULL
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const float4 d = xv[bi] - float4(mean);
            xv[bi] = d;
            partial_var = fma(d.x, d.x, partial_var);
            partial_var = fma(d.y, d.y, partial_var);
            partial_var = fma(d.z, d.z, partial_var);
            partial_var = fma(d.w, d.w, partial_var);
        }
    }

    {
        const float sg = simd_sum(partial_var);
        if (lane == 0u) tg_red[simd_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float tot = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
            if (lane == 0u) tg_scalar = rsqrt(max(tot / float(H), 0.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = tg_scalar;

    // Scale-only AdaLN * inv_smooth -> FWHT128 -> row absmax
    float local_max = 0.0f;
    GRAIN_UNROLL_FULL
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const ulong off = ulong(blk << 7u) + base4;
            const float4 sc = float4(1.0f) + float4(*reinterpret_cast<device const bfloat4*>(scale_mod + off));
            const float4 invs = *reinterpret_cast<device const float4*>(inv_smooth + off);
            const float4 y = (xv[bi] * inv_std) * sc * invs;
            const float4 w = grain_fwht128_simd_unscaled(y, lane);
            xv[bi] = w;
            const float4 av = fabs(w);
            local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
        }
    }

    const float sg_max = simd_max(local_max);
    if (lane == 0u) tg_red[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = simd_max((lane < 8u) ? tg_red[lane] : 0.0f);
    const bool valid_scale = (row_max > 1e-30f) && isfinite(row_max);
    const float inv_scale = valid_scale ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        A_scale[m] = valid_scale ? ((row_max * GRAIN_FWHT128_INV_SQRT128) / 127.0f) : 1.0f;
    }

    GRAIN_UNROLL_FULL
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const ulong off = ulong(blk << 7u) + base4;
            *reinterpret_cast<device char4*>(X_q + row_off + off) =
                grain_quant_i8_magic_rne_f4(xv[bi], inv_scale, valid_scale);
        }
    }
}

// ===========================================================================
// Fused Single-Pass SwiGLU (concat [M, 2*FFN]) + SmoothQuant + FWHT128 + INT8
// Eliminates the 96 MiB intermediate [S_img, 12288] BF16 SwiGLU buffer (29
// dispatches, 29 barriers, and 5.57 GiB DRAM R+W per 1024x1024 denoising step!).
// Supports FFN % 128 == 0, FFN <= 12288. Dispatch: grid=(M,1,1), tg=(256,1,1).
// ===========================================================================
[[kernel]] void qwen21_swiglu_fwht128_smooth_quant_int8_bf16(
    device const bfloat*            gate_up    [[buffer(0)]], // [M, 2 * FFN]
    device const float*             inv_smooth [[buffer(1)]], // [FFN]
    device int8_t*                  X_q        [[buffer(2)]], // [M, FFN]
    device float*                   A_scale    [[buffer(3)]], // [M]
    constant Qwen21FusedSwigluParams& p        [[buffer(4)]],
    uint tgid_x                                [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                  [[thread_index_in_simdgroup]])
{
    const uint m = tgid_x;
    if (m >= p.M || p.FFN == 0u) return;

    const uint FFN = p.FFN;
    const uint num_blks = FFN >> 7u;
    const ulong gu_row = ulong(m) * ulong(2u * FFN);
    const ulong out_row = ulong(m) * ulong(FFN);
    const uint base4 = lane * 4u;

    threadgroup float tg_max[8];
    float4 vr[12];
    float local_max = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint bi = 0u; bi < 12u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const ulong off = ulong(blk << 7u) + base4;
            const float4 g = float4(*reinterpret_cast<device const bfloat4*>(gate_up + gu_row + off));
            const float4 u = float4(*reinterpret_cast<device const bfloat4*>(gate_up + gu_row + ulong(FFN) + off));
            const float4 invs = *reinterpret_cast<device const float4*>(inv_smooth + off);
            const float4 y = grain_apply_swiglu_clamped_fast_f4(g, u, 0.0f) * invs;
            const float4 w = grain_fwht128_simd_unscaled(y, lane);
            grain_set_reg12(vr, bi, w);
            const float4 av = fabs(w);
            local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
        } else {
            grain_set_reg12(vr, bi, float4(0.0f));
        }
    }

    const float sg_max = simd_max(local_max);
    if (lane == 0u) tg_max[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = simd_max((lane < 8u) ? tg_max[lane] : 0.0f);
    const bool valid_scale = (row_max > 1e-30f) && isfinite(row_max);
    const float inv_scale = valid_scale ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        A_scale[m] = valid_scale ? ((row_max * GRAIN_FWHT128_INV_SQRT128) / 127.0f) : 1.0f;
    }

    GRAIN_UNROLL_FULL
    for (uint bi = 0u; bi < 12u; ++bi) {
        const uint blk = simd_id + bi * 8u;
        if (blk < num_blks) {
            const ulong off = ulong(blk << 7u) + base4;
            *reinterpret_cast<device char4*>(X_q + out_row + off) =
                grain_quant_i8_magic_rne_f4(vr[bi], inv_scale, valid_scale);
        }
    }
}

[[kernel]] void qwen21_slice_text_hidden_bf16(
    device const bfloat*   src        [[buffer(0)]],
    device bfloat*         dst        [[buffer(1)]],
    device const uint32_t* step_meta  [[buffer(2)]],
    constant Qwen21SliceParams& p     [[buffer(3)]],
    uint gid                          [[thread_position_in_grid]])
{
    const uint rows = min(step_meta[1], p.max_rows);
    const ulong total = ulong(rows) * ulong(p.H);
    const ulong idx = ulong(gid) * 4ull;
    if (idx >= total) return;
    const ulong src_base = ulong(p.drop_idx) * ulong(p.H);
    if ((p.H & 3u) == 0u && idx + 4ull <= total) {
        *reinterpret_cast<device bfloat4*>(dst + idx) =
            *reinterpret_cast<device const bfloat4*>(src + src_base + idx);
        return;
    }
    for (uint k = 0u; k < 4u && idx + k < total; ++k) {
        dst[idx + k] = src[src_base + idx + k];
    }
}

[[kernel]] void qwen21_gelu_tanh_bf16(
    device bfloat*             io  [[buffer(0)]],
    constant Qwen21ElemParams& p   [[buffer(1)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    const float x = float(io[gid]);
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    io[gid] = bfloat(0.5f * x * (1.0f + tanh(clamp(inner, -20.0f, 20.0f))));
}

[[kernel]] void qwen21_residual_add_bf16(
    device bfloat*             io      [[buffer(0)]],
    device const bfloat*       branch  [[buffer(1)]],
    constant Qwen21ElemParams& p       [[buffer(2)]],
    uint gid                           [[thread_position_in_grid]])
{
    const ulong base = ulong(gid) * 4ull;
    if (base + 3ull < ulong(p.count)) {
        device bfloat4* d = reinterpret_cast<device bfloat4*>(io + base);
        const float4 a = float4(*d);
        const float4 b = float4(*reinterpret_cast<device const bfloat4*>(branch + base));
        *d = bfloat4(a + b);
        return;
    }
    for (uint k = 0u; k < 4u && base + k < ulong(p.count); ++k) {
        io[base + k] = bfloat(float(io[base + k]) + float(branch[base + k]));
    }
}

[[kernel]] void qwen21_bf16_to_f32(
    device const bfloat*       src [[buffer(0)]],
    device float*              dst [[buffer(1)]],
    constant Qwen21ElemParams& p   [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid < p.count) dst[gid] = float(src[gid]);
}

[[kernel]] void qwen21_select_step_mod_bf16(
    device const uint32_t*         step_idx_buf     [[buffer(0)]],
    device const bfloat*           mods_table       [[buffer(1)]], // [max_steps + 1, 4 * H]
    device const bfloat*           norm_out_table   [[buffer(2)]], // [max_steps, H]
    device bfloat*                 cur_mod_out      [[buffer(3)]], // [5 * H]
    constant Qwen21SelectModParams& p               [[buffer(4)]],
    uint gid                                        [[thread_position_in_grid]])
{
    const uint step = min(step_idx_buf[0], p.max_steps - 1u);
    const uint H = p.H;
    const uint total = 5u * H;
    if (gid >= total) return;
    if (gid < 4u * H) {
        cur_mod_out[gid] = mods_table[ulong(step) * ulong(4u * H) + ulong(gid)];
    } else {
        cur_mod_out[gid] = norm_out_table[ulong(step) * ulong(H) + ulong(gid - 4u * H)];
    }
}

[[kernel]] void qwen21_extract_prefix_kv_bf16(
    device const bfloat*   qkv_prefix [[buffer(0)]], // [prefix_len, 3 * H]
    device bfloat*         kv_k_dst   [[buffer(1)]], // [max_prefix, H]
    device bfloat*         kv_v_dst   [[buffer(2)]], // [max_prefix, H]
    device const uint32_t* step_meta  [[buffer(3)]],
    constant Qwen21KvParams& p        [[buffer(4)]],
    uint gid                          [[thread_position_in_grid]])
{
    const uint P = min(step_meta[1], p.max_prefix);
    const ulong total = ulong(P) * ulong(p.H);
    const ulong idx = ulong(gid) * 4ull;
    if (idx >= total) return;
    const uint r = uint(idx / ulong(p.H));
    const uint c = uint(idx - ulong(r) * ulong(p.H));
    const ulong qkv_row = ulong(r) * ulong(3u * p.H);
    if ((p.H & 3u) == 0u && c + 4u <= p.H) {
        *reinterpret_cast<device bfloat4*>(kv_k_dst + idx) =
            *reinterpret_cast<device const bfloat4*>(qkv_prefix + qkv_row + ulong(p.H) + ulong(c));
        *reinterpret_cast<device bfloat4*>(kv_v_dst + idx) =
            *reinterpret_cast<device const bfloat4*>(qkv_prefix + qkv_row + ulong(2u * p.H) + ulong(c));
        return;
    }
    for (uint k = 0u; k < 4u && idx + k < total; ++k) {
        const ulong i = idx + k;
        const uint rr = uint(i / ulong(p.H));
        const uint cc = uint(i - ulong(rr) * ulong(p.H));
        kv_k_dst[i] = qkv_prefix[ulong(rr) * ulong(3u * p.H) + ulong(p.H) + ulong(cc)];
        kv_v_dst[i] = qkv_prefix[ulong(rr) * ulong(3u * p.H) + ulong(2u * p.H) + ulong(cc)];
    }
}

[[kernel]] void qwen21_assemble_img_kv_bf16(
    device const bfloat*   prefix_k   [[buffer(0)]], // [max_prefix, H]
    device const bfloat*   prefix_v   [[buffer(1)]], // [max_prefix, H]
    device const bfloat*   qkv_img    [[buffer(2)]], // [S_img, 3 * H]
    device bfloat*         k_full     [[buffer(3)]], // [P + S_img, H]
    device bfloat*         v_full     [[buffer(4)]], // [P + S_img, H]
    device const uint32_t* step_meta  [[buffer(5)]],
    constant Qwen21KvParams& p        [[buffer(6)]],
    uint gid                          [[thread_position_in_grid]])
{
    const uint P = min(step_meta[1], p.max_prefix);
    const uint S_kv = P + p.S_img;
    const ulong total = ulong(S_kv) * ulong(p.H);
    const ulong idx = ulong(gid) * 4ull;
    if (idx >= total) return;
    const uint r = uint(idx / ulong(p.H));
    const uint c = uint(idx - ulong(r) * ulong(p.H));
    if ((p.H & 3u) == 0u && c + 4u <= p.H) {
        if (r < P) {
            *reinterpret_cast<device bfloat4*>(k_full + idx) =
                *reinterpret_cast<device const bfloat4*>(prefix_k + idx);
            *reinterpret_cast<device bfloat4*>(v_full + idx) =
                *reinterpret_cast<device const bfloat4*>(prefix_v + idx);
        } else {
            const ulong qrow = ulong(r - P) * ulong(3u * p.H);
            *reinterpret_cast<device bfloat4*>(k_full + idx) =
                *reinterpret_cast<device const bfloat4*>(qkv_img + qrow + ulong(p.H) + ulong(c));
            *reinterpret_cast<device bfloat4*>(v_full + idx) =
                *reinterpret_cast<device const bfloat4*>(qkv_img + qrow + ulong(2u * p.H) + ulong(c));
        }
        return;
    }
    for (uint k = 0u; k < 4u && idx + k < total; ++k) {
        const ulong i = idx + k;
        const uint rr = uint(i / ulong(p.H));
        const uint cc = uint(i - ulong(rr) * ulong(p.H));
        if (rr < P) {
            k_full[i] = prefix_k[i];
            v_full[i] = prefix_v[i];
        } else {
            const ulong qrow = ulong(rr - P) * ulong(3u * p.H);
            k_full[i] = qkv_img[qrow + ulong(p.H) + ulong(cc)];
            v_full[i] = qkv_img[qrow + ulong(2u * p.H) + ulong(cc)];
        }
    }
}

[[kernel]] void qwen21_vae_unpack_seq_to_nchw_bf16(
    device const float*           latent_seq_f32 [[buffer(0)]], // [lat_hw, z_dim]
    device const float*           lat_mean       [[buffer(1)]], // [z_dim]
    device const float*           lat_std        [[buffer(2)]], // [z_dim]
    device bfloat*                out_nchw       [[buffer(3)]], // [z_dim, lat_hw]
    constant Qwen21VaeUnpackParams& p            [[buffer(4)]],
    uint gid                                     [[thread_position_in_grid]])
{
    const ulong total = ulong(p.z_dim) * ulong(p.lat_hw);
    if (ulong(gid) >= total) return;
    const uint c = uint(ulong(gid) / ulong(p.lat_hw));
    const uint hw = uint(ulong(gid) - ulong(c) * ulong(p.lat_hw));
    const float v = latent_seq_f32[ulong(hw) * ulong(p.z_dim) + ulong(c)] * lat_std[c] + lat_mean[c];
    out_nchw[gid] = bfloat(v);
}

// ===========================================================================
// Coalesced 16x16 TG-SRAM Tiled Horizontal-Strip im2col (544 B TG SRAM)
// Phase 1: 16 consecutive threads along lx read 16 contiguous `ow` pixels from
//          NCHW `in_nchw` (100% coalesced!) into bank-conflict-free tg[16][17].
// Phase 2: 16 consecutive threads along lx write 16 contiguous `col` outputs
//          into row-major `out_col` (100% coalesced!).
// Dispatch: grid=(div_ceil(out_stride, 16), div_ceil(strip_hw, 16), 1), tg=(256,1,1)
// ===========================================================================
[[kernel]] void qwen21_vae_im2col_strip_bf16(
    device const bfloat*                in_nchw  [[buffer(0)]], // [C_in, H, W]
    device bfloat*                      out_col  [[buffer(1)]], // [strip_h * W, out_stride]
    constant Qwen21VaeIm2colStripParams& p       [[buffer(2)]],
    uint2 tgid                                   [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_tile[16][17];
    const uint lx = tid & 15u;
    const uint ly = tid >> 4u;
    const uint strip_hw = p.strip_h * p.W;
    const uint k_elems = p.C_in * p.kH * p.kW;
    const uint k_area = p.kH * p.kW;

    // Phase 1: coalesced NCHW gather along `row` (contiguous `ow`)
    const uint row_in = tgid.y * 16u + lx;
    const uint col_in = tgid.x * 16u + ly;
    bfloat val = bfloat(0.0f);
    if (row_in < strip_hw && col_in < k_elems) {
        const uint c = col_in / k_area;
        const uint rem = col_in - c * k_area;
        const uint kh = rem / p.kW;
        const uint kw = rem - kh * p.kW;
        const uint oh = p.y_start + (row_in / p.W);
        const uint ow = row_in % p.W;
        const int ih = int(oh) + int(kh) - int(p.pad_h);
        const int iw = int(ow) + int(kw) - int(p.pad_w);
        if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = in_nchw[(ulong(c) * ulong(p.H) + ulong(ih)) * ulong(p.W) + ulong(iw)];
        }
    }
    tg_tile[lx][ly] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: coalesced row-major store along `col`
    const uint col_out = tgid.x * 16u + lx;
    const uint row_out = tgid.y * 16u + ly;
    if (row_out < strip_hw && col_out < p.out_stride) {
        out_col[ulong(row_out) * ulong(p.out_stride) + ulong(col_out)] = tg_tile[ly][lx];
    }
}

// ===========================================================================
// Coalesced 16x16 TG-SRAM Tiled NHWC (+ Bias + Optional Residual) -> NCHW
// Phase 1: 16 consecutive threads along lx read contiguous `c` from `in_nhwc`
//          and add `bias_f32[c]` into bank-conflict-free tg[16][17].
// Phase 2: 16 consecutive threads along lx write contiguous `hw` pixels into
//          NCHW `out_nchw` (and read coalesced `res_nchw` if add_res != 0).
// Dispatch: grid=(div_ceil(shw, 16), div_ceil(C_out, 16), 1), tg=(256,1,1)
// ===========================================================================
[[kernel]] void qwen21_vae_nhwc_bias_to_nchw_bf16(
    device const bfloat*              in_nhwc   [[buffer(0)]], // [strip_hw, C_out]
    device const float*               bias_f32  [[buffer(1)]], // [C_out]
    device const bfloat*              res_nchw  [[buffer(2)]], // [C_out, HW] (used if add_res != 0)
    device bfloat*                    out_nchw  [[buffer(3)]], // [C_out, HW]
    constant Qwen21VaeBiasLayoutParams& p       [[buffer(4)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint tid                                    [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_tile[16][17];
    const uint lx = tid & 15u;
    const uint ly = tid >> 4u;
    const uint shw = (p.strip_hw > 0u) ? p.strip_hw : p.HW;

    // Phase 1: coalesced NHWC read along C_out
    const uint c_in = tgid.y * 16u + lx;
    const uint hw_in = tgid.x * 16u + ly;
    bfloat val = bfloat(0.0f);
    if (c_in < p.C_out && hw_in < shw) {
        val = bfloat(float(in_nhwc[ulong(hw_in) * ulong(p.C_out) + ulong(c_in)]) + bias_f32[c_in]);
    }
    tg_tile[ly][lx] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: coalesced NCHW write along local_hw
    const uint hw_out = tgid.x * 16u + lx;
    const uint c_out = tgid.y * 16u + ly;
    if (c_out < p.C_out && hw_out < shw) {
        const ulong full_idx = ulong(c_out) * ulong(p.HW) + ulong(p.hw_offset + hw_out);
        float v = float(tg_tile[lx][ly]);
        if (p.add_res != 0u) {
            v += float(res_nchw[full_idx]);
        }
        out_nchw[full_idx] = bfloat(v);
    }
}

[[kernel]] void qwen21_vae_mid_qkv_split_bf16(
    device const bfloat*            qkv_nhwc  [[buffer(0)]], // [HW, 3 * C]
    device const float*             bias_f32  [[buffer(1)]], // [3 * C]
    device bfloat*                  q_out     [[buffer(2)]], // [HW, C]
    device bfloat*                  k_out     [[buffer(3)]], // [HW, C]
    device bfloat*                  vt_out    [[buffer(4)]], // [C, HW]
    constant Qwen21VaeMidSplitParams& p       [[buffer(5)]],
    uint gid                                  [[thread_position_in_grid]])
{
    const ulong total = ulong(p.HW) * ulong(p.C);
    if (ulong(gid) >= total) return;
    const uint hw = uint(ulong(gid) / ulong(p.C));
    const uint c = uint(ulong(gid) - ulong(hw) * ulong(p.C));
    const ulong base = ulong(hw) * ulong(3u * p.C);
    q_out[gid] = bfloat(float(qkv_nhwc[base + ulong(c)]) + bias_f32[c]);
    k_out[gid] = bfloat(float(qkv_nhwc[base + ulong(p.C) + ulong(c)]) + bias_f32[p.C + c]);
    vt_out[ulong(c) * ulong(p.HW) + ulong(hw)] =
        bfloat(float(qkv_nhwc[base + ulong(2u * p.C) + ulong(c)]) + bias_f32[2u * p.C + c]);
}

[[kernel]] void qwen21_row_softmax_scale_bf16(
    device bfloat*                io [[buffer(0)]], // [M, N]
    constant Qwen21SoftmaxParams& p  [[buffer(1)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M || p.N == 0u) return;
    const ulong row = ulong(tgid) * ulong(p.N);
    threadgroup float tg_buf[8];
    threadgroup float tg_val_a;
    threadgroup float tg_val_b;

    float local_max = -INFINITY;
    for (uint j = tid; j < p.N; j += 256u) {
        local_max = max(local_max, float(io[row + ulong(j)]) * p.scale);
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) tg_buf[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float rm = simd_max((lane < 8u) ? tg_buf[lane] : -INFINITY);
        if (lane == 0u) tg_val_a = rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = tg_val_a;

    float local_sum = 0.0f;
    for (uint j = tid; j < p.N; j += 256u) {
        local_sum += exp(float(io[row + ulong(j)]) * p.scale - row_max);
    }
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) tg_buf[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float rs = simd_sum((lane < 8u) ? tg_buf[lane] : 0.0f);
        if (lane == 0u) tg_val_b = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = tg_val_b;

    for (uint j = tid; j < p.N; j += 256u) {
        const float v = exp(float(io[row + ulong(j)]) * p.scale - row_max) * inv_sum;
        io[row + ulong(j)] = bfloat(v);
    }
}
"""

_GLUE_ENTRIES: tuple[tuple[str, int], ...] = (
    ("qwen21_prep_text_and_pos", 256),
    ("qwen21_adaln_fwht128_smooth_quant_int8_bf16", 256),
    ("qwen21_swiglu_fwht128_smooth_quant_int8_bf16", 256),
    ("qwen21_slice_text_hidden_bf16", 256),
    ("qwen21_gelu_tanh_bf16", 256),
    ("qwen21_residual_add_bf16", 256),
    ("qwen21_bf16_to_f32", 256),
    ("qwen21_select_step_mod_bf16", 256),
    ("qwen21_extract_prefix_kv_bf16", 256),
    ("qwen21_assemble_img_kv_bf16", 256),
    ("qwen21_vae_unpack_seq_to_nchw_bf16", 256),
    ("qwen21_vae_im2col_strip_bf16", 256),
    ("qwen21_vae_nhwc_bias_to_nchw_bf16", 256),
    ("qwen21_vae_mid_qkv_split_bf16", 256),
    ("qwen21_row_softmax_scale_bf16", 256),
)

_GRAIN_KERNEL_SPECS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    ("kernels/state/gather_rows.metal", (("gather_rows_bf16", 256),)),
    ("kernels/norm_rope/rmsnorm.metal", (("rmsnorm_bf16", 256),)),
    ("kernels/norm_rope/qk_rmsnorm_rope.metal", (("qk_rmsnorm_rope_bf16", 128),)),
    ("kernels/norm_rope/swiglu.metal", (("swiglu_bf16", 256),)),
    ("kernels/linear/gemm_bf16.metal", (("gemm_bf16_out_128x64", 128),)),
    (
        "kernels/linear/gemm_w8a8_int8.metal",
        (
            ("gemm_w8a8_int8_bf16_64x128", 128),
            ("gemm_w8a8_int8_bf16_128x64", 128),
        ),
    ),
    (
        "kernels/linear/gemm_w8a8_int8_g128.metal",
        (
            ("fwht128_smooth_quant_int8_per_row_bf16", 256),
            ("two_fwht128_signed_quant_int8_per_row_bf16", 256),
            ("two_fwht128_signed_smooth_quant_int8_per_row_bf16", 256),
            ("fwht128_quant_int8_g128_bf16", 128),
            ("gemm_w8a8_int8_g128_sg_64x64_bf16", 128),
        ),
    ),
    (
        "kernels/diffusion/dit_adaln_rope.metal",
        (
            ("dit_adaln_rmsnorm_bf16", 256),
            ("dit_gated_residual_add_bf16", 256),
            ("dit_qk_norm_rope_nd_bf16", 128),
        ),
    ),
    ("kernels/diffusion/dit_flash_attn_nax.metal", (("dit_flash_attn_nax_bf16_d128", 128),)),
    (
        "kernels/diffusion/diffusion_step.metal",
        (
            ("diffusion_philox_init_bf16", 256),
            ("diffusion_euler_cfg_step_fp32", 256),
        ),
    ),
    (
        "kernels/vae/vae_2d.metal",
        (
            ("vae_rmsnorm_silu_2d_bf16", 256),
            ("vae_upsample2x_2d_bf16", 256),
            ("vae_dup_up2x_2d_bf16", 256),
            ("vae_rgb8_pack_clamped_u8", 256),
        ),
    ),
)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


class ArenaBuilder:
    """Packs 256 B-aligned tensors into one 16 KiB-padded ``PersistentWeights`` payload."""

    def __init__(self, align: int = ARENA_TENSOR_ALIGN) -> None:
        self._buf = bytearray()
        self._align = align

    def append(self, raw: bytes) -> int:
        pad = (-len(self._buf)) % self._align
        if pad:
            self._buf.extend(bytes(pad))
        off = len(self._buf)
        self._buf.extend(raw)
        return off

    def finalize(self) -> bytes:
        if not self._buf:
            return bytes(INGOT_PAGE_ALIGN)
        pad = (-len(self._buf)) % INGOT_PAGE_ALIGN
        if pad:
            self._buf.extend(bytes(pad))
        return bytes(self._buf)


def _silu_fp64(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return x / (1.0 + np.exp(-x))


def precompute_qwen21_turbo_modulations(
    *,
    linear_1: NDArray[np.floating],
    linear_2: NDArray[np.floating],
    modulation_1: NDArray[np.floating],
    norm_out_linear: NDArray[np.floating],
    sigmas: Sequence[float] = QWEN21_TURBO_SAMPLE_SIGMAS,
) -> tuple[bytes, bytes]:
    """Exact FP64 precomputation of ``mods_bf16 [N+1, 4*H]`` and ``norm_out_scales_bf16 [N, H]``."""
    ts = np.array([*sigmas, 0.0], dtype=np.float64) * 1000.0
    half = linear_1.shape[1] // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(0, half, dtype=np.float64) / float(half))
    args = ts[:, np.newaxis] * freqs[np.newaxis, :]
    t_proj = np.concatenate([np.cos(args), np.sin(args)], axis=-1)  # [N+1, 256]

    h1 = _silu_fp64(t_proj @ np.asarray(linear_1, dtype=np.float64).T)
    temb = h1 @ np.asarray(linear_2, dtype=np.float64).T  # [N+1, H]
    temb_silu = _silu_fp64(temb)
    mods = temb_silu @ np.asarray(modulation_1, dtype=np.float64).T  # [N+1, 4*H]
    norm_out_scales = temb_silu[:-1] @ np.asarray(norm_out_linear, dtype=np.float64).T  # [N, H]
    return f32_to_bf16_bytes(mods), f32_to_bf16_bytes(norm_out_scales)


def build_minimal_byte_tokenizer_json(vocab_size: int = 256) -> bytes:
    """Build a valid HuggingFace ``tokenizer.json`` for synthetic/offline testing."""
    vocab = {chr(i): i for i in range(32, 127)}
    for i in range(vocab_size):
        key = f"<tok_{i}>"
        if i not in vocab.values():
            vocab[key] = i
    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _inline_grain_includes(source_utf8: str, include_root: Path) -> str:
    """Recursively inline local ``#include "grain/..."`` headers for single-TU MSL 4.1 compile."""
    root_resolved = include_root.resolve()
    seen: set[Path] = set()

    def _expand(src: str) -> str:
        out_lines: list[str] = []
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith('#include "') and stripped.endswith('"'):
                rel = stripped[len('#include "') : -1]
                hdr = (root_resolved / rel).resolve()
                if not hdr.is_relative_to(root_resolved):
                    raise ValueError(f"Header include {rel!r} escapes include root {root_resolved}")
                if hdr.is_file():
                    if hdr not in seen:
                        seen.add(hdr)
                        out_lines.append(_expand(hdr.read_text(encoding="utf-8")))
                    continue
            out_lines.append(line)
        return "\n".join(out_lines) + "\n"

    return _expand(source_utf8)


def collect_qwen21_kernel_sources(
    grain_root: str | Path,
    *,
    include_edit_kernels: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build ``kernel_sources`` for ``superalloy_crucible.compile_mtl4_archive`` & pipeline index map."""
    groot = Path(grain_root)
    inc_root = (groot / "include").resolve()
    sources: list[dict[str, Any]] = []
    pipe_idx: dict[str, int] = {}

    for rel_path, entries in _GRAIN_KERNEL_SPECS:
        src_path = groot / rel_path
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing grain kernel source: {src_path}")
        src_utf8 = _inline_grain_includes(src_path.read_text(encoding="utf-8"), inc_root)
        for fn_name, req_tx in entries:
            pipe_idx[fn_name] = len(sources)
            sources.append(
                {
                    "name": fn_name,
                    "label": fn_name,
                    "source_utf8": src_utf8,
                    "include_dir": None,
                    "req_threads_x": req_tx,
                    "support_icb": False,
                }
            )

    glue_inlined = _inline_grain_includes(QWEN21_GLUE_MSL, inc_root)
    for fn_name, req_tx in _GLUE_ENTRIES:
        pipe_idx[fn_name] = len(sources)
        sources.append(
            {
                "name": fn_name,
                "label": fn_name,
                "source_utf8": glue_inlined,
                "include_dir": None,
                "req_threads_x": req_tx,
                "support_icb": False,
            }
        )

    if include_edit_kernels:
        edit_inlined = _inline_grain_includes(QWEN21_EDIT_MSL, inc_root)
        for fn_name, req_tx in QWEN21_EDIT_KERNEL_SPECS:
            pipe_idx[fn_name] = len(sources)
            sources.append(
                {
                    "name": fn_name,
                    "label": fn_name,
                    "source_utf8": edit_inlined,
                    "include_dir": None,
                    "req_threads_x": req_tx,
                    "support_icb": False,
                }
            )

    return sources, pipe_idx


class _BundleProgramRecorder:
    """Records both ``smelt.ProgramRecorder`` ops AND concrete ``SerializedProgramBundle`` ops."""

    def __init__(self, smelt_recorder: Any, pipe_idx: Mapping[str, int]) -> None:
        self._rec = smelt_recorder
        self._pipe_idx = pipe_idx
        self.ops: list[dict[str, Any]] = []

    def dispatch(
        self,
        fn_name: str,
        grid: tuple[int, int, int],
        tg: tuple[int, int, int],
        bindings: Sequence[tuple[int, int, int]],  # (slot, alloc_id, byte_offset)
        *,
        barrier_before: int = 2,
        label: str = "",
    ) -> None:
        from smelt.preparation.programs import BarrierKind, SymbolicArgBinding

        sym_args = tuple(
            SymbolicArgBinding.buffer(slot, alloc_id, off) for (slot, alloc_id, off) in bindings
        )
        self._rec.dispatch(
            fn_name,
            fn_name,
            grid=grid,
            tg=tg,
            bindings=sym_args,
            barrier_before=BarrierKind(barrier_before),
            label=label,
        )
        self.ops.append(
            {
                "op": "compute_dispatch",
                "pipeline_idx": self._pipe_idx[fn_name],
                "grid": [int(grid[0]), int(grid[1]), int(grid[2])],
                "tg": [int(tg[0]), int(tg[1]), int(tg[2])],
                "tg_mem_bytes": 0,
                "barrier_before": int(barrier_before),
                "bindings": [
                    {
                        "kind": "buffer_offset",
                        "slot": int(slot),
                        "allocation_id": int(alloc_id),
                        "byte_offset": int(off),
                    }
                    for (slot, alloc_id, off) in bindings
                ],
            }
        )

    def buffer_copy(
        self,
        src_alloc: int,
        src_off: int,
        dst_alloc: int,
        dst_off: int,
        nbytes: int,
        *,
        barrier_before: int = 2,
        label: str = "",
    ) -> None:
        from smelt.preparation.programs import BarrierKind, SymbolicArgBinding

        self._rec.buffer_copy(
            SymbolicArgBinding.buffer(0, dst_alloc, dst_off),
            SymbolicArgBinding.buffer(1, src_alloc, src_off),
            nbytes=nbytes,
            barrier_before=BarrierKind(barrier_before),
            label=label,
        )
        self.ops.append(
            {
                "op": "buffer_copy",
                "src_allocation_id": int(src_alloc),
                "src_offset": int(src_off),
                "dst_allocation_id": int(dst_alloc),
                "dst_offset": int(dst_off),
                "size": int(nbytes),
                "barrier_before": int(barrier_before),
            }
        )


def _pack_u32_struct(fmt: str, *vals: Any) -> bytes:
    raw = struct.pack(fmt, *vals)
    assert len(raw) <= PARAM_SLOT_BYTES
    return raw + bytes(PARAM_SLOT_BYTES - len(raw))


@dataclass(frozen=True, slots=True)
class ExecutableIngotBuildConfig:
    """Configuration for building a concrete executable ``Qwen-Image-2.1-Turbo`` Metal 4 ingot."""

    model: Qwen21ModelConfig = Qwen21ModelConfig(max_text_tokens=256)
    arm_name: str = "w8a8_rot"
    text_arm: str = "w8a8_two_rot"  # "w8a8_two_rot" (~6.5 GiB smaller!) | "bf16"
    compact_mode: CompactMode = CompactMode.AUTO
    width: int | None = None
    height: int | None = None
    buckets: tuple[tuple[int, int], ...] = DEFAULT_QWEN21_BUCKETS
    fuse_dit_pre_quant: bool = True
    enable_editing: bool = True
    vision: Qwen3VlVisionConfig = Qwen3VlVisionConfig()
    max_vision_patches: int = 4096
    sigmas: tuple[float, ...] = QWEN21_TURBO_SAMPLE_SIGMAS
    prefix_tokens: tuple[int, ...] = QWEN21_PREFIX_TOKEN_IDS
    suffix_tokens: tuple[int, ...] = QWEN21_SUFFIX_TOKEN_IDS
    drop_idx: int = QWEN21_SYS_DROP_IDX
    rope_theta_text: float = 5_000_000.0
    axes_dims_rope: tuple[int, int, int] = QWEN21_AXES_DIMS_ROPE
    outlier_rms_ratio_threshold: float = DEFAULT_EXTREME_OUTLIER_RMS_RATIO
    smoothquant_alpha: float = DEFAULT_SMOOTHQUANT_ALPHA

    def resolved_buckets(self) -> tuple[tuple[int, int], ...]:
        if self.width is not None or self.height is not None:
            w = self.width if self.width is not None else 1024
            h = self.height if self.height is not None else 1024
            return ((int(w), int(h)),)
        if not self.buckets:
            raise ValueError("ExecutableIngotBuildConfig.buckets must be non-empty")
        return tuple((int(w), int(h)) for (w, h) in self.buckets)


def build_qwen21_executable_artifacts(
    *,
    grain_root: str | Path,
    checkpoint_dir: str | Path | None = None,
    config: ExecutableIngotBuildConfig | None = None,
    act_rms_by_site: Mapping[str, NDArray[np.floating]] | None = None,
    device: Any = None,
    signing_key_hex: str | None = None,
    publisher_id: str | None = None,
    seed_synthetic: int = 202701,
) -> Any:
    """Build a complete, zero-JIT executable Contract-v4 ``PreparedBuildArtifacts`` for ``superalloy run``."""
    from smelt.components.capacity import ProgramKind, VisionCapacity
    from smelt.components.state import ContinuationPoolLayout, StateRegion
    from smelt.preparation.contract import (
        CacheGeometryContract,
        FrontendContract,
        ImageLayoutKind,
        ImagePreprocessorKind,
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
        bind_diffusion_bucket_index,
        bind_diffusion_dims,
        bind_diffusion_seed,
        bind_diffusion_step_count,
        bind_diffusion_step_index,
        bind_image_feature_slot,
        bind_media_output_bytes,
        expected_visual_output_bytes,
    )
    from smelt.preparation.programs import (
        InputIndexingKind,
        ProgramCatalog,
        ProgramRecorder,
        ProgramSignature,
        ValueSourceKind,
    )
    from smelt.preparation.runtime_core import PreparedBuildArtifacts

    ecfg = config or ExecutableIngotBuildConfig()
    mcfg = ecfg.model
    arm = ecfg.arm_name
    text_arm = ecfg.text_arm
    if arm not in ("w8a8_rot", "w8a8_two_rot", "w8a8_g128", "bf16"):
        raise ValueError(f"Unsupported arm_name {arm!r}")
    if text_arm not in ("w8a8_two_rot", "bf16"):
        raise ValueError(f"Unsupported text_arm {text_arm!r}; expected 'w8a8_two_rot' or 'bf16'")

    bucket_pairs = ecfg.resolved_buckets()
    for w_px, h_px in bucket_pairs:
        if w_px % mcfg.vae_scale_factor != 0 or h_px % mcfg.vae_scale_factor != 0:
            raise ValueError(
                f"Bucket {w_px}x{h_px} must be divisible by VAE spatial factor {mcfg.vae_scale_factor}"
            )

    s_txt = mcfg.max_text_tokens
    num_steps = len(ecfg.sigmas)
    use_te_w8a8 = (
        text_arm == "w8a8_two_rot"
        and (mcfg.text_hidden_size % 128 == 0)
        and (mcfg.text_ffn_size % 128 == 0)
    )
    can_fuse_adaln = (
        ecfg.fuse_dit_pre_quant
        and arm == "w8a8_rot"
        and (mcfg.dit_hidden_size % 128 == 0)
        and (mcfg.dit_hidden_size <= 4096)
    )
    can_fuse_swiglu = (
        ecfg.fuse_dit_pre_quant
        and arm == "w8a8_rot"
        and (mcfg.dit_ffn_size % 128 == 0)
        and (mcfg.dit_ffn_size <= 12288)
    )

    dit_plan = plan_qwen_image_21_dit_weights(
        arm,
        compact_mode=ecfg.compact_mode,
        act_rms_by_site=act_rms_by_site,
        outlier_rms_ratio_threshold=ecfg.outlier_rms_ratio_threshold,
        num_layers=mcfg.dit_num_layers,
    )
    vae_plan = plan_qwen21_vae_decoder_weights(mcfg.vae, compact_mode=ecfg.compact_mode)
    promoted = frozenset(dit_plan.outlier_promoted_sites)

    # ------------------------------------------------------------------
    # 1. Pack all resolution-independent persistent weight arenas ONCE
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed_synthetic)
    te_store: CheckpointTensorStore | None = None
    dit_store: CheckpointTensorStore | None = None
    vae_store: CheckpointTensorStore | None = None
    frontend_assets: dict[str, bytes] = {}

    if checkpoint_dir is not None:
        ckpt = Path(checkpoint_dir)
        te_store = CheckpointTensorStore(ckpt / "text_encoder")
        dit_store = CheckpointTensorStore(ckpt / "transformer")
        vae_store = CheckpointTensorStore(ckpt / "vae")
        proc_dir = ckpt / "processor"
        if (proc_dir / "tokenizer.json").is_file():
            frontend_assets["tokenizer.json"] = (proc_dir / "tokenizer.json").read_bytes()
        if (proc_dir / "chat_template.jinja").is_file():
            frontend_assets["chat_template.jinja"] = (proc_dir / "chat_template.jinja").read_bytes()
    else:
        frontend_assets["tokenizer.json"] = build_minimal_byte_tokenizer_json(mcfg.vocab_size)
        frontend_assets["chat_template.jinja"] = b"{{ messages[-1]['content'] }}"

    def _get_te(key: str, shape: tuple[int, ...], *, is_norm: bool = False) -> NDArray[np.float32]:
        if te_store is not None:
            return te_store.read_f32(key)
        if is_norm:
            return np.ones(shape, dtype=np.float32)
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def _get_dit(key: str, shape: tuple[int, ...], *, is_norm: bool = False) -> NDArray[np.float32]:
        if dit_store is not None:
            return dit_store.read_f32(key)
        if is_norm:
            return np.ones(shape, dtype=np.float32)
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def _get_vae(key: str, shape: tuple[int, ...], kind: str) -> NDArray[np.float32]:
        if vae_store is not None:
            if key not in vae_store:
                if kind == "bias":
                    return np.zeros(shape, dtype=np.float32)
                raise KeyError(f"Missing required VAE checkpoint tensor {key!r} (kind={kind})")
            return vae_store.read_f32(key)
        if kind == "norm_gamma":
            return np.ones(shape, dtype=np.float32)
        if kind == "bias":
            return np.zeros(shape, dtype=np.float32)
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    # Arena 1: weights.text_embed
    ar_te_embed = ArenaBuilder()
    te_embed_off = ar_te_embed.append(
        f32_to_bf16_bytes(
            _get_te("model.language_model.embed_tokens.weight", (mcfg.vocab_size, mcfg.text_hidden_size))
        )
    )
    te_embed_bytes = ar_te_embed.finalize()
    del ar_te_embed
    gc.collect()

    # Arenas 2 & 3: weights.text_layers_a & weights.text_layers_b (data-free TwoH128 W8A8 or BF16)
    ar_te_a = ArenaBuilder()
    ar_te_b = ArenaBuilder()
    te_split = max(1, mcfg.text_num_layers // 2)
    te_layer_offs: list[dict[str, Any]] = []
    kv_dim_te = mcfg.text_num_kv_heads * mcfg.text_head_dim

    def _pack_te_linear(ar: ArenaBuilder, arr: NDArray[np.float32]) -> dict[str, Any]:
        if not use_te_w8a8:
            return {"mode": "bf16", "w": ar.append(f32_to_bf16_bytes(arr))}
        pk = quantize_rotated_w8a8_tier1_fp64(arr, smooth_scales=None, use_two_stage=True)
        return {
            "mode": "w8a8_two_rot",
            "q": ar.append(pk.weight_i8.tobytes()),
            "s": ar.append(pk.row_scales_f32.astype("<f4").tobytes()),
        }

    for layer in range(mcfg.text_num_layers):
        use_a = layer < te_split
        ar = ar_te_a if use_a else ar_te_b
        p = f"model.language_model.layers.{layer}"
        norm1 = _get_te(f"{p}.input_layernorm.weight", (mcfg.text_hidden_size,), is_norm=True)
        norm2 = _get_te(f"{p}.post_attention_layernorm.weight", (mcfg.text_hidden_size,), is_norm=True)
        qn = _get_te(f"{p}.self_attn.q_norm.weight", (mcfg.text_head_dim,), is_norm=True)
        kn = _get_te(f"{p}.self_attn.k_norm.weight", (mcfg.text_head_dim,), is_norm=True)
        wq = _get_te(f"{p}.self_attn.q_proj.weight", (mcfg.text_hidden_size, mcfg.text_hidden_size))
        wk = _get_te(f"{p}.self_attn.k_proj.weight", (kv_dim_te, mcfg.text_hidden_size))
        wv = _get_te(f"{p}.self_attn.v_proj.weight", (kv_dim_te, mcfg.text_hidden_size))
        qkv = np.concatenate([wq, wk, wv], axis=0)
        wo = _get_te(f"{p}.self_attn.o_proj.weight", (mcfg.text_hidden_size, mcfg.text_hidden_size))
        wg = _get_te(f"{p}.mlp.gate_proj.weight", (mcfg.text_ffn_size, mcfg.text_hidden_size))
        wu = _get_te(f"{p}.mlp.up_proj.weight", (mcfg.text_ffn_size, mcfg.text_hidden_size))
        gu = np.concatenate([wg, wu], axis=0)
        wd = _get_te(f"{p}.mlp.down_proj.weight", (mcfg.text_hidden_size, mcfg.text_ffn_size))

        te_layer_offs.append(
            {
                "use_a": use_a,
                "norm1": ar.append(np.ascontiguousarray(norm1, dtype="<f4").tobytes()),
                "norm2": ar.append(np.ascontiguousarray(norm2, dtype="<f4").tobytes()),
                "q_norm": ar.append(np.ascontiguousarray(qn, dtype="<f4").tobytes()),
                "k_norm": ar.append(np.ascontiguousarray(kn, dtype="<f4").tobytes()),
                "qkv": _pack_te_linear(ar, qkv),
                "o_proj": _pack_te_linear(ar, wo),
                "gate_up": _pack_te_linear(ar, gu),
                "down": _pack_te_linear(ar, wd),
            }
        )
    te_a_bytes = ar_te_a.finalize()
    te_b_bytes = ar_te_b.finalize()
    del ar_te_a, ar_te_b
    gc.collect()

    # Arena 4: weights.dit_globals
    ar_dit_g = ArenaBuilder()
    dit_g: dict[str, int] = {}
    dit_g["img_in"] = ar_dit_g.append(
        f32_to_bf16_bytes(_get_dit("img_in.weight", (mcfg.dit_hidden_size, mcfg.latent_channels)))
    )
    txt_norm_w = _get_dit("txt_in.text_norm.weight", (mcfg.text_hidden_size,), is_norm=True)
    if dit_store is not None:
        txt_norm_w = txt_norm_w + np.float32(1.0)  # QwenImage21ZeroCenterRMSNorm
    dit_g["txt_norm"] = ar_dit_g.append(np.ascontiguousarray(txt_norm_w, dtype="<f4").tobytes())
    dit_g["txt_in1"] = ar_dit_g.append(
        f32_to_bf16_bytes(_get_dit("txt_in.in_layer.weight", (mcfg.dit_hidden_size, mcfg.text_hidden_size)))
    )
    dit_g["txt_in2"] = ar_dit_g.append(
        f32_to_bf16_bytes(_get_dit("txt_in.out_layer.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size)))
    )
    dit_g["proj_out"] = ar_dit_g.append(
        f32_to_bf16_bytes(_get_dit("proj_out.weight", (mcfg.latent_channels, mcfg.dit_hidden_size)))
    )
    t_lin1 = _get_dit("time_text_embed.timestep_embedder.linear_1.weight", (mcfg.dit_hidden_size, 256))
    t_lin2 = _get_dit("time_text_embed.timestep_embedder.linear_2.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size))
    mod1 = _get_dit("modulation.1.weight", (4 * mcfg.dit_hidden_size, mcfg.dit_hidden_size))
    norm_out_lin = _get_dit("norm_out.linear.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size))
    mods_bf16, norm_out_scales_bf16 = precompute_qwen21_turbo_modulations(
        linear_1=t_lin1,
        linear_2=t_lin2,
        modulation_1=mod1,
        norm_out_linear=norm_out_lin,
        sigmas=ecfg.sigmas,
    )
    dit_g["mods"] = ar_dit_g.append(mods_bf16)
    dit_g["mod_t0"] = dit_g["mods"] + num_steps * 4 * mcfg.dit_hidden_size * 2
    dit_g["norm_out_scales"] = ar_dit_g.append(norm_out_scales_bf16)
    dit_g["inv_freq"] = ar_dit_g.append(build_qwen21_inv_freq(ecfg.axes_dims_rope).astype("<f4").tobytes())
    dit_g["sigmas"] = ar_dit_g.append(np.array([*ecfg.sigmas, 0.0], dtype="<f4").tobytes())
    dit_g["prefix_toks"] = ar_dit_g.append(np.array(ecfg.prefix_tokens, dtype="<i4").tobytes())
    dit_g["img_tag_toks"] = ar_dit_g.append(np.array(QWEN21_IMAGE1_TAG_TOKEN_IDS, dtype="<i4").tobytes())
    dit_g["suffix_toks"] = ar_dit_g.append(np.array(ecfg.suffix_tokens, dtype="<i4").tobytes())
    dit_g["vae_mean"] = ar_dit_g.append(
        np.array(QWEN21_VAE_LATENTS_MEAN[: mcfg.latent_channels], dtype="<f4").tobytes()
    )
    dit_g["vae_std"] = ar_dit_g.append(
        np.array(QWEN21_VAE_LATENTS_STD[: mcfg.latent_channels], dtype="<f4").tobytes()
    )
    dit_g["dummy"] = ar_dit_g.append(bytes(256))
    dit_g_bytes = ar_dit_g.finalize()

    # Arena 5: weights.dit_blocks (all 32 DiT blocks)
    ar_dit_b = ArenaBuilder()
    dit_blk_offs: list[dict[str, Any]] = []

    def _pack_dit_linear(site_id: str, arr: NDArray[np.float32]) -> dict[str, Any]:
        if arm == "bf16" or site_id in promoted:
            return {"mode": "bf16", "w": ar_dit_b.append(f32_to_bf16_bytes(arr))}
        if arm in ("w8a8_rot", "w8a8_two_rot"):
            use_two = arm == "w8a8_two_rot"
            smooth_s: NDArray[np.float64] | None = None
            if act_rms_by_site is not None and site_id in act_rms_by_site:
                w_rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=0) + 1e-10)
                smooth_s = compute_rms_smoothquant_scales_fp64(
                    act_rms_by_site[site_id], w_rms, alpha=ecfg.smoothquant_alpha
                )
            pk = quantize_rotated_w8a8_tier1_fp64(arr, smooth_scales=smooth_s, use_two_stage=use_two)
            inv_s = (1.0 / pk.smooth_scales_f32.astype(np.float64)).astype("<f4")
            return {
                "mode": arm,
                "q": ar_dit_b.append(pk.weight_i8.tobytes()),
                "s": ar_dit_b.append(pk.row_scales_f32.astype("<f4").tobytes()),
                "inv": ar_dit_b.append(inv_s.tobytes()),
            }
        pk_g = quantize_rotated_w8a8_tier2_g128_fp64(arr)
        return {
            "mode": "w8a8_g128",
            "q": ar_dit_b.append(pk_g.weight_i8.tobytes()),
            "gs": ar_dit_b.append(pk_g.group_scales_f16.astype("<f2").tobytes()),
        }

    for b in range(mcfg.dit_num_layers):
        p = f"transformer_blocks.{b}"
        nq = _get_dit(f"{p}.attn.norm_q.weight", (mcfg.dit_head_dim,), is_norm=True)
        nk = _get_dit(f"{p}.attn.norm_k.weight", (mcfg.dit_head_dim,), is_norm=True)
        qkv = np.concatenate(
            [
                _get_dit(f"{p}.attn.to_q.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size)),
                _get_dit(f"{p}.attn.to_k.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size)),
                _get_dit(f"{p}.attn.to_v.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size)),
            ],
            axis=0,
        )
        wo = _get_dit(f"{p}.attn.to_out.0.weight", (mcfg.dit_hidden_size, mcfg.dit_hidden_size))
        gu = np.concatenate(
            [
                _get_dit(f"{p}.img_mlp.gate_layer.weight", (mcfg.dit_ffn_size, mcfg.dit_hidden_size)),
                _get_dit(f"{p}.img_mlp.proj.weight", (mcfg.dit_ffn_size, mcfg.dit_hidden_size)),
            ],
            axis=0,
        )
        wd = _get_dit(f"{p}.img_mlp.out.weight", (mcfg.dit_hidden_size, mcfg.dit_ffn_size))
        dit_blk_offs.append(
            {
                "norm_q": ar_dit_b.append(np.ascontiguousarray(nq, dtype="<f4").tobytes()),
                "norm_k": ar_dit_b.append(np.ascontiguousarray(nk, dtype="<f4").tobytes()),
                "qkv": _pack_dit_linear(f"b{b}.qkv", qkv),
                "out": _pack_dit_linear(f"b{b}.out", wo),
                "gate_up": _pack_dit_linear(f"b{b}.gate_up", gu),
                "down": _pack_dit_linear(f"b{b}.down", wd),
            }
        )
    dit_b_bytes = ar_dit_b.finalize()
    del ar_dit_b
    gc.collect()

    # Arena 6: weights.vae_decoder
    ar_vae = ArenaBuilder()
    vae_offs: dict[str, int] = {}
    for vt in vae_plan.tensors:
        arr = _get_vae(vt.key, vt.source_shape, vt.kind)
        if vt.kind == "conv2d":
            vae_offs[vt.key] = ar_vae.append(pack_conv2d_weight_for_im2col_bf16(arr))
        else:
            vae_offs[vt.key] = ar_vae.append(np.ascontiguousarray(arr.reshape(-1), dtype="<f4").tobytes())
    vae_bytes = ar_vae.finalize()
    del ar_vae
    gc.collect()

    # Optional Arenas 7 & 8 (editing): weights.vision_vit + weights.vae_encoder
    enable_edit = bool(ecfg.enable_editing)
    vcfg = ecfg.vision
    max_patches = int(ecfg.max_vision_patches) if enable_edit else 0
    max_vis_toks = (max_patches // (vcfg.spatial_merge_size * vcfg.spatial_merge_size)) if enable_edit else 0
    vit_bytes = b""
    vit_offs: dict[str, Any] = {}
    vae_enc_bytes = b""
    vae_enc_offs: dict[str, int] = {}
    if enable_edit:
        if max_patches < 4 or (max_patches % 4) != 0:
            raise ValueError(f"max_vision_patches must be a positive multiple of 4, got {max_patches}")
        if vcfg.out_hidden_size != mcfg.text_hidden_size:
            raise ValueError(
                f"vision.out_hidden_size ({vcfg.out_hidden_size}) must equal text_hidden_size ({mcfg.text_hidden_size})"
            )
        vit_bytes, vit_offs = pack_qwen3vl_vit_arena(
            vcfg,
            lambda k, shp, is_n: _get_te(k, shp, is_norm=is_n),
            ArenaBuilder,
        )
        vae_enc_bytes, vae_enc_offs = pack_qwen21_vae_encoder_arena(
            mcfg.vae,
            _get_vae,
            ArenaBuilder,
        )
        gc.collect()

    # ------------------------------------------------------------------
    # 2. Size STATE_ROWS, abi.media_out, and ScratchArena to max across buckets
    # ------------------------------------------------------------------
    s_vlm = s_txt + max_vis_toks
    s_prefix = s_txt + max_patches
    num_rt_slots = 26 if enable_edit else 16

    max_s_img = max(
        (w // mcfg.vae_scale_factor) * (h // mcfg.vae_scale_factor) for (w, h) in bucket_pairs
    )
    max_lat_elems = max_s_img * mcfg.latent_channels
    prefix_kv_per_layer = s_prefix * mcfg.dit_hidden_size * 2
    state_region_list: list[StateRegionSpec] = [
        StateRegionSpec("latent_f32", max_lat_elems * 4, "fp32", "FP32 latent accumulator"),
        StateRegionSpec("latent_bf16", max_lat_elems * 2, "bf16", "BF16 latent mirror"),
        StateRegionSpec("prefix_kv_k", mcfg.dit_num_layers * prefix_kv_per_layer, "bf16", "Prefix K cache"),
        StateRegionSpec("prefix_kv_v", mcfg.dit_num_layers * prefix_kv_per_layer, "bf16", "Prefix V cache"),
        StateRegionSpec("pos_3d_txt", s_prefix * 3 * 4, "i32", "Dynamic 3D prefix RoPE coordinates"),
        StateRegionSpec("pos_3d_img", max_s_img * 3 * 4, "i32", "Dynamic 3D image RoPE coordinates"),
        StateRegionSpec("cur_mod", 5 * mcfg.dit_hidden_size * 2, "bf16", "Active step modulation + norm_out"),
        StateRegionSpec("step_meta", 256, "u32", "[vlm_len, prefix_len, S_kv, S_img, V, S_ref, len_before, len_after, txt_dit_len]"),
        StateRegionSpec("runtime_params", num_rt_slots * PARAM_SLOT_BYTES, "u8", "Dynamic GPU-patched Grain*Params"),
    ]
    if enable_edit:
        ds_cnt = max(1, len(vcfg.deepstack_visual_indexes))
        state_region_list.extend(
            [
                StateRegionSpec(
                    "vision_features",
                    max_vis_toks * mcfg.text_hidden_size * 2,
                    "bf16",
                    "Merged Qwen3-VL ViT visual embeddings",
                ),
                StateRegionSpec(
                    "vision_deepstack",
                    ds_cnt * max_vis_toks * mcfg.text_hidden_size * 2,
                    "bf16",
                    "DeepStack multi-scale visual features",
                ),
                StateRegionSpec(
                    "ref_latents",
                    max_patches * mcfg.latent_channels * 2,
                    "bf16",
                    "Normalized VAE-encoded reference image latents",
                ),
            ]
        )
    state_layout = build_diffusion_state_layout(
        tuple(state_region_list), max_active=1, alignment=STATE_ROW_ALIGN_BYTES
    )

    # ENCODE scratch (shared across buckets)
    te_qkv_dim = mcfg.text_hidden_size + 2 * kv_dim_te
    te_max_k = max(mcfg.text_hidden_size, mcfg.text_ffn_size)
    enc_full_toks = 0
    enc_pos_1d = align_up(s_vlm * 4, 256)
    enc_te_hid = enc_pos_1d + align_up(s_vlm * (12 if enable_edit else 4), 256)
    enc_te_norm = enc_te_hid + align_up(s_vlm * mcfg.text_hidden_size * 2, 256)
    enc_te_xq = enc_te_norm + align_up(s_vlm * mcfg.text_hidden_size * 2, 256)
    enc_te_asc = enc_te_xq + align_up(s_vlm * te_max_k * 1, 256)
    enc_te_qkv = enc_te_asc + align_up(s_vlm * max(1, te_max_k // 128) * 4, 256)
    enc_te_attn = enc_te_qkv + align_up(s_vlm * te_qkv_dim * 2, 256)
    enc_te_gu = enc_te_attn + align_up(s_vlm * mcfg.text_hidden_size * 2, 256)
    enc_te_sw = enc_te_gu + align_up(s_vlm * 2 * mcfg.text_ffn_size * 2, 256)
    enc_te_br = enc_te_sw + align_up(s_vlm * mcfg.text_ffn_size * 2, 256)
    enc_dit_hid = enc_te_br + align_up(s_vlm * mcfg.text_hidden_size * 2, 256)
    enc_dit_norm = enc_dit_hid + align_up(s_prefix * mcfg.dit_hidden_size * 2, 256)
    enc_dit_xq = enc_dit_norm + align_up(s_prefix * mcfg.dit_hidden_size * 2, 256)
    enc_dit_asc = enc_dit_xq + align_up(s_prefix * mcfg.dit_ffn_size * 1, 256)
    enc_dit_qkv = enc_dit_asc + align_up(s_prefix * max(1, mcfg.dit_ffn_size // 128) * 4, 256)
    enc_dit_attn = enc_dit_qkv + align_up(s_prefix * 3 * mcfg.dit_hidden_size * 2, 256)
    enc_dit_gu = enc_dit_attn + align_up(s_prefix * mcfg.dit_hidden_size * 2, 256)
    enc_dit_sw = enc_dit_gu + align_up(s_prefix * 2 * mcfg.dit_ffn_size * 2, 256)
    enc_dit_br = enc_dit_sw + align_up(s_prefix * mcfg.dit_ffn_size * 2, 256)
    enc_scratch_end = enc_dit_br + align_up(s_prefix * mcfg.dit_hidden_size * 2, 256)

    vis_scratch = (
        compute_vision_scratch_layout(vcfg, mcfg.vae, max_patches)
        if enable_edit
        else {"vision_scratch_end": 0}
    )

    vae_strip_max_h = 128
    vdims = mcfg.vae.decoder_dims

    def _compute_bucket_scratch(w_px: int, h_px: int) -> dict[str, int]:
        lat_h = h_px // mcfg.vae_scale_factor
        lat_w = w_px // mcfg.vae_scale_factor
        s_img = lat_h * lat_w
        s_kv_max = s_prefix + s_img

        den_hid = 0
        den_norm = den_hid + align_up(s_img * mcfg.dit_hidden_size * 2, 256)
        den_xq = den_norm + align_up(s_img * mcfg.dit_hidden_size * 2, 256)
        den_asc = den_xq + align_up(s_img * mcfg.dit_ffn_size * 1, 256)
        den_qkv = den_asc + align_up(s_img * max(1, mcfg.dit_ffn_size // 128) * 4, 256)
        den_kfull = den_qkv + align_up(s_img * 3 * mcfg.dit_hidden_size * 2, 256)
        den_vfull = den_kfull + align_up(s_kv_max * mcfg.dit_hidden_size * 2, 256)
        den_attn = den_vfull + align_up(s_kv_max * mcfg.dit_hidden_size * 2, 256)
        den_gu = den_attn + align_up(s_img * mcfg.dit_hidden_size * 2, 256)
        den_sw = den_gu + align_up(s_img * 2 * mcfg.dit_ffn_size * 2, 256)
        den_br = den_sw + align_up(s_img * mcfg.dit_ffn_size * 2, 256)
        den_vpred = den_br + align_up(s_img * mcfg.dit_hidden_size * 2, 256)
        den_end = den_vpred + align_up(s_img * mcfg.latent_channels * 2, 256)

        vae_max_feat = max(mcfg.vae.z_dim * lat_h * lat_w, vdims[0] * 3 * lat_h * lat_w)
        vae_max_im2col = max(
            align_up_elems(mcfg.vae.z_dim * 9) * min(lat_h, vae_strip_max_h) * lat_w,
            align_up_elems(vdims[0] * 9) * min(lat_h, vae_strip_max_h) * lat_w,
        )
        hh, ww = lat_h, lat_w
        for i, (in_d, out_d) in enumerate(zip(vdims[:-1], vdims[1:])):
            eff_h = min(hh, vae_strip_max_h)
            vae_max_feat = max(vae_max_feat, in_d * hh * ww, out_d * hh * ww)
            vae_max_im2col = max(
                vae_max_im2col,
                align_up_elems(in_d * 9) * eff_h * ww,
                align_up_elems(out_d * 9) * eff_h * ww,
            )
            if i != len(mcfg.vae.dim_mult) - 1:
                hh *= 2
                ww *= 2
                eff_h2 = min(hh, vae_strip_max_h)
                vae_max_feat = max(vae_max_feat, out_d * hh * ww)
                vae_max_im2col = max(vae_max_im2col, align_up_elems(out_d * 9) * eff_h2 * ww)
        vae_feat_bytes = align_up(vae_max_feat * 2, 256)
        vae_im2col_bytes = align_up(max(vae_max_im2col, s_img * s_img) * 2, 256)
        vae_slot_a = 0
        vae_slot_b = vae_feat_bytes
        vae_slot_res = vae_feat_bytes * 2
        vae_slot_skip = vae_feat_bytes * 3
        vae_slot_nhwc = vae_feat_bytes * 4
        vae_slot_q = vae_feat_bytes * 5
        vae_slot_k = vae_slot_q + align_up(s_img * vdims[0] * 2, 256)
        vae_slot_vt = vae_slot_k + align_up(s_img * vdims[0] * 2, 256)
        vae_slot_im2col = vae_slot_vt + align_up(s_img * vdims[0] * 2, 256)
        dec_end = vae_slot_im2col + vae_im2col_bytes

        return {
            "den_hid": den_hid, "den_norm": den_norm, "den_xq": den_xq, "den_asc": den_asc,
            "den_qkv": den_qkv, "den_kfull": den_kfull, "den_vfull": den_vfull, "den_attn": den_attn,
            "den_gu": den_gu, "den_sw": den_sw, "den_br": den_br, "den_vpred": den_vpred,
            "den_end": den_end,
            "vae_slot_a": vae_slot_a, "vae_slot_b": vae_slot_b, "vae_slot_res": vae_slot_res,
            "vae_slot_skip": vae_slot_skip, "vae_slot_nhwc": vae_slot_nhwc, "vae_slot_q": vae_slot_q,
            "vae_slot_k": vae_slot_k, "vae_slot_vt": vae_slot_vt, "vae_slot_im2col": vae_slot_im2col,
            "dec_end": dec_end,
        }

    bucket_scratches = [_compute_bucket_scratch(w, h) for (w, h) in bucket_pairs]
    peak_scratch = align_up(
        max(
            enc_scratch_end,
            vis_scratch["vision_scratch_end"],
            *(max(bs["den_end"], bs["dec_end"]) for bs in bucket_scratches),
        ),
        INGOT_PAGE_ALIGN,
    )
    max_vis_bytes = max(
        expected_visual_output_bytes(MediaPixelFormat.RGBA8, w, h, 1) for (w, h) in bucket_pairs
    )

    # ------------------------------------------------------------------
    # 3. Allocate CoreStorage (16 KiB weights + state + retained + scratch)
    # ------------------------------------------------------------------
    storage = CoreStorage()
    state_alloc = storage.allocate_dynamic(
        "state.rows",
        Sizing(
            group=DynamicCapacityGroup.STATE_ROWS,
            unit_bytes=state_layout.row_bytes,
            maximum=state_layout.total_rows,
        ),
    )
    a_te_embed = storage.allocate_persistent("weights.text_embed", len(te_embed_bytes))
    a_te_a = storage.allocate_persistent("weights.text_layers_a", len(te_a_bytes))
    a_te_b = storage.allocate_persistent("weights.text_layers_b", len(te_b_bytes))
    a_dit_g = storage.allocate_persistent("weights.dit_globals", len(dit_g_bytes))
    a_dit_b = storage.allocate_persistent("weights.dit_blocks", len(dit_b_bytes))
    a_vae = storage.allocate_persistent("weights.vae_decoder", len(vae_bytes))
    a_vit_w = storage.allocate_persistent("weights.vision_vit", len(vit_bytes)) if enable_edit else None
    a_vae_enc_w = storage.allocate_persistent("weights.vae_encoder", len(vae_enc_bytes)) if enable_edit else None
    ar_params = ArenaBuilder(align=PARAM_SLOT_BYTES)

    a_scalars = storage.allocate_retained("abi.scalars", nbytes=max(4096, 256 + s_txt * 4), alignment=256)
    a_media_out = storage.allocate_retained("abi.media_out", nbytes=align_up(max_vis_bytes, 256), alignment=256)
    a_image_tensor = (
        storage.allocate_retained(
            "abi.image_tensor",
            nbytes=align_up(max_patches * vcfg.patch_flat_dim * 4, 256),
            alignment=256,
        )
        if enable_edit
        else None
    )
    a_grid_thw = storage.allocate_retained("abi.vision_grid_thw", nbytes=256, alignment=256) if enable_edit else None
    a_scratch = storage.allocate_scratch_arena()
    storage.update_scratch_arena_bytes(peak_scratch)

    params_reserve = align_up(max(1024 * 1024, len(bucket_pairs) * 512 * 1024), INGOT_PAGE_ALIGN)
    a_params = storage.allocate_persistent("weights.static_params", params_reserve)

    def _p(raw: bytes) -> int:
        return ar_params.append(raw)

    row1 = state_layout.row_byte_offset(1)

    def _st(name: str) -> int:
        return row1 + state_layout.region_by_name(name).offset_bytes

    def _rp(slot: int) -> int:
        return _st("runtime_params") + slot * PARAM_SLOT_BYTES

    kernel_sources, pipe_idx = collect_qwen21_kernel_sources(grain_root, include_edit_kernels=enable_edit)

    # Shared text-encoder params (resolution-independent across all buckets!)
    p_gather = _p(
        _pack_u32_struct(
            "<8I",
            s_vlm,
            mcfg.vocab_size,
            s_vlm,
            mcfg.text_hidden_size,
            mcfg.text_hidden_size,
            mcfg.text_hidden_size,
            0,
            0,
        )
    )
    p_te_rms = _p(
        _pack_u32_struct(
            "<5If2I",
            s_txt,
            mcfg.text_hidden_size,
            mcfg.text_hidden_size,
            mcfg.text_hidden_size,
            0,
            QWEN21_NORM_EPS,
            0,
            0,
        )
    )
    p_te_prep_h = _p(
        _pack_u32_struct(
            "<8I", s_txt, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, 1, 0, 0, 0
        )
    )
    p_te_prep_ffn = _p(
        _pack_u32_struct(
            "<8I", s_txt, mcfg.text_ffn_size, mcfg.text_ffn_size, mcfg.text_ffn_size, 1, 0, 0, 0
        )
    )
    p_te_qkv = _p(
        _pack_u32_struct(
            "<8I", s_txt, te_qkv_dim, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, te_qkv_dim, 0, 0
        )
    )
    p_te_rope = _p(
        _pack_u32_struct(
            "<6I2f4I",
            s_txt,
            mcfg.text_num_q_heads,
            mcfg.text_num_kv_heads,
            mcfg.text_head_dim,
            te_qkv_dim,
            te_qkv_dim,
            QWEN21_NORM_EPS,
            ecfg.rope_theta_text,
            mcfg.text_head_dim,
            0,
            0,
            0,
        )
    )
    p_te_attn = _p(
        _pack_u32_struct(
            "<12If3I",
            1,
            s_txt,
            s_txt,
            mcfg.text_num_q_heads,
            mcfg.text_num_kv_heads,
            mcfg.text_head_dim,
            te_qkv_dim,
            te_qkv_dim,
            te_qkv_dim,
            mcfg.text_hidden_size,
            1,  # CAUSAL
            0,
            1.0 / math.sqrt(float(mcfg.text_head_dim)),
            0,
            0,
            0,
        )
    )
    p_te_o = _p(
        _pack_u32_struct(
            "<8I", s_txt, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, 0, 0
        )
    )
    p_te_res = _p(_pack_u32_struct("<4I", s_vlm * mcfg.text_hidden_size, 0, 0, 0))
    p_te_gu = _p(
        _pack_u32_struct(
            "<8I", s_txt, 2 * mcfg.text_ffn_size, mcfg.text_hidden_size, mcfg.text_hidden_size, mcfg.text_hidden_size, 2 * mcfg.text_ffn_size, 0, 0
        )
    )
    p_te_sw = _p(
        _pack_u32_struct(
            "<8I", s_txt, mcfg.text_ffn_size, 2 * mcfg.text_ffn_size, 2 * mcfg.text_ffn_size, mcfg.text_ffn_size, 1, 0, 0
        )
    )
    te_dn_flags = 0x80000000 if (use_te_w8a8 and mcfg.text_ffn_size >= 8192) else 0
    p_te_dn = _p(
        _pack_u32_struct(
            "<8I", s_txt, mcfg.text_hidden_size, mcfg.text_ffn_size, mcfg.text_ffn_size, mcfg.text_ffn_size, mcfg.text_hidden_size, te_dn_flags, 0
        )
    )
    p_slice = _p(_pack_u32_struct("<4I", ecfg.drop_idx, s_txt, mcfg.text_hidden_size, 0))
    p_gelu = _p(_pack_u32_struct("<4I", s_txt * mcfg.dit_hidden_size, 0, 0, 0))
    p_sel_mod = _p(_pack_u32_struct("<4I", mcfg.dit_hidden_size, num_steps, 0, 0))
    zero_bias_off = ar_params.append(bytes(vdims[0] * 4))

    dn_flags = 0x80000000 if (arm in ("w8a8_rot", "w8a8_two_rot") and mcfg.dit_ffn_size >= 8192) else 0
    is_g128_arm = arm == "w8a8_g128"
    prep_dn_flags = dn_flags | (1 if is_g128_arm else 0)

    def _emit_te_linear(
        rec: _BundleProgramRecorder,
        w_id: int,
        w_spec: Mapping[str, Any],
        in_off: int,
        out_off: int,
        n_out: int,
        k_in: int,
        prep_alloc: int,
        prep_off: int,
        gemm_alloc: int,
        gemm_off: int,
        m_cap: int,
        lbl: str,
    ) -> None:
        if w_spec["mode"] == "bf16":
            rec.dispatch(
                "gemm_bf16_out_128x64",
                (_div_ceil(n_out, 64), _div_ceil(m_cap, 128), 1),
                (128, 1, 1),
                ((0, a_scratch.id, in_off), (1, w_id, w_spec["w"]), (2, a_scratch.id, out_off), (3, gemm_alloc, gemm_off)),
                label=lbl,
            )
            return
        rec.dispatch(
            "two_fwht128_signed_quant_int8_per_row_bf16",
            (m_cap, 1, 1),
            (256, 1, 1),
            (
                (0, a_scratch.id, in_off),
                (1, a_dit_g.id, dit_g["dummy"]),
                (2, a_scratch.id, enc_te_xq),
                (3, a_scratch.id, enc_te_asc),
                (4, prep_alloc, prep_off),
            ),
            label=f"{lbl}.prep",
        )
        use_128x64 = k_in > n_out
        gemm_fn = "gemm_w8a8_int8_bf16_128x64" if use_128x64 else "gemm_w8a8_int8_bf16_64x128"
        grid = (
            (_div_ceil(n_out, 64), _div_ceil(m_cap, 128), 1)
            if use_128x64
            else (_div_ceil(n_out, 128), _div_ceil(m_cap, 64), 1)
        )
        rec.dispatch(
            gemm_fn,
            grid,
            (128, 1, 1),
            (
                (0, a_scratch.id, enc_te_xq),
                (1, w_id, w_spec["q"]),
                (2, a_scratch.id, enc_te_asc),
                (3, w_id, w_spec["s"]),
                (4, a_scratch.id, out_off),
                (5, gemm_alloc, gemm_off),
            ),
            label=lbl,
        )

    def _emit_dit_linear(
        rec: _BundleProgramRecorder,
        w_spec: Mapping[str, Any],
        in_off: int,
        out_off: int,
        xq_off: int,
        asc_off: int,
        m_cap: int,
        n_out: int,
        k_in: int,
        prep_param_alloc: int,
        prep_param_off: int,
        gemm_param_alloc: int,
        gemm_param_off: int,
        lbl: str,
        *,
        skip_prep: bool = False,
    ) -> None:
        mode = w_spec["mode"]
        if mode == "bf16":
            rec.dispatch(
                "gemm_bf16_out_128x64",
                (_div_ceil(n_out, 64), _div_ceil(m_cap, 128), 1),
                (128, 1, 1),
                ((0, a_scratch.id, in_off), (1, a_dit_b.id, w_spec["w"]), (2, a_scratch.id, out_off), (3, gemm_param_alloc, gemm_param_off)),
                label=lbl,
            )
        elif mode in ("w8a8_rot", "w8a8_two_rot"):
            if not skip_prep:
                prep_fn = (
                    "two_fwht128_signed_smooth_quant_int8_per_row_bf16"
                    if mode == "w8a8_two_rot"
                    else "fwht128_smooth_quant_int8_per_row_bf16"
                )
                rec.dispatch(
                    prep_fn,
                    (m_cap, 1, 1),
                    (256, 1, 1),
                    (
                        (0, a_scratch.id, in_off),
                        (1, a_dit_b.id, w_spec["inv"]),
                        (2, a_scratch.id, xq_off),
                        (3, a_scratch.id, asc_off),
                        (4, prep_param_alloc, prep_param_off),
                    ),
                    label=f"{lbl}.prep",
                )
            # Per Apple10 M5 Ultra silicon law: 128x64 (+ NO_SWIZZLE) for deep-K (K > N), 64x128 for K <= N!
            use_128x64 = k_in > n_out
            gemm_fn = "gemm_w8a8_int8_bf16_128x64" if use_128x64 else "gemm_w8a8_int8_bf16_64x128"
            grid = (
                (_div_ceil(n_out, 64), _div_ceil(m_cap, 128), 1)
                if use_128x64
                else (_div_ceil(n_out, 128), _div_ceil(m_cap, 64), 1)
            )
            rec.dispatch(
                gemm_fn,
                grid,
                (128, 1, 1),
                (
                    (0, a_scratch.id, xq_off),
                    (1, a_dit_b.id, w_spec["q"]),
                    (2, a_scratch.id, asc_off),
                    (3, a_dit_b.id, w_spec["s"]),
                    (4, a_scratch.id, out_off),
                    (5, gemm_param_alloc, gemm_param_off),
                ),
                label=lbl,
            )
        else:
            rec.dispatch(
                "fwht128_quant_int8_g128_bf16",
                (_div_ceil(k_in // 128, 4), m_cap, 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, in_off),
                    (1, a_scratch.id, xq_off),
                    (2, a_scratch.id, asc_off),
                    (3, prep_param_alloc, prep_param_off),
                ),
                label=f"{lbl}.prep",
            )
            rec.dispatch(
                "gemm_w8a8_int8_g128_sg_64x64_bf16",
                (_div_ceil(n_out, 64), _div_ceil(m_cap, 64), 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, xq_off),
                    (1, a_dit_b.id, w_spec["q"]),
                    (2, a_scratch.id, asc_off),
                    (3, a_dit_b.id, w_spec["gs"]),
                    (4, a_scratch.id, out_off),
                    (5, gemm_param_alloc, gemm_param_off),
                ),
                label=lbl,
            )

    # ------------------------------------------------------------------
    # 4. Record optional VISION program + (ENCODE, DENOISE, DECODE) per bucket
    # ------------------------------------------------------------------
    catalog = ProgramCatalog()
    bundle_programs: list[dict[str, Any]] = []
    bucket_specs: list[MediaBucketSpec] = []
    ops_summary: dict[str, dict[str, int]] = {}

    if enable_edit:
        assert a_image_tensor is not None and a_grid_thw is not None
        assert a_vit_w is not None and a_vae_enc_w is not None
        vis_smelt = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_vision_{max_patches}",
                kind=ProgramKind.VISION,
                batch_capacity=1,
                token_capacity=max_patches,
                prefill_capacity=max_patches,
            )
        )
        vis_smelt.bind_input(
            a_image_tensor.id, ValueSourceKind.IMAGE_TENSOR, byte_offset=0, indexing=InputIndexingKind.SCALAR
        )
        vis_smelt.bind_input(
            a_grid_thw.id, ValueSourceKind.VISION_GRID_THW, byte_offset=0, indexing=InputIndexingKind.SCALAR
        )
        bind_image_feature_slot(vis_smelt, a_scalars.id, byte_offset=96)
        vis_rec = _BundleProgramRecorder(vis_smelt, pipe_idx)
        record_qwen21_vision_program(
            vis=vis_rec,
            vcfg=vcfg,
            vae_cfg=mcfg.vae,
            max_patches=max_patches,
            a_image_tensor_id=a_image_tensor.id,
            a_grid_thw_id=a_grid_thw.id,
            a_vit_w_id=a_vit_w.id,
            vit_offs=vit_offs,
            a_vae_enc_w_id=a_vae_enc_w.id,
            vae_enc_offs=vae_enc_offs,
            a_dit_g_id=a_dit_g.id,
            dit_g=dit_g,
            a_params_id=a_params.id,
            a_scratch_id=a_scratch.id,
            state_alloc_id=state_alloc.id,
            st_fn=_st,
            p_fn=_p,
            vis_scratch=vis_scratch,
        )
        vis_prog = vis_smelt.finalize()
        catalog.add_program(vis_prog)
        bundle_programs.append({"name": vis_prog.name, "ops": vis_rec.ops})
        ops_summary["vision"] = {"vision_ops": len(vis_rec.ops)}

    # Shared TI2I edit encode params (used when enable_edit=True)
    if enable_edit:
        te_n_pairs = mcfg.text_head_dim // 2
        if te_n_pairs == sum(QWEN21_MROPE_SECTIONS):
            mrope_h_lim = QWEN21_MROPE_SECTIONS[1] * 3
            mrope_w_lim = QWEN21_MROPE_SECTIONS[2] * 3
        else:
            s_hw = max(1, te_n_pairs // 3)
            mrope_h_lim = s_hw * 3
            mrope_w_lim = s_hw * 3
        p_te_mrope = _p(
            _pack_u32_struct(
                "<8I2f2I",
                s_vlm,
                mcfg.text_num_q_heads,
                mcfg.text_num_kv_heads,
                mcfg.text_head_dim,
                te_qkv_dim,
                te_qkv_dim,
                mrope_h_lim,
                mrope_w_lim,
                QWEN21_NORM_EPS,
                ecfg.rope_theta_text,
                0,
                0,
            )
        )
        vis_insert_off = len(ecfg.prefix_tokens) + len(QWEN21_IMAGE1_TAG_TOKEN_IDS)
        p_splice_vis = _p(_pack_u32_struct("<4I", max_vis_toks, mcfg.text_hidden_size, vis_insert_off, 0))
        p_splice_ds = _p(_pack_u32_struct("<4I", max_vis_toks, mcfg.text_hidden_size, vis_insert_off, 1))
        p_interleave = _p(
            _pack_u32_struct("<4I", s_prefix, mcfg.dit_hidden_size, mcfg.text_hidden_size, ecfg.drop_idx)
        )
        p_tail_attn = _p(
            _pack_u32_struct(
                "<4If3I",
                s_txt,
                mcfg.dit_num_heads,
                mcfg.dit_head_dim,
                mcfg.dit_hidden_size,
                1.0 / math.sqrt(float(mcfg.dit_head_dim)),
                0,
                0,
                0,
            )
        )

    for b_idx, ((w_px, h_px), bs) in enumerate(zip(bucket_pairs, bucket_scratches)):
        lat_h = h_px // mcfg.vae_scale_factor
        lat_w = w_px // mcfg.vae_scale_factor
        s_img = lat_h * lat_w
        s_kv_max = s_prefix + s_img
        lat_elems = s_img * mcfg.latent_channels
        vis_bytes = expected_visual_output_bytes(MediaPixelFormat.RGBA8, w_px, h_px, 1)
        b_label = f"{w_px}x{h_px}"

        # --- Program 1: DIFFUSION_ENCODE ---
        enc_smelt = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_encode_{b_label}",
                kind=ProgramKind.DIFFUSION_ENCODE,
                batch_capacity=1,
                token_capacity=s_prefix,
                prefill_capacity=s_prefix,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_seed(enc_smelt, a_scalars.id, byte_offset=0)
        bind_diffusion_bucket_index(enc_smelt, a_scalars.id, byte_offset=16)
        bind_diffusion_dims(enc_smelt, a_scalars.id, byte_offset=32)
        enc_smelt.bind_input(a_scalars.id, ValueSourceKind.QUERY_LENGTH, byte_offset=64, indexing=InputIndexingKind.SCALAR)
        enc_smelt.bind_input(a_scalars.id, ValueSourceKind.PROMPT_TOKEN, byte_offset=128, indexing=InputIndexingKind.PACKED_TOKEN)
        if enable_edit:
            assert a_grid_thw is not None
            bind_image_feature_slot(enc_smelt, a_scalars.id, byte_offset=96)
            enc_smelt.bind_input(
                a_grid_thw.id, ValueSourceKind.VISION_GRID_THW, byte_offset=0, indexing=InputIndexingKind.SCALAR
            )
        enc = _BundleProgramRecorder(enc_smelt, pipe_idx)

        if enable_edit:
            assert a_grid_thw is not None
            p_prep_ti2i = _p(
                struct.pack(
                    "<21If3I2iI",
                    s_vlm,
                    s_prefix,
                    s_txt,
                    len(ecfg.prefix_tokens),
                    len(QWEN21_IMAGE1_TAG_TOKEN_IDS),
                    len(ecfg.suffix_tokens),
                    ecfg.drop_idx,
                    lat_h,
                    lat_w,
                    mcfg.text_hidden_size,
                    mcfg.text_ffn_size,
                    mcfg.text_num_q_heads,
                    mcfg.text_num_kv_heads,
                    mcfg.text_head_dim,
                    mcfg.dit_hidden_size,
                    mcfg.dit_ffn_size,
                    mcfg.dit_num_heads,
                    mcfg.dit_head_dim,
                    ecfg.axes_dims_rope[0],
                    ecfg.axes_dims_rope[1],
                    ecfg.axes_dims_rope[2],
                    QWEN21_NORM_EPS,
                    prep_dn_flags,
                    max_patches,
                    mcfg.latent_channels,
                    QWEN21_IMAGE_PAD_TOKEN_ID,
                    QWEN21_VISION_END_TOKEN_ID,
                    0,
                )
            )
            enc.dispatch(
                "qwen21_prep_ti2i_and_pos",
                (1, 1, 1),
                (256, 1, 1),
                (
                    (0, a_scalars.id, 64),
                    (1, a_scalars.id, 128),
                    (2, a_dit_g.id, dit_g["prefix_toks"]),
                    (3, a_dit_g.id, dit_g["img_tag_toks"]),
                    (4, a_dit_g.id, dit_g["suffix_toks"]),
                    (5, a_grid_thw.id, 0),
                    (6, a_scratch.id, enc_full_toks),
                    (7, a_scratch.id, enc_pos_1d),
                    (8, state_alloc.id, _st("pos_3d_txt")),
                    (9, state_alloc.id, _st("pos_3d_img")),
                    (10, state_alloc.id, _st("step_meta")),
                    (11, state_alloc.id, _st("runtime_params")),
                    (12, a_params.id, p_prep_ti2i),
                ),
                barrier_before=0,
                label="qwen21.prep_ti2i_and_pos",
            )
        else:
            p_prep = _p(
                _pack_u32_struct(
                    "<14IfI",
                    s_txt,
                    len(ecfg.prefix_tokens),
                    len(ecfg.suffix_tokens),
                    ecfg.drop_idx,
                    lat_h,
                    lat_w,
                    mcfg.text_hidden_size,
                    mcfg.dit_hidden_size,
                    mcfg.dit_ffn_size,
                    mcfg.dit_num_heads,
                    mcfg.dit_head_dim,
                    ecfg.axes_dims_rope[0],
                    ecfg.axes_dims_rope[1],
                    ecfg.axes_dims_rope[2],
                    QWEN21_NORM_EPS,
                    prep_dn_flags,
                )
            )
            enc.dispatch(
                "qwen21_prep_text_and_pos",
                (1, 1, 1),
                (256, 1, 1),
                (
                    (0, a_scalars.id, 64),
                    (1, a_scalars.id, 128),
                    (2, a_dit_g.id, dit_g["prefix_toks"]),
                    (3, a_dit_g.id, dit_g["suffix_toks"]),
                    (4, a_scratch.id, enc_full_toks),
                    (5, a_scratch.id, enc_pos_1d),
                    (6, state_alloc.id, _st("pos_3d_txt")),
                    (7, state_alloc.id, _st("pos_3d_img")),
                    (8, state_alloc.id, _st("step_meta")),
                    (9, state_alloc.id, _st("runtime_params")),
                    (10, a_params.id, p_prep),
                ),
                barrier_before=0,
                label="qwen21.prep_text_and_pos",
            )
        enc.dispatch(
            "gather_rows_bf16",
            (_div_ceil(mcfg.text_hidden_size, 256), s_vlm, 1),
            (256, 1, 1),
            (
                (0, a_te_embed.id, te_embed_off),
                (1, a_scratch.id, enc_full_toks),
                (2, a_scratch.id, enc_te_hid),
                (3, a_params.id, p_gather),
            ),
            barrier_before=2,
            label="te.embed_tokens",
        )
        if enable_edit:
            enc.dispatch(
                "qwen21_splice_vision_embeds_bf16",
                (_div_ceil(max_vis_toks * mcfg.text_hidden_size, 256), 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch.id, enc_te_hid),
                    (1, state_alloc.id, _st("vision_features")),
                    (2, state_alloc.id, _st("step_meta")),
                    (3, a_params.id, p_splice_vis),
                ),
                label="te.splice_vision_embeds",
            )

        te_p_alloc = state_alloc.id if enable_edit else a_params.id
        te_rms_off = _rp(16) if enable_edit else p_te_rms
        te_ph_off = _rp(17) if enable_edit else p_te_prep_h
        te_pf_off = _rp(18) if enable_edit else p_te_prep_ffn
        te_qkv_off = _rp(19) if enable_edit else p_te_qkv
        te_o_off = _rp(20) if enable_edit else p_te_o
        te_gu_off = _rp(21) if enable_edit else p_te_gu
        te_dn_off = _rp(22) if enable_edit else p_te_dn
        te_attn_off = _rp(23) if enable_edit else p_te_attn
        te_sw_off = _rp(24) if enable_edit else p_te_sw
        ds_stride = max_vis_toks * mcfg.text_hidden_size * 2

        for layer, lo in enumerate(te_layer_offs):
            w_id = a_te_a.id if lo["use_a"] else a_te_b.id
            enc.dispatch(
                "rmsnorm_bf16",
                (s_vlm, 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, w_id, lo["norm1"]), (2, a_scratch.id, enc_te_norm), (3, te_p_alloc, te_rms_off)),
                label=f"te.l{layer}.norm1",
            )
            _emit_te_linear(enc, w_id, lo["qkv"], enc_te_norm, enc_te_qkv, te_qkv_dim, mcfg.text_hidden_size, te_p_alloc, te_ph_off, te_p_alloc, te_qkv_off, s_vlm, f"te.l{layer}.qkv")
            if enable_edit:
                enc.dispatch(
                    "qwen21_mrope_qk_norm_bf16",
                    (_div_ceil(mcfg.text_num_q_heads + mcfg.text_num_kv_heads, 4), s_vlm, 1),
                    (128, 1, 1),
                    (
                        (0, a_scratch.id, enc_te_qkv),
                        (1, a_scratch.id, enc_te_qkv + mcfg.text_hidden_size * 2),
                        (2, w_id, lo["q_norm"]),
                        (3, w_id, lo["k_norm"]),
                        (4, a_scratch.id, enc_pos_1d),
                        (5, state_alloc.id, _st("step_meta")),
                        (6, a_params.id, p_te_mrope),
                    ),
                    label=f"te.l{layer}.qk_mrope",
                )
            else:
                enc.dispatch(
                    "qk_rmsnorm_rope_bf16",
                    (_div_ceil(mcfg.text_num_q_heads + mcfg.text_num_kv_heads, 4), s_txt, 1),
                    (128, 1, 1),
                    (
                        (0, a_scratch.id, enc_te_qkv),
                        (1, a_scratch.id, enc_te_qkv + mcfg.text_hidden_size * 2),
                        (2, w_id, lo["q_norm"]),
                        (3, w_id, lo["k_norm"]),
                        (4, a_scratch.id, enc_pos_1d),
                        (5, a_params.id, p_te_rope),
                    ),
                    label=f"te.l{layer}.qk_rope",
                )
            enc.dispatch(
                "dit_flash_attn_nax_bf16_d128",
                (_div_ceil(s_vlm, 64), mcfg.text_num_q_heads, 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, enc_te_qkv),
                    (1, a_scratch.id, enc_te_qkv + mcfg.text_hidden_size * 2),
                    (2, a_scratch.id, enc_te_qkv + (mcfg.text_hidden_size + kv_dim_te) * 2),
                    (3, a_scratch.id, enc_te_attn),
                    (4, te_p_alloc, te_attn_off),
                ),
                label=f"te.l{layer}.attn",
            )
            _emit_te_linear(enc, w_id, lo["o_proj"], enc_te_attn, enc_te_br, mcfg.text_hidden_size, mcfg.text_hidden_size, te_p_alloc, te_ph_off, te_p_alloc, te_o_off, s_vlm, f"te.l{layer}.o_proj")
            enc.dispatch(
                "qwen21_residual_add_bf16",
                (_div_ceil(s_vlm * mcfg.text_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, a_scratch.id, enc_te_br), (2, a_params.id, p_te_res)),
                label=f"te.l{layer}.res1",
            )
            enc.dispatch(
                "rmsnorm_bf16",
                (s_vlm, 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, w_id, lo["norm2"]), (2, a_scratch.id, enc_te_norm), (3, te_p_alloc, te_rms_off)),
                label=f"te.l{layer}.norm2",
            )
            _emit_te_linear(enc, w_id, lo["gate_up"], enc_te_norm, enc_te_gu, 2 * mcfg.text_ffn_size, mcfg.text_hidden_size, te_p_alloc, te_ph_off, te_p_alloc, te_gu_off, s_vlm, f"te.l{layer}.gate_up")
            enc.dispatch(
                "swiglu_bf16",
                (_div_ceil(mcfg.text_ffn_size, 256), s_vlm, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_gu), (1, a_scratch.id, enc_te_gu), (2, a_scratch.id, enc_te_sw), (3, te_p_alloc, te_sw_off)),
                label=f"te.l{layer}.swiglu",
            )
            _emit_te_linear(enc, w_id, lo["down"], enc_te_sw, enc_te_br, mcfg.text_hidden_size, mcfg.text_ffn_size, te_p_alloc, te_pf_off, te_p_alloc, te_dn_off, s_vlm, f"te.l{layer}.down")
            enc.dispatch(
                "qwen21_residual_add_bf16",
                (_div_ceil(s_vlm * mcfg.text_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, a_scratch.id, enc_te_br), (2, a_params.id, p_te_res)),
                label=f"te.l{layer}.res2",
            )
            if enable_edit and layer < len(vcfg.deepstack_visual_indexes):
                enc.dispatch(
                    "qwen21_splice_vision_embeds_bf16",
                    (_div_ceil(max_vis_toks * mcfg.text_hidden_size, 256), 1, 1),
                    (256, 1, 1),
                    (
                        (0, a_scratch.id, enc_te_hid),
                        (1, state_alloc.id, _st("vision_deepstack") + layer * ds_stride),
                        (2, state_alloc.id, _st("step_meta")),
                        (3, a_params.id, p_splice_ds),
                    ),
                    label=f"te.l{layer}.deepstack_add",
                )

        # Slice off system tokens -> txt_in (+ optional img_in(ref_latents) interleave) -> 32L DiT prefix KV prefill
        if enable_edit:
            enc.dispatch(
                "qwen21_gather_txt_for_dit_bf16",
                (_div_ceil(s_txt * mcfg.text_hidden_size, 256), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, a_scratch.id, enc_te_br), (2, state_alloc.id, _st("step_meta")), (3, a_params.id, p_interleave)),
                label="dit.txt_in.gather",
            )
        else:
            enc.dispatch(
                "qwen21_slice_text_hidden_bf16",
                (_div_ceil(s_txt * mcfg.text_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, enc_te_hid), (1, a_scratch.id, enc_te_br), (2, state_alloc.id, _st("step_meta")), (3, a_params.id, p_slice)),
                label="dit.txt_in.slice",
            )
        enc.dispatch(
            "rmsnorm_bf16",
            (s_txt, 1, 1),
            (256, 1, 1),
            ((0, a_scratch.id, enc_te_br), (1, a_dit_g.id, dit_g["txt_norm"]), (2, a_scratch.id, enc_te_norm), (3, state_alloc.id, _rp(12))),
            label="dit.txt_in.norm",
        )
        enc.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(mcfg.dit_hidden_size, 64), _div_ceil(s_txt, 128), 1),
            (128, 1, 1),
            ((0, a_scratch.id, enc_te_norm), (1, a_dit_g.id, dit_g["txt_in1"]), (2, a_scratch.id, enc_dit_norm), (3, state_alloc.id, _rp(13))),
            label="dit.txt_in.in_layer",
        )
        enc.dispatch(
            "qwen21_gelu_tanh_bf16",
            (_div_ceil(s_txt * mcfg.dit_hidden_size, 256), 1, 1),
            (256, 1, 1),
            ((0, a_scratch.id, enc_dit_norm), (1, a_params.id, p_gelu)),
            label="dit.txt_in.gelu",
        )
        enc.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(mcfg.dit_hidden_size, 64), _div_ceil(s_txt, 128), 1),
            (128, 1, 1),
            (
                (0, a_scratch.id, enc_dit_norm),
                (1, a_dit_g.id, dit_g["txt_in2"]),
                (2, a_scratch.id, enc_dit_br if enable_edit else enc_dit_hid),
                (3, state_alloc.id, _rp(14)),
            ),
            label="dit.txt_in.out_layer",
        )
        if enable_edit:
            enc.dispatch(
                "gemm_bf16_out_128x64",
                (_div_ceil(mcfg.dit_hidden_size, 64), _div_ceil(max_patches, 128), 1),
                (128, 1, 1),
                (
                    (0, state_alloc.id, _st("ref_latents")),
                    (1, a_dit_g.id, dit_g["img_in"]),
                    (2, a_scratch.id, enc_dit_norm),
                    (3, state_alloc.id, _rp(25)),
                ),
                label="dit.img_in.ref_latents",
            )
            enc.dispatch(
                "qwen21_interleave_dit_prefix_bf16",
                (_div_ceil(s_prefix * mcfg.dit_hidden_size, 256), 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch.id, enc_dit_br),
                    (1, a_scratch.id, enc_dit_norm),
                    (2, a_scratch.id, enc_dit_hid),
                    (3, state_alloc.id, _st("step_meta")),
                    (4, a_params.id, p_interleave),
                ),
                label="dit.interleave_prefix",
            )

        p_kv = _p(_pack_u32_struct("<4I", mcfg.dit_hidden_size, s_img, s_prefix, 0))
        mod_t0 = dit_g["mod_t0"]
        sc1_0 = mod_t0 + 0 * mcfg.dit_hidden_size * 2
        gt1_0 = mod_t0 + 1 * mcfg.dit_hidden_size * 2
        sc2_0 = mod_t0 + 2 * mcfg.dit_hidden_size * 2
        gt2_0 = mod_t0 + 3 * mcfg.dit_hidden_size * 2
        for b, bo in enumerate(dit_blk_offs):
            if can_fuse_adaln and bo["qkv"]["mode"] == "w8a8_rot":
                enc.dispatch(
                    "qwen21_adaln_fwht128_smooth_quant_int8_bf16",
                    (s_prefix, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, enc_dit_hid), (1, a_dit_g.id, sc1_0), (2, a_dit_b.id, bo["qkv"]["inv"]), (3, a_scratch.id, enc_dit_xq), (4, a_scratch.id, enc_dit_asc), (5, state_alloc.id, _rp(15))),
                    label=f"dit_pref.b{b}.adaln1_q",
                )
                _emit_dit_linear(enc, bo["qkv"], enc_dit_norm, enc_dit_qkv, enc_dit_xq, enc_dit_asc, s_prefix, 3 * mcfg.dit_hidden_size, mcfg.dit_hidden_size, state_alloc.id, _rp(4), state_alloc.id, _rp(6), f"dit_pref.b{b}.qkv", skip_prep=True)
            else:
                enc.dispatch(
                    "dit_adaln_rmsnorm_bf16",
                    (s_prefix, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, enc_dit_hid), (1, a_dit_g.id, dit_g["dummy"]), (2, a_dit_g.id, dit_g["dummy"]), (3, a_dit_g.id, sc1_0), (4, a_scratch.id, enc_dit_norm), (5, state_alloc.id, _rp(0))),
                    label=f"dit_pref.b{b}.adaln1",
                )
                _emit_dit_linear(enc, bo["qkv"], enc_dit_norm, enc_dit_qkv, enc_dit_xq, enc_dit_asc, s_prefix, 3 * mcfg.dit_hidden_size, mcfg.dit_hidden_size, state_alloc.id, _rp(4), state_alloc.id, _rp(6), f"dit_pref.b{b}.qkv")
            enc.dispatch(
                "dit_qk_norm_rope_nd_bf16",
                (_div_ceil(2 * mcfg.dit_num_heads, 4), s_prefix, 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, enc_dit_qkv),
                    (1, a_scratch.id, enc_dit_qkv + mcfg.dit_hidden_size * 2),
                    (2, a_dit_b.id, bo["norm_q"]),
                    (3, a_dit_b.id, bo["norm_k"]),
                    (4, state_alloc.id, _st("pos_3d_txt")),
                    (5, a_dit_g.id, dit_g["inv_freq"]),
                    (6, state_alloc.id, _rp(2)),
                ),
                label=f"dit_pref.b{b}.rope",
            )
            enc.dispatch(
                "qwen21_extract_prefix_kv_bf16",
                (_div_ceil(s_prefix * mcfg.dit_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                (
                    (0, a_scratch.id, enc_dit_qkv),
                    (1, state_alloc.id, _st("prefix_kv_k") + b * prefix_kv_per_layer),
                    (2, state_alloc.id, _st("prefix_kv_v") + b * prefix_kv_per_layer),
                    (3, state_alloc.id, _st("step_meta")),
                    (4, a_params.id, p_kv),
                ),
                label=f"dit_pref.b{b}.save_kv",
            )
            # Last prefix block only needs its cached KV — skip unused attn/FFN on final prefix layer!
            if b < mcfg.dit_num_layers - 1:
                enc.dispatch(
                    "dit_flash_attn_nax_bf16_d128",
                    (_div_ceil(s_prefix, 64), mcfg.dit_num_heads, 1),
                    (128, 1, 1),
                    (
                        (0, a_scratch.id, enc_dit_qkv),
                        (1, a_scratch.id, enc_dit_qkv + mcfg.dit_hidden_size * 2),
                        (2, a_scratch.id, enc_dit_qkv + 2 * mcfg.dit_hidden_size * 2),
                        (3, a_scratch.id, enc_dit_attn),
                        (4, state_alloc.id, _rp(3)),
                    ),
                    label=f"dit_pref.b{b}.attn",
                )
                if enable_edit:
                    enc.dispatch(
                        "qwen21_dit_attn_causal_tail_bf16",
                        (mcfg.dit_num_heads, _div_ceil(s_txt, 8), 1),
                        (256, 1, 1),
                        (
                            (0, a_scratch.id, enc_dit_qkv),
                            (1, a_scratch.id, enc_dit_attn),
                            (2, state_alloc.id, _st("step_meta")),
                            (3, a_params.id, p_tail_attn),
                        ),
                        label=f"dit_pref.b{b}.attn_tail",
                    )
                _emit_dit_linear(enc, bo["out"], enc_dit_attn, enc_dit_br, enc_dit_xq, enc_dit_asc, s_prefix, mcfg.dit_hidden_size, mcfg.dit_hidden_size, state_alloc.id, _rp(4), state_alloc.id, _rp(7), f"dit_pref.b{b}.out")
                enc.dispatch(
                    "dit_gated_residual_add_bf16",
                    (_div_ceil(s_prefix * mcfg.dit_hidden_size, 1024), 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, enc_dit_hid), (1, a_scratch.id, enc_dit_br), (2, a_dit_g.id, gt1_0), (3, state_alloc.id, _rp(1))),
                    label=f"dit_pref.b{b}.gate1",
                )
                if can_fuse_adaln and bo["gate_up"]["mode"] == "w8a8_rot":
                    enc.dispatch(
                        "qwen21_adaln_fwht128_smooth_quant_int8_bf16",
                        (s_prefix, 1, 1),
                        (256, 1, 1),
                        ((0, a_scratch.id, enc_dit_hid), (1, a_dit_g.id, sc2_0), (2, a_dit_b.id, bo["gate_up"]["inv"]), (3, a_scratch.id, enc_dit_xq), (4, a_scratch.id, enc_dit_asc), (5, state_alloc.id, _rp(15))),
                        label=f"dit_pref.b{b}.adaln2_q",
                    )
                    _emit_dit_linear(enc, bo["gate_up"], enc_dit_norm, enc_dit_gu, enc_dit_xq, enc_dit_asc, s_prefix, 2 * mcfg.dit_ffn_size, mcfg.dit_hidden_size, state_alloc.id, _rp(4), state_alloc.id, _rp(8), f"dit_pref.b{b}.gate_up", skip_prep=True)
                else:
                    enc.dispatch(
                        "dit_adaln_rmsnorm_bf16",
                        (s_prefix, 1, 1),
                        (256, 1, 1),
                        ((0, a_scratch.id, enc_dit_hid), (1, a_dit_g.id, dit_g["dummy"]), (2, a_dit_g.id, dit_g["dummy"]), (3, a_dit_g.id, sc2_0), (4, a_scratch.id, enc_dit_norm), (5, state_alloc.id, _rp(0))),
                        label=f"dit_pref.b{b}.adaln2",
                    )
                    _emit_dit_linear(enc, bo["gate_up"], enc_dit_norm, enc_dit_gu, enc_dit_xq, enc_dit_asc, s_prefix, 2 * mcfg.dit_ffn_size, mcfg.dit_hidden_size, state_alloc.id, _rp(4), state_alloc.id, _rp(8), f"dit_pref.b{b}.gate_up")
                enc.dispatch(
                    "swiglu_bf16",
                    (_div_ceil(mcfg.dit_ffn_size, 256), s_prefix, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, enc_dit_gu), (1, a_scratch.id, enc_dit_gu), (2, a_scratch.id, enc_dit_sw), (3, state_alloc.id, _rp(10))),
                    label=f"dit_pref.b{b}.swiglu",
                )
                _emit_dit_linear(enc, bo["down"], enc_dit_sw, enc_dit_br, enc_dit_xq, enc_dit_asc, s_prefix, mcfg.dit_hidden_size, mcfg.dit_ffn_size, state_alloc.id, _rp(5), state_alloc.id, _rp(9), f"dit_pref.b{b}.down")
                enc.dispatch(
                    "dit_gated_residual_add_bf16",
                    (_div_ceil(s_prefix * mcfg.dit_hidden_size, 1024), 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, enc_dit_hid), (1, a_scratch.id, enc_dit_br), (2, a_dit_g.id, gt2_0), (3, state_alloc.id, _rp(1))),
                    label=f"dit_pref.b{b}.gate2",
                )

        p_philox = _p(_pack_u32_struct("<4If3I", lat_elems, 0, 0, 0, 1.0, 1, 0, 0))
        enc.dispatch(
            "diffusion_philox_init_bf16",
            (_div_ceil(lat_elems, 1024), 1, 1),
            (256, 1, 1),
            ((0, state_alloc.id, _st("latent_bf16")), (1, a_scalars.id, 0), (2, a_params.id, p_philox)),
            label="diffusion.philox_init",
        )
        p_lat_cast = _p(_pack_u32_struct("<4I", lat_elems, 0, 0, 0))
        enc.dispatch(
            "qwen21_bf16_to_f32",
            (_div_ceil(lat_elems, 256), 1, 1),
            (256, 1, 1),
            ((0, state_alloc.id, _st("latent_bf16")), (1, state_alloc.id, _st("latent_f32")), (2, a_params.id, p_lat_cast)),
            label="diffusion.init_latent_f32",
        )

        # --- Program 2: DIFFUSION_DENOISE ---
        den_smelt = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_denoise_{b_label}",
                kind=ProgramKind.DIFFUSION_DENOISE,
                batch_capacity=1,
                token_capacity=s_img,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_step_index(den_smelt, a_scalars.id, byte_offset=0)
        bind_diffusion_step_count(den_smelt, a_scalars.id, byte_offset=16)
        bind_diffusion_bucket_index(den_smelt, a_scalars.id, byte_offset=32)
        bind_diffusion_dims(den_smelt, a_scalars.id, byte_offset=48)
        den = _BundleProgramRecorder(den_smelt, pipe_idx)

        den_hid = bs["den_hid"]
        den_norm = bs["den_norm"]
        den_xq = bs["den_xq"]
        den_asc = bs["den_asc"]
        den_qkv = bs["den_qkv"]
        den_kfull = bs["den_kfull"]
        den_vfull = bs["den_vfull"]
        den_attn = bs["den_attn"]
        den_gu = bs["den_gu"]
        den_sw = bs["den_sw"]
        den_br = bs["den_br"]
        den_vpred = bs["den_vpred"]

        den.dispatch(
            "qwen21_select_step_mod_bf16",
            (_div_ceil(5 * mcfg.dit_hidden_size, 256), 1, 1),
            (256, 1, 1),
            (
                (0, a_scalars.id, 0),
                (1, a_dit_g.id, dit_g["mods"]),
                (2, a_dit_g.id, dit_g["norm_out_scales"]),
                (3, state_alloc.id, _st("cur_mod")),
                (4, a_params.id, p_sel_mod),
            ),
            barrier_before=0,
            label="dit.select_step_mod",
        )
        p_img_in = _p(
            _pack_u32_struct(
                "<8I", s_img, mcfg.dit_hidden_size, mcfg.latent_channels, mcfg.latent_channels, mcfg.latent_channels, mcfg.dit_hidden_size, 0, 0
            )
        )
        den.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(mcfg.dit_hidden_size, 64), _div_ceil(s_img, 128), 1),
            (128, 1, 1),
            ((0, state_alloc.id, _st("latent_bf16")), (1, a_dit_g.id, dit_g["img_in"]), (2, a_scratch.id, den_hid), (3, a_params.id, p_img_in)),
            label="dit.img_in",
        )

        p_img_adaln = _p(
            _pack_u32_struct("<4If3I", s_img, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, QWEN21_NORM_EPS, 1, 1, 3)
        )
        p_img_fused_adaln = _p(_pack_u32_struct("<2IfI", s_img, mcfg.dit_hidden_size, QWEN21_NORM_EPS, 0))
        p_img_fused_sw = _p(_pack_u32_struct("<4I", s_img, mcfg.dit_ffn_size, 0, 0))
        p_img_gate = _p(
            _pack_u32_struct("<8I", s_img, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, 1, 1, 0, 0)
        )
        p_img_rope = _p(
            _pack_u32_struct(
                "<7If4I",
                s_img,
                mcfg.dit_num_heads,
                mcfg.dit_num_heads,
                mcfg.dit_head_dim,
                3 * mcfg.dit_hidden_size,
                3 * mcfg.dit_hidden_size,
                1,
                QWEN21_NORM_EPS,
                ecfg.axes_dims_rope[0],
                ecfg.axes_dims_rope[1],
                ecfg.axes_dims_rope[2],
                0,
            )
        )
        img_scale_stride = s_img if is_g128_arm else 1
        img_group_size = 128 if is_g128_arm else 0
        img_a_sc_stride = s_img if is_g128_arm else 0
        p_img_prep_h = _p(_pack_u32_struct("<8I", s_img, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, img_scale_stride, img_group_size, 0, 0))
        p_img_prep_ffn = _p(_pack_u32_struct("<8I", s_img, mcfg.dit_ffn_size, mcfg.dit_ffn_size, mcfg.dit_ffn_size, img_scale_stride, img_group_size, 0, 0))
        p_img_qkv = _p(_pack_u32_struct("<8I", s_img, 3 * mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, 3 * mcfg.dit_hidden_size, img_a_sc_stride, (3 * mcfg.dit_hidden_size) if is_g128_arm else 0))
        p_img_out = _p(_pack_u32_struct("<8I", s_img, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, img_a_sc_stride, mcfg.dit_hidden_size if is_g128_arm else 0))
        p_img_gu = _p(_pack_u32_struct("<8I", s_img, 2 * mcfg.dit_ffn_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, 2 * mcfg.dit_ffn_size, img_a_sc_stride, (2 * mcfg.dit_ffn_size) if is_g128_arm else 0))
        p_img_dn = _p(_pack_u32_struct("<8I", s_img, mcfg.dit_hidden_size, mcfg.dit_ffn_size, mcfg.dit_ffn_size, mcfg.dit_ffn_size, mcfg.dit_hidden_size, img_a_sc_stride | dn_flags, mcfg.dit_hidden_size if is_g128_arm else 0))
        p_img_sw = _p(_pack_u32_struct("<8I", s_img, mcfg.dit_ffn_size, 2 * mcfg.dit_ffn_size, 2 * mcfg.dit_ffn_size, mcfg.dit_ffn_size, 1, 0, 0))

        cur_mod = _st("cur_mod")
        sc1_cur = cur_mod + 0 * mcfg.dit_hidden_size * 2
        gt1_cur = cur_mod + 1 * mcfg.dit_hidden_size * 2
        sc2_cur = cur_mod + 2 * mcfg.dit_hidden_size * 2
        gt2_cur = cur_mod + 3 * mcfg.dit_hidden_size * 2
        nout_cur = cur_mod + 4 * mcfg.dit_hidden_size * 2

        for b, bo in enumerate(dit_blk_offs):
            if can_fuse_adaln and bo["qkv"]["mode"] == "w8a8_rot":
                den.dispatch(
                    "qwen21_adaln_fwht128_smooth_quant_int8_bf16",
                    (s_img, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_hid), (1, state_alloc.id, sc1_cur), (2, a_dit_b.id, bo["qkv"]["inv"]), (3, a_scratch.id, den_xq), (4, a_scratch.id, den_asc), (5, a_params.id, p_img_fused_adaln)),
                    label=f"dit.b{b}.adaln1_q",
                )
                _emit_dit_linear(den, bo["qkv"], den_norm, den_qkv, den_xq, den_asc, s_img, 3 * mcfg.dit_hidden_size, mcfg.dit_hidden_size, a_params.id, p_img_prep_h, a_params.id, p_img_qkv, f"dit.b{b}.qkv", skip_prep=True)
            else:
                den.dispatch(
                    "dit_adaln_rmsnorm_bf16",
                    (s_img, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_hid), (1, a_dit_g.id, dit_g["dummy"]), (2, a_dit_g.id, dit_g["dummy"]), (3, state_alloc.id, sc1_cur), (4, a_scratch.id, den_norm), (5, a_params.id, p_img_adaln)),
                    label=f"dit.b{b}.adaln1",
                )
                _emit_dit_linear(den, bo["qkv"], den_norm, den_qkv, den_xq, den_asc, s_img, 3 * mcfg.dit_hidden_size, mcfg.dit_hidden_size, a_params.id, p_img_prep_h, a_params.id, p_img_qkv, f"dit.b{b}.qkv")

            den.dispatch(
                "dit_qk_norm_rope_nd_bf16",
                (_div_ceil(2 * mcfg.dit_num_heads, 4), s_img, 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, den_qkv),
                    (1, a_scratch.id, den_qkv + mcfg.dit_hidden_size * 2),
                    (2, a_dit_b.id, bo["norm_q"]),
                    (3, a_dit_b.id, bo["norm_k"]),
                    (4, state_alloc.id, _st("pos_3d_img")),
                    (5, a_dit_g.id, dit_g["inv_freq"]),
                    (6, a_params.id, p_img_rope),
                ),
                label=f"dit.b{b}.rope",
            )
            den.dispatch(
                "qwen21_assemble_img_kv_bf16",
                (_div_ceil(s_kv_max * mcfg.dit_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                (
                    (0, state_alloc.id, _st("prefix_kv_k") + b * prefix_kv_per_layer),
                    (1, state_alloc.id, _st("prefix_kv_v") + b * prefix_kv_per_layer),
                    (2, a_scratch.id, den_qkv),
                    (3, a_scratch.id, den_kfull),
                    (4, a_scratch.id, den_vfull),
                    (5, state_alloc.id, _st("step_meta")),
                    (6, a_params.id, p_kv),
                ),
                label=f"dit.b{b}.assemble_kv",
            )
            den.dispatch(
                "dit_flash_attn_nax_bf16_d128",
                (_div_ceil(s_img, 64), mcfg.dit_num_heads, 1),
                (128, 1, 1),
                (
                    (0, a_scratch.id, den_qkv),
                    (1, a_scratch.id, den_kfull),
                    (2, a_scratch.id, den_vfull),
                    (3, a_scratch.id, den_attn),
                    (4, state_alloc.id, _rp(11)),
                ),
                label=f"dit.b{b}.attn",
            )
            _emit_dit_linear(den, bo["out"], den_attn, den_br, den_xq, den_asc, s_img, mcfg.dit_hidden_size, mcfg.dit_hidden_size, a_params.id, p_img_prep_h, a_params.id, p_img_out, f"dit.b{b}.out")
            den.dispatch(
                "dit_gated_residual_add_bf16",
                (_div_ceil(s_img * mcfg.dit_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, den_hid), (1, a_scratch.id, den_br), (2, state_alloc.id, gt1_cur), (3, a_params.id, p_img_gate)),
                label=f"dit.b{b}.gate1",
            )

            if can_fuse_adaln and bo["gate_up"]["mode"] == "w8a8_rot":
                den.dispatch(
                    "qwen21_adaln_fwht128_smooth_quant_int8_bf16",
                    (s_img, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_hid), (1, state_alloc.id, sc2_cur), (2, a_dit_b.id, bo["gate_up"]["inv"]), (3, a_scratch.id, den_xq), (4, a_scratch.id, den_asc), (5, a_params.id, p_img_fused_adaln)),
                    label=f"dit.b{b}.adaln2_q",
                )
                _emit_dit_linear(den, bo["gate_up"], den_norm, den_gu, den_xq, den_asc, s_img, 2 * mcfg.dit_ffn_size, mcfg.dit_hidden_size, a_params.id, p_img_prep_h, a_params.id, p_img_gu, f"dit.b{b}.gate_up", skip_prep=True)
            else:
                den.dispatch(
                    "dit_adaln_rmsnorm_bf16",
                    (s_img, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_hid), (1, a_dit_g.id, dit_g["dummy"]), (2, a_dit_g.id, dit_g["dummy"]), (3, state_alloc.id, sc2_cur), (4, a_scratch.id, den_norm), (5, a_params.id, p_img_adaln)),
                    label=f"dit.b{b}.adaln2",
                )
                _emit_dit_linear(den, bo["gate_up"], den_norm, den_gu, den_xq, den_asc, s_img, 2 * mcfg.dit_ffn_size, mcfg.dit_hidden_size, a_params.id, p_img_prep_h, a_params.id, p_img_gu, f"dit.b{b}.gate_up")

            if can_fuse_swiglu and bo["down"]["mode"] == "w8a8_rot":
                den.dispatch(
                    "qwen21_swiglu_fwht128_smooth_quant_int8_bf16",
                    (s_img, 1, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_gu), (1, a_dit_b.id, bo["down"]["inv"]), (2, a_scratch.id, den_xq), (3, a_scratch.id, den_asc), (4, a_params.id, p_img_fused_sw)),
                    label=f"dit.b{b}.swiglu_q",
                )
                _emit_dit_linear(den, bo["down"], den_sw, den_br, den_xq, den_asc, s_img, mcfg.dit_hidden_size, mcfg.dit_ffn_size, a_params.id, p_img_prep_ffn, a_params.id, p_img_dn, f"dit.b{b}.down", skip_prep=True)
            else:
                den.dispatch(
                    "swiglu_bf16",
                    (_div_ceil(mcfg.dit_ffn_size, 256), s_img, 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, den_gu), (1, a_scratch.id, den_gu), (2, a_scratch.id, den_sw), (3, a_params.id, p_img_sw)),
                    label=f"dit.b{b}.swiglu",
                )
                _emit_dit_linear(den, bo["down"], den_sw, den_br, den_xq, den_asc, s_img, mcfg.dit_hidden_size, mcfg.dit_ffn_size, a_params.id, p_img_prep_ffn, a_params.id, p_img_dn, f"dit.b{b}.down")

            den.dispatch(
                "dit_gated_residual_add_bf16",
                (_div_ceil(s_img * mcfg.dit_hidden_size, 1024), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, den_hid), (1, a_scratch.id, den_br), (2, state_alloc.id, gt2_cur), (3, a_params.id, p_img_gate)),
                label=f"dit.b{b}.gate2",
            )

        den.dispatch(
            "dit_adaln_rmsnorm_bf16",
            (s_img, 1, 1),
            (256, 1, 1),
            ((0, a_scratch.id, den_hid), (1, a_dit_g.id, dit_g["dummy"]), (2, a_dit_g.id, dit_g["dummy"]), (3, state_alloc.id, nout_cur), (4, a_scratch.id, den_norm), (5, a_params.id, p_img_adaln)),
            label="dit.norm_out",
        )
        p_proj_out = _p(
            _pack_u32_struct("<8I", s_img, mcfg.latent_channels, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.dit_hidden_size, mcfg.latent_channels, 0, 0)
        )
        den.dispatch(
            "gemm_bf16_out_128x64",
            (_div_ceil(mcfg.latent_channels, 64), _div_ceil(s_img, 128), 1),
            (128, 1, 1),
            ((0, a_scratch.id, den_norm), (1, a_dit_g.id, dit_g["proj_out"]), (2, a_scratch.id, den_vpred), (3, a_params.id, p_proj_out)),
            label="dit.proj_out",
        )
        p_euler = _p(_pack_u32_struct("<2IfIf3I", lat_elems, 0, 1.0, 0xFFFFFFFF, 0.0, 3, 0, 0))
        den.dispatch(
            "diffusion_euler_cfg_step_fp32",
            (_div_ceil(lat_elems, 1024), 1, 1),
            (256, 1, 1),
            (
                (0, state_alloc.id, _st("latent_f32")),
                (1, a_scratch.id, den_vpred),
                (2, a_scratch.id, den_vpred),
                (3, a_dit_g.id, dit_g["sigmas"]),
                (4, a_scalars.id, 0),
                (5, state_alloc.id, _st("latent_bf16")),
                (6, a_params.id, p_euler),
            ),
            label="diffusion.euler_step",
        )

        # --- Program 3: DIFFUSION_DECODE (16x16 coalesced tiled striped 16x RGBA VAE) ---
        dec_smelt = ProgramRecorder(
            ProgramSignature(
                name=f"qwen21_decode_{b_label}",
                kind=ProgramKind.DIFFUSION_DECODE,
                batch_capacity=1,
                token_capacity=s_img,
                media_bucket_index=b_idx,
            )
        )
        bind_diffusion_dims(dec_smelt, a_scalars.id, byte_offset=0)
        bind_media_output_bytes(dec_smelt, a_media_out.id, byte_offset=0)
        dec = _BundleProgramRecorder(dec_smelt, pipe_idx)

        vae_slot_a = bs["vae_slot_a"]
        vae_slot_b = bs["vae_slot_b"]
        vae_slot_res = bs["vae_slot_res"]
        vae_slot_skip = bs["vae_slot_skip"]
        vae_slot_nhwc = bs["vae_slot_nhwc"]
        vae_slot_q = bs["vae_slot_q"]
        vae_slot_k = bs["vae_slot_k"]
        vae_slot_vt = bs["vae_slot_vt"]
        vae_slot_im2col = bs["vae_slot_im2col"]

        p_unp = _p(_pack_u32_struct("<4I", mcfg.latent_channels, s_img, 0, 0))
        dec.dispatch(
            "qwen21_vae_unpack_seq_to_nchw_bf16",
            (_div_ceil(lat_elems, 256), 1, 1),
            (256, 1, 1),
            (
                (0, state_alloc.id, _st("latent_f32")),
                (1, a_dit_g.id, dit_g["vae_mean"]),
                (2, a_dit_g.id, dit_g["vae_std"]),
                (3, a_scratch.id, vae_slot_a),
                (4, a_params.id, p_unp),
            ),
            barrier_before=0,
            label="vae.unpack_latents",
        )

        def _vae_conv(
            prefix: str,
            in_slot: int,
            out_slot: int,
            c_in: int,
            c_out: int,
            h_c: int,
            w_c: int,
            ks: int,
            *,
            res_slot: int | None = None,
        ) -> None:
            hw = h_c * w_c
            pad = 1 if ks == 3 else 0
            k_al = align_up_elems(c_in * ks * ks, BF16_ROW_ALIGN_ELEMS)
            for y0 in range(0, h_c, vae_strip_max_h):
                sh = min(vae_strip_max_h, h_c - y0)
                shw = sh * w_c
                suf = f"_y{y0}" if h_c > vae_strip_max_h else ""
                p_im = _p(_pack_u32_struct("<12I", c_in, h_c, w_c, ks, ks, pad, pad, y0, sh, k_al, 0, 0))
                dec.dispatch(
                    "qwen21_vae_im2col_strip_bf16",
                    (_div_ceil(k_al, 16), _div_ceil(shw, 16), 1),
                    (256, 1, 1),
                    ((0, a_scratch.id, in_slot), (1, a_scratch.id, vae_slot_im2col), (2, a_params.id, p_im)),
                    label=f"{prefix}.im2col{suf}",
                )
                p_gm = _p(_pack_u32_struct("<8I", shw, c_out, k_al, k_al, k_al, c_out, 0, 0))
                dec.dispatch(
                    "gemm_bf16_out_128x64",
                    (_div_ceil(c_out, 64), _div_ceil(shw, 128), 1),
                    (128, 1, 1),
                    ((0, a_scratch.id, vae_slot_im2col), (1, a_vae.id, vae_offs[f"{prefix}.weight"]), (2, a_scratch.id, vae_slot_nhwc), (3, a_params.id, p_gm)),
                    label=f"{prefix}.gemm{suf}",
                )
                p_bl = _p(_pack_u32_struct("<8I", hw, c_out, 1 if res_slot is not None else 0, y0 * w_c, shw, 0, 0, 0))
                dec.dispatch(
                    "qwen21_vae_nhwc_bias_to_nchw_bf16",
                    (_div_ceil(shw, 16), _div_ceil(c_out, 16), 1),
                    (256, 1, 1),
                    (
                        (0, a_scratch.id, vae_slot_nhwc),
                        (1, a_vae.id, vae_offs[f"{prefix}.bias"]),
                        (2, a_scratch.id, res_slot if res_slot is not None else vae_slot_a),
                        (3, a_scratch.id, out_slot),
                        (4, a_params.id, p_bl),
                    ),
                    label=f"{prefix}.bias_nchw{suf}",
                )

        def _vae_norm(prefix: str, in_slot: int, out_slot: int, ch: int, h_c: int, w_c: int, silu: bool = True) -> None:
            p_nm = _p(_pack_u32_struct("<5If2I", 1, ch, h_c, w_c, 1 if silu else 0, mcfg.vae.rms_eps, 0, 0))
            dec.dispatch(
                "vae_rmsnorm_silu_2d_bf16",
                (_div_ceil(h_c * w_c, 256), 1, 1),
                (256, 1, 1),
                ((0, a_scratch.id, in_slot), (1, a_vae.id, vae_offs[f"{prefix}.gamma"]), (2, a_scratch.id, out_slot), (3, a_params.id, p_nm)),
                label=f"{prefix}.rmsnorm",
            )

        def _vae_resblock(prefix: str, cur: int, in_d: int, out_d: int, h_c: int, w_c: int) -> int:
            alt = vae_slot_b if cur == vae_slot_a else vae_slot_a
            if in_d != out_d:
                _vae_conv(f"{prefix}.conv_shortcut", cur, vae_slot_res, in_d, out_d, h_c, w_c, 1)
                short_slot = vae_slot_res
                mid_slot = cur
            else:
                short_slot = cur
                mid_slot = vae_slot_res
            _vae_norm(f"{prefix}.norm1", cur, alt, in_d, h_c, w_c, silu=True)
            _vae_conv(f"{prefix}.conv1", alt, mid_slot, in_d, out_d, h_c, w_c, 3)
            _vae_norm(f"{prefix}.norm2", mid_slot, alt, out_d, h_c, w_c, silu=True)
            _vae_conv(f"{prefix}.conv2", alt, cur, out_d, out_d, h_c, w_c, 3, res_slot=short_slot)
            return cur

        _vae_conv("post_quant_conv", vae_slot_a, vae_slot_b, mcfg.vae.z_dim, mcfg.vae.z_dim, lat_h, lat_w, 1)
        _vae_conv("decoder.conv_in", vae_slot_b, vae_slot_a, mcfg.vae.z_dim, vdims[0], lat_h, lat_w, 3)

        hc, wc = lat_h, lat_w
        cur = _vae_resblock("decoder.mid_block.resnets.0", vae_slot_a, vdims[0], vdims[0], hc, wc)
        mid_c = vdims[0]
        mid_hw = hc * wc
        alt = vae_slot_b if cur == vae_slot_a else vae_slot_a
        _vae_norm("decoder.mid_block.attentions.0.norm", cur, alt, mid_c, hc, wc, silu=False)
        k_mid_al = align_up_elems(mid_c, BF16_ROW_ALIGN_ELEMS)
        p_mid_im = _p(_pack_u32_struct("<12I", mid_c, hc, wc, 1, 1, 0, 0, 0, hc, k_mid_al, 0, 0))
        dec.dispatch("qwen21_vae_im2col_strip_bf16", (_div_ceil(k_mid_al, 16), _div_ceil(mid_hw, 16), 1), (256, 1, 1), ((0, a_scratch.id, alt), (1, a_scratch.id, vae_slot_im2col), (2, a_params.id, p_mid_im)), label="mid.attn.im2col")
        p_mid_qkv = _p(_pack_u32_struct("<8I", mid_hw, 3 * mid_c, k_mid_al, k_mid_al, k_mid_al, 3 * mid_c, 0, 0))
        dec.dispatch("gemm_bf16_out_128x64", (_div_ceil(3 * mid_c, 64), _div_ceil(mid_hw, 128), 1), (128, 1, 1), ((0, a_scratch.id, vae_slot_im2col), (1, a_vae.id, vae_offs["decoder.mid_block.attentions.0.to_qkv.weight"]), (2, a_scratch.id, vae_slot_nhwc), (3, a_params.id, p_mid_qkv)), label="mid.attn.qkv")
        p_mid_sp = _p(_pack_u32_struct("<4I", mid_hw, mid_c, 0, 0))
        dec.dispatch(
            "qwen21_vae_mid_qkv_split_bf16",
            (_div_ceil(mid_hw * mid_c, 256), 1, 1),
            (256, 1, 1),
            (
                (0, a_scratch.id, vae_slot_nhwc),
                (1, a_vae.id, vae_offs["decoder.mid_block.attentions.0.to_qkv.bias"]),
                (2, a_scratch.id, vae_slot_q),
                (3, a_scratch.id, vae_slot_k),
                (4, a_scratch.id, vae_slot_vt),
                (5, a_params.id, p_mid_sp),
            ),
            label="mid.attn.split",
        )
        p_mid_qk = _p(_pack_u32_struct("<8I", mid_hw, mid_hw, mid_c, mid_c, mid_c, mid_hw, 0, 0))
        dec.dispatch("gemm_bf16_out_128x64", (_div_ceil(mid_hw, 64), _div_ceil(mid_hw, 128), 1), (128, 1, 1), ((0, a_scratch.id, vae_slot_q), (1, a_scratch.id, vae_slot_k), (2, a_scratch.id, vae_slot_im2col), (3, a_params.id, p_mid_qk)), label="mid.attn.qk")
        p_mid_sm = _p(_pack_u32_struct("<2IfI", mid_hw, mid_hw, 1.0 / math.sqrt(float(mid_c)), 0))
        dec.dispatch("qwen21_row_softmax_scale_bf16", (mid_hw, 1, 1), (256, 1, 1), ((0, a_scratch.id, vae_slot_im2col), (1, a_params.id, p_mid_sm)), label="mid.attn.softmax")
        p_mid_pv = _p(_pack_u32_struct("<8I", mid_hw, mid_c, mid_hw, mid_hw, mid_hw, mid_c, 0, 0))
        dec.dispatch("gemm_bf16_out_128x64", (_div_ceil(mid_c, 64), _div_ceil(mid_hw, 128), 1), (128, 1, 1), ((0, a_scratch.id, vae_slot_im2col), (1, a_scratch.id, vae_slot_vt), (2, a_scratch.id, vae_slot_nhwc), (3, a_params.id, p_mid_pv)), label="mid.attn.pv")
        p_mid_to_nchw = _p(_pack_u32_struct("<8I", mid_hw, mid_c, 0, 0, mid_hw, 0, 0, 0))
        dec.dispatch(
            "qwen21_vae_nhwc_bias_to_nchw_bf16",
            (_div_ceil(mid_hw, 16), _div_ceil(mid_c, 16), 1),
            (256, 1, 1),
            ((0, a_scratch.id, vae_slot_nhwc), (1, a_params.id, zero_bias_off), (2, a_scratch.id, cur), (3, a_scratch.id, alt), (4, a_params.id, p_mid_to_nchw)),
            label="mid.attn.to_nchw",
        )
        _vae_conv("decoder.mid_block.attentions.0.proj", alt, cur, mid_c, mid_c, hc, wc, 1, res_slot=cur)
        cur = _vae_resblock("decoder.mid_block.resnets.1", cur, vdims[0], vdims[0], hc, wc)

        for i, (in_d, out_d) in enumerate(zip(vdims[:-1], vdims[1:])):
            up_flag = i != len(mcfg.vae.dim_mult) - 1
            if up_flag and mcfg.vae.is_residual:
                dec.buffer_copy(a_scratch.id, cur, a_scratch.id, vae_slot_skip, in_d * hc * wc * 2, label=f"vae.up{i}.save_skip")
            c_in_r = in_d
            for r in range(mcfg.vae.num_res_blocks + 1):
                cur = _vae_resblock(f"decoder.up_blocks.{i}.resnets.{r}", cur, c_in_r, out_d, hc, wc)
                c_in_r = out_d
            if up_flag:
                alt = vae_slot_b if cur == vae_slot_a else vae_slot_a
                p_up = _p(_pack_u32_struct("<4I", 1, out_d, hc, wc))
                dec.dispatch("vae_upsample2x_2d_bf16", (_div_ceil(out_d * hc * wc, 256), 1, 1), (256, 1, 1), ((0, a_scratch.id, cur), (1, a_scratch.id, alt), (2, a_params.id, p_up)), label=f"vae.up{i}.up2x")
                h_prev, w_prev = hc, wc
                hc *= 2
                wc *= 2
                _vae_conv(f"decoder.up_blocks.{i}.upsampler.resample.1", alt, cur, out_d, out_d, hc, wc, 3)
                if mcfg.vae.is_residual:
                    ft = 2 if mcfg.vae.temperal_upsample[i] else 1
                    p_dup = _p(_pack_u32_struct("<8I", 1, in_d, out_d, h_prev, w_prev, ft, 1, 0))
                    dec.dispatch("vae_dup_up2x_2d_bf16", (_div_ceil(out_d * hc * wc, 256), 1, 1), (256, 1, 1), ((0, a_scratch.id, vae_slot_skip), (1, a_scratch.id, cur), (2, a_params.id, p_dup)), label=f"vae.up{i}.dup_add")

        alt = vae_slot_b if cur == vae_slot_a else vae_slot_a
        _vae_norm("decoder.norm_out", cur, alt, vdims[-1], hc, wc, silu=True)
        _vae_conv("decoder.conv_out", alt, cur, vdims[-1], mcfg.vae.out_channels, hc, wc, 3)
        p_pk = _p(_pack_u32_struct("<4I2f2I", 1, mcfg.vae.out_channels, hc, wc, 127.5, 127.5, 0, 0))
        dec.dispatch("vae_rgb8_pack_clamped_u8", (_div_ceil(hc * wc, 256), 1, 1), (256, 1, 1), ((0, a_scratch.id, cur), (1, a_media_out.id, 0), (2, a_params.id, p_pk)), label="vae.pack_rgba8")

        enc_prog = enc_smelt.finalize()
        den_prog = den_smelt.finalize()
        dec_prog = dec_smelt.finalize()
        catalog.add_program(enc_prog)
        catalog.add_program(den_prog)
        catalog.add_program(dec_prog)
        bundle_programs.extend(
            (
                {"name": enc_prog.name, "ops": enc.ops},
                {"name": den_prog.name, "ops": den.ops},
                {"name": dec_prog.name, "ops": dec.ops},
            )
        )
        bucket_specs.append(
            MediaBucketSpec(
                bucket_index=b_idx,
                label=b_label,
                width=w_px,
                height=h_px,
                frames=1,
                visual_output_bytes=vis_bytes,
                required_state_row_bytes=state_layout.row_bytes,
            )
        )
        ops_summary[b_label] = {
            "encode_ops": len(enc.ops),
            "denoise_ops": len(den.ops),
            "decode_ops": len(dec.ops),
        }

    # Finalize static params arena & pad to reserved PersistentWeights allocation
    params_bytes = ar_params.finalize()
    if len(params_bytes) > a_params.nbytes:
        raise RuntimeError(
            f"Static params arena ({len(params_bytes)} B) exceeded reserved {a_params.nbytes} B"
        )
    params_bytes = params_bytes + bytes(a_params.nbytes - len(params_bytes))

    # ------------------------------------------------------------------
    # 5. Finalize SerializedProgramBundle & ServingContractSpec
    # ------------------------------------------------------------------
    program_bundle = {
        "version": 1,
        "pipelines": [
            {
                "fn_name": src["name"],
                "archive_label": src["label"],
                "req_threads_x": src["req_threads_x"],
                "support_icb": False,
            }
            for src in kernel_sources
        ],
        "programs": bundle_programs,
    }

    diffusion_contract = DiffusionDeliveryContract(
        modality=MediaModality.IMAGE,
        iterations=IterationBounds(min_steps=num_steps, default_steps=num_steps, max_steps=num_steps),
        pixel_format=MediaPixelFormat.RGBA8,
        audio_format=AudioPcmFormat.UNSPECIFIED,
        default_bucket_index=0,
        buckets=tuple(bucket_specs),
        max_batch_outputs=1,
        supports_edits=enable_edit,
        supports_mask=False,
        supports_negative_prompt=False,
        max_reference_media=1 if enable_edit else 0,
        max_reference_media_bytes=(64 * 1024 * 1024) if enable_edit else 0,
        requires_text_encoder=True,
        supported_output_formats=("png", "webp", "jpeg"),
        default_output_format="png",
    )

    vision_cap = (
        VisionCapacity(
            max_images_per_request=1,
            patches_per_feature=vcfg.spatial_merge_size * vcfg.spatial_merge_size,
            patch_capacities=(max_patches,),
            patch_size=vcfg.patch_size,
            image_token_id=QWEN21_IMAGE_PAD_TOKEN_ID,
            image_newline_token_id=0,
            image_end_token_id=0,
        )
        if enable_edit
        else VisionCapacity()
    )
    frontend_contract = (
        FrontendContract(
            image_preprocessor=ImagePreprocessorKind.PATCH_MERGE,
            image_layout=ImageLayoutKind.MERGED_SPATIAL_2X2,
        )
        if enable_edit
        else FrontendContract()
    )

    raw_hw = getattr(device, "hardware_identity", "apple10")
    hw_id = raw_hw if raw_hw in ("apple10", "apple10-metal4") or raw_hw.startswith("apple10:") else "apple10"
    b0_label = bucket_specs[0].label if len(bucket_specs) == 1 else f"multi{len(bucket_specs)}"
    edit_tag = "-edit" if enable_edit else ""
    contract = ServingContractSpec(
        model_id="Qwen/Qwen-Image-2.1-Turbo",
        identity=f"qwen_image_21_turbo-{arm}-{text_arm}-{b0_label}{edit_tag}-c4",
        vocab=VocabContract(
            vocabulary=mcfg.vocab_size,
            input_vocabulary=mcfg.vocab_size,
            eos_token_ids=QWEN3_VL_8B_EOS_TOKENS if checkpoint_dir is not None else (0,),
        ),
        sampling_defaults=None,  # type: ignore[arg-type]
        vision=vision_cap,
        vision_feature_slots=1 if enable_edit else 0,
        vision_features_per_request=max_vis_toks if enable_edit else 0,
        frontend=frontend_contract,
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
            regions=tuple(StateRegion(r.name, r.offset_bytes, r.aligned_size_bytes) for r in state_layout.regions),
        ),
        max_active=1,
        max_sequence_tokens=s_prefix,
        prefill_chunk_size=s_prefix,
        page_tokens=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("export", "--recipe", "qwen_image_21_turbo", "--arm", arm),
            recipe_name="qwen_image_21_turbo",
            arm_name=arm,
            model_id="Qwen/Qwen-Image-2.1-Turbo",
            hardware_identity=hw_id,
        ),
        model_contract_version=4,
        core_parameters=(),
        diffusion=diffusion_contract,
    )

    weight_payloads = {
        "weights.text_embed": te_embed_bytes,
        "weights.text_layers_a": te_a_bytes,
        "weights.text_layers_b": te_b_bytes,
        "weights.dit_globals": dit_g_bytes,
        "weights.dit_blocks": dit_b_bytes,
        "weights.vae_decoder": vae_bytes,
        "weights.static_params": params_bytes,
    }
    if enable_edit:
        weight_payloads["weights.vision_vit"] = vit_bytes
        weight_payloads["weights.vae_encoder"] = vae_enc_bytes

    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads=weight_payloads,
        inspection_summary={
            "recipe": "qwen_image_21_turbo",
            "arm": arm,
            "text_arm": "w8a8_two_rot" if use_te_w8a8 else "bf16",
            "fused_dit_pre_quant": can_fuse_adaln and can_fuse_swiglu,
            "supports_edits": enable_edit,
            "max_vision_patches": max_patches,
            "buckets": [b.label for b in bucket_specs],
            "outlier_promoted_sites": list(dit_plan.outlier_promoted_sites),
            "ops_by_bucket": ops_summary,
            "total_weight_bytes": sum(len(v) for v in weight_payloads.values()),
            "peak_scratch_bytes": peak_scratch,
        },
        kernel_sources=kernel_sources,
        program_bundle=program_bundle,
        frontend_assets=frontend_assets,
        signing_key_hex=signing_key_hex,
        publisher_id=publisher_id,
    )


__all__ = [
    "ArenaBuilder",
    "ExecutableIngotBuildConfig",
    "QWEN21_GLUE_MSL",
    "QWEN21_PREFIX_TOKEN_IDS",
    "QWEN21_SUFFIX_TOKEN_IDS",
    "QWEN21_SYS_DROP_IDX",
    "build_minimal_byte_tokenizer_json",
    "build_qwen21_executable_artifacts",
    "collect_qwen21_kernel_sources",
    "precompute_qwen21_turbo_modulations",
]
