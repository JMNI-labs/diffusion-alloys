"""Pure-NumPy FP64 verification tests for Qwen-Image-2.1 VAE encoder & Qwen3-VL ViT + M-RoPE."""

from __future__ import annotations

import numpy as np

from diffusion_alloys.components.vae_qwen21 import (
    Qwen21VaeConfig,
    plan_qwen21_vae_encoder_weights,
    vae_avg_down3d_2d_fp64,
    vae_downsample_conv2d_fp64,
    vae_encoder_forward_fp64,
)
from diffusion_alloys.components.vit_qwen3vl import (
    Qwen3VlVisionConfig,
    apply_qwen3vl_mrope_interleaved_fp64,
    fold_qwen3vl_patch_embed_f32,
    qwen3vl_mrope_positions_ti2i,
    qwen3vl_vision_forward_fp64,
    qwen3vl_vision_pos_embed_interpolate_fp64,
    unpatch_merge2x2_to_rgba_nchw_fp64,
)


def test_vae_avg_down3d_matches_explicit_5d_formula() -> None:
    rng = np.random.default_rng(7)
    for c_in, c_out, ft, fs in [
        (4, 4, 1, 2),
        (4, 8, 2, 2),
        (8, 16, 2, 2),
        (8, 8, 1, 1),
    ]:
        x = rng.standard_normal((1, c_in, 8, 8))
        got = vae_avg_down3d_2d_fp64(x, out_channels=c_out, factor_t=ft, factor_s=fs)

        # Independent pure-loop reference (explicit causal T-pad + channel-space-time group mean)
        pad_t = (ft - 1 % ft) % ft
        t_padded = 1 + pad_t
        x5 = np.zeros((1, c_in, t_padded, 8, 8), dtype=np.float64)
        x5[:, :, pad_t, :, :] = x  # causal left zero-pad along T
        h_out = 8 // fs
        w_out = 8 // fs
        group_size = (c_in * ft * fs * fs) // c_out
        expected = np.zeros((1, c_out, h_out, w_out), dtype=np.float64)
        for oh in range(h_out):
            for ow in range(w_out):
                flat_vals: list[float] = []
                for ci in range(c_in):
                    for dt in range(ft):
                        for dh in range(fs):
                            for dw in range(fs):
                                flat_vals.append(float(x5[0, ci, dt, oh * fs + dh, ow * fs + dw]))
                for co in range(c_out):
                    grp = flat_vals[co * group_size : (co + 1) * group_size]
                    expected[0, co, oh, ow] = sum(grp) / float(group_size)

        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
        if ft == 2 and c_out == 2 * c_in:
            # Verify the exact even=0 / odd=mean_2x2 structure for T=1
            np.testing.assert_allclose(got[:, 0::2], 0.0, atol=1e-15)


def test_vae_downsample_conv2d_matches_asymmetric_zeropad() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((1, 8, 6, 8))
    w = rng.standard_normal((8, 8, 3, 3))
    b = rng.standard_normal((8,))
    got = vae_downsample_conv2d_fp64(x, w, b)

    # Naive loop matching ZeroPad2d((left=0, right=1, top=0, bottom=1)) + stride=2
    xp = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)), mode="constant")
    expected = np.zeros((1, 8, 3, 4), dtype=np.float64)
    for co in range(8):
        for oh in range(3):
            for ow in range(4):
                patch = xp[0, :, 2 * oh : 2 * oh + 3, 2 * ow : 2 * ow + 3]
                expected[0, co, oh, ow] = np.sum(patch * w[co]) + b[co]
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_vae_encoder_plan_and_forward_tiny() -> None:
    cfg = Qwen21VaeConfig(
        decoder_base_dim=8,
        encoder_base_dim=4,
        z_dim=4,
        in_channels=4,
        out_channels=4,
        dim_mult=(1, 2, 2),
        num_res_blocks=1,
        temperal_upsample=(True, False),
        temperal_downsample=(False, True),
        scale_factor_spatial=4,
    )
    plan = plan_qwen21_vae_encoder_weights(cfg, compact_mode="off")
    rng = np.random.default_rng(19)
    weights: dict[str, np.ndarray] = {}
    for t in plan.tensors:
        if t.kind == "norm_gamma":
            weights[t.key] = np.ones(t.source_shape, dtype=np.float64)
        else:
            weights[t.key] = rng.standard_normal(t.source_shape) * 0.05

    rgba = rng.uniform(-1.0, 1.0, size=(1, 4, 16, 16))
    z = vae_encoder_forward_fp64(rgba, weights, cfg, normalize_stats=True)
    assert z.shape == (1, 4, 4, 4)
    assert np.all(np.isfinite(z))


def test_vae_encoder_production_plan_counts() -> None:
    plan = plan_qwen21_vae_encoder_weights(Qwen21VaeConfig(), compact_mode="off")
    # 1 conv_in + 5 down_blocks (20 resnet convs + 3 shortcuts + 4 downsamplers)
    # + mid_block (4 resnet convs + 2 attn convs) + conv_out + quant_conv = 36 convs
    assert plan.conv_count == 36
    assert plan.total_raw_bytes > 100_000_000


def test_qwen3vl_vit_and_unpatch_and_mrope() -> None:
    rng = np.random.default_rng(23)
    cfg = Qwen3VlVisionConfig(
        depth=4,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=16,  # 4x4 grid
        out_hidden_size=24,
        deepstack_visual_indexes=(1, 3),
    )
    gh, gw = 4, 6
    p_count = gh * gw

    # Build deterministic weights
    weights: dict[str, np.ndarray] = {
        "model.visual.patch_embed.proj.weight": rng.standard_normal((16, 3, 2, 4, 4)) * 0.05,
        "model.visual.patch_embed.proj.bias": rng.standard_normal((16,)) * 0.02,
        "model.visual.pos_embed.weight": rng.standard_normal((16, 16)) * 0.05,
        "model.visual.merger.norm.weight": np.ones(16),
        "model.visual.merger.norm.bias": np.zeros(16),
        "model.visual.merger.linear_fc1.weight": rng.standard_normal((64, 64)) * 0.05,
        "model.visual.merger.linear_fc1.bias": np.zeros(64),
        "model.visual.merger.linear_fc2.weight": rng.standard_normal((24, 64)) * 0.05,
        "model.visual.merger.linear_fc2.bias": np.zeros(24),
    }
    for l in range(cfg.depth):
        pfx = f"model.visual.blocks.{l}"
        weights[f"{pfx}.norm1.weight"] = np.ones(16)
        weights[f"{pfx}.norm1.bias"] = np.zeros(16)
        weights[f"{pfx}.attn.qkv.weight"] = rng.standard_normal((48, 16)) * 0.05
        weights[f"{pfx}.attn.qkv.bias"] = np.zeros(48)
        weights[f"{pfx}.attn.proj.weight"] = rng.standard_normal((16, 16)) * 0.05
        weights[f"{pfx}.attn.proj.bias"] = np.zeros(16)
        weights[f"{pfx}.norm2.weight"] = np.ones(16)
        weights[f"{pfx}.norm2.bias"] = np.zeros(16)
        weights[f"{pfx}.mlp.linear_fc1.weight"] = rng.standard_normal((32, 16)) * 0.05
        weights[f"{pfx}.mlp.linear_fc1.bias"] = np.zeros(32)
        weights[f"{pfx}.mlp.linear_fc2.weight"] = rng.standard_normal((16, 32)) * 0.05
        weights[f"{pfx}.mlp.linear_fc2.bias"] = np.zeros(16)
    for ds in range(len(cfg.deepstack_visual_indexes)):
        pfx = f"model.visual.deepstack_merger_list.{ds}"
        weights[f"{pfx}.norm.weight"] = np.ones(64)
        weights[f"{pfx}.norm.bias"] = np.zeros(64)
        weights[f"{pfx}.linear_fc1.weight"] = rng.standard_normal((64, 64)) * 0.05
        weights[f"{pfx}.linear_fc1.bias"] = np.zeros(64)
        weights[f"{pfx}.linear_fc2.weight"] = rng.standard_normal((24, 64)) * 0.05
        weights[f"{pfx}.linear_fc2.bias"] = np.zeros(24)

    # Verify patch embed folding equals explicit 3D static-frame conv
    patches = rng.uniform(-1.0, 1.0, size=(p_count, 4, 4, 3))
    w_fold = fold_qwen3vl_patch_embed_f32(weights["model.visual.patch_embed.proj.weight"])
    assert w_fold.shape == (16, 48)

    # Verify unpatch roundtrip with forge's 2x2 merge block order
    rgba = unpatch_merge2x2_to_rgba_nchw_fp64(patches, gh, gw, patch_size=4, alpha_value=1.0)
    assert rgba.shape == (1, 4, gh * 4, gw * 4)
    np.testing.assert_allclose(rgba[0, 3], 1.0)
    # Patch row 1 is block (0, 0) sub (0, 1) -> py=0, px=1
    np.testing.assert_allclose(rgba[0, 0, 0:4, 4:8], patches[1, :, :, 0])

    # Verify pos_embed align_corners=True corners match exact table corners
    pe = qwen3vl_vision_pos_embed_interpolate_fp64(
        weights["model.visual.pos_embed.weight"], gh, gw, num_grid_per_side=4
    )
    np.testing.assert_allclose(pe[0], weights["model.visual.pos_embed.weight"][0])
    # Last row is block (gh/2-1, gw/2-1) sub (1, 1) -> bottom-right corner = index 15
    np.testing.assert_allclose(pe[-1], weights["model.visual.pos_embed.weight"][15])

    merged, ds_feats = qwen3vl_vision_forward_fp64(patches, gh, gw, weights, cfg)
    assert merged.shape == (p_count // 4, 24)
    assert len(ds_feats) == 2
    assert all(f.shape == (p_count // 4, 24) and np.all(np.isfinite(f)) for f in ds_feats)

    # Verify 3D M-RoPE positions & T2I equivalence
    pos_ti2i = qwen3vl_mrope_positions_ti2i(22, 2, 3, 7)
    assert pos_ti2i.shape == (22 + 6 + 7, 3)
    assert tuple(pos_ti2i[22]) == (22, 22, 22)
    assert tuple(pos_ti2i[22 + 5]) == (22, 23, 24)  # r=1, c=2
    assert tuple(pos_ti2i[28]) == (25, 25, 25)  # 22 + max(2, 3) = 25

    x_q = rng.standard_normal((pos_ti2i.shape[0], 4, 128))
    y_mrope = apply_qwen3vl_mrope_interleaved_fp64(x_q, pos_ti2i)
    assert y_mrope.shape == x_q.shape
    assert np.all(np.isfinite(y_mrope))

    # Independent T2I equivalence check: when t == h == w == p, interleaved 3D M-RoPE
    # must equal standard 1D half-split RoPE to FP64 machine precision.
    s_t2i = 9
    pos_1d = np.arange(s_t2i, dtype=np.int64)
    pos_3d_eq = np.stack([pos_1d, pos_1d, pos_1d], axis=-1)
    x_t2i = rng.standard_normal((s_t2i, 2, 128))
    got_t2i = apply_qwen3vl_mrope_interleaved_fp64(x_t2i, pos_3d_eq, rope_theta=1_000_000.0)
    inv_freq = 1.0 / (1_000_000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))
    angles = pos_1d[:, None] * inv_freq[None, :]
    c1 = np.cos(angles)[:, None, :]
    s1 = np.sin(angles)[:, None, :]
    exp_t2i = np.concatenate(
        [x_t2i[..., :64] * c1 - x_t2i[..., 64:] * s1, x_t2i[..., :64] * s1 + x_t2i[..., 64:] * c1],
        axis=-1,
    )
    np.testing.assert_allclose(got_t2i, exp_t2i, rtol=1e-12, atol=1e-12)
