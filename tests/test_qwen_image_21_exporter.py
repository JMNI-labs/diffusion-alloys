"""Tests for Qwen-Image-2.1(-Turbo) RGBA VAE reference, safetensors packer, and Contract-v4 exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from diffusion_alloys.components.compact import CODEC_BF16_EXP_PAIR_HUFF_V2, CODEC_RAW
from diffusion_alloys.components.safetensors_io import (
    CheckpointTensorStore,
    SafetensorsReader,
    bf16_bytes_to_f32,
    f32_to_bf16_bytes,
    write_simple_safetensors,
)
from diffusion_alloys.components.vae_qwen21 import (
    QWEN21_VAE_LATENTS_MEAN,
    QWEN21_VAE_LATENTS_STD,
    Qwen21VaeConfig,
    pack_conv2d_weight_for_im2col_bf16,
    plan_qwen21_vae_decoder_weights,
    vae_decoder_forward_fp64,
    vae_dup_up2x_2d_fp64,
    vae_im2col_conv2d_fp64,
    vae_rmsnorm_2d_fp64,
)
from diffusion_alloys.recipes.qwen_image_21_exporter import (
    Qwen21ModelConfig,
    pack_qwen21_checkpoint_weights,
)


def _has_smelt() -> bool:
    try:
        import smelt  # noqa: F401
        return True
    except ModuleNotFoundError:
        return False


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Safetensors I/O & BF16 RNE conversion
# ---------------------------------------------------------------------------


def test_safetensors_io_bf16_roundtrip_and_sharded_store(tmp_path: Path) -> None:
    rng = np.random.default_rng(12345)
    w0 = rng.standard_normal((16, 32)).astype(np.float32)
    w1 = rng.standard_normal((8,)).astype(np.float32)

    shard0 = tmp_path / "model-00001-of-00002.safetensors"
    shard1 = tmp_path / "model-00002-of-00002.safetensors"
    write_simple_safetensors(
        shard0,
        {"layer0.weight": ("BF16", w0.shape, f32_to_bf16_bytes(w0))},
        metadata={"format": "pt"},
    )
    write_simple_safetensors(
        shard1,
        {"layer0.bias": ("F32", w1.shape, w1.astype("<f4").tobytes())},
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layer0.weight": shard0.name,
                    "layer0.bias": shard1.name,
                }
            }
        ),
        encoding="utf-8",
    )

    reader = SafetensorsReader(shard0)
    assert reader.keys() == ("layer0.weight",)
    assert reader.metadata == {"format": "pt"}
    w0_rt = reader.read_f32("layer0.weight")
    assert w0_rt.shape == w0.shape
    assert np.max(np.abs(w0_rt - w0)) < 0.02  # BF16 7-bit mantissa precision

    store = CheckpointTensorStore(tmp_path)
    assert set(store.keys()) == {"layer0.weight", "layer0.bias"}
    assert np.allclose(store.read_f32("layer0.bias"), w1, atol=0.0)


def test_safetensors_store_rejects_shard_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "secret.safetensors"
    write_simple_safetensors(
        outside,
        {"x": ("F32", (2,), np.zeros(2, dtype="<f4").tobytes())},
    )
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "../secret.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        CheckpointTensorStore(ckpt_dir)


# ---------------------------------------------------------------------------
# 2. AutoencoderKLQwenImage21 (64ch 16x RGBA VAE) FP64 reference & packer
# ---------------------------------------------------------------------------


def test_qwen21_vae_production_plan_and_dup_up2x_exactness() -> None:
    cfg = Qwen21VaeConfig()
    assert cfg.decoder_dims == (1152, 1152, 1152, 576, 288, 144)
    assert len(QWEN21_VAE_LATENTS_MEAN) == 64
    assert len(QWEN21_VAE_LATENTS_STD) == 64

    plan = plan_qwen21_vae_decoder_weights(cfg, compact_mode="auto")
    # post_quant_conv + conv_in + mid(2*2 + 2 attn) + 5 up_blocks(3*2 res + 3 shortcuts + 4 upsamplers) + conv_out
    assert plan.conv_count == 1 + 1 + 6 + (5 * 6 + 3 + 4) + 1
    conv_tensors = [t for t in plan.tensors if t.kind == "conv2d"]
    assert len(conv_tensors) == plan.conv_count
    assert all(t.codec == CODEC_BF16_EXP_PAIR_HUFF_V2 for t in conv_tensors)
    assert all(t.packed_shape[1] % 64 == 0 for t in conv_tensors)  # 128-byte aligned BF16 rows
    assert all(t.codec == CODEC_RAW for t in plan.tensors if t.kind != "conv2d")

    # Verify DupUp3D exact single-frame (T=1, first_chunk=True) index mapping against PyTorch view/permute
    rng = np.random.default_rng(77)
    for c_in, c_out, factor_t in ((16, 16, 2), (16, 8, 2), (8, 4, 1)):
        x = rng.standard_normal((1, c_in, 3, 4))
        got = vae_dup_up2x_2d_fp64(x, out_channels=c_out, factor_t=factor_t)
        # Explicit PyTorch QwenImage21DupUp3D reference:
        repeats = (c_out * factor_t * 4) // c_in
        ref = np.repeat(x[:, :, np.newaxis, :, :], repeats, axis=1)
        ref = ref.reshape(1, c_out, factor_t, 2, 2, 1, 3, 4)
        ref = np.transpose(ref, (0, 1, 5, 2, 6, 3, 7, 4)).reshape(1, c_out, factor_t, 6, 8)
        ref = ref[:, :, factor_t - 1, :, :]
        assert np.array_equal(got, ref)


def test_qwen21_vae_tiny_16x_rgba_end_to_end_decode_and_conv_packer() -> None:
    rng = np.random.default_rng(202704)
    tiny_cfg = Qwen21VaeConfig(
        decoder_base_dim=4,
        z_dim=8,
        out_channels=4,
        dim_mult=(1, 2, 4, 8, 8),
        num_res_blocks=1,
        temperal_upsample=(True, True, True, False),
        is_residual=True,
        scale_factor_spatial=16,
    )
    plan = plan_qwen21_vae_decoder_weights(tiny_cfg, compact_mode="auto")

    weights: dict[str, np.ndarray] = {}
    for t in plan.tensors:
        if t.kind == "norm_gamma":
            weights[t.key] = np.ones(t.source_shape, dtype=np.float64)
        elif t.kind == "bias":
            weights[t.key] = rng.standard_normal(t.source_shape) * 0.02
        else:
            weights[t.key] = rng.standard_normal(t.source_shape) * 0.05

    # Verify im2col BF16 packer layout matches im2col GEMM mathematically
    w_sample = weights["decoder.conv_in.weight"]
    packed_bytes = pack_conv2d_weight_for_im2col_bf16(w_sample)
    c_out, c_in, kh, kw = w_sample.shape
    k_aligned = ((c_in * kh * kw + 63) // 64) * 64
    unpacked = bf16_bytes_to_f32(packed_bytes, (c_out, k_aligned))
    assert unpacked.shape == (c_out, k_aligned)
    assert np.all(unpacked[:, c_in * kh * kw :] == 0.0)
    assert np.max(np.abs(unpacked[:, : c_in * kh * kw] - w_sample.reshape(c_out, -1))) < 5e-3

    # Verify RMSNorm + SiLU exact L2 normalization
    x_norm_test = rng.standard_normal((1, 8, 4, 4))
    y_norm = vae_rmsnorm_2d_fp64(x_norm_test, np.ones(8), apply_silu=False)
    l2_per_pixel = np.sqrt(np.mean(y_norm**2, axis=1))
    assert np.allclose(l2_per_pixel, 1.0, atol=1e-12)

    # Full 16x spatial decode: [1, 8, 2, 2] -> [1, 4, 32, 32] RGBA8!
    latents = rng.standard_normal((1, 8, 2, 2))
    decoded_f64, rgba8 = vae_decoder_forward_fp64(
        latents,
        weights,
        tiny_cfg,
        unpack_stats=True,
    )
    assert decoded_f64.shape == (1, 4, 32, 32)
    assert float(np.min(decoded_f64)) >= -1.0 and float(np.max(decoded_f64)) <= 1.0
    assert rgba8.shape == (1, 32, 32, 4)
    assert rgba8.dtype == np.uint8

    # Direct conv check on 1x1 post_quant_conv
    conv1x1 = vae_im2col_conv2d_fp64(
        latents, weights["post_quant_conv.weight"], weights["post_quant_conv.bias"], pad=0
    )
    assert conv1x1.shape == (1, 8, 2, 2)


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Checkpoint Packer (QKV/GateUp fusion + auto outlier BF16)
# ---------------------------------------------------------------------------


def test_pack_qwen21_checkpoint_weights_fuses_and_promotes_outliers(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    # Minimal 2-layer DiT with real Qwen21 tensor keys (K=128 multiple)
    dit_dir = tmp_path / "transformer"
    dit_dir.mkdir(parents=True)

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def _add_bf16(name: str, shape: tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        tensors[name] = ("BF16", shape, f32_to_bf16_bytes(arr))

    # Global 9 sensitive tensors (scaled to tiny K=128 for fast unit test, using exact real keys)
    _add_bf16("img_in.weight", (128, 64))
    _add_bf16("txt_in.text_norm.weight", (128,))
    _add_bf16("txt_in.in_layer.weight", (128, 128))
    _add_bf16("txt_in.out_layer.weight", (128, 128))
    _add_bf16("time_text_embed.timestep_embedder.linear_1.weight", (128, 256))
    _add_bf16("time_text_embed.timestep_embedder.linear_2.weight", (128, 128))
    _add_bf16("modulation.1.weight", (512, 128))
    _add_bf16("norm_out.linear.weight", (128, 128))
    _add_bf16("proj_out.weight", (64, 128))

    for b in range(2):
        p = f"transformer_blocks.{b}"
        _add_bf16(f"{p}.attn.norm_q.weight", (128,))
        _add_bf16(f"{p}.attn.norm_k.weight", (128,))
        _add_bf16(f"{p}.attn.to_q.weight", (128, 128))
        _add_bf16(f"{p}.attn.to_k.weight", (128, 128))
        _add_bf16(f"{p}.attn.to_v.weight", (128, 128))
        _add_bf16(f"{p}.attn.to_out.0.weight", (128, 128))
        _add_bf16(f"{p}.img_mlp.gate_layer.weight", (256, 128))
        _add_bf16(f"{p}.img_mlp.proj.weight", (256, 128))
        _add_bf16(f"{p}.img_mlp.out.weight", (128, 256))

    write_simple_safetensors(dit_dir / "diffusion_pytorch_model.safetensors", tensors)

    normal_rms = np.ones(256, dtype=np.float64)
    spike_rms = np.ones(256, dtype=np.float64)
    spike_rms[7] = 350.0  # > 100x threshold triggers automatic lossless BF16 promotion!

    cfg = Qwen21ModelConfig(dit_num_layers=2)
    payloads, summary = pack_qwen21_checkpoint_weights(
        tmp_path,
        arm_name="w8a8_rot",
        compact_mode="auto",
        act_rms_by_site={"b0.down": normal_rms, "b1.down": spike_rms},
        config=cfg,
    )

    assert summary["outlier_promoted_sites"] == ["b1.down"]
    # b0.down is quantized rotated INT8 with row_scale & inv_smooth
    assert "dit.transformer_blocks.0.img_mlp.out.weight.i8" in payloads
    assert "dit.transformer_blocks.0.img_mlp.out.weight.row_scale" in payloads
    assert "dit.transformer_blocks.0.img_mlp.out.weight.inv_smooth" in payloads
    # b1.down was automatically promoted to lossless BF16!
    assert "dit.transformer_blocks.1.img_mlp.out.weight" in payloads
    assert "dit.transformer_blocks.1.img_mlp.out.weight.i8" not in payloads
    # QKV and GateUp fused cleanly
    assert len(payloads["dit.transformer_blocks.0.attn.qkv.weight.i8"]) == 3 * 128 * 128
    assert len(payloads["dit.transformer_blocks.0.img_mlp.gate_up.weight.i8"]) == 2 * 256 * 128
    # Static RoPE & Turbo sigma tables included
    assert len(payloads["dit.inv_freq_f32"]) == 64 * 4
    assert len(payloads["dit.turbo_sigmas_f32"]) == 9 * 4


def test_pack_qwen21_checkpoint_weights_rejects_missing_required_vae_tensor(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dit_dir = tmp_path / "transformer"
    vae_dir = tmp_path / "vae"
    dit_dir.mkdir(parents=True)
    vae_dir.mkdir(parents=True)

    dit_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name, shape in (
        ("img_in.weight", (128, 64)),
        ("txt_in.text_norm.weight", (128,)),
        ("txt_in.in_layer.weight", (128, 128)),
        ("txt_in.out_layer.weight", (128, 128)),
        ("time_text_embed.timestep_embedder.linear_1.weight", (128, 256)),
        ("time_text_embed.timestep_embedder.linear_2.weight", (128, 128)),
        ("modulation.1.weight", (512, 128)),
        ("norm_out.linear.weight", (128, 128)),
        ("proj_out.weight", (64, 128)),
    ):
        dit_tensors[name] = ("BF16", shape, f32_to_bf16_bytes(rng.standard_normal(shape).astype(np.float32)))
    write_simple_safetensors(dit_dir / "diffusion_pytorch_model.safetensors", dit_tensors)

    # Write a VAE file missing required conv/norm weights
    write_simple_safetensors(
        vae_dir / "diffusion_pytorch_model.safetensors",
        {"post_quant_conv.bias": ("F32", (8,), np.zeros(8, dtype="<f4").tobytes())},
    )
    tiny_vae = Qwen21VaeConfig(
        decoder_base_dim=4,
        z_dim=8,
        out_channels=4,
        dim_mult=(1, 2),
        num_res_blocks=1,
        temperal_upsample=(False,),
        scale_factor_spatial=2,
    )
    cfg = Qwen21ModelConfig(dit_num_layers=0, vae=tiny_vae)
    with pytest.raises(KeyError, match="Missing required VAE checkpoint tensor"):
        pack_qwen21_checkpoint_weights(tmp_path, arm_name="bf16", config=cfg)


# ---------------------------------------------------------------------------
# 4. Full Contract-v4 smelt 9-Stage Exporter & CLI Integration
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_smelt(), reason="superalloy smelt package not on PYTHONPATH")
@pytest.mark.parametrize("arm_name", ["w8a8_rot", "w8a8_two_rot", "w8a8_g128", "bf16"])
def test_qwen21_turbo_smelt_9stage_export_directory_and_packed(
    tmp_path: Path, arm_name: str
) -> None:
    from smelt.preparation.diffusion import MediaModality, MediaPixelFormat
    from smelt.preparation.contract import decode_diffusion_contract_pb, _pb_iter_fields
    from smelt.preparation.runtime_core import IngotOutputFormat, RuntimeCoreExporter
    from diffusion_alloys.recipes.qwen_image_21 import build_prepared_artifacts

    spike_rms = np.ones(12288, dtype=np.float64)
    spike_rms[42] = 351.95
    act_rms = {"b5.down": spike_rms, "b6.down": spike_rms}

    exporter = RuntimeCoreExporter()
    dir_out = tmp_path / f"qwen21_turbo_{arm_name}_dir"
    res = exporter.export(
        recipe_name="qwen_image_21_turbo",
        arm_name=arm_name,
        build_fn=lambda _loader, dev: build_prepared_artifacts(
            arm_name=arm_name,
            device=dev,
            buckets=((1024, 1024), (512, 512)),
            act_rms_by_site=act_rms,
            compact="auto",
        ),
        output_path=dir_out,
        output_format=IngotOutputFormat.DIRECTORY,
        use_crucible=False,
        compact="auto",
    )

    assert len(res.stages) == 9
    assert res.program_count == 6  # 2 buckets x (DIFFUSION_ENCODE, DIFFUSION_DENOISE, DIFFUSION_DECODE)
    assert (dir_out / "contract.pb").is_file()
    assert (dir_out / "weights.safetensors").is_file()

    # Verify protobuf contract v4 round-trip matches RGBA8 + 8 Turbo steps
    pb = (dir_out / "contract.pb").read_bytes()
    top_fields = _pb_iter_fields(pb)
    assert [v for fno, wt, v in top_fields if fno == 4 and wt == 0] == [4]
    diff_blobs = [v for fno, wt, v in top_fields if fno == 24 and wt == 2]
    assert len(diff_blobs) == 1
    decoded = decode_diffusion_contract_pb(diff_blobs[0])
    assert decoded.modality is MediaModality.IMAGE
    assert decoded.pixel_format is MediaPixelFormat.RGBA8
    assert decoded.iterations.default_steps == 8
    assert [b.label for b in decoded.buckets] == ["1024x1024", "512x512"]
    assert decoded.buckets[0].visual_output_bytes == 1024 * 1024 * 4

    # Also test packed 16 KiB-aligned ingot output on w8a8_rot
    if arm_name == "w8a8_rot":
        packed_out = tmp_path / "qwen21_turbo_w8a8_rot.safetensors"
        res_packed = exporter.export(
            recipe_name="qwen_image_21_turbo",
            arm_name=arm_name,
            build_fn=lambda _loader, dev: build_prepared_artifacts(
                arm_name=arm_name,
                device=dev,
                buckets=((1024, 1024),),
                act_rms_by_site=act_rms,
                compact="auto",
            ),
            output_path=packed_out,
            output_format=IngotOutputFormat.PACKED,
            use_crucible=False,
            compact="auto",
        )
        assert res_packed.output_path.is_file()
        reader = SafetensorsReader(res_packed.output_path)
        assert "ingot.contract.pb" in reader
        assert "weights.dit.inv_freq_f32" in reader


@pytest.mark.skipif(not _has_smelt(), reason="superalloy smelt package not on PYTHONPATH")
def test_diffusion_alloys_cli_plan_via_real_smelt(capsys) -> None:
    from diffusion_alloys.cli import main as cli_main

    rc = cli_main(["plan", "--recipe", "qwen_image_21_turbo", "--arm", "w8a8_rot", "--compact", "auto"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "recipe=qwen_image_21_turbo" in out
    assert "arm=w8a8_rot" in out
    assert "qwen21_encode_1024x1024" in out
    assert "qwen21_denoise_1024x1024" in out
    assert "qwen21_decode_1024x1024" in out
    assert "dit_flash_attn_nax_bf16_d128" in out
    assert "vae_dup_up2x_2d_bf16" in out
    assert "vae_rgb8_pack_clamped_u8" in out


@pytest.mark.skipif(not _has_smelt(), reason="superalloy smelt package not on PYTHONPATH")
def test_qwen21_recorded_programs_verify_offsets_dataflow_and_vae_scratch() -> None:
    """Regression test for R1-B1, R1-B2, and R1-B3:
    - Real non-zero per-tensor weight offsets (no aliasing across layers/projections)
    - Distinct Q/K/V and AdaLN modulation offsets
    - Complete STATE_ROWS dataflow (latent_f32 init, txt_proj_bf16 -> prefix KV -> denoise)
    - Dynamic VAE scratch sizing (including full-res 288ch stage and short dim_mult)
    - Full VAE op parity (latent unpack, conv bias+scatter, ResBlock add, mid-attention)
    """
    from diffusion_alloys.recipes.qwen_image_21_exporter import build_prepared_artifacts

    # 1. Production 1024x1024 check: verify VAE scratch covers 288ch full-res stage (up_blocks.3/4)
    arts = build_prepared_artifacts(
        arm_name="w8a8_rot",
        buckets=((1024, 1024),),
        compact="auto",
    )
    state_id = arts.storage.by_name("state.rows").id
    dit_w_id = arts.storage.by_name("weights.dit").id
    txt_w_id = arts.storage.by_name("weights.text_encoder").id
    scratch_alloc = arts.storage.scratch_arena_allocation
    assert scratch_alloc is not None

    enc = arts.catalog.get("qwen21_encode_1024x1024")
    den = arts.catalog.get("qwen21_denoise_1024x1024")
    dec = arts.catalog.get("qwen21_decode_1024x1024")

    # R1-B1: Peak VAE feature map is dims[4]=288 at 1024x1024 -> 288 * 1024 * 1024 * 2 = 603,979,776 B per slot
    min_full_res_feat_bytes = 288 * 1024 * 1024 * 2
    assert scratch_alloc.nbytes >= 5 * min_full_res_feat_bytes

    # R1-B2: VAE decode emits latent unpack, scatter+bias, mid-block attention, and ResBlock residual add
    dec_kernels = {op.entry_point for op in dec.ops if getattr(op, "entry_point", None)}
    assert "vae_latent_unscale_pack_bf16" in dec_kernels
    assert "vae_im2col_strip_2d_bf16" in dec_kernels
    assert "vae_scatter_strip_bias_bf16" in dec_kernels
    assert "vae_mid_attn_bf16" in dec_kernels
    assert "vae_add_inplace_bf16" in dec_kernels

    # R1-B3: Zero aliased weight offsets across distinct text layers and DiT layers
    text_qkv_offs = [
        b.byte_offset
        for op in enc.ops
        if getattr(op, "label", "").endswith(".qkv") and getattr(op, "label", "").startswith("text_encoder.")
        for b in op.bindings
        if b.allocation_id == txt_w_id
    ]
    assert len(text_qkv_offs) == 36
    assert len(set(text_qkv_offs)) == 36
    assert all(off > 0 for off in text_qkv_offs)

    dit_qkv_offs = [
        b.byte_offset
        for op in den.ops
        if getattr(op, "label", "").endswith(".qkv.w8a8_rot")
        for b in op.bindings
        if b.allocation_id == dit_w_id and b.slot == 1
    ]
    assert len(dit_qkv_offs) == 32
    assert len(set(dit_qkv_offs)) == 32
    assert all(off > 0 for off in dit_qkv_offs)

    # Distinct Q/K/V offsets on every attention dispatch
    for op in den.ops:
        if getattr(op, "entry_point", "") == "dit_flash_attn_nax_bf16_d128":
            qkv_offs = [b.byte_offset for b in op.bindings[:3]]
            assert len(set(qkv_offs)) == 3

    # Distinct per-step AdaLN scale1/gate1/scale2/gate2/norm_out_scale offsets populated via dit.select_step_mod
    sel_ops = [op for op in den.ops if getattr(op, "label", "") == "dit.select_step_mod"]
    assert len(sel_ops) == 1
    assert sel_ops[0].bindings[0].allocation_id == arts.storage.by_name("abi.scalars").id
    assert sel_ops[0].bindings[0].byte_offset == 0  # DIFFUSION_STEP_INDEX
    assert sel_ops[0].bindings[3].allocation_id == state_id

    b0_adaln_offs = [
        op.bindings[3].byte_offset
        for op in den.ops
        if getattr(op, "label", "") in ("dit.b0.adaln1", "dit.b0.adaln2", "dit.norm_out")
    ]
    norm_out_ops = [op for op in den.ops if getattr(op, "label", "") == "dit.norm_out"]
    assert len(norm_out_ops) == 1
    assert norm_out_ops[0].bindings[3].allocation_id == state_id
    b0_gate_offs = [
        op.bindings[2].byte_offset
        for op in den.ops
        if getattr(op, "label", "") in ("dit.b0.gated_res_attn", "dit.b0.gated_res_mlp")
    ]
    assert len(set(b0_adaln_offs + b0_gate_offs)) == 5

    # STATE_ROWS dataflow: encode initializes latent_f32 and writes prefix_kv; denoise reads prefix_kv
    region_by_name = {r.name: r for r in arts.contract.continuation.regions}
    enc_state_offs = {
        b.byte_offset
        for op in enc.ops
        for b in getattr(op, "bindings", ())
        if b.allocation_id == state_id
    }
    den_state_offs = {
        b.byte_offset
        for op in den.ops
        for b in getattr(op, "bindings", ())
        if b.allocation_id == state_id
    }
    assert region_by_name["latent_f32"].offset_bytes in enc_state_offs
    assert region_by_name["txt_proj_bf16"].offset_bytes in enc_state_offs
    assert region_by_name["prefix_kv_k_bf16"].offset_bytes in enc_state_offs
    assert region_by_name["prefix_kv_v_bf16"].offset_bytes in enc_state_offs
    assert region_by_name["prefix_kv_k_bf16"].offset_bytes in den_state_offs
    assert region_by_name["prefix_kv_v_bf16"].offset_bytes in den_state_offs

    # R1-B1 edge case: shorter dim_mult=(1, 2) must not raise IndexError
    short_vae = Qwen21VaeConfig(
        decoder_base_dim=8,
        z_dim=8,
        out_channels=4,
        dim_mult=(1, 2),
        num_res_blocks=1,
        temperal_upsample=(False,),
        scale_factor_spatial=2,
    )
    short_cfg = Qwen21ModelConfig(dit_num_layers=1, text_num_layers=1, max_text_tokens=16, vae=short_vae)
    short_arts = build_prepared_artifacts(
        arm_name="bf16",
        buckets=((32, 32),),
        config=short_cfg,
    )
    assert short_arts.catalog.get("qwen21_encode_32x32") is not None
    assert short_arts.catalog.get("qwen21_denoise_32x32") is not None
    assert short_arts.catalog.get("qwen21_decode_32x32") is not None

    # R2-B2 & R2-SF1: Plan-only exports emit all static AdaLN/RoPE tables with frame == max_text_tokens
    for key in (
        "text.rope_inv_freq_f32",
        "dit.inv_freq_f32",
        "dit.turbo_sigmas_f32",
        "dit.txt_pos_ids_i32",
        "dit.pos_ids_32x32_i32",
        "dit.step_mods_bf16",
        "dit.prefix_mod_t0_bf16",
        "dit.norm_out_scales_bf16",
        "dit.zero_shift_bf16",
        "dit.ones_gamma_bf16",
        "vae.latents_mean_f32",
        "vae.latents_std_f32",
    ):
        assert key in short_arts.weight_payloads and len(short_arts.weight_payloads[key]) > 0
    pos_img = np.frombuffer(short_arts.weight_payloads["dit.pos_ids_32x32_i32"], dtype="<i4").reshape(-1, 3)
    assert np.all(pos_img[:, 0] == short_cfg.max_text_tokens)


@pytest.mark.skipif(not _has_smelt(), reason="superalloy smelt package not on PYTHONPATH")
def test_qwen21_full_checkpoint_export_emits_every_bound_layout_key(tmp_path: Path) -> None:
    """Regression test for R2-B1, R2-B2, R2-SF1, and R2-S1:
    Verifies a full transformer + text_encoder + vae checkpoint export emits a non-empty
    payload for every single key in text_weight_offsets, dit_weight_offsets, and vae_offsets.
    """
    from diffusion_alloys.recipes.qwen_image_21 import plan_qwen_image_21_dit_weights
    from diffusion_alloys.recipes.qwen_image_21_exporter import (
        build_prepared_artifacts,
        build_qwen21_dit_weight_layout,
        build_qwen21_text_weight_layout,
    )

    rng = np.random.default_rng(202705)
    tiny_vae = Qwen21VaeConfig(
        decoder_base_dim=4,
        z_dim=8,
        out_channels=4,
        dim_mult=(1, 2),
        num_res_blocks=1,
        temperal_upsample=(False,),
        scale_factor_spatial=2,
    )
    cfg = Qwen21ModelConfig(
        dit_num_layers=1,
        dit_hidden_size=128,
        dit_ffn_size=256,
        dit_num_heads=1,
        dit_head_dim=128,
        latent_channels=8,
        vae_scale_factor=2,
        vae_out_channels=4,
        text_num_layers=1,
        text_hidden_size=128,
        text_ffn_size=256,
        text_num_q_heads=1,
        text_num_kv_heads=1,
        text_head_dim=128,
        vocab_size=64,
        max_text_tokens=16,
        vae=tiny_vae,
    )

    def _bf16(shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
        return ("BF16", shape, f32_to_bf16_bytes((rng.standard_normal(shape) * 0.02).astype(np.float32)))

    # 1. transformer/
    dit_tensors = {
        "img_in.weight": _bf16((128, 8)),
        "txt_in.text_norm.weight": _bf16((128,)),
        "txt_in.in_layer.weight": _bf16((128, 128)),
        "txt_in.out_layer.weight": _bf16((128, 128)),
        "time_text_embed.timestep_embedder.linear_1.weight": _bf16((128, 256)),
        "time_text_embed.timestep_embedder.linear_2.weight": _bf16((128, 128)),
        "modulation.1.weight": _bf16((512, 128)),
        "norm_out.linear.weight": _bf16((128, 128)),
        "proj_out.weight": _bf16((8, 128)),
        "transformer_blocks.0.attn.norm_q.weight": _bf16((128,)),
        "transformer_blocks.0.attn.norm_k.weight": _bf16((128,)),
        "transformer_blocks.0.attn.to_q.weight": _bf16((128, 128)),
        "transformer_blocks.0.attn.to_k.weight": _bf16((128, 128)),
        "transformer_blocks.0.attn.to_v.weight": _bf16((128, 128)),
        "transformer_blocks.0.attn.to_out.0.weight": _bf16((128, 128)),
        "transformer_blocks.0.img_mlp.gate_layer.weight": _bf16((256, 128)),
        "transformer_blocks.0.img_mlp.proj.weight": _bf16((256, 128)),
        "transformer_blocks.0.img_mlp.out.weight": _bf16((128, 256)),
    }
    write_simple_safetensors(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors", dit_tensors)

    # 2. text_encoder/
    te_tensors = {
        "model.language_model.embed_tokens.weight": _bf16((64, 128)),
        "model.language_model.layers.0.input_layernorm.weight": _bf16((128,)),
        "model.language_model.layers.0.self_attn.q_proj.weight": _bf16((128, 128)),
        "model.language_model.layers.0.self_attn.k_proj.weight": _bf16((128, 128)),
        "model.language_model.layers.0.self_attn.v_proj.weight": _bf16((128, 128)),
        "model.language_model.layers.0.self_attn.q_norm.weight": _bf16((128,)),
        "model.language_model.layers.0.self_attn.k_norm.weight": _bf16((128,)),
        "model.language_model.layers.0.self_attn.o_proj.weight": _bf16((128, 128)),
        "model.language_model.layers.0.post_attention_layernorm.weight": _bf16((128,)),
        "model.language_model.layers.0.mlp.gate_proj.weight": _bf16((256, 128)),
        "model.language_model.layers.0.mlp.up_proj.weight": _bf16((256, 128)),
        "model.language_model.layers.0.mlp.down_proj.weight": _bf16((128, 256)),
    }
    write_simple_safetensors(tmp_path / "text_encoder" / "model.safetensors", te_tensors)

    # 3. vae/
    vae_plan = plan_qwen21_vae_decoder_weights(tiny_vae)
    vae_tensors = {vt.key: _bf16(vt.source_shape) for vt in vae_plan.tensors}
    write_simple_safetensors(tmp_path / "vae" / "diffusion_pytorch_model.safetensors", vae_tensors)

    buckets = ((32, 32),)
    arts = build_prepared_artifacts(
        arm_name="w8a8_rot",
        checkpoint_path=tmp_path,
        buckets=buckets,
        config=cfg,
    )

    dit_plan = plan_qwen_image_21_dit_weights("w8a8_rot", num_layers=cfg.dit_num_layers)
    text_offsets, _ = build_qwen21_text_weight_layout(cfg)
    dit_offsets, _ = build_qwen21_dit_weight_layout(cfg, dit_plan, bucket_pairs=buckets, num_steps=8)

    # Every single bound layout key MUST exist as a non-empty emitted payload!
    for k in text_offsets:
        assert f"text.{k}" in arts.weight_payloads and len(arts.weight_payloads[f"text.{k}"]) > 0
    for k in dit_offsets:
        assert f"dit.{k}" in arts.weight_payloads and len(arts.weight_payloads[f"dit.{k}"]) > 0
    for vt in vae_plan.tensors:
        assert f"vae.{vt.key}" in arts.weight_payloads and len(arts.weight_payloads[f"vae.{vt.key}"]) > 0
    assert "vae.latents_mean_f32" in arts.weight_payloads
    assert "vae.latents_std_f32" in arts.weight_payloads

    # R2-SF1: Cached-decode image 3D pos_ids carry frame == max_text_tokens
    pos_img = np.frombuffer(arts.weight_payloads["dit.pos_ids_32x32_i32"], dtype="<i4").reshape(-1, 3)
    assert np.all(pos_img[:, 0] == cfg.max_text_tokens)
