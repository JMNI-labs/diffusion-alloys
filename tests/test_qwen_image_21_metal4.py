"""Tests for the executable Metal 4 Qwen-Image-2.1-Turbo ingot exporter."""

from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from diffusion_alloys.components.safetensors_io import bf16_bytes_to_f32
from diffusion_alloys.components.vae_qwen21 import Qwen21VaeConfig
from diffusion_alloys.components.vit_qwen3vl import Qwen3VlVisionConfig
from diffusion_alloys.recipes.qwen_image_21_exporter import Qwen21ModelConfig
from diffusion_alloys.recipes.qwen_image_21_metal4 import (
    ArenaBuilder,
    ExecutableIngotBuildConfig,
    _inline_grain_includes,
    build_minimal_byte_tokenizer_json,
    build_qwen21_executable_artifacts,
    collect_qwen21_kernel_sources,
    precompute_qwen21_turbo_modulations,
)


def _find_sibling_grain() -> Path | None:
    cand = Path(__file__).resolve().parents[2] / "grain"
    return cand if (cand / "include" / "grain" / "common.h").is_file() else None


def _has_smelt_and_crucible() -> bool:
    try:
        import smelt  # noqa: F401
        import superalloy_crucible  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


def test_arena_builder_alignment_and_page_padding() -> None:
    ar = ArenaBuilder(align=256)
    o0 = ar.append(b"abcd")
    o1 = ar.append(b"efghij")
    assert o0 == 0
    assert o1 == 256
    blob = ar.finalize()
    assert len(blob) == 16_384
    assert blob[0:4] == b"abcd"
    assert blob[256:262] == b"efghij"


def test_executable_config_resolved_buckets_and_validation() -> None:
    cfg_default = ExecutableIngotBuildConfig()
    assert cfg_default.resolved_buckets() == ((1024, 1024), (1280, 768), (768, 1280), (512, 512))

    cfg_override = ExecutableIngotBuildConfig(width=512, height=512)
    assert cfg_override.resolved_buckets() == ((512, 512),)

    cfg_empty = ExecutableIngotBuildConfig(buckets=())
    with pytest.raises(ValueError, match="non-empty"):
        cfg_empty.resolved_buckets()


def test_precompute_qwen21_turbo_modulations_matches_fp64_reference() -> None:
    rng = np.random.default_rng(42)
    h = 16
    l1 = rng.standard_normal((h, 32)).astype(np.float32) * 0.05
    l2 = rng.standard_normal((h, h)).astype(np.float32) * 0.05
    mod1 = rng.standard_normal((4 * h, h)).astype(np.float32) * 0.05
    nout = rng.standard_normal((h, h)).astype(np.float32) * 0.05
    sigmas = (1.0, 0.5, 0.25)

    mods_raw, nout_raw = precompute_qwen21_turbo_modulations(
        linear_1=l1,
        linear_2=l2,
        modulation_1=mod1,
        norm_out_linear=nout,
        sigmas=sigmas,
    )
    mods = bf16_bytes_to_f32(mods_raw, (len(sigmas) + 1, 4 * h))
    nout_s = bf16_bytes_to_f32(nout_raw, (len(sigmas), h))
    assert mods.shape == (4, 64)
    assert nout_s.shape == (3, 16)
    assert np.all(np.isfinite(mods))
    assert np.all(np.isfinite(nout_s))

    # Independent FP64 reference matching QwenImage21TimestepProjEmbeddings + modulation + norm_out
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    half_d = 32 // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half_d, dtype=np.float64) / float(half_d))
    l1_64, l2_64 = l1.astype(np.float64), l2.astype(np.float64)
    mod1_64, nout_64 = mod1.astype(np.float64), nout.astype(np.float64)
    exp_mods = np.empty((len(sigmas) + 1, 4 * h), dtype=np.float64)
    exp_nout = np.empty((len(sigmas), h), dtype=np.float64)
    for idx, sigma in enumerate((*sigmas, 0.0)):
        t_val = float(sigma) * 1000.0
        args = t_val * freqs
        sin_emb = np.concatenate([np.cos(args), np.sin(args)], axis=0)
        temb = _silu(sin_emb @ l1_64.T) @ l2_64.T
        exp_mods[idx] = _silu(temb) @ mod1_64.T
        if idx < len(sigmas):
            exp_nout[idx] = _silu(temb) @ nout_64.T

    np.testing.assert_allclose(mods, exp_mods, rtol=1e-2, atol=1e-3)
    np.testing.assert_allclose(nout_s, exp_nout, rtol=1e-2, atol=1e-3)
    # Distinct sigma timesteps produce distinct modulation rows
    assert not np.allclose(mods[0], mods[1])
    assert not np.allclose(nout_s[0], nout_s[1])


def test_inline_grain_includes_inlines_and_blocks_traversal(tmp_path: Path) -> None:
    inc_root = tmp_path / "include"
    (inc_root / "grain").mkdir(parents=True)
    (inc_root / "grain" / "a.h").write_text('#include "grain/b.h"\n#define A 1\n', encoding="utf-8")
    (inc_root / "grain" / "b.h").write_text("#define B 2\n", encoding="utf-8")
    (tmp_path / "secret.h").write_text("#define SECRET 99\n", encoding="utf-8")

    expanded = _inline_grain_includes('#include "grain/a.h"\nint x = A + B;\n', inc_root)
    assert "#define B 2" in expanded
    assert "#define A 1" in expanded
    assert "int x = A + B;" in expanded

    with pytest.raises(ValueError, match="escapes include root"):
        _inline_grain_includes('#include "../secret.h"\n', inc_root)


def test_build_minimal_byte_tokenizer_json_valid() -> None:
    raw = build_minimal_byte_tokenizer_json(128)
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["model"]["type"] == "BPE"
    assert len(parsed["model"]["vocab"]) >= 128


@pytest.mark.skipif(_find_sibling_grain() is None, reason="sibling grain checkout not present")
def test_collect_qwen21_kernel_sources_inlines_headers() -> None:
    grain_root = _find_sibling_grain()
    assert grain_root is not None
    sources, pipe_idx = collect_qwen21_kernel_sources(grain_root)
    assert len(sources) == len(pipe_idx)
    for fn in (
        "gemm_w8a8_int8_bf16_64x128",
        "gemm_w8a8_int8_bf16_128x64",
        "two_fwht128_signed_quant_int8_per_row_bf16",
        "qwen21_adaln_fwht128_smooth_quant_int8_bf16",
        "qwen21_swiglu_fwht128_smooth_quant_int8_bf16",
        "qwen21_vae_im2col_strip_bf16",
        "qwen21_vae_nhwc_bias_to_nchw_bf16",
    ):
        assert fn in pipe_idx
        src = sources[pipe_idx[fn]]["source_utf8"]
        assert '#include "grain/' not in src


@pytest.mark.skipif(
    not _has_smelt_and_crucible() or _find_sibling_grain() is None,
    reason="smelt, superalloy_crucible, or sibling grain checkout not available",
)
def test_qwen21_executable_ingot_multi_bucket_crucible_export(tmp_path: Path) -> None:
    import fcntl

    import superalloy_crucible as crucible
    from smelt.preparation.runtime_core import IngotOutputFormat, RuntimeCoreExporter
    from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE

    grain_root = _find_sibling_grain()
    assert grain_root is not None

    tiny_vae = Qwen21VaeConfig(
        decoder_base_dim=4,
        z_dim=16,
        out_channels=4,
        dim_mult=(1, 2, 4, 8, 8),
        num_res_blocks=1,
        temperal_upsample=(True, True, True, False),
        is_residual=True,
        scale_factor_spatial=16,
    )
    tiny_model = Qwen21ModelConfig(
        dit_num_layers=2,
        dit_hidden_size=256,
        dit_ffn_size=512,
        dit_num_heads=2,
        dit_head_dim=128,
        latent_channels=16,
        vae_scale_factor=16,
        vae_out_channels=4,
        text_num_layers=2,
        text_hidden_size=256,
        text_ffn_size=512,
        text_num_q_heads=2,
        text_num_kv_heads=2,
        text_head_dim=128,
        vocab_size=256,
        max_text_tokens=32,
        vae=tiny_vae,
    )

    class _Dev:
        name = M5_PRO_ROOFLINE_PROFILE.name
        hw_model = M5_PRO_ROOFLINE_PROFILE.hw_model
        gpu_family = M5_PRO_ROOFLINE_PROFILE.gpu_family
        msl_version = M5_PRO_ROOFLINE_PROFILE.msl_version
        submission = M5_PRO_ROOFLINE_PROFILE.submission
        hardware_identity = "apple10"

    sk_hex, _pk_hex = crucible.generate_ed25519_keypair()
    ecfg = ExecutableIngotBuildConfig(
        model=tiny_model,
        arm_name="w8a8_rot",
        text_arm="w8a8_two_rot",
        buckets=((32, 32), (64, 32)),
        fuse_dit_pre_quant=True,
        enable_editing=False,
        prefix_tokens=(1, 2, 3),
        suffix_tokens=(4, 5),
        drop_idx=1,
        sigmas=(1.0, 0.5),
    )

    out_dir = tmp_path / "qwen21_multi_ingot"
    lock_path = Path(tempfile.gettempdir()) / f"diffusion_alloys_gpu_{os.getuid()}.lock"
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        res = RuntimeCoreExporter(device=_Dev()).export(
            recipe_name="qwen_image_21_turbo",
            arm_name="w8a8_rot",
            build_fn=lambda _loader, dev: build_qwen21_executable_artifacts(
                grain_root=grain_root,
                checkpoint_dir=None,
                config=ecfg,
                device=dev,
                signing_key_hex=sk_hex,
                publisher_id="jmni-dev",
            ),
            output_path=out_dir,
            output_format=IngotOutputFormat.DIRECTORY,
            signing_key_hex=sk_hex,
            publisher_id="jmni-dev",
            use_crucible=True,
            compact="auto",
        )

    assert res.used_crucible is True
    assert res.program_count == 6  # 2 buckets x (ENCODE, DENOISE, DECODE)
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "deployments" / "apple10-tp1" / "rank-0" / "archive.safetensors").is_file()
    assert (out_dir / "deployments" / "apple10-tp1" / "rank-0" / "programs.safetensors").is_file()


@pytest.mark.skipif(
    _find_sibling_grain() is None or not _has_smelt_and_crucible(),
    reason="requires sibling grain + smelt + superalloy_crucible",
)
def test_build_qwen21_w8a8_g128_arm_uses_group_major_scale_strides() -> None:
    """Verify w8a8_g128 sets group-major scale_stride=M, group_size=128, and tg=(128,1,1)."""
    grain_root = _find_sibling_grain()
    assert grain_root is not None
    tiny_model = Qwen21ModelConfig(
        vocab_size=256,
        text_hidden_size=128,
        text_ffn_size=256,
        text_num_layers=1,
        text_num_q_heads=2,
        text_num_kv_heads=1,
        text_head_dim=64,
        dit_hidden_size=128,
        dit_ffn_size=256,
        dit_num_layers=1,
        dit_num_heads=2,
        dit_head_dim=64,
        latent_channels=8,
        max_text_tokens=16,
        vae_scale_factor=2,
        vae=Qwen21VaeConfig(
            decoder_base_dim=8,
            z_dim=8,
            out_channels=4,
            dim_mult=(1, 2),
            num_res_blocks=1,
            temperal_upsample=(False,),
            scale_factor_spatial=2,
        ),
    )
    ecfg = ExecutableIngotBuildConfig(
        model=tiny_model,
        arm_name="w8a8_g128",
        text_arm="bf16",
        buckets=((32, 32),),
        fuse_dit_pre_quant=False,
        enable_editing=False,
        prefix_tokens=(1, 2, 3),
        suffix_tokens=(4, 5),
        drop_idx=1,
        sigmas=(1.0,),
    )
    arts = build_qwen21_executable_artifacts(
        grain_root=grain_root,
        checkpoint_dir=None,
        config=ecfg,
    )
    pipes = arts.program_bundle["pipelines"]
    g128_prep_idx = next(i for i, p in enumerate(pipes) if p["fn_name"] == "fwht128_quant_int8_g128_bf16")
    g128_gemm_idx = next(i for i, p in enumerate(pipes) if p["fn_name"] == "gemm_w8a8_int8_g128_sg_64x64_bf16")
    assert pipes[g128_prep_idx]["req_threads_x"] == 128

    den_prog = next(p for p in arts.program_bundle["programs"] if p["name"] == "qwen21_denoise_32x32")
    params_blob = arts.weight_payloads["weights.static_params"]
    s_img = (32 // 2) * (32 // 2)  # 256

    prep_ops = [op for op in den_prog["ops"] if op.get("pipeline_idx") == g128_prep_idx]
    gemm_ops = [op for op in den_prog["ops"] if op.get("pipeline_idx") == g128_gemm_idx]
    assert len(prep_ops) == 4
    assert len(gemm_ops) == 4

    for op in prep_ops:
        assert op["tg"] == [128, 1, 1]
        assert op["grid"][1] == s_img
        p_off = next(b["byte_offset"] for b in op["bindings"] if b["slot"] == 3)
        m, k, _in_s, _out_s, sc_stride, grp_sz, _, _ = struct.unpack_from("<8I", params_blob, p_off)
        assert m == s_img
        assert sc_stride == s_img
        assert grp_sz == 128
        assert op["grid"][0] == ((k // 128) + 3) // 4

    for op in gemm_ops:
        p_off = next(b["byte_offset"] for b in op["bindings"] if b["slot"] == 5)
        m, n, _k, _as, _bs, _cs, a_sc_stride, b_sc_stride = struct.unpack_from("<8I", params_blob, p_off)
        assert m == s_img
        assert (a_sc_stride & 0x7FFFFFFF) == s_img
        assert b_sc_stride == n


def _bundle_op_to_replay_op(op: dict, pipelines: list[dict]) -> dict:
    """Convert a SerializedProgramBundle op dict to QualificationReplay.replay_program format."""
    barrier_map = {0: "none", 1: "exec_only", 2: "device_flush"}
    barrier = barrier_map[int(op.get("barrier_before", 2))]
    kind = op["op"]
    if kind == "compute_dispatch":
        pipe = pipelines[int(op["pipeline_idx"])]
        return {
            "op_type": "compute_dispatch",
            "pipeline_label": pipe["archive_label"],
            "grid": list(op["grid"]),
            "tg": list(op["tg"]),
            "barrier_before": barrier,
            "bindings": [
                {
                    "slot": int(b["slot"]),
                    "allocation_id": int(b["allocation_id"]),
                    "byte_offset": int(b["byte_offset"]),
                }
                for b in op["bindings"]
            ],
        }
    if kind == "buffer_copy":
        return {
            "op_type": "buffer_copy",
            "src_allocation_id": int(op["src_allocation_id"]),
            "src_offset": int(op["src_offset"]),
            "dst_allocation_id": int(op["dst_allocation_id"]),
            "dst_offset": int(op["dst_offset"]),
            "nbytes": int(op["size"]),
            "barrier_before": barrier,
        }
    raise ValueError(f"Unsupported bundle op kind: {kind!r}")


@pytest.mark.skipif(
    _find_sibling_grain() is None or not _has_smelt_and_crucible(),
    reason="requires sibling grain + smelt + superalloy_crucible",
)
def test_build_and_export_qwen21_editing_ingot_with_crucible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile all 22 MSL 4.1 editing kernels and verify live Metal 4 GPU-vs-FP64 parity.

    Covers:
    1. Full signed ingot build + zero-JIT ``QualificationReplay.from_ingot`` with ``poison_scratch=True``.
    2. Live Metal 4 GPU execution of ``qwen21_vision_32`` (Qwen3-VL ViT + DeepStack + 16x RGBA VAE
       encoder) numerically verified against ``qwen3vl_vision_forward_fp64`` and
       ``vae_encoder_forward_fp64``.
    3. Live Metal 4 GPU execution of ``qwen21_prep_ti2i_and_pos`` with a small reference image
       (``S_ref=4 << max_patches=32``) and oversized prompt (``query_len=999 > s_txt=32``),
       verifying ``txt_dit_len <= s_txt``, ``len_after <= s_txt``, exact token IDs from params,
       and bit-exact 3D M-RoPE coordinates.
    """
    import fcntl

    import superalloy_crucible as crucible
    from smelt.preparation.runtime_core import IngotOutputFormat, RuntimeCoreExporter
    from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE

    import diffusion_alloys.recipes.qwen_image_21_metal4 as qm4
    from diffusion_alloys.components.vae_qwen21 import vae_encoder_forward_fp64
    from diffusion_alloys.components.vit_qwen3vl import (
        qwen3vl_mrope_positions_ti2i,
        qwen3vl_vision_forward_fp64,
        unpatch_merge2x2_to_rgba_nchw_fp64,
    )
    from diffusion_alloys.recipes.qwen_image_21_edit_metal4 import (
        QWEN21_IMAGE1_TAG_TOKEN_IDS,
        QWEN21_IMAGE_PAD_TOKEN_ID,
        QWEN21_VISION_END_TOKEN_ID,
    )

    grain_root = _find_sibling_grain()
    assert grain_root is not None

    tiny_model = Qwen21ModelConfig(
        vocab_size=256,
        text_hidden_size=128,
        text_ffn_size=256,
        text_num_layers=2,
        text_num_q_heads=2,
        text_num_kv_heads=1,
        text_head_dim=64,
        dit_hidden_size=128,
        dit_ffn_size=256,
        dit_num_layers=2,
        dit_num_heads=2,
        dit_head_dim=64,
        latent_channels=8,
        max_text_tokens=32,
        vae_scale_factor=8,
        vae=Qwen21VaeConfig(
            decoder_base_dim=8,
            encoder_base_dim=4,
            z_dim=8,
            in_channels=4,
            out_channels=4,
            dim_mult=(1, 2, 4, 4),
            num_res_blocks=1,
            temperal_upsample=(True, True, False),
            temperal_downsample=(False, True, True),
            scale_factor_spatial=8,
        ),
    )
    tiny_vision = Qwen3VlVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=2,
        intermediate_size=64,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=16,
        out_hidden_size=128,
        deepstack_visual_indexes=(0, 1),
    )

    class _Dev:
        name = M5_PRO_ROOFLINE_PROFILE.name
        hw_model = M5_PRO_ROOFLINE_PROFILE.hw_model
        gpu_family = M5_PRO_ROOFLINE_PROFILE.gpu_family
        msl_version = M5_PRO_ROOFLINE_PROFILE.msl_version
        submission = M5_PRO_ROOFLINE_PROFILE.submission
        hardware_identity = "apple10"

    # Capture the exact synthetic weights packed into the signed ingot for FP64 parity
    vit_weights_f64: dict[str, np.ndarray] = {}
    vae_enc_weights_f64: dict[str, np.ndarray] = {}
    orig_pack_vit = qm4.pack_qwen3vl_vit_arena
    orig_pack_vae_enc = qm4.pack_qwen21_vae_encoder_arena

    def _capture_pack_vit(vcfg_arg, get_fn, arena_cls):
        def _wrapped(k: str, shp: tuple[int, ...], is_n: bool):
            arr = get_fn(k, shp, is_n)
            vit_weights_f64[k] = np.asarray(arr, dtype=np.float64)
            return arr

        return orig_pack_vit(vcfg_arg, _wrapped, arena_cls)

    def _capture_pack_vae_enc(vae_cfg_arg, get_fn, arena_cls):
        def _wrapped(k: str, shp: tuple[int, ...], kind: str):
            arr = get_fn(k, shp, kind)
            vae_enc_weights_f64[k] = np.asarray(arr, dtype=np.float64)
            return arr

        return orig_pack_vae_enc(vae_cfg_arg, _wrapped, arena_cls)

    monkeypatch.setattr(qm4, "pack_qwen3vl_vit_arena", _capture_pack_vit)
    monkeypatch.setattr(qm4, "pack_qwen21_vae_encoder_arena", _capture_pack_vae_enc)

    sk_hex, pk_hex = crucible.generate_ed25519_keypair()
    ecfg = ExecutableIngotBuildConfig(
        model=tiny_model,
        arm_name="w8a8_rot",
        text_arm="w8a8_two_rot",
        buckets=((32, 32), (64, 32)),
        fuse_dit_pre_quant=True,
        enable_editing=True,
        vision=tiny_vision,
        max_vision_patches=32,
        prefix_tokens=(1, 2, 3),
        suffix_tokens=(4, 5),
        drop_idx=1,
        sigmas=(1.0, 0.5),
    )

    built_holder: dict[str, object] = {}

    def _build_fn(_loader, dev):
        arts = build_qwen21_executable_artifacts(
            grain_root=grain_root,
            checkpoint_dir=None,
            config=ecfg,
            device=dev,
            signing_key_hex=sk_hex,
            publisher_id="jmni-dev",
        )
        built_holder["arts"] = arts
        return arts

    out_dir = tmp_path / "qwen21_edit_ingot"
    lock_path = Path(tempfile.gettempdir()) / f"diffusion_alloys_gpu_{os.getuid()}.lock"
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        res = RuntimeCoreExporter(device=_Dev()).export(
            recipe_name="qwen_image_21_turbo",
            arm_name="w8a8_rot",
            build_fn=_build_fn,
            output_path=out_dir,
            output_format=IngotOutputFormat.DIRECTORY,
            signing_key_hex=sk_hex,
            publisher_id="jmni-dev",
            use_crucible=True,
            compact="auto",
        )

        assert res.used_crucible is True
        assert res.program_count == 7  # 1 VISION + 2 buckets x (ENCODE, DENOISE, DECODE)
        assert (out_dir / "model.safetensors").is_file()
        assert (out_dir / "deployments" / "apple10-tp1" / "rank-0" / "archive.safetensors").is_file()
        assert (out_dir / "deployments" / "apple10-tp1" / "rank-0" / "programs.safetensors").is_file()

        arts = built_holder["arts"]
        storage = arts.storage
        bundle = arts.program_bundle
        pipelines = bundle["pipelines"]

        # Live zero-JIT Metal 4 GPU replay of ProgramKind.VISION vs FP64 CPU references
        replay = crucible.QualificationReplay.from_ingot(str(out_dir), pk_hex, None, 0)
        for spec in pipelines:
            replay.load_pipeline(
                spec["fn_name"],
                spec["archive_label"],
                int(spec.get("req_threads_x", 0)),
                bool(spec.get("support_icb", False)),
            )

        state_alloc = storage.by_name("state.rows")
        img_alloc = storage.by_name("abi.image_tensor")
        grid_alloc = storage.by_name("abi.vision_grid_thw")
        scalars_alloc = storage.by_name("abi.scalars")
        scratch_alloc = storage.by_name("scratch_arena")

        from diffusion_alloys.components.state import (
            STATE_ROW_ALIGN_BYTES,
            StateRegionSpec,
            build_diffusion_state_layout,
        )

        s_prefix = tiny_model.max_text_tokens + ecfg.max_vision_patches
        max_s_img = max((w // tiny_model.vae_scale_factor) * (h // tiny_model.vae_scale_factor) for w, h in ecfg.buckets)
        max_lat_elems = max_s_img * tiny_model.latent_channels
        prefix_kv_per_layer = s_prefix * tiny_model.dit_hidden_size * 2
        max_vis_toks = ecfg.max_vision_patches // 4
        state_layout = build_diffusion_state_layout(
            (
                StateRegionSpec("latent_f32", max_lat_elems * 4, "fp32", ""),
                StateRegionSpec("latent_bf16", max_lat_elems * 2, "bf16", ""),
                StateRegionSpec("prefix_kv_k", tiny_model.dit_num_layers * prefix_kv_per_layer, "bf16", ""),
                StateRegionSpec("prefix_kv_v", tiny_model.dit_num_layers * prefix_kv_per_layer, "bf16", ""),
                StateRegionSpec("pos_3d_txt", s_prefix * 3 * 4, "i32", ""),
                StateRegionSpec("pos_3d_img", max_s_img * 3 * 4, "i32", ""),
                StateRegionSpec("cur_mod", 5 * tiny_model.dit_hidden_size * 2, "bf16", ""),
                StateRegionSpec("step_meta", 256, "u32", ""),
                StateRegionSpec("runtime_params", 26 * 64, "u8", ""),
                StateRegionSpec("vision_features", max_vis_toks * tiny_model.text_hidden_size * 2, "bf16", ""),
                StateRegionSpec(
                    "vision_deepstack",
                    len(tiny_vision.deepstack_visual_indexes) * max_vis_toks * tiny_model.text_hidden_size * 2,
                    "bf16",
                    "",
                ),
                StateRegionSpec("ref_latents", ecfg.max_vision_patches * tiny_model.latent_channels * 2, "bf16", ""),
            ),
            max_active=1,
            alignment=STATE_ROW_ALIGN_BYTES,
        )
        state_total_bytes = state_layout.total_bytes
        replay.allocate_buffer(state_alloc.id, state_total_bytes, False)
        replay.write_buffer(state_alloc.id, bytes(state_total_bytes), 0)

        rng = np.random.default_rng(1234)
        gh, gw = 4, 4
        n_patches = gh * gw  # 16 <= max_vision_patches=32
        n_vis_toks = n_patches // 4  # 4
        patches_f32 = rng.uniform(-1.0, 1.0, size=(n_patches, tiny_vision.patch_size, tiny_vision.patch_size, 3)).astype(
            np.float32
        )
        grid_thw = np.array([1, gh, gw, n_patches], dtype=np.int32)
        replay.write_buffer(img_alloc.id, patches_f32.tobytes(), 0)
        replay.write_buffer(grid_alloc.id, grid_thw.tobytes(), 0)

        vis_prog = next(p for p in bundle["programs"] if p["name"] == "qwen21_vision_32")
        vis_ops = [_bundle_op_to_replay_op(op, pipelines) for op in vis_prog["ops"]]
        replay.replay_program(vis_ops, poison_scratch=True)

        row1 = state_layout.row_byte_offset(1)

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            af = a.astype(np.float64).ravel()
            bf = b.astype(np.float64).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        # Reference 1: Qwen3-VL ViT + DeepStack FP64
        ref_vis, ref_ds = qwen3vl_vision_forward_fp64(
            patches_f32.astype(np.float64), gh, gw, vit_weights_f64, tiny_vision
        )
        vf_off = row1 + state_layout.region_by_name("vision_features").offset_bytes
        gpu_vis = bf16_bytes_to_f32(
            replay.read_buffer(state_alloc.id, vf_off, n_vis_toks * tiny_model.text_hidden_size * 2),
            (n_vis_toks, tiny_model.text_hidden_size),
        )
        assert np.all(np.isfinite(gpu_vis))
        assert np.linalg.norm(gpu_vis) > 1e-4
        assert _cos(gpu_vis, ref_vis) > 0.999
        np.testing.assert_allclose(gpu_vis, ref_vis, rtol=3e-2, atol=1e-2)

        ds_off = row1 + state_layout.region_by_name("vision_deepstack").offset_bytes
        ds_stride = max_vis_toks * tiny_model.text_hidden_size * 2
        for ds_i, ref_ds_arr in enumerate(ref_ds):
            gpu_ds = bf16_bytes_to_f32(
                replay.read_buffer(
                    state_alloc.id, ds_off + ds_i * ds_stride, n_vis_toks * tiny_model.text_hidden_size * 2
                ),
                (n_vis_toks, tiny_model.text_hidden_size),
            )
            assert np.all(np.isfinite(gpu_ds))
            assert _cos(gpu_ds, ref_ds_arr) > 0.999
            np.testing.assert_allclose(gpu_ds, ref_ds_arr, rtol=3e-2, atol=1e-2)

        # Reference 2: 16x RGBA VAE Encoder FP64
        rgba_ref = unpatch_merge2x2_to_rgba_nchw_fp64(
            patches_f32.astype(np.float64), gh, gw, patch_size=tiny_vision.patch_size, alpha_value=1.0
        )
        z_ref_nchw = vae_encoder_forward_fp64(rgba_ref, vae_enc_weights_f64, tiny_model.vae, normalize_stats=True)
        z_ref = np.transpose(z_ref_nchw[0], (1, 2, 0)).reshape(n_patches, tiny_model.latent_channels)
        rl_off = row1 + state_layout.region_by_name("ref_latents").offset_bytes
        gpu_rl = bf16_bytes_to_f32(
            replay.read_buffer(state_alloc.id, rl_off, n_patches * tiny_model.latent_channels * 2),
            (n_patches, tiny_model.latent_channels),
        )
        assert np.all(np.isfinite(gpu_rl))
        assert np.linalg.norm(gpu_rl) > 1e-3
        assert _cos(gpu_rl, z_ref) > 0.999
        np.testing.assert_allclose(gpu_rl, z_ref, rtol=3e-2, atol=2e-2)

        # R1-SF1 + R1-N1 GPU regression check: small ref image (gh=2, gw=2 -> S_ref=4, V=1 << max_patches=32)
        # + oversized prompt (query_len=999 > s_txt=32) MUST keep txt_dit_len <= s_txt and len_after <= s_txt!
        enc_prog = next(p for p in bundle["programs"] if p["name"] == "qwen21_encode_32x32")
        prep_op = _bundle_op_to_replay_op(enc_prog["ops"][0], pipelines)
        assert prep_op["pipeline_label"] == "qwen21_prep_ti2i_and_pos"

        small_grid = np.array([1, 2, 2, 4], dtype=np.int32)
        replay.write_buffer(grid_alloc.id, small_grid.tobytes(), 0)
        replay.write_buffer(scalars_alloc.id, np.array([999], dtype=np.uint32).tobytes(), 64)
        user_toks = np.arange(100, 100 + tiny_model.max_text_tokens, dtype=np.uint32)
        replay.write_buffer(scalars_alloc.id, user_toks.tobytes(), 128)
        replay.replay_program([prep_op], poison_scratch=True)

        meta_off = row1 + state_layout.region_by_name("step_meta").offset_bytes
        meta = np.frombuffer(replay.read_buffer(state_alloc.id, meta_off, 9 * 4), dtype=np.uint32)
        vlm_len, prefix_len, _s_kv, _s_img, v_toks, s_ref, len_before, len_after, txt_dit_len = [
            int(x) for x in meta
        ]
        s_txt = tiny_model.max_text_tokens
        s_vlm = s_txt + max_vis_toks
        assert v_toks == 1
        assert s_ref == 4
        assert txt_dit_len <= s_txt, f"R1-SF1 violated: txt_dit_len={txt_dit_len} > s_txt={s_txt}"
        assert len_after <= s_txt, f"R1-SF1 violated: len_after={len_after} > s_txt={s_txt}"
        assert vlm_len <= s_vlm
        assert prefix_len <= s_prefix
        assert txt_dit_len == s_txt  # exact clamp to full text budget

        # Verify token IDs (R1-N1 single source of truth) and bit-exact 3D M-RoPE positions
        pre_vis = len(ecfg.prefix_tokens) + len(QWEN21_IMAGE1_TAG_TOKEN_IDS)
        full_toks = np.frombuffer(replay.read_buffer(scratch_alloc.id, 0, vlm_len * 4), dtype=np.int32)
        assert int(full_toks[pre_vis]) == QWEN21_IMAGE_PAD_TOKEN_ID
        assert int(full_toks[pre_vis + v_toks]) == QWEN21_VISION_END_TOKEN_ID

        pos_mrope_off = (s_vlm * 4 + 255) & ~255
        pos_mrope_gpu = np.frombuffer(
            replay.read_buffer(scratch_alloc.id, pos_mrope_off, vlm_len * 3 * 4), dtype=np.int32
        ).reshape(vlm_len, 3)
        tail_cnt = vlm_len - pre_vis - v_toks
        pos_mrope_ref = qwen3vl_mrope_positions_ti2i(pre_vis, 1, 1, tail_cnt)
        np.testing.assert_array_equal(pos_mrope_gpu, pos_mrope_ref)


def test_cli_export_ingot_help_exits_cleanly() -> None:
    """Verify export-ingot subcommand resolves all imports cleanly (regression guard)."""
    from diffusion_alloys.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["export-ingot", "--help"])
    assert exc_info.value.code == 0
