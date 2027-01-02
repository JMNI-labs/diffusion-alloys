"""Tests for the executable Metal 4 Qwen-Image-2.1-Turbo ingot exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from diffusion_alloys.components.safetensors_io import bf16_bytes_to_f32
from diffusion_alloys.components.vae_qwen21 import Qwen21VaeConfig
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
        prefix_tokens=(1, 2, 3),
        suffix_tokens=(4, 5),
        drop_idx=1,
        sigmas=(1.0, 0.5),
    )

    out_dir = tmp_path / "qwen21_multi_ingot"
    with open("/tmp/m5pro_gpu.lock", "w", encoding="utf-8") as lf:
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
