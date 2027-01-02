"""Comprehensive unit tests for ``diffusion_alloys`` components, recipes, and CLI."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from diffusion_alloys.cli import main as cli_main
from diffusion_alloys.components.compact import (
    CODEC_BF16_EXP_PAIR_HUFF_V2,
    CODEC_E4M3_5B,
    CODEC_E4M3_6B,
    CODEC_FP8_EXP_PAIR_HUFF_4X,
    CODEC_RAW,
    CODEC_UE8M0_2B,
    CODEC_UE8M0_4B,
    CompactMode,
    resolve_tensor_codec,
)
from diffusion_alloys.components.flow_matching import (
    FlowScheduleConfig,
    apply_cfg_fp64,
    build_shifted_sigma_table,
    euler_step_fp64,
)
from diffusion_alloys.components.philox import philox4x32_10, philox_randn_fp64
from diffusion_alloys.components.resolutions import (
    Resolution,
    group_shared_denoise_buckets,
    latent_token_count,
    parse_resolution,
    snap_resolution,
)
from diffusion_alloys.components.state import (
    STATE_ROW_ALIGN_BYTES,
    StateRegionSpec,
    build_diffusion_state_layout,
)
from diffusion_alloys.recipes import (
    DIFFUSION_RECIPES,
    CompactProfile,
    DiffusionModality,
    DiffusionRecipeStatus,
    ResolutionBucket,
    get_recipe,
    recipes_by_modality,
)


# ---------------------------------------------------------------------------
# Resolutions & shared denoise bucket grouping
# ---------------------------------------------------------------------------


def test_parse_resolution_valid_and_invalid() -> None:
    res = parse_resolution("1024x1024")
    assert res == Resolution(1024, 1024)
    assert res.aspect_ratio == pytest.approx(1.0)
    assert res.pixels == 1024 * 1024
    assert str(res) == "1024x1024"

    assert parse_resolution(" 1280 X 720 ") == Resolution(1280, 720)

    for bad in ("", "1024", "1024x0", "0x512", "-512x512", "1024x768x3", "1024.5x512"):
        with pytest.raises(ValueError):
            parse_resolution(bad)


def test_snap_resolution_exact_aspect_area_and_auto() -> None:
    buckets = (
        Resolution(1024, 1024),
        Resolution(1280, 768),
        Resolution(768, 1280),
        Resolution(512, 512),
    )

    # Exact match
    assert snap_resolution("1280x768", buckets) == Resolution(1280, 768)
    # Near-square high-res -> 1024x1024
    assert snap_resolution("1000x1000", buckets) == Resolution(1024, 1024)
    # Small square -> 512x512
    assert snap_resolution("560x560", buckets) == Resolution(512, 512)
    # 16:9 landscape -> landscape bucket
    assert snap_resolution("1920x1080", buckets) == Resolution(1280, 768)
    # 9:16 portrait -> portrait bucket
    assert snap_resolution("1080x1920", buckets) == Resolution(768, 1280)
    # "auto" without reference -> default first bucket
    assert snap_resolution("auto", buckets) == Resolution(1024, 1024)
    # "auto" with portrait reference -> snaps to portrait bucket
    assert snap_resolution("auto", buckets, reference_size=(720, 1280)) == Resolution(768, 1280)

    with pytest.raises(ValueError):
        snap_resolution("1024x1024", ())


def test_group_shared_denoise_buckets_images_and_video() -> None:
    image_buckets = (
        Resolution(1024, 1024),  # 64*64 = 4096 tokens (stride=16)
        Resolution(2048, 512),   # 128*32 = 4096 tokens (shares graph with 1024x1024!)
        Resolution(1280, 768),   # 80*48 = 3840 tokens
        Resolution(768, 1280),   # 48*80 = 3840 tokens (shares graph with 1280x768!)
        Resolution(512, 512),    # 32*32 = 1024 tokens
    )
    groups = group_shared_denoise_buckets(
        image_buckets, spatial_downsample=8, patch_size=2
    )
    assert list(groups.keys()) == [1024, 3840, 4096]
    assert groups[1024] == (Resolution(512, 512),)
    assert groups[3840] == (Resolution(1280, 768), Resolution(768, 1280))
    assert groups[4096] == (Resolution(1024, 1024), Resolution(2048, 512))

    # Video buckets with 4x causal temporal downsampling: 81 frames -> 1 + 80/4 = 21 latent frames.
    vid_landscape = ResolutionBucket(1280, 720, frames=81, fps=24.0)
    vid_portrait = ResolutionBucket(720, 1280, frames=81, fps=24.0)
    vid_groups = group_shared_denoise_buckets(
        (vid_landscape, vid_portrait),
        spatial_downsample=8,
        patch_size=2,
        temporal_downsample=4,
    )
    expected_tokens = 21 * (1280 // 16) * (720 // 16)
    assert latent_token_count(vid_landscape, 8, 2, 4) == expected_tokens
    assert vid_groups == {expected_tokens: (vid_landscape, vid_portrait)}

    # Non-divisible resolution must raise
    with pytest.raises(ValueError):
        group_shared_denoise_buckets((Resolution(1000, 1000),), spatial_downsample=8, patch_size=2)


# ---------------------------------------------------------------------------
# Flow-matching schedule, Euler step, and CFG
# ---------------------------------------------------------------------------


def test_build_shifted_sigma_table_linear_shifted_and_terminal() -> None:
    sigmas, dts = build_shifted_sigma_table(8, shift=1.0, terminal=0.0, dtype=np.float64)
    assert sigmas.dtype == np.float64
    assert dts.dtype == np.float64
    assert sigmas.shape == (9,)
    assert dts.shape == (8,)
    assert sigmas[0] == pytest.approx(1.0)
    assert sigmas[-1] == 0.0
    assert np.all(np.diff(sigmas) < 0.0)
    assert np.allclose(dts, -0.125)
    assert np.sum(dts) == pytest.approx(-1.0)

    # Shifted (shift=3.0): interior sigmas shifted higher than linear
    sig_s3, dts_s3 = build_shifted_sigma_table(8, shift=3.0, terminal=0.0, dtype=np.float32)
    assert sig_s3.dtype == np.float32
    assert dts_s3.dtype == np.float32
    assert sig_s3[0] == pytest.approx(1.0)
    assert sig_s3[-1] == 0.0
    assert np.all(sig_s3[1:-1] > sigmas[1:-1])
    assert np.sum(dts_s3) == pytest.approx(-1.0, abs=1e-6)

    # Terminal stretch: last active sigma lands exactly on terminal, final endpoint stays 0.0
    cfg = FlowScheduleConfig(num_steps=8, shift=3.0, terminal=0.05, dtype="float64")
    sig_t, dts_t = cfg.build_table()
    assert sig_t[0] == pytest.approx(1.0)
    assert sig_t[-2] == pytest.approx(0.05)
    assert sig_t[-1] == 0.0
    assert np.all(np.diff(sig_t) < 0.0)
    assert np.sum(dts_t) == pytest.approx(-1.0)


def test_euler_step_and_cfg_fp64() -> None:
    latent = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    vel = np.array([0.5, 1.5, -2.0], dtype=np.float32)
    updated = euler_step_fp64(latent, vel, -0.25)
    assert updated.dtype == np.float64
    assert np.allclose(updated, [0.875, -2.375, 1.0])

    v_cond = np.array([2.0, 4.0], dtype=np.float64)
    v_uncond = np.array([1.0, 1.0], dtype=np.float64)
    assert np.allclose(apply_cfg_fp64(v_cond, v_uncond, 1.0), v_cond)
    assert np.allclose(apply_cfg_fp64(v_cond, v_uncond, 4.0), [5.0, 13.0])

    with pytest.raises(ValueError):
        euler_step_fp64(np.zeros((2, 2)), np.zeros((2, 3)), -0.1)


# ---------------------------------------------------------------------------
# Philox-4x32-10 exact Random123 KATs & FP64 Box-Muller normal generator
# ---------------------------------------------------------------------------


def test_philox4x32_10_official_random123_kat_vectors() -> None:
    """Verify bit-exact parity against the 3 official Salmon et al. (Random123) KAT vectors."""
    counters = np.array(
        [
            [0x00000000, 0x00000000, 0x00000000, 0x00000000],
            [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344],
        ],
        dtype=np.uint32,
    )
    keys = np.array(
        [
            [0x00000000, 0x00000000],
            [0xFFFFFFFF, 0xFFFFFFFF],
            [0xA4093822, 0x299F31D0],
        ],
        dtype=np.uint32,
    )
    expected = np.array(
        [
            [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8],
            [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD],
            [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1],
        ],
        dtype=np.uint32,
    )
    actual = philox4x32_10(counters, keys)
    assert actual.dtype == np.uint32
    assert np.array_equal(actual, expected)


def test_philox_randn_fp64_determinism_lane_independence_and_statistics() -> None:
    a = philox_randn_fp64((2, 16, 8, 8), seed=42, offset=0)
    b = philox_randn_fp64((2, 16, 8, 8), seed=42, offset=0)
    c = philox_randn_fp64((2, 16, 8, 8), seed=43, offset=0)
    assert a.dtype == np.float64
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.all(np.isfinite(a))

    # Lane independence: shifting offset by 5 blocks matches slicing at element 4*5 = 20
    full = philox_randn_fp64(40, seed=1337, offset=0)
    shifted = philox_randn_fp64(20, seed=1337, offset=5)
    assert np.array_equal(full[20:], shifted)

    # Zero-mean, unit-variance statistical sanity over 65,536 draws
    samples = philox_randn_fp64(65_536, seed=2027, offset=0)
    assert abs(float(np.mean(samples))) < 0.02
    assert abs(float(np.std(samples)) - 1.0) < 0.02

    # Empty shape supported cleanly
    empty = philox_randn_fp64((0, 4), seed=7)
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float64


# ---------------------------------------------------------------------------
# Flat STATE_ROWS layout (256 B alignment, null row 0, multi-modal MAGI-2)
# ---------------------------------------------------------------------------


def test_diffusion_state_layout_alignment_null_row_and_magi2_multimodal() -> None:
    # Multi-modal MAGI-2 slot: video latent + audio latent + conditioning + schedule + RNG state
    regions = (
        StateRegionSpec("video_latent", 16 * 21 * 90 * 160 * 2, "bf16", "Wan2.2/TurboVAED latent"),
        StateRegionSpec("audio_latent", 64 * 172 * 2 + 17, "bf16", "EAR_VAE joint audio latent"),
        StateRegionSpec("text_conditioning", 512 * 5120 * 2, "bf16", "Qwen3.5-27B hidden states"),
        StateRegionSpec("sigma_schedule", 17 * 4 + 16 * 4, "fp32", "Shifted flow-matching (sigmas, dts)"),
        StateRegionSpec("rng_cursor", 32, "u64", "Philox seed & step counter"),
    )
    layout = build_diffusion_state_layout(regions, max_active=4, alignment=STATE_ROW_ALIGN_BYTES)

    assert layout.null_row_index == 0
    assert layout.execution_rows == 4
    assert layout.total_rows == 5  # row 0 null + 4 active slots
    assert layout.execution_row_range == range(1, 5)
    assert layout.row_bytes % 256 == 0
    assert layout.total_bytes == 5 * layout.row_bytes
    assert layout.row_byte_offset(0) == 0
    assert layout.row_byte_offset(1) == layout.row_bytes

    prev_end = 0
    for placed in layout.regions:
        assert placed.offset_bytes % 256 == 0
        assert placed.aligned_size_bytes % 256 == 0
        assert placed.offset_bytes == prev_end
        prev_end = placed.aligned_end_bytes
    assert prev_end == layout.row_bytes

    audio = layout.region_by_name("audio_latent")
    assert audio.size_bytes == 64 * 172 * 2 + 17
    assert audio.aligned_size_bytes == ((audio.size_bytes + 255) // 256) * 256

    with pytest.raises(ValueError):
        build_diffusion_state_layout(regions, alignment=128)
    with pytest.raises(IndexError):
        layout.row_byte_offset(5)


# ---------------------------------------------------------------------------
# Lossless compact codec laws (all 4 modes + E2M1 nibble NO-GO)
# ---------------------------------------------------------------------------


def test_compact_codec_laws_and_e2m1_nibble_nogo() -> None:
    # Mode OFF -> everything RAW
    for role, dtype in (
        ("weight", "bf16"),
        ("vae", "bf16"),
        ("weight", "mxfp8"),
        ("scale", "ue8m0"),
        ("scale", "e4m3"),
        ("nibble", "e2m1"),
    ):
        choice = resolve_tensor_codec(role, dtype, CompactMode.OFF)
        assert choice.codec == CODEC_RAW
        assert not choice.compressed

    # Mode SCALES -> only block scales compressed
    assert resolve_tensor_codec("scale", "ue8m0", CompactMode.SCALES).codec == CODEC_UE8M0_4B
    assert resolve_tensor_codec("scale", "e4m3", CompactMode.SCALES).codec == CODEC_E4M3_6B
    assert resolve_tensor_codec("weight", "bf16", CompactMode.SCALES).codec == CODEC_RAW
    assert resolve_tensor_codec("weight", "mxfp8", CompactMode.SCALES).codec == CODEC_RAW

    # Mode AUTO -> BF16-ExpPairHuff-v2, FP8-ExpPairHuff-4x, UE8M0-4b, E4M3-6b
    assert resolve_tensor_codec("weight", "bf16", CompactMode.AUTO).codec == CODEC_BF16_EXP_PAIR_HUFF_V2
    assert resolve_tensor_codec("vae", "bf16", CompactMode.AUTO).codec == CODEC_BF16_EXP_PAIR_HUFF_V2
    assert resolve_tensor_codec("weight", "fp8_e4m3", CompactMode.AUTO).codec == CODEC_FP8_EXP_PAIR_HUFF_4X
    assert resolve_tensor_codec("weight", "mxfp8", CompactMode.AUTO).codec == CODEC_FP8_EXP_PAIR_HUFF_4X
    assert resolve_tensor_codec("scale", "ue8m0", CompactMode.AUTO).codec == CODEC_UE8M0_4B
    assert resolve_tensor_codec("scale", "e4m3", CompactMode.AUTO).codec == CODEC_E4M3_6B

    # Mode MAX -> highest density scale packing (UE8M0-2b, E4M3-5b) + ExpPairHuff
    assert resolve_tensor_codec("scale", "ue8m0", CompactMode.MAX).codec == CODEC_UE8M0_2B
    assert resolve_tensor_codec("scale", "e4m3", CompactMode.MAX).codec == CODEC_E4M3_5B
    assert resolve_tensor_codec("vae", "bf16", CompactMode.MAX).codec == CODEC_BF16_EXP_PAIR_HUFF_V2
    assert resolve_tensor_codec("weight", "mxfp8", CompactMode.MAX).codec == CODEC_FP8_EXP_PAIR_HUFF_4X

    # Strict lowercase string parity with superalloy#55 (--compact CLI)
    assert resolve_tensor_codec("weight", "bf16", "auto").codec == CODEC_BF16_EXP_PAIR_HUFF_V2
    assert resolve_tensor_codec("scale", "ue8m0", "max").codec == CODEC_UE8M0_2B
    for bad_mode in ("AUTO", "Max", " auto ", "off ", "fast", ""):
        with pytest.raises(ValueError):
            resolve_tensor_codec("weight", "bf16", bad_mode)

    # INT8 weight payloads (including rotated W8A8) are strictly RAW passthrough
    for mode in CompactMode:
        for dtype in ("int8", "w8a8", "w8a8_rot", "w8a8_g128"):
            choice = resolve_tensor_codec("weight", dtype, mode)
            assert choice.codec == CODEC_RAW
            assert not choice.compressed
            assert "NO-GO" in choice.reason

    # E2M1 4-bit nibbles are strictly NO-GO (RAW passthrough) in EVERY mode
    for mode in CompactMode:
        for role, dtype in (
            ("weight", "e2m1"),
            ("weight", "fp4_e2m1"),
            ("nibble", "mxfp4_nibble"),
            ("quant_nibble", "nvfp4_nibble"),
        ):
            choice = resolve_tensor_codec(role, dtype, mode)
            assert choice.codec == CODEC_RAW
            assert not choice.compressed
            assert "NO-GO" in choice.reason

    # CompactProfile rejects non-RAW nibble_codec
    with pytest.raises(ValueError):
        CompactProfile(
            mode=CompactMode.MAX,
            dit_codec=CODEC_RAW,
            text_encoder_codec=CODEC_RAW,
            vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
            nibble_codec="E2M1-Huff",
        )


# ---------------------------------------------------------------------------
# Roadmap registry & CLI
# ---------------------------------------------------------------------------


def test_full_roadmap_registry_completeness_and_smelt_compatibility() -> None:
    expected = {
        "z_image_turbo": ("Tongyi-MAI/Z-Image-Turbo", 0, DiffusionModality.IMAGE, 8),
        "qwen_image_21_turbo": ("Qwen/Qwen-Image-2.1-Turbo", 1, DiffusionModality.IMAGE, 8),
        "qwen_image_21": ("Qwen/Qwen-Image-2.1", 1, DiffusionModality.IMAGE, 28),
        "qwen_image_edit": ("Qwen/Qwen-Image-Edit", 1, DiffusionModality.IMAGE_EDIT, 28),
        "realesrgan_x2plus": ("xinntao/Real-ESRGAN", 1, DiffusionModality.IMAGE, 1),
        "minimax_h3_image": ("MiniMaxAI/MiniMax-H3-Image", 2, DiffusionModality.IMAGE, 6),
        "flux2_klein": ("black-forest-labs/FLUX.2-klein-4B", 2, DiffusionModality.IMAGE, 4),
        "flux2_dev": ("black-forest-labs/FLUX.2-dev", 2, DiffusionModality.IMAGE, 28),
        "magi2_preview": ("sand-ai/MAGI-2-preview", 2, DiffusionModality.AUDIO_VIDEO, 16),
        "magi2": ("sand-ai/MAGI-2", 3, DiffusionModality.AUDIO_VIDEO, 16),
    }
    assert tuple(r.name for r in DIFFUSION_RECIPES) == tuple(expected.keys())

    for name, (model_id, rung, modality, steps) in expected.items():
        recipe = get_recipe(name)
        assert recipe.canonical_model_id == model_id
        assert recipe.rung == rung
        assert recipe.modality is modality
        assert recipe.iteration_bounds.default_steps == steps
        if name == "qwen_image_21_turbo":
            assert recipe.status is DiffusionRecipeStatus.EXPORTER_READY
            assert recipe.is_implemented is True
            assert recipe.implemented_module == "diffusion_alloys.recipes.qwen_image_21"
        elif name == "qwen_image_21":
            assert recipe.status is DiffusionRecipeStatus.SPEC_ONLY
            assert recipe.is_implemented is True
            assert recipe.implemented_module == "diffusion_alloys.recipes.qwen_image_21"
        elif name == "magi2":
            assert recipe.status is DiffusionRecipeStatus.EXPORTER_READY
            assert recipe.is_implemented is True
            assert recipe.implemented_module == "diffusion_alloys.recipes.magi2"
        elif name == "realesrgan_x2plus":
            assert recipe.status is DiffusionRecipeStatus.EXPORTER_READY
            assert recipe.is_implemented is True
            assert recipe.has_exporter is True
            assert recipe.implemented_module == "diffusion_alloys.recipes.realesrgan"
        else:
            assert recipe.status is DiffusionRecipeStatus.PLANNED
            assert recipe.is_implemented is False
            assert recipe.implemented_module is None
        assert recipe.compact_profile.nibble_codec == CODEC_RAW

    # Spot-check RGBA, multi-ref, and MAGI-2 Rung-3 specs
    assert get_recipe("qwen_image_21_turbo").supports_rgba is True
    assert get_recipe("qwen_image_21").supports_rgba is True
    assert get_recipe("qwen_image_edit").supports_rgba is True
    assert get_recipe("minimax_h3_image").supports_multi_ref is True
    assert get_recipe("minimax_h3_image").supports_modality(DiffusionModality.IMAGE_EDIT)

    magi2 = get_recipe("magi2")
    assert magi2.audio_vae_architecture == "EAR_VAE"
    assert magi2.iteration_bounds.supports_cfg is False
    assert magi2.iteration_bounds.default_shift == 7.0
    assert magi2.compact_profile.scale_codec == CODEC_BF16_EXP_PAIR_HUFF_V2
    assert [a.name for a in magi2.quant_arms] == [
        "w6a16_sage2",
        "w6a16_bf16",
        "bf16",
    ]
    assert len(recipes_by_modality("audio-video")) == 2


def test_cli_list_filters_and_smelt_forwarding(capsys, monkeypatch) -> None:
    # Plain table output
    assert cli_main(["--list-recipes"]) == 0
    table_out = capsys.readouterr().out
    assert "z_image_turbo" in table_out
    assert "realesrgan_x2plus" in table_out
    assert "magi2" in table_out
    assert "Summary: 10 total" in table_out

    # Modality filter + JSON output
    assert cli_main(["--list-recipes", "--modality", "audio-video", "--json"]) == 0
    av_payload = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in av_payload["recipes"]] == ["magi2_preview", "magi2"]
    assert av_payload["total_count"] == 2

    # Image-edit includes Qwen-Image-Edit and multi-ref MiniMax-H3-Image
    assert cli_main(["--list-recipes", "--modality", "image-edit", "--json"]) == 0
    edit_payload = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in edit_payload["recipes"]] == [
        "qwen_image_edit",
        "minimax_h3_image",
    ]

    # Implemented-only returns Qwen-Image-2.1 (2), RealESRGAN_x2plus, and MAGI-2
    assert cli_main(["--list-recipes", "--implemented-only", "--json"]) == 0
    impl_payload = json.loads(capsys.readouterr().out)
    assert impl_payload["total_count"] == 4
    assert [r["name"] for r in impl_payload["recipes"]] == [
        "qwen_image_21_turbo",
        "qwen_image_21",
        "realesrgan_x2plus",
        "magi2",
    ]
    assert impl_payload["implemented_count"] == 4
    assert impl_payload["exporter_ready_count"] == 3

    # Forwarding to smelt.cli.main passes explicit DIFFUSION_RECIPES tuple
    recorded: dict[str, object] = {}

    fake_smelt_pkg = types.ModuleType("smelt")
    fake_smelt_cli = types.ModuleType("smelt.cli")

    def _fake_smelt_main(argv, *, recipes=()):
        recorded["argv"] = list(argv)
        recorded["recipes"] = recipes
        return 0

    fake_smelt_cli.main = _fake_smelt_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smelt", fake_smelt_pkg)
    monkeypatch.setitem(sys.modules, "smelt.cli", fake_smelt_cli)

    assert cli_main(["plan", "--recipe", "z_image_turbo", "--arm", "bf16"]) == 0
    assert recorded["argv"] == ["plan", "--recipe", "z_image_turbo", "--arm", "bf16"]
    assert recorded["recipes"] is DIFFUSION_RECIPES


# ---------------------------------------------------------------------------
# Rotated W8A8 INT8 (Tier-1 SmoothQuant+FWHT128 & Tier-2 Zero-Cal g128)
# ---------------------------------------------------------------------------


def test_rotated_w8a8_fwht128_orthogonality_and_adaln_20x_outlier_recovery() -> None:
    from diffusion_alloys.components.rotated_w8a8 import (
        compute_smoothquant_scales_fp64,
        forward_rotated_w8a8_tier1_fp64,
        forward_rotated_w8a8_tier2_g128_fp64,
        fwht128_blocks_fp64,
        quantize_rotated_w8a8_tier1_fp64,
        quantize_rotated_w8a8_tier2_g128_fp64,
        should_keep_bf16_sensitive,
    )

    rng = np.random.default_rng(20270101)
    m, k, n = 64, 512, 256
    x_raw = rng.standard_normal((m, k), dtype=np.float64)
    w = rng.standard_normal((n, k), dtype=np.float64) * 0.05

    # Orthonormality: FWHT128 is its own inverse and preserves L2 norms.
    x_rt = fwht128_blocks_fp64(fwht128_blocks_fp64(x_raw))
    assert np.allclose(x_rt, x_raw, atol=1e-12, rtol=1e-12)
    assert np.allclose(
        np.sum(fwht128_blocks_fp64(x_raw) ** 2, axis=-1),
        np.sum(x_raw**2, axis=-1),
        atol=1e-11,
        rtol=1e-11,
    )

    # Simulate AdaLN 20x channel outliers on 8 activation channels.
    x = x_raw.copy()
    outlier_cols = [3, 17, 129, 144, 260, 301, 390, 455]
    x[:, outlier_cols] *= 20.0
    y_ref = x @ w.T

    def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
        sig = float(np.sum(ref**2))
        err = float(np.sum((ref - approx) ** 2))
        return 10.0 * np.log10(sig / max(err, 1e-30))

    # Naive unrotated per-row W8A8 baseline
    x_sc = np.max(np.abs(x), axis=1, keepdims=True) / 127.0
    w_sc = np.max(np.abs(w), axis=1, keepdims=True) / 127.0
    x_q = np.clip(np.rint(x / x_sc), -127, 127)
    w_q = np.clip(np.rint(w / w_sc), -127, 127)
    y_naive = (x_q @ w_q.T) * x_sc * w_sc.T
    sqnr_naive = _sqnr_db(y_ref, y_naive)

    # Tier-1: SmoothQuant alpha=0.50 + FWHT128 per-row INT8 (0 extra bytes)
    s = compute_smoothquant_scales_fp64(
        np.max(np.abs(x), axis=0),
        np.max(np.abs(w), axis=0),
        alpha=0.50,
    )
    t1_packed = quantize_rotated_w8a8_tier1_fp64(w, smooth_scales=s)
    assert t1_packed.weight_i8.shape == (n, k)
    assert t1_packed.weight_i8.dtype == np.int8
    y_t1 = forward_rotated_w8a8_tier1_fp64(x, t1_packed)
    sqnr_t1 = _sqnr_db(y_ref, y_t1)

    # Tier-2: Zero-calibration FWHT128 + g128 INT8 (group-major FP16 scales)
    t2_packed = quantize_rotated_w8a8_tier2_g128_fp64(w)
    assert t2_packed.weight_i8.shape == (n, k)
    assert t2_packed.group_scales_f16.shape == (k // 128, n)
    assert t2_packed.group_scales_f16.dtype == np.float16
    y_t2 = forward_rotated_w8a8_tier2_g128_fp64(x, t2_packed)
    sqnr_t2 = _sqnr_db(y_ref, y_t2)

    # Both rotated tiers must decisively crush naive W8A8 under 20x AdaLN outliers.
    assert sqnr_t1 > sqnr_naive + 10.0, f"expected Tier-1 >> naive: {sqnr_t1:.2f} vs {sqnr_naive:.2f} dB"
    assert sqnr_t2 > sqnr_naive + 8.0, f"expected Tier-2 >> naive: {sqnr_t2:.2f} vs {sqnr_naive:.2f} dB"
    assert sqnr_t1 > 45.0
    assert sqnr_t2 > 41.0

    # Sensitive-layer & K%128 alignment guard
    assert should_keep_bf16_sensitive("blocks.0.adaLN_modulation.1.weight", in_features=3072)
    assert should_keep_bf16_sensitive("x_embedder.proj.weight", in_features=64)
    assert should_keep_bf16_sensitive("final_layer.linear.weight", in_features=3072)
    assert should_keep_bf16_sensitive("vae.decoder.conv_out.weight", in_features=128)
    assert should_keep_bf16_sensitive("blocks.0.attn.qkv.weight", in_features=192)  # K % 128 != 0
    assert not should_keep_bf16_sensitive("blocks.0.attn.qkv.weight", in_features=3072)
    assert not should_keep_bf16_sensitive("blocks.12.mlp.fc1.weight", in_features=3840)


def test_rms_smoothquant_beats_unclamped_amax_under_50x_adaln_and_weight_span() -> None:
    from diffusion_alloys.components.rotated_w8a8 import (
        compute_rms_smoothquant_scales_fp64,
        compute_smoothquant_scales_fp64,
        forward_rotated_w8a8_tier1_fp64,
        quantize_rotated_w8a8_tier1_fp64,
    )

    rng = np.random.default_rng(20270202)
    m, k, n = 64, 512, 256
    x_cal = rng.standard_normal((m, k), dtype=np.float64)
    x_eval = rng.standard_normal((m, k), dtype=np.float64)
    w = rng.standard_normal((n, k), dtype=np.float64) * 0.05

    # Persistent 50x AdaLN outliers + 32x block weight span + transient calibration spikes
    # on normal weight columns (a_max over-reacts and blows up W*s across every row,
    # whereas RMS-SQ is governed by L2 energy and median-clamped to [0.05, 20.0]).
    x_cal[:, [5, 133, 261, 389]] *= 50.0
    x_eval[:, [5, 133, 261, 389]] *= 50.0
    x_cal[0, [19, 200, 350]] = 500.0
    w[:, 0:128] *= 4.0
    w[:, 128:256] *= 0.125
    w[0, [5, 133, 261, 389]] *= 40.0  # single-row weight outlier skews w_max vs w_rms
    y_ref = x_eval @ w.T

    def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
        sig = float(np.sum(ref**2))
        err = float(np.sum((ref - approx) ** 2))
        return 10.0 * np.log10(sig / max(err, 1e-30))

    s_amax_raw = compute_smoothquant_scales_fp64(
        np.max(np.abs(x_cal), axis=0),
        np.max(np.abs(w), axis=0),
        alpha=0.50,
        min_scale=1e-4,
        max_scale=1e4,
        normalize_median=False,
    )
    a_rms = np.sqrt(np.mean(x_cal**2, axis=0) + 1e-10)
    w_rms = np.sqrt(np.mean(w**2, axis=0) + 1e-10)
    s_rms = compute_rms_smoothquant_scales_fp64(a_rms, w_rms, alpha=0.50)

    assert np.all(s_rms >= 0.05) and np.all(s_rms <= 20.0)
    y_amax_raw = forward_rotated_w8a8_tier1_fp64(x_eval, quantize_rotated_w8a8_tier1_fp64(w, s_amax_raw))
    y_rms = forward_rotated_w8a8_tier1_fp64(x_eval, quantize_rotated_w8a8_tier1_fp64(w, s_rms))
    sqnr_amax_raw = _sqnr_db(y_ref, y_amax_raw)
    sqnr_rms = _sqnr_db(y_ref, y_rms)
    assert sqnr_rms > sqnr_amax_raw + 2.0, (
        f"expected RMS-SQ >> unclamped amax: {sqnr_rms:.2f} vs {sqnr_amax_raw:.2f} dB"
    )
    assert sqnr_rms > 48.0


def test_two_fwht128_orthogonality_and_cross_block_span_recovery() -> None:
    from diffusion_alloys.components.rotated_w8a8 import (
        compute_rms_smoothquant_scales_fp64,
        forward_rotated_w8a8_tier1_fp64,
        quantize_rotated_w8a8_tier1_fp64,
        two_fwht128_signed_blocks_fp64,
    )

    rng = np.random.default_rng(20270303)
    # Test both single-superblock (K=1024) and multi-superblock (K=10240 -> [40, 40]) orthogonality:
    # Q^T Q = I => dot(Q(a), Q(b)) == dot(a, b) bit-tight in FP64.
    for k in (1024, 10240):
        a = rng.standard_normal((4, k), dtype=np.float64)
        b = rng.standard_normal((4, k), dtype=np.float64)
        qa = two_fwht128_signed_blocks_fp64(a)
        qb = two_fwht128_signed_blocks_fp64(b)
        assert np.allclose(qa @ qb.T, a @ b.T, atol=1e-10, rtol=1e-10)

    # Cross-block 32x weight energy span + 50x AdaLN outliers: TwoH128 + RMS-SQ must
    # decisively outperform 1-stage H128 + RMS-SQ by mixing energy across 128-wide blocks.
    m, k, n = 64, 1024, 256
    x = rng.standard_normal((m, k), dtype=np.float64)
    w = rng.standard_normal((n, k), dtype=np.float64) * 0.05
    x[:, [5, 261, 517, 773]] *= 50.0
    w[:, 0:128] *= 4.0
    w[:, 128:256] *= 0.125
    y_ref = x @ w.T

    a_rms = np.sqrt(np.mean(x**2, axis=0) + 1e-10)
    w_rms = np.sqrt(np.mean(w**2, axis=0) + 1e-10)
    s_rms = compute_rms_smoothquant_scales_fp64(a_rms, w_rms, alpha=0.50)

    y_1stage = forward_rotated_w8a8_tier1_fp64(
        x, quantize_rotated_w8a8_tier1_fp64(w, s_rms, use_two_stage=False), use_two_stage=False
    )
    y_2stage = forward_rotated_w8a8_tier1_fp64(
        x, quantize_rotated_w8a8_tier1_fp64(w, s_rms, use_two_stage=True), use_two_stage=True
    )

    def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
        return 10.0 * np.log10(float(np.sum(ref**2)) / max(float(np.sum((ref - approx) ** 2)), 1e-30))

    sqnr_1 = _sqnr_db(y_ref, y_1stage)
    sqnr_2 = _sqnr_db(y_ref, y_2stage)
    assert sqnr_2 > sqnr_1 + 1.5, f"expected TwoH128+RMS >> H128+RMS: {sqnr_2:.2f} vs {sqnr_1:.2f} dB"
    assert sqnr_2 > 50.0


def test_qwen_image_21_recipe_export_plan_and_rope_coords() -> None:
    from diffusion_alloys.components.rotated_w8a8 import should_keep_bf16_for_outliers
    from diffusion_alloys.recipes.qwen_image_21 import (
        QWEN21_TURBO_SAMPLE_SIGMAS,
        build_qwen21_3d_pos_ids,
        build_qwen21_inv_freq,
        plan_qwen_image_21_dit_weights,
    )

    assert len(QWEN21_TURBO_SAMPLE_SIGMAS) == 8
    assert QWEN21_TURBO_SAMPLE_SIGMAS[0] == 1.0

    # Verify exact 3-axis RoPE inverse frequencies and negative centered spatial coords
    inv_freq = build_qwen21_inv_freq()
    assert inv_freq.shape == (64,)
    assert inv_freq.dtype == np.float32
    assert abs(float(inv_freq[0]) - 1.0) < 1e-6
    assert abs(float(inv_freq[8]) - 1.0) < 1e-6  # axis 1 starts at pair 8
    assert abs(float(inv_freq[36]) - 1.0) < 1e-6  # axis 2 starts at pair 8 + 28 = 36

    pos_full = build_qwen21_3d_pos_ids(prefix_len=12, height_lat=64, width_lat=64)
    assert pos_full.shape == (12 + 4096, 3)
    assert pos_full.dtype == np.int32
    assert np.array_equal(pos_full[0], [0, 0, 0])
    assert np.array_equal(pos_full[11], [11, 11, 11])
    assert np.array_equal(pos_full[12], [12, -32, -32])
    assert np.array_equal(pos_full[-1], [12, 31, 31])

    pos_cached = build_qwen21_3d_pos_ids(prefix_len=12, height_lat=64, width_lat=64, cached_decode_only=True)
    assert pos_cached.shape == (4096, 3)
    assert np.array_equal(pos_cached, pos_full[12:])

    # Verify automatic extreme-outlier BF16 promotion matches real Qwen-Image-2.1-Turbo b5/b6.down
    normal_rms = np.ones(12288, dtype=np.float64)
    normal_rms[0] = 35.0
    assert should_keep_bf16_for_outliers(normal_rms)[0] is False

    spike_rms = np.ones(12288, dtype=np.float64)
    spike_rms[42] = 351.95
    keep, ratio = should_keep_bf16_for_outliers(spike_rms)
    assert keep is True and abs(ratio - 351.95) < 1e-6

    act_rms_by_site = {"b5.down": spike_rms, "b6.down": spike_rms, "b11.down": normal_rms}
    plan = plan_qwen_image_21_dit_weights("w8a8_rot", compact_mode="auto", act_rms_by_site=act_rms_by_site)
    assert plan.outlier_promoted_sites == ("b5.down", "b6.down")
    assert plan.total_params == 7_115_124_736
    # 9 sensitive globals + 64 Q/K norm weights + 2 promoted outlier downs = 75 bf16 tensors;
    # 32*4 - 2 = 126 quantized fused trunk tensors.
    assert sum(1 for t in plan.tensors if t.precision == "w8a8_rot") == 126
    assert sum(1 for t in plan.tensors if t.precision == "bf16") == 75
    assert all(t.codec == CODEC_RAW for t in plan.tensors if t.precision == "w8a8_rot")
    assert plan.estimated_dit_bytes < 7_400_000_000  # ~7.1 GiB vs 13.25 GiB raw BF16!
