"""Unit, OpSec, grain-catalog, and Contract-v4 smelt tests for Sand.ai MAGI-2."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import struct
from pathlib import Path

import pytest

from diffusion_alloys.cli import main as cli_main
from diffusion_alloys.components.compact import CODEC_BF16_EXP_PAIR_HUFF_V2
from diffusion_alloys.recipes import MAGI2_RECIPE, get_recipe
from diffusion_alloys.recipes.magi2 import (
    M5_ULTRA_256GB_HARDWARE_PROFILE,
    M5_ULTRA_WORKING_SET_BYTES,
    MAGI2_AUDIO_VAE_KERNELS,
    MAGI2_AUDIO_VAE_SPEC,
    MAGI2_GEOMETRY,
    MAGI2_GRAIN_KERNEL_DISPATCH,
    MAGI2_SAGE2_PIPELINE_KERNELS,
    MAGI2_VIDEO_VAE_KERNELS,
    MAGI2_VIDEO_VAE_SPEC,
    ExportedSlabRecord,
    Magi2AdapterBundleRecord,
    Magi2AudioVaeSpec,
    Magi2ExportReport,
    build_magi2_state_layout,
    build_prepared_artifacts,
    export_magi2_diffusion_core,
    plan_magi2_tiered_slabs,
    read_safetensors_header,
)

# Verified verbatim allowlist of `grain` (`main` + `#65` + `#66` + `#68`)
# `(library_name, entry_point, required_threads_per_threadgroup)` tuples used by MAGI-2.
_VERIFIED_GRAIN_ALLOWLIST: dict[str, tuple[str, int]] = {
    # grain main
    "diffusion_philox_init_bf16": ("diffusion_step", 256),
    "diffusion_patchify_2d_bf16": ("diffusion_step", 256),
    "diffusion_unpatchify_2d_bf16": ("diffusion_step", 256),
    "diffusion_euler_cfg_step_fp32": ("diffusion_step", 256),
    "hc_4stream_pre_bf16": ("hc_mixer", 256),
    "hc_4stream_post_bf16": ("hc_mixer", 256),
    "rmsnorm_bf16": ("rmsnorm", 256),
    "dit_qk_norm_rope_nd_bf16": ("dit_adaln_rope", 128),
    "dit_flash_attn_nax_bf16_d128": ("dit_flash_attn_nax", 128),
    "glimmer_attn_sigmoid_gate_bf16": ("glimmer_ops", 256),
    "gemm_bf16_128x64": ("gemm_bf16", 128),
    "gemm_bf16_64x64": ("gemm_bf16", 128),
    "swiglu_bf16": ("swiglu", 256),
    "router_topk_f32": ("router_topk", 128),
    "moe_sort_tokens_by_expert": ("moe_grouped_nax", 256),
    "moe_gather_sorted_a_bf16": ("moe_grouped_nax", 256),
    "moe_weighted_scatter_reduce_bf16": ("moe_grouped_nax", 256),
    # grain#65 (dense rotated-INT8-QK / BF16-PV SageAttention2)
    "sage2_smooth_stats_part_d128": ("sage2_nax", 128),
    "sage2_smooth_stats_fin_d128": ("sage2_nax", 128),
    "sage2_smooth_v_bf16_d128": ("sage2_nax", 128),
    "sage2_quant_k_smooth_i8_d128": ("sage2_nax", 128),
    "sage2_quant_q_and_sink_i8_d128": ("sage2_nax", 128),
    "sage2_fa_gqa_sinks_32x256_4sg_d128": ("sage2_nax", 128),
    # grain#66 (pure W6A16 affine group-64 MoE)
    "moe_w6a16_gu_swiglu_32x64_4sg": ("moe_w6_affine_gs64", 128),
    "moe_w6a16_down_32x64_4sg": ("moe_w6_affine_gs64", 128),
    # grain#68 (3D causal video VAE + 1D stereo audio VAE)
    "vae3d_winograd_f2x2_weight_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_winograd_f2x2_input_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_winograd_f2x2_gemm_nax_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_winograd_f2x2_output_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_rmsnorm_silu_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_upsample_2x_f16": ("vae_3d_winograd_nax", 128),
    "vae3d_update_cache_f16": ("vae_3d_winograd_nax", 256),
    "vae3d_pack_rgb8": ("vae_3d_winograd_nax", 128),
    "vae1d_audio_snake1d_f32": ("vae_1d_audio_nax", 128),
    "vae1d_audio_zero_guard_f32": ("vae_1d_audio_nax", 256),
    "vae1d_audio_conv1d_nax_f32": ("vae_1d_audio_nax", 128),
    "vae1d_audio_conv1d_small_out_f32": ("vae_1d_audio_nax", 32),
    "vae1d_audio_conv_transpose1d_nax_f32": ("vae_1d_audio_nax", 128),
    "vae1d_audio_gemm_nax_f32": ("vae_1d_audio_nax", 128),
    "vae1d_audio_sdpa_f32": ("vae_1d_audio_nax", 32),
    "vae1d_audio_rope_qkv_split_f32": ("vae_1d_audio_nax", 128),
    "vae1d_audio_norm_f32": ("vae_1d_audio_nax", 64),
    "vae1d_audio_swiglu_f32": ("vae_1d_audio_nax", 256),
}

# OpSec patterns that MUST NEVER appear in user-facing arm descriptions or exported manifest.json.
_OPSEC_FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Internal kernel / library identifiers
    re.compile(r"\bfa_gqa_sinks_[A-Za-z0-9_]*", re.IGNORECASE),
    re.compile(r"\bsage2_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bsparge_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bmoe_w6[A-Za-z0-9_]*", re.IGNORECASE),
    re.compile(r"\bvae3d_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bvae1d_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bdit_flash_attn[A-Za-z0-9_]*", re.IGNORECASE),
    re.compile(r"\bgemm_bf16_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bhc_4stream_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bmagi2_[A-Za-z0-9_]+", re.IGNORECASE),
    re.compile(r"\bmetal_kernels\b", re.IGNORECASE),
    re.compile(r"\bfa_kernel\b", re.IGNORECASE),
    re.compile(r"\bmoe_kernels\b", re.IGNORECASE),
    # Internal tile dimensions
    re.compile(r"\b(?:32x256|32x128|32x64|64x64|128x64)\b", re.IGNORECASE),
    # Internal hardware roofline / TFLOPS / microbenchmark numbers
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:eff\s*)?(?:TFLOPS|TOPS|TF)\b", re.IGNORECASE),
    re.compile(r"\b(?:108|186\.8|324|79\.8)\s*(?:eff\s*)?TF\b", re.IGNORECASE),
    re.compile(r"\bNAX\b"),
    # Dishonest quantization phrasing
    re.compile(r"lossless-weight", re.IGNORECASE),
)


def _assert_opsec_clean(text: str, *, context: str) -> None:
    for pattern in _OPSEC_FORBIDDEN_PATTERNS:
        match = pattern.search(text)
        assert match is None, (
            f"OpSec violation in {context}: matched forbidden pattern "
            f"{pattern.pattern!r} -> {match.group(0)!r} in:\n{text}"
        )


def _require_orthogonal_slabs_smelt():
    prep = pytest.importorskip("smelt.preparation")
    params = inspect.signature(prep.ServingContractSpec).parameters
    if "slab_staging_allocation_ids" not in params or "diffusion" not in params:
        pytest.skip(
            "Requires superalloy Contract v4 + orthogonal tiered-slabs (superalloy#60)"
        )
    return prep


def test_magi2_geometry_and_tiered_slab_plan_m5_ultra() -> None:
    assert MAGI2_GEOMETRY.num_layers == 40
    assert MAGI2_GEOMETRY.dense_layer_indices == (0, 1, 38, 39)
    assert len(MAGI2_GEOMETRY.moe_layer_indices) == 36
    assert MAGI2_GEOMETRY.moe_total_experts == 4096
    assert MAGI2_GEOMETRY.supports_cfg is False
    assert MAGI2_GEOMETRY.video_shift == 7.0
    assert MAGI2_GEOMETRY.audio_shift == 3.0

    # EAR_VAE hop_length must equal product of upsample strides (8*4*4*4*2 = 1024)
    # and audio_token_count must be derived directly from sample_rate / hop_length.
    assert MAGI2_AUDIO_VAE_SPEC.sample_rate_hz == 44_100
    assert MAGI2_AUDIO_VAE_SPEC.upsample_strides == (8, 4, 4, 4, 2)
    assert MAGI2_AUDIO_VAE_SPEC.hop_length == 1024
    assert math.prod(MAGI2_AUDIO_VAE_SPEC.upsample_strides) == MAGI2_AUDIO_VAE_SPEC.hop_length
    assert MAGI2_AUDIO_VAE_SPEC.latent_rate_hz == pytest.approx(44_100 / 1024)
    for bucket in MAGI2_RECIPE.resolution_buckets:
        fps = bucket.fps or 24.0
        sample_rate = bucket.audio_sample_rate or MAGI2_AUDIO_VAE_SPEC.sample_rate_hz
        duration_s = max(bucket.frames / fps, 1.0 / fps)
        expected_audio_tokens = max(
            1, math.ceil(duration_s * (sample_rate / MAGI2_AUDIO_VAE_SPEC.hop_length))
        )
        assert MAGI2_GEOMETRY.audio_token_count(bucket) == expected_audio_tokens
        assert (
            MAGI2_GEOMETRY.audio_token_count(bucket) * MAGI2_AUDIO_VAE_SPEC.hop_length
            >= MAGI2_GEOMETRY.audio_sample_count(bucket)
        )
    with pytest.raises(ValueError, match="product of upsample_strides"):
        Magi2AudioVaeSpec(upsample_strides=(8, 4, 4, 4, 2), hop_length=882)

    # Compact profile must compress BF16 scale blocks using BF16-ExpPairHuff-v2.
    assert MAGI2_RECIPE.compact_profile.scale_codec == CODEC_BF16_EXP_PAIR_HUFF_V2

    # 6-bit affine group-64 MoE on 256 GB M5 Ultra working set:
    # All 4 dense layers + prefix of MoE layers pinned resident; rest streamed.
    arm_q6 = MAGI2_RECIPE.get_arm("w6a16_sage2")
    plan_q6 = plan_magi2_tiered_slabs(arm_q6, working_set_bytes=M5_ULTRA_WORKING_SET_BYTES)
    assert len(plan_q6.slabs) == 40
    assert all(plan_q6.slabs[i].pin_resident for i in (0, 1, 38, 39))
    assert 14 <= plan_q6.resident_slab_count <= 17
    assert plan_q6.streamed_slab_count == 40 - plan_q6.resident_slab_count
    assert plan_q6.total_serving_residency_bytes < int(M5_ULTRA_WORKING_SET_BYTES * 0.80)
    assert 500.0 <= plan_q6.estimated_stream_ms_per_layer <= 900.0

    # w6a16_bf16 shares identical 6-bit MoE weight footprint with w6a16_sage2.
    arm_q6_bf16 = MAGI2_RECIPE.get_arm("w6a16_bf16")
    plan_q6_bf16 = plan_magi2_tiered_slabs(
        arm_q6_bf16, working_set_bytes=M5_ULTRA_WORKING_SET_BYTES
    )
    assert plan_q6_bf16.resident_slab_count == plan_q6.resident_slab_count
    assert plan_q6_bf16.total_slab_bytes == plan_q6.total_slab_bytes

    # Full-precision bf16 reference arm has larger per-MoE-layer footprint and pins fewer slabs.
    arm_bf16 = MAGI2_RECIPE.get_arm("bf16")
    plan_bf16 = plan_magi2_tiered_slabs(arm_bf16, working_set_bytes=M5_ULTRA_WORKING_SET_BYTES)
    assert all(plan_bf16.slabs[i].pin_resident for i in (0, 1, 38, 39))
    assert plan_bf16.total_slab_bytes > plan_q6.total_slab_bytes
    assert plan_bf16.resident_slab_count < plan_q6.resident_slab_count
    assert plan_bf16.total_serving_residency_bytes < int(M5_ULTRA_WORKING_SET_BYTES * 0.80)


def test_magi2_multimodal_state_layout() -> None:
    bucket_720p = MAGI2_RECIPE.resolution_buckets[0]
    layout = build_magi2_state_layout(bucket_720p, max_active=1)
    assert layout.null_row_index == 0
    assert layout.total_rows == 2
    assert layout.row_bytes % 256 == 0
    names = [r.name for r in layout.regions]
    assert names == [
        "video_latent",
        "audio_latent",
        "text_conditioning",
        "fourier_rope_coords",
        "video_sigma_schedule",
        "audio_sigma_schedule",
        "rng_cursor",
    ]


def test_magi2_quant_arms_honest_and_opsec_clean() -> None:
    """Verify honest W6A16/BF16 arm set and zero OpSec leaks in public metadata."""
    arm_names = [a.name for a in MAGI2_RECIPE.quant_arms]
    assert arm_names == ["w6a16_sage2", "w6a16_bf16", "bf16"]
    for forbidden_arm in ("w6a8_sage2", "w6a8_sparge", "w4a8_pqa8", "w4a8"):
        assert forbidden_arm not in arm_names

    for arm in MAGI2_RECIPE.quant_arms:
        _assert_opsec_clean(arm.description, context=f"MAGI2_RECIPE arm {arm.name!r}")

    _assert_opsec_clean(MAGI2_RECIPE.notes, context="MAGI2_RECIPE.notes")
    _assert_opsec_clean(
        MAGI2_RECIPE.compact_profile.notes,
        context="MAGI2_RECIPE.compact_profile.notes",
    )
    _assert_opsec_clean(
        json.dumps(MAGI2_VIDEO_VAE_SPEC.to_dict(), sort_keys=True),
        context="MAGI2_VIDEO_VAE_SPEC.to_dict()",
    )
    _assert_opsec_clean(
        json.dumps(MAGI2_AUDIO_VAE_SPEC.to_dict(), sort_keys=True),
        context="MAGI2_AUDIO_VAE_SPEC.to_dict()",
    )
    _assert_opsec_clean(
        json.dumps(M5_ULTRA_256GB_HARDWARE_PROFILE, sort_keys=True),
        context="M5_ULTRA_256GB_HARDWARE_PROFILE",
    )

    # Also check Magi2ExportReport.to_dict() structure offline.
    synthetic_report = Magi2ExportReport(
        model_id=MAGI2_RECIPE.canonical_model_id,
        recipe_name=MAGI2_RECIPE.name,
        arm_name="w6a16_sage2",
        ckpt_dir=Path("/tmp/ckpt"),
        out_dir=Path("/tmp/out"),
        contract_pb_path=Path("/tmp/out/serving_contract.pb"),
        manifest_json_path=Path("/tmp/out/manifest.json"),
        slabs=(
            ExportedSlabRecord(
                slab_id=0,
                layer_index=0,
                name="layer_00.dense",
                relative_path="slabs/layer_00.safetensors",
                source_bytes=16_384,
                aligned_bytes=16_384,
                sha256_hex="0" * 64,
                pin_resident=True,
                tensor_count=1,
                symlinked=True,
            ),
        ),
        total_aligned_bytes=32_768,
        resident_slab_count=1,
        streamed_slab_count=0,
        adapters_shard=Magi2AdapterBundleRecord(
            slab_id=40,
            allocation_name="weights.adapters",
            relative_path="adapters.safetensors",
            source_bytes=16_384,
            byte_length=16_384,
            tensor_count=2,
            sha256_hex="a" * 64,
            pin_resident=True,
            symlinked=True,
        ),
    )
    _assert_opsec_clean(
        json.dumps(synthetic_report.to_dict(), sort_keys=True),
        context="Magi2ExportReport.to_dict()",
    )


def test_magi2_grain_kernel_catalog_verbatim() -> None:
    """Assert 0 prototype `magi2_*`/removed/sparge kernels and 100% verbatim `grain` match."""
    assert MAGI2_GRAIN_KERNEL_DISPATCH, "Kernel dispatch table must be non-empty"

    for ep, (lib, tg) in MAGI2_GRAIN_KERNEL_DISPATCH.items():
        # Zero prototype magi2_* library or entry-point names.
        assert not lib.startswith("magi2_"), f"Prototype library name forbidden: {lib!r}"
        assert not ep.startswith("magi2_"), f"Prototype entry point forbidden: {ep!r}"
        # Zero lossy SpargeAttn or removed W6A8 MoE kernels.
        assert "sparge" not in lib and "sparge" not in ep, (
            f"SpargeAttn must not be wired as a MAGI-2 arm: {(lib, ep)!r}"
        )
        assert "w6a8" not in ep and ep != "moe_w6_quant_act_i8_gs64", (
            f"Removed W6A8 MoE kernel forbidden: {(lib, ep)!r}"
        )
        # Exact match against verified grain (main + #65 + #66 + #68) allowlist.
        assert ep in _VERIFIED_GRAIN_ALLOWLIST, (
            f"Entry point {ep!r} not in verified grain allowlist"
        )
        expected_lib, expected_threads = _VERIFIED_GRAIN_ALLOWLIST[ep]
        assert lib == expected_lib, (
            f"Entry point {ep!r} library {lib!r} != expected {expected_lib!r}"
        )
        assert tg == (expected_threads, 1, 1), (
            f"Entry point {ep!r} TG {tg!r} != expected {(expected_threads, 1, 1)!r}"
        )

    # All helper tuples must be registered in the dispatch table.
    for ep in (
        *MAGI2_SAGE2_PIPELINE_KERNELS,
        *MAGI2_VIDEO_VAE_KERNELS,
        *MAGI2_AUDIO_VAE_KERNELS,
    ):
        assert ep in MAGI2_GRAIN_KERNEL_DISPATCH

    # When `grain.catalog` is importable on PYTHONPATH, dynamically cross-check
    # every library present in the loaded grain catalog verbatim!
    try:
        import grain.catalog as grain_catalog  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return

    loaded_catalog = grain_catalog.KERNEL_CATALOG
    all_entry_points = set(grain_catalog.list_entry_points())
    checked = 0
    for ep, (lib, tg) in MAGI2_GRAIN_KERNEL_DISPATCH.items():
        if lib not in loaded_catalog:
            continue
        spec = loaded_catalog[lib]
        assert ep in spec.entry_points, (
            f"Entry point {ep!r} missing from grain.catalog.KERNEL_CATALOG[{lib!r}]"
        )
        assert ep in all_entry_points, (
            f"Entry point {ep!r} missing from grain.catalog.list_entry_points()"
        )
        assert spec.threads_for_entry_point(ep) == tg[0], (
            f"Entry point {ep!r} TG {tg[0]} != grain catalog {spec.threads_for_entry_point(ep)}"
        )
        checked += 1
    assert checked >= 17, f"Expected to verify at least grain main kernels, checked {checked}"


def test_magi2_safetensors_header_validation(tmp_path: Path) -> None:
    payload = bytes(range(64))
    good_header = json.dumps(
        {"w": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}
    ).encode("utf-8")
    good_path = tmp_path / "good.safetensors"
    good_path.write_bytes(struct.pack("<Q", len(good_header)) + good_header + payload)

    summary = read_safetensors_header(good_path)
    assert summary.tensor_count == 1
    assert summary.file_bytes == 8 + len(good_header) + 64
    assert summary.aligned_bytes == 16_384
    assert not hasattr(summary, "header_bytes")
    assert not hasattr(summary, "sample_keys")

    # Out-of-bounds offset rejected.
    bad_header = json.dumps(
        {"w": {"dtype": "U8", "shape": [128], "data_offsets": [0, 128]}}
    ).encode("utf-8")
    bad_path = tmp_path / "bad.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(bad_header)) + bad_header + payload)
    with pytest.raises(ValueError, match="exceed payload size"):
        read_safetensors_header(bad_path)

    # Truncated file rejected.
    trunc_path = tmp_path / "trunc.safetensors"
    trunc_path.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated"):
        read_safetensors_header(trunc_path)


def test_magi2_build_prepared_artifacts_contract_v4_and_orthogonal_slabs() -> None:
    prep = _require_orthogonal_slabs_smelt()
    from smelt.preparation.contract import _pb_iter_fields
    from smelt.preparation.diffusion import AudioPcmFormat, MediaModality, MediaPixelFormat

    ProgramKind = prep.ProgramKind
    encode_serving_contract_pb = prep.encode_serving_contract_pb

    for arm_name, expected_gu, expected_dn, expected_moe_lib, expected_attn, expected_attn_lib in (
        (
            "w6a16_sage2",
            "moe_w6a16_gu_swiglu_32x64_4sg",
            "moe_w6a16_down_32x64_4sg",
            "moe_w6_affine_gs64",
            "sage2_fa_gqa_sinks_32x256_4sg_d128",
            "sage2_nax",
        ),
        (
            "w6a16_bf16",
            "moe_w6a16_gu_swiglu_32x64_4sg",
            "moe_w6a16_down_32x64_4sg",
            "moe_w6_affine_gs64",
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax",
        ),
        (
            "bf16",
            "gemm_bf16_64x64",
            "gemm_bf16_64x64",
            "gemm_bf16",
            "dit_flash_attn_nax_bf16_d128",
            "dit_flash_attn_nax",
        ),
    ):
        art = build_prepared_artifacts(
            arm_name=arm_name, working_set_bytes=M5_ULTRA_WORKING_SET_BYTES
        )
        contract = art.contract
        assert contract.is_diffusion_only() is True
        assert contract.model_contract_version == 4
        assert "Apple M5 Ultra" in contract.rebuild_manifest.hardware_identity

        # Contract v4 DiffusionDeliveryContract checks
        diff = contract.diffusion
        assert diff is not None
        assert diff.modality is MediaModality.AUDIO_VIDEO
        assert diff.pixel_format is MediaPixelFormat.RGB8
        assert diff.audio_format is AudioPcmFormat.PCM_F32LE
        assert diff.iterations.min_steps == 8
        assert diff.iterations.default_steps == 16
        assert diff.iterations.max_steps == 32
        assert len(diff.buckets) == 3
        assert diff.requires_text_encoder is True
        assert diff.supports_negative_prompt is False

        # Orthogonal superalloy#60 tiered slabs checks (40 layers + 1 pinned weights.adapters)
        assert len(contract.tiered_slabs) == 41
        assert len(contract.slab_staging_allocation_ids) == 2
        adapters_slab = contract.tiered_slabs[40]
        assert adapters_slab.id == 40
        assert adapters_slab.layer_index == 40
        assert adapters_slab.name == "weights.adapters"
        assert adapters_slab.shard_filename == "adapters.safetensors"
        assert adapters_slab.pin_resident is True
        adapters_alloc = art.storage.by_name("weights.adapters")
        assert adapters_slab.byte_length == adapters_alloc.nbytes
        assert adapters_alloc.metadata["tiered_slab_id"] == 40
        assert adapters_alloc.metadata["shard_filename"] == "adapters.safetensors"
        assert art.inspection_summary["adapters_slab"]["slab_id"] == 40

        # Full Contract v4 triad (3 buckets x encode/denoise/decode = 9 programs)
        assert len(art.catalog.programs) == 9
        enc_progs = [p for p in art.catalog.programs if p.kind is ProgramKind.DIFFUSION_ENCODE]
        den_progs = [p for p in art.catalog.programs if p.kind is ProgramKind.DIFFUSION_DENOISE]
        dec_progs = [p for p in art.catalog.programs if p.kind is ProgramKind.DIFFUSION_DECODE]
        assert len(enc_progs) == 3
        assert len(den_progs) == 3
        assert len(dec_progs) == 3

        assert art.inspection_summary["moe_kernels"] == [expected_gu, expected_dn]
        assert art.inspection_summary["attention_kernel"] == expected_attn

        # Every dispatched op across all 9 programs uses 100% verbatim grain libraries/entry points.
        for prog in art.catalog.programs:
            assert prog.state_accesses[0].offset_bytes == contract.continuation.row_bytes
            for op in prog.ops:
                assert op.entry_point in MAGI2_GRAIN_KERNEL_DISPATCH, (
                    f"Unregistered entry point {op.entry_point!r}"
                )
                exp_lib, exp_tg = MAGI2_GRAIN_KERNEL_DISPATCH[op.entry_point]
                assert op.kernel_name == exp_lib
                assert op.tg == exp_tg
                assert not op.kernel_name.startswith("magi2_")
                assert "sparge" not in op.entry_point
                assert "w6a8" not in op.entry_point

        den0 = den_progs[0]
        attn_ops = [op for op in den0.ops if op.entry_point == expected_attn]
        assert len(attn_ops) == 40
        assert all(op.kernel_name == expected_attn_lib and op.tg == (128, 1, 1) for op in attn_ops)

        if arm_name != "bf16":
            gu_ops = [op for op in den0.ops if op.entry_point == expected_gu]
            dn_ops = [op for op in den0.ops if op.entry_point == expected_dn]
            assert len(gu_ops) == 36
            assert len(dn_ops) == 36
            assert all(op.kernel_name == expected_moe_lib and op.tg == (128, 1, 1) for op in gu_ops)
            assert all(op.kernel_name == expected_moe_lib and op.tg == (128, 1, 1) for op in dn_ops)

        # Decode program dispatches verbatim grain#68 3D video VAE + 1D audio VAE kernels.
        dec0_eps = {op.entry_point for op in dec_progs[0].ops}
        assert set(MAGI2_VIDEO_VAE_KERNELS).issubset(dec0_eps)
        assert set(MAGI2_AUDIO_VAE_KERNELS).issubset(dec0_eps)

        # Contract v4 validation + Protobuf roundtrip including orthogonal tags 27 & 28.
        contract.validate(art.storage)
        pb = encode_serving_contract_pb(contract)
        assert len(pb) > 1024
        fields = _pb_iter_fields(pb)
        tag27 = [v for fno, wt, v in fields if fno == 27 and wt == 2]
        tag28 = [v for fno, wt, v in fields if fno == 28 and wt == 2]
        assert len(tag27) == 41
        assert len(tag28) == 1


def test_magi2_cli_plan_subcommand(capsys) -> None:
    _require_orthogonal_slabs_smelt()
    assert get_recipe("magi2", require_implemented=True).name == "magi2"
    rc = cli_main(["plan", "--recipe", "magi2", "--arm", "w6a16_sage2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "recipe=magi2" in out
    assert "arm=w6a16_sage2" in out
    assert "moe_w6a16_gu_swiglu_32x64_4sg" in out
    assert "sage2_fa_gqa_sinks_32x256_4sg_d128" in out
    assert "vae3d_winograd_f2x2_gemm_nax_f16" in out
    assert "vae1d_audio_conv1d_nax_f32" in out
    assert "diffusion_denoise" in out


def _write_synthetic_safetensors(path: Path, payload: bytes, *, key: str = "w") -> None:
    header = json.dumps(
        {
            key: {
                "dtype": "U8",
                "shape": [len(payload)],
                "data_offsets": [0, len(payload)],
            }
        }
    ).encode("utf-8")
    raw = struct.pack("<Q", len(header)) + header + payload
    path.write_bytes(raw)


def _write_aligned_synthetic_safetensors(path: Path, *, seed: int = 0) -> None:
    """Create a valid ``.safetensors`` file whose exact size is 16 KiB."""
    # Pick payload size so that 8 + len(header) + len(payload) == 16_384.
    base_len = 16_000
    header = json.dumps(
        {"w": {"dtype": "U8", "shape": [base_len], "data_offsets": [0, base_len]}}
    ).encode("utf-8")
    exact_payload_len = 16_384 - 8 - len(header)
    header = json.dumps(
        {
            "w": {
                "dtype": "U8",
                "shape": [exact_payload_len],
                "data_offsets": [0, exact_payload_len],
            }
        }
    ).encode("utf-8")
    # Adjust if digit width changed by 1.
    while 8 + len(header) + exact_payload_len != 16_384:
        exact_payload_len = 16_384 - 8 - len(header)
        header = json.dumps(
            {
                "w": {
                    "dtype": "U8",
                    "shape": [exact_payload_len],
                    "data_offsets": [0, exact_payload_len],
                }
            }
        ).encode("utf-8")
    payload = bytes([(seed + i) & 0xFF for i in range(exact_payload_len)])
    raw = struct.pack("<Q", len(header)) + header + payload
    assert len(raw) == 16_384
    path.write_bytes(raw)


def test_magi2_export_diffusion_core_16k_alignment_sha256_and_manifest_opsec(
    tmp_path: Path,
) -> None:
    _require_orthogonal_slabs_smelt()
    from smelt.preparation.contract import _pb_iter_fields

    assert MAGI2_VIDEO_VAE_SPEC.z_dim == 48
    assert MAGI2_AUDIO_VAE_SPEC.sample_rate_hz == 44_100
    assert MAGI2_AUDIO_VAE_SPEC.hop_length == 1024

    # Create a synthetic 40-layer + adapters checkpoint with intentionally unaligned sizes.
    ckpt_dir = tmp_path / "ckpt_q6"
    ckpt_dir.mkdir()
    for layer_idx in range(40):
        payload = bytes([(layer_idx + i) & 0xFF for i in range(64)])
        _write_synthetic_safetensors(ckpt_dir / f"layer_{layer_idx:02d}.safetensors", payload)

    # Missing adapters.safetensors must fail fast before creating out_dir.
    out_missing = tmp_path / "out_missing_adapters"
    with pytest.raises(FileNotFoundError, match="adapters.safetensors"):
        export_magi2_diffusion_core(ckpt_dir=ckpt_dir, out_dir=out_missing)
    assert not out_missing.exists()

    _write_synthetic_safetensors(
        ckpt_dir / "adapters.safetensors",
        bytes([(0xA5 + i) & 0xFF for i in range(128)]),
        key="patchify.weight",
    )

    out_dir = tmp_path / "exported_core"
    report = export_magi2_diffusion_core(
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        arm_name="w6a16_sage2",
        allow_symlink=True,
        compute_sha256=True,
    )
    assert report.arm_name == "w6a16_sage2"
    assert report.model_id == "sand-ai/MAGI-2"
    assert len(report.slabs) == 40
    assert report.adapters_shard is not None
    assert report.adapters_shard.slab_id == 40
    assert report.adapters_shard.allocation_name == "weights.adapters"
    assert report.adapters_shard.relative_path == "adapters.safetensors"
    assert report.adapters_shard.byte_length == 16_384
    assert report.adapters_shard.tensor_count == 1
    assert report.adapters_shard.pin_resident is True
    assert report.adapters_shard.symlinked is False
    adapters_file = out_dir / report.adapters_shard.relative_path
    assert adapters_file.is_file()
    assert adapters_file.stat().st_size == 16_384
    assert (
        report.adapters_shard.sha256_hex
        == hashlib.sha256(adapters_file.read_bytes()).hexdigest()
    )
    assert report.contract_pb_path.is_file()
    assert report.contract_pb_path.stat().st_size > 1024
    pb_fields = _pb_iter_fields(report.contract_pb_path.read_bytes())
    assert len([v for fno, wt, v in pb_fields if fno == 27 and wt == 2]) == 41
    assert report.manifest_json_path.is_file()

    # OpSec gate on the actually exported manifest.json!
    manifest_text = report.manifest_json_path.read_text(encoding="utf-8")
    _assert_opsec_clean(manifest_text, context="exported manifest.json")
    manifest = json.loads(manifest_text)
    assert manifest["arm_name"] == "w6a16_sage2"
    assert len(manifest["slabs"]) == 40
    assert manifest["adapters_shard"] == report.adapters_shard.to_dict()
    assert manifest["video_vae_spec"]["architecture"] == "Wan2.2_VAE"
    assert manifest["audio_vae_spec"]["architecture"] == "EAR_VAE"
    assert manifest["audio_vae_spec"]["hop_length"] == 1024
    assert manifest["audio_vae_spec"]["upsample_strides"] == [8, 4, 4, 4, 2]
    assert "metal_kernels" not in manifest["video_vae_spec"]
    assert "metal_kernels" not in manifest["audio_vae_spec"]

    for slab in report.slabs:
        slab_file = out_dir / slab.relative_path
        assert slab_file.is_file()
        assert slab.aligned_bytes % 16_384 == 0
        assert slab_file.stat().st_size == slab.aligned_bytes
        assert len(slab.sha256_hex) == 64
        assert slab.sha256_hex == hashlib.sha256(slab_file.read_bytes()).hexdigest()
        summary = read_safetensors_header(slab_file)
        assert summary.tensor_count == 1


def test_magi2_export_diffusion_core_no_sha256_and_no_symlink(tmp_path: Path) -> None:
    """Verify ``compute_sha256=False`` and ``allow_symlink=False`` even on aligned shards."""
    _require_orthogonal_slabs_smelt()

    ckpt_dir = tmp_path / "ckpt_aligned"
    ckpt_dir.mkdir()
    for layer_idx in range(40):
        _write_aligned_synthetic_safetensors(
            ckpt_dir / f"layer_{layer_idx:02d}.safetensors",
            seed=layer_idx,
        )
    _write_aligned_synthetic_safetensors(ckpt_dir / "adapters.safetensors", seed=99)

    out_copy = tmp_path / "exported_copy_no_hash"
    report_copy = export_magi2_diffusion_core(
        ckpt_dir=ckpt_dir,
        out_dir=out_copy,
        arm_name="w6a16_bf16",
        allow_symlink=False,
        compute_sha256=False,
    )
    assert len(report_copy.slabs) == 40
    assert report_copy.adapters_shard is not None
    assert report_copy.adapters_shard.sha256_hex == ""
    assert report_copy.adapters_shard.symlinked is False
    assert not (out_copy / "adapters.safetensors").is_symlink()
    assert (out_copy / "adapters.safetensors").stat().st_size == 16_384
    for slab in report_copy.slabs:
        dst = out_copy / slab.relative_path
        assert slab.sha256_hex == ""
        assert slab.symlinked is False
        assert not dst.is_symlink()
        assert dst.stat().st_size == 16_384

    manifest = json.loads(report_copy.manifest_json_path.read_text(encoding="utf-8"))
    _assert_opsec_clean(json.dumps(manifest, sort_keys=True), context="no-sha256 manifest.json")
    assert manifest["adapters_shard"]["sha256_hex"] == ""
    assert manifest["adapters_shard"]["symlinked"] is False

    # Contrast with allow_symlink=True on already-16 KiB-aligned shards: symlinks used.
    out_sym = tmp_path / "exported_symlink_no_hash"
    report_sym = export_magi2_diffusion_core(
        ckpt_dir=ckpt_dir,
        out_dir=out_sym,
        arm_name="w6a16_bf16",
        allow_symlink=True,
        compute_sha256=False,
    )
    assert report_sym.adapters_shard is not None
    assert report_sym.adapters_shard.symlinked is True
    assert report_sym.adapters_shard.sha256_hex == ""
    assert (out_sym / "adapters.safetensors").is_symlink()
    assert all(s.symlinked and s.sha256_hex == "" for s in report_sym.slabs)
