"""Comprehensive offline tests for the generic Dynamic Weight-Patching Adapter Core exporter.

Zero PyTorch / diffusers / transformers / alloys imports; 100% CPU-only pure Python + NumPy.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from diffusion_alloys.components import (
    AdapterTargetSpan,
    LokrPatch,
    LoraPatch,
    bind_adapter_to_base_spans,
    build_adapter_prepared_artifacts,
    export_adapter_core,
    parse_adapter_safetensors,
)
from diffusion_alloys.components import adapter as adapter_mod
from diffusion_alloys.components.adapter import (
    ADAPTER_CORE_PLAN_SCHEMA,
    ADAPTER_GRAIN_KERNELS,
    GRAIN_ADAPTER_FLAG_AB_BF16,
    GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF,
    GRAIN_ADAPTER_LIBRARY,
    GRAIN_ADAPTER_THREADS_PER_TG,
    GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR,
    GRAIN_KERNEL_PATCH_ACCUMULATE_LORA,
    GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64,
    GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64,
    GRAIN_KERNEL_PATCH_BEGIN_BF16,
    GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64,
    GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64,
    GRAIN_KERNEL_PATCH_COMMIT_BF16,
    PATCH_PROTOCOL_PHASES,
    apply_adapter_cohort_f32,
    compute_sqnr_db,
    dequantize_affine_gs64,
    load_base_manifest_spans,
    normalize_adapter_target_key,
    plan_adapter_patch_programs,
    quantize_affine_gs64,
    read_safetensors_f32,
    read_safetensors_header_validated,
)
from diffusion_alloys.components.safetensors_io import (
    SafetensorsReader,
    bf16_bytes_to_f32,
    bf16_roundtrip_f32,
    bf16_u16_to_f32,
    f32_to_bf16_bytes,
    f32_to_bf16_u16,
    sha256_file,
    write_safetensors_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Verbatim `grain#67` `KERNEL_CATALOG["adapter_patch"].entry_points`.
EXPECTED_GRAIN67_ENTRY_POINTS: tuple[str, ...] = (
    "adapter_patch_begin_bf16_to_f32",
    "adapter_patch_begin_affine_w6_gs64_to_f32",
    "adapter_patch_begin_affine_w4_gs64_to_f32",
    "adapter_patch_accumulate_lora_f32",
    "adapter_patch_accumulate_lokr_f32",
    "adapter_patch_commit_f32_to_bf16",
    "adapter_patch_commit_f32_to_affine_w6_gs64",
    "adapter_patch_commit_f32_to_affine_w4_gs64",
)


# ---------------------------------------------------------------------------
# BF16 <-> FP32 pure-NumPy codec & bounds-checked safetensors I/O
# ---------------------------------------------------------------------------


def test_bf16_pure_numpy_codec_accuracy_and_bounds_checked_safetensors(tmp_path: Path) -> None:
    exact_vals = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.5, -2.25, 3.5, 65536.0, -(2.0**-64), 2.0**64, np.inf, -np.inf],
        dtype=np.float32,
    )
    u16 = f32_to_bf16_u16(exact_vals)
    decoded = bf16_u16_to_f32(u16)
    assert np.array_equal(decoded[:-2], exact_vals[:-2])
    assert np.isposinf(decoded[-2]) and np.isneginf(decoded[-1])
    assert np.signbit(decoded[1])
    assert float(bf16_roundtrip_f32(np.array([65504.0], dtype=np.float32))[0]) == 65536.0

    # IEEE-754 RNE tie-to-even check.
    tie_u32 = np.array([0x3F808000, 0x3F818000], dtype="<u4")
    tie_bf16 = f32_to_bf16_u16(tie_u32.view("<f4"))
    assert list(tie_bf16) == [0x3F80, 0x3F82]

    # NaN preservation.
    nan_arr = np.array([np.nan], dtype=np.float32)
    assert np.isnan(bf16_u16_to_f32(f32_to_bf16_u16(nan_arr))[0])

    # Random Gaussian tensor accuracy: BF16 has 7 mantissa bits -> max rel error <= 2^-8.
    rng = np.random.default_rng(42)
    vals = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    raw_bytes = f32_to_bf16_bytes(vals)
    rt = bf16_bytes_to_f32(raw_bytes, vals.shape)
    nonzero = np.abs(vals) > 1e-6
    rel_err = np.abs(rt[nonzero] - vals[nonzero]) / np.abs(vals[nonzero])
    assert float(np.max(rel_err)) <= 2.0**-8 + 1e-6

    # Safetensors mixed-dtype write + pure-NumPy read round-trip.
    st_path = tmp_path / "mixed.safetensors"
    f16_vals = rng.normal(0.0, 0.5, size=(8, 16)).astype(np.float16)
    f32_scalar = np.asarray(16.0, dtype=np.float32)
    nbytes = write_safetensors_numpy(
        st_path,
        {"bf16_w": vals, "f16_w": f16_vals, "alpha": f32_scalar},
        dtype="BF16",
        dtype_overrides={"f16_w": "F16", "alpha": "F32"},
        metadata={"author": "test"},
    )
    assert nbytes == st_path.stat().st_size

    header, header_len, file_bytes = read_safetensors_header_validated(st_path)
    assert header_len > 0 and file_bytes == nbytes
    assert set(header.keys()) == {"__metadata__", "alpha", "bf16_w", "f16_w"}
    reader = SafetensorsReader(st_path)
    assert reader.data_offset == 8 + header_len
    assert sha256_file(st_path) == hashlib.sha256(st_path.read_bytes()).hexdigest()

    loaded, meta, dtypes = read_safetensors_f32(st_path)
    assert meta == {"author": "test"}
    assert dtypes == {"alpha": "F32", "bf16_w": "BF16", "f16_w": "F16"}
    assert np.array_equal(loaded["bf16_w"], rt)
    assert np.array_equal(loaded["f16_w"], f16_vals.astype(np.float32))
    assert float(loaded["alpha"]) == 16.0

    # Bounds-checked header validation rejects truncated payload and out-of-bounds offsets.
    truncated = tmp_path / "truncated.safetensors"
    truncated.write_bytes(st_path.read_bytes()[:-16])
    with pytest.raises(ValueError, match="exceed payload size"):
        read_safetensors_header_validated(truncated)

    bad_len = tmp_path / "bad_len.safetensors"
    bad_header = json.dumps(
        {"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}
    ).encode("utf-8")
    bad_len.write_bytes(struct.pack("<Q", len(bad_header)) + bad_header + bytes(16))
    with pytest.raises(ValueError, match="byte length"):
        read_safetensors_header_validated(bad_len)


# ---------------------------------------------------------------------------
# Prefix normalization across PEFT / Kohya / LyCORIS / Diffusers
# ---------------------------------------------------------------------------


def test_prefix_normalization_peft_kohya_lycoris_and_diffusers() -> None:
    cases = [
        ("transformer.blocks.0.attn.to_q", "blocks.0.attn.to_q.weight"),
        ("dit.blocks.0.attn.to_q.weight", "blocks.0.attn.to_q.weight"),
        ("diffusion_model.blocks.0.attn.to_q", "blocks.0.attn.to_q.weight"),
        ("model.diffusion_model.blocks.0.attn.to_q", "blocks.0.attn.to_q.weight"),
        ("base_model.model.transformer.blocks.0.attn.to_q", "blocks.0.attn.to_q.weight"),
        ("unet.down_blocks.0.attentions.0.to_k", "down_blocks.0.attentions.0.to_k.weight"),
        ("lora_transformer_blocks.0.attn.to_v", "blocks.0.attn.to_v.weight"),
        ("lora_unet_down_blocks_0_to_q", "down_blocks_0_to_q.weight"),
        ("lycoris_blocks_0_ff_net_0_proj", "blocks_0_ff_net_0_proj.weight"),
        ("lora_te_encoder_layers_0_q_proj", "text_encoder.encoder_layers_0_q_proj.weight"),
        ("lora_te1_encoder_layers_0_q_proj", "text_encoder.encoder_layers_0_q_proj.weight"),
        ("lora_te2_encoder_layers_0_q_proj", "text_encoder_2.encoder_layers_0_q_proj.weight"),
        ("lora_te3_encoder_layers_0_q_proj", "text_encoder_3.encoder_layers_0_q_proj.weight"),
    ]
    for raw, expected in cases:
        assert normalize_adapter_target_key(raw) == expected
        assert (
            normalize_adapter_target_key(raw, ensure_weight_suffix=False)
            == expected.removesuffix(".weight")
        )


# ---------------------------------------------------------------------------
# PEFT LoRA, Kohya BF16 LoRA, and LoKR (full + factorized) parsing
# ---------------------------------------------------------------------------


def test_parse_peft_lora_kohya_bf16_lora_and_lokr_deltas(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)

    a_q = rng.normal(0.0, 0.1, size=(8, 128)).astype(np.float32)
    b_q = rng.normal(0.0, 0.1, size=(64, 8)).astype(np.float32)
    a_k = rng.normal(0.0, 0.1, size=(16, 128)).astype(np.float32)
    b_k = rng.normal(0.0, 0.1, size=(64, 16)).astype(np.float32)

    peft_path = tmp_path / "peft_lora.safetensors"
    write_safetensors_numpy(
        peft_path,
        {
            "base_model.model.transformer.blocks.0.attn.to_q.lora_A.weight": a_q,
            "base_model.model.transformer.blocks.0.attn.to_q.lora_B.weight": b_q,
            "dit.blocks.0.attn.to_k.lora_A.default.weight": a_k,
            "dit.blocks.0.attn.to_k.lora_B.default.weight": b_k,
            "dit.blocks.0.attn.to_k.alpha": np.asarray(32.0, dtype=np.float32),
        },
        dtype="F32",
    )
    peft_summary = parse_adapter_safetensors(peft_path)
    assert peft_summary.adapter_kind == "lora"
    assert peft_summary.source_formats == ("peft",)
    assert peft_summary.lora_patch_count == 2
    assert peft_summary.lokr_patch_count == 0
    assert peft_summary.rank_distribution == {8: 1, 16: 1}
    assert peft_summary.total_params == (8 * 128 + 64 * 8) + (16 * 128 + 64 * 16)

    p_q = peft_summary.patch_by_key("blocks.0.attn.to_q.weight")
    assert isinstance(p_q, LoraPatch)
    assert p_q.alpha_scale == pytest.approx(1.0)
    expected_q = (b_q.astype(np.float64) @ a_q.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(p_q.materialize_delta_f32(), expected_q, rtol=1e-6, atol=1e-6)

    p_k = peft_summary.patch_by_key("blocks.0.attn.to_k.weight")
    assert isinstance(p_k, LoraPatch)
    assert p_k.alpha_scale == pytest.approx(2.0)
    expected_k = (2.0 * (b_k.astype(np.float64) @ a_k.astype(np.float64))).astype(np.float32)
    np.testing.assert_allclose(p_k.materialize_delta_f32(), expected_k, rtol=1e-6, atol=1e-6)

    down = rng.normal(0.0, 0.2, size=(12, 128)).astype(np.float32)
    up = rng.normal(0.0, 0.2, size=(64, 12)).astype(np.float32)
    kohya_path = tmp_path / "kohya_bf16.safetensors"
    write_safetensors_numpy(
        kohya_path,
        {
            "lora_transformer_blocks_0_attn_to_v.lora_down.weight": down,
            "lora_transformer_blocks_0_attn_to_v.lora_up.weight": up,
            "lora_transformer_blocks_0_attn_to_v.alpha": np.asarray(6.0, dtype=np.float32),
        },
        dtype="BF16",
        dtype_overrides={"lora_transformer_blocks_0_attn_to_v.alpha": "F32"},
    )
    kohya_summary = parse_adapter_safetensors(kohya_path)
    assert kohya_summary.adapter_kind == "lora"
    assert kohya_summary.source_formats == ("kohya",)
    assert kohya_summary.source_dtypes == {"BF16": 2, "F32": 1}
    p_v = kohya_summary.patches[0]
    assert isinstance(p_v, LoraPatch)
    assert p_v.target_key == "blocks_0_attn_to_v.weight"
    assert p_v.alpha_scale == pytest.approx(0.5)
    down_bf16 = bf16_roundtrip_f32(down)
    up_bf16 = bf16_roundtrip_f32(up)
    expected_v = (0.5 * (up_bf16.astype(np.float64) @ down_bf16.astype(np.float64))).astype(
        np.float32
    )
    np.testing.assert_allclose(p_v.materialize_delta_f32(), expected_v, rtol=1e-6, atol=1e-6)

    w1_full = rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)
    w2_full = rng.normal(0.0, 0.15, size=(8, 16)).astype(np.float32)
    w1_a = rng.normal(0.0, 0.2, size=(8, 4)).astype(np.float32)
    w1_b = rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float32)
    w2_a = rng.normal(0.0, 0.2, size=(8, 4)).astype(np.float32)
    w2_b = rng.normal(0.0, 0.2, size=(4, 16)).astype(np.float32)

    lokr_path = tmp_path / "lycoris_lokr.safetensors"
    write_safetensors_numpy(
        lokr_path,
        {
            "lycoris_blocks_0_attn_to_q.lokr_w1": w1_full,
            "lycoris_blocks_0_attn_to_q.lokr_w2": w2_full,
            "diffusion_model.blocks.0.attn.to_k.lokr_w1_a": w1_a,
            "diffusion_model.blocks.0.attn.to_k.lokr_w1_b": w1_b,
            "diffusion_model.blocks.0.attn.to_k.lokr_w2_a": w2_a,
            "diffusion_model.blocks.0.attn.to_k.lokr_w2_b": w2_b,
            "diffusion_model.blocks.0.attn.to_k.alpha": np.asarray(12.0, dtype=np.float32),
        },
        dtype="F32",
    )
    lokr_summary = parse_adapter_safetensors(lokr_path)
    assert lokr_summary.adapter_kind == "lokr"
    assert lokr_summary.lokr_patch_count == 2
    assert lokr_summary.rank_distribution == {0: 1, 4: 1}

    p_full = lokr_summary.patch_by_key("blocks_0_attn_to_q.weight")
    assert isinstance(p_full, LokrPatch)
    assert p_full.target_shape == (64, 128)
    assert p_full.alpha_scale == pytest.approx(1.0)
    expected_full = np.kron(w1_full.astype(np.float64), w2_full.astype(np.float64)).astype(
        np.float32
    )
    np.testing.assert_allclose(p_full.materialize_delta_f32(), expected_full, rtol=1e-6, atol=1e-6)

    p_fact = lokr_summary.patch_by_key("blocks.0.attn.to_k.weight")
    assert isinstance(p_fact, LokrPatch)
    assert p_fact.target_shape == (64, 128)
    assert p_fact.rank == 4
    assert p_fact.alpha_scale == pytest.approx(3.0)
    expected_fact = (
        3.0
        * np.kron(
            w1_a.astype(np.float64) @ w1_b.astype(np.float64),
            w2_a.astype(np.float64) @ w2_b.astype(np.float64),
        )
    ).astype(np.float32)
    np.testing.assert_allclose(p_fact.materialize_delta_f32(), expected_fact, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# bind_adapter_to_base_spans: matching, staging_nbytes, overlap & strict checks
# ---------------------------------------------------------------------------


def test_bind_adapter_to_base_spans_staging_overlap_and_strict_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    adapter_path = tmp_path / "style_lora.safetensors"
    write_safetensors_numpy(
        adapter_path,
        {
            "transformer.blocks.0.attn.to_q.lora_A.weight": rng.normal(size=(8, 128)).astype(
                np.float32
            ),
            "transformer.blocks.0.attn.to_q.lora_B.weight": rng.normal(size=(64, 8)).astype(
                np.float32
            ),
            "lora_unet_blocks_0_ff_proj_in.lora_down.weight": rng.normal(size=(16, 128)).astype(
                np.float32
            ),
            "lora_unet_blocks_0_ff_proj_in.lora_up.weight": rng.normal(size=(256, 16)).astype(
                np.float32
            ),
            "lora_unet_blocks_0_ff_proj_in.alpha": np.asarray(32.0, dtype=np.float32),
        },
        dtype="BF16",
        dtype_overrides={"lora_unet_blocks_0_ff_proj_in.alpha": "F32"},
    )

    target_span_map = {
        "blocks.0.attn.to_q.weight": AdapterTargetSpan(
            base_allocation_id="slab_00",
            byte_offset=0,
            byte_length=64 * 128 * 2,
            shape=(64, 128),
            dtype="affine_6b_gs64",
            base_payload_sha256="a" * 64,
        ),
        "blocks.0.ff.proj_in.weight": AdapterTargetSpan(
            base_allocation_id="slab_00",
            byte_offset=16384,
            byte_length=256 * 128 * 2,
            shape=(256, 128),
            dtype="affine_6b_gs64",
            base_payload_sha256="b" * 64,
        ),
    }

    plan = bind_adapter_to_base_spans(
        adapter_path,
        target_span_map,
        adapter_name="cinematic-style",
        adapter_scale=0.75,
        base_manifest_id="flux2-klein-q6",
    )
    assert plan.schema_version == ADAPTER_CORE_PLAN_SCHEMA
    assert plan.patch_protocol == PATCH_PROTOCOL_PHASES
    assert plan.matched_patch_count == 2
    assert plan.total_patch_count == 2
    assert not plan.unmatched_targets
    assert not plan.shape_mismatches
    assert plan.cohort_staging_nbytes == 256 * 128 * 4
    assert plan.base_allocation_ids == ("slab_00",)
    span_by_key = {s.target_key: s for s in plan.spans}
    assert span_by_key["blocks.0.ff.proj_in.weight"].alpha_scale == pytest.approx(2.0)
    assert span_by_key["blocks.0.ff.proj_in.weight"].effective_scale == pytest.approx(1.5)
    assert span_by_key["blocks.0.attn.to_q.weight"].effective_scale == pytest.approx(0.75)

    # Reject overlapping base weight spans on the same allocation.
    overlapping_map = {
        "blocks.0.attn.to_q.weight": AdapterTargetSpan(
            base_allocation_id=1,
            byte_offset=0,
            byte_length=16_384,
            shape=(64, 128),
            dtype="bf16",
            base_payload_sha256="a" * 64,
        ),
        "blocks.0.ff.proj_in.weight": AdapterTargetSpan(
            base_allocation_id=1,
            byte_offset=8_192,
            byte_length=65_536,
            shape=(256, 128),
            dtype="bf16",
            base_payload_sha256="b" * 64,
        ),
    }
    with pytest.raises(ValueError, match="Overlapping base weight spans"):
        bind_adapter_to_base_spans(adapter_path, overlapping_map, strict=True)

    # Strict mode rejects unmatched target AND shape mismatch.
    bad_span_map = {
        "blocks.0.attn.to_q.weight": AdapterTargetSpan(
            base_allocation_id="slab_00",
            byte_offset=0,
            byte_length=32 * 128 * 2,
            shape=(32, 128),
            dtype="bf16",
            base_payload_sha256="c" * 64,
        ),
    }
    with pytest.raises(ValueError, match="1 unmatched target.*1 shape mismatch"):
        bind_adapter_to_base_spans(adapter_path, bad_span_map, strict=True)

    relaxed = bind_adapter_to_base_spans(adapter_path, bad_span_map, strict=False)
    assert relaxed.matched_patch_count == 0
    assert len(relaxed.unmatched_targets) == 1
    assert len(relaxed.shape_mismatches) == 1
    assert relaxed.unmatched_targets[0].reason == "unmatched_target"
    assert relaxed.shape_mismatches[0].reason == "shape_mismatch"


# ---------------------------------------------------------------------------
# Verbatim `grain#67` kernel catalog & ABI struct packing parity
# ---------------------------------------------------------------------------


def _make_all_formats_adapter_fixture(
    tmp_path: Path,
    *,
    base_alloc_ids: tuple[int, int, int, int, int, int, int] = (1, 2, 3, 4, 5, 6, 7),
) -> tuple[Path, dict[str, AdapterTargetSpan]]:
    rng = np.random.default_rng(314)
    ckpt_path = tmp_path / "all_formats_adapter.safetensors"
    write_safetensors_numpy(
        ckpt_path,
        {
            # 1. BF16 target + 2D LoRA
            "transformer.blocks.0.attn.to_q.lora_A.weight": rng.normal(size=(8, 128)).astype(
                np.float32
            ),
            "transformer.blocks.0.attn.to_q.lora_B.weight": rng.normal(size=(64, 8)).astype(
                np.float32
            ),
            # 2. Affine W6 gs=64 target + batched 3D LoRA (G=3)
            "transformer.blocks.0.mlp.mod_proj.lora_A.weight": rng.normal(
                size=(3, 4, 128)
            ).astype(np.float32),
            "transformer.blocks.0.mlp.mod_proj.lora_B.weight": rng.normal(
                size=(3, 32, 4)
            ).astype(np.float32),
            # 3. Affine W4 gs=64 target + factorized LoKR
            "diffusion_model.blocks.0.attn.to_v.lokr_w1_a": rng.normal(size=(8, 4)).astype(
                np.float32
            ),
            "diffusion_model.blocks.0.attn.to_v.lokr_w1_b": rng.normal(size=(4, 8)).astype(
                np.float32
            ),
            "diffusion_model.blocks.0.attn.to_v.lokr_w2": rng.normal(size=(8, 16)).astype(
                np.float32
            ),
        },
        dtype="BF16",
    )

    a1, a2, a3, a4, a5, a6, a7 = base_alloc_ids
    span_map = {
        "blocks.0.attn.to_q.weight": AdapterTargetSpan(
            base_allocation_id=a1,
            byte_offset=0,
            byte_length=64 * 128 * 2,
            shape=(64, 128),
            dtype="bf16",
            base_payload_sha256="1" * 64,
        ),
        "blocks.0.mlp.mod_proj.weight": AdapterTargetSpan(
            base_allocation_id=a2,
            byte_offset=0,
            byte_length=96 * (128 // 64) * 12 * 4,
            shape=(96, 128),
            dtype="affine_6b_gs64",
            base_payload_sha256="2" * 64,
            scales_allocation_id=a3,
            scales_byte_offset=0,
            scales_byte_length=96 * (128 // 64) * 2,
            scales_payload_sha256="3" * 64,
            biases_allocation_id=a4,
            biases_byte_offset=0,
            biases_byte_length=96 * (128 // 64) * 2,
            biases_payload_sha256="4" * 64,
        ),
        "blocks.0.attn.to_v.weight": AdapterTargetSpan(
            base_allocation_id=a5,
            byte_offset=0,
            byte_length=64 * (128 // 64) * 8 * 4,
            shape=(64, 128),
            dtype="affine_4b_gs64",
            base_payload_sha256="5" * 64,
            scales_allocation_id=a6,
            scales_byte_offset=0,
            scales_byte_length=64 * (128 // 64) * 2,
            scales_payload_sha256="6" * 64,
            biases_allocation_id=a7,
            biases_byte_offset=0,
            biases_byte_length=64 * (128 // 64) * 2,
            biases_payload_sha256="7" * 64,
        ),
    }
    return ckpt_path, span_map


def test_patch_program_specs_use_100_percent_verbatim_grain67_kernels(tmp_path: Path) -> None:
    assert ADAPTER_GRAIN_KERNELS == EXPECTED_GRAIN67_ENTRY_POINTS
    assert GRAIN_ADAPTER_LIBRARY == "adapter_patch"
    assert GRAIN_ADAPTER_THREADS_PER_TG == 128

    ckpt_path, span_map = _make_all_formats_adapter_fixture(tmp_path)

    summary = parse_adapter_safetensors(ckpt_path)
    plan = bind_adapter_to_base_spans(summary, span_map, adapter_name="all-kernels")
    programs = plan_adapter_patch_programs(plan, summary, packed_dtype="BF16")
    assert len(programs) == 9  # 3 targets * (BEGIN, ACCUMULATE, COMMIT)

    emitted_eps = {d.entry_point for prog in programs for d in prog.dispatches}
    assert emitted_eps == set(EXPECTED_GRAIN67_ENTRY_POINTS)

    for prog in programs:
        for disp in prog.dispatches:
            assert disp.library == GRAIN_ADAPTER_LIBRARY
            assert disp.tg == (128, 1, 1)
            if disp.entry_point in (
                GRAIN_KERNEL_PATCH_BEGIN_BF16,
                GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64,
                GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64,
                GRAIN_KERNEL_PATCH_COMMIT_BF16,
                GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64,
                GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64,
            ):
                assert len(disp.params_bytes) == 32
                n, k, w_stride, st_stride, sc_stride, gs, flags, pad0 = struct.unpack(
                    "<8I", disp.params_bytes
                )
                assert n > 0 and k == 128 and st_stride == 128 and flags == 0 and pad0 == 0
                if "bf16" in disp.entry_point:
                    assert w_stride == 128 and sc_stride == 0 and gs == 0
                elif "w6" in disp.entry_point:
                    assert w_stride == 24 and sc_stride == 2 and gs == 64
                else:
                    assert w_stride == 16 and sc_stride == 2 and gs == 64
            elif disp.entry_point == GRAIN_KERNEL_PATCH_ACCUMULATE_LORA:
                assert len(disp.params_bytes) == 48
                n, k, rank, st_stride, b_stride, a_stride, flags, sc_idx, scale, p0, p1, p2 = (
                    struct.unpack("<8If3I", disp.params_bytes)
                )
                assert k == 128 and st_stride == 128 and b_stride == rank and a_stride == 128
                assert flags == (GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF | GRAIN_ADAPTER_FLAG_AB_BF16)
                assert sc_idx == 0 and scale == pytest.approx(1.0) and (p0, p1, p2) == (0, 0, 0)
            elif disp.entry_point == GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR:
                assert len(disp.params_bytes) == 48
                n1, n2, k1, k2, st_stride, w1_s, w2_s, flags, sc_idx, p0, scale, p1 = (
                    struct.unpack("<10IfI", disp.params_bytes)
                )
                assert (n1, n2, k1, k2) == (8, 8, 8, 16)
                assert st_stride == 128 and w1_s == 8 and w2_s == 16
                assert flags == (GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF | GRAIN_ADAPTER_FLAG_AB_BF16)
                assert sc_idx == 0 and scale == pytest.approx(1.0) and (p0, p1) == (0, 0)

    # Verify batched 3D LoRA emitted 3 group dispatches with contiguous FP32 staging offsets.
    mod_acc = [
        p
        for p in programs
        if p.patch_target == "blocks.0.mlp.mod_proj.weight" and p.phase == "PATCH_ACCUMULATE"
    ][0]
    assert len(mod_acc.dispatches) == 3
    assert [d.staging_byte_offset for d in mod_acc.dispatches] == [
        0,
        32 * 128 * 4,
        64 * 128 * 4,
    ]
    assert [d.factor_group_index for d in mod_acc.dispatches] == [0, 1, 2]


def test_build_adapter_prepared_artifacts_missing_smelt_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_path, span_map = _make_all_formats_adapter_fixture(tmp_path)
    summary = parse_adapter_safetensors(ckpt_path)
    monkeypatch.setitem(sys.modules, "smelt.preparation", None)
    with pytest.raises(RuntimeError, match="superalloy#64"):
        build_adapter_prepared_artifacts(
            summary,
            span_map,
            base_model_identity="base-diffusion-v1",
            adapter_name="all-kernels",
        )


def test_build_adapter_prepared_artifacts_superalloy64_contract(tmp_path: Path) -> None:
    try:
        from smelt.components.capacity import ProgramKind
        from smelt.preparation import (
            AdapterInfoSpec,
            ValueSourceKind,
            encode_serving_contract_pb,
        )
    except ImportError:
        pytest.skip("requires superalloy#64 (AdapterInfoSpec / ProgramKind.PATCH_BEGIN)")
    if (
        AdapterInfoSpec is None
        or not hasattr(ProgramKind, "PATCH_BEGIN")
        or not hasattr(ValueSourceKind, "ADAPTER_SCALE")
    ):
        pytest.skip("requires superalloy#64 (AdapterInfoSpec / ProgramKind.PATCH_BEGIN)")

    # Verify both dense low base IDs (1..7) and sparse/high base IDs (>4096) produce
    # disjoint local + staging allocation IDs and pass full contract validation + protobuf encode.
    for sub, base_ids in (
        ("dense_low", (1, 2, 3, 4, 5, 6, 7)),
        ("sparse_high", (1, 3, 10_000, 10_001, 50_000, 50_001, 50_002)),
    ):
        sub_dir = tmp_path / sub
        sub_dir.mkdir()
        ckpt_path, span_map = _make_all_formats_adapter_fixture(sub_dir, base_alloc_ids=base_ids)
        summary = parse_adapter_safetensors(ckpt_path)
        art = build_adapter_prepared_artifacts(
            summary,
            span_map,
            base_model_identity="base-diffusion-v1",
            adapter_name=f"all-kernels-{sub}",
            adapter_scale=0.75,
            packed_dtype="BF16",
        )
        assert art.contract.is_adapter_core() is True
        assert len(art.catalog.programs) == 9
        assert len(art.contract.adapter_base_spans) == 7  # 1 bf16 + 3 w6 + 3 w4
        local_ids = {rec.id for rec in art.storage.exportable_allocations()}
        assert local_ids.isdisjoint(set(base_ids))
        assert art.contract.adapter.staging_allocation_id not in local_ids
        assert art.contract.adapter.staging_allocation_id not in set(base_ids)
        art.contract.validate(art.storage)
        pb = encode_serving_contract_pb(art.contract)
        assert len(pb) > 0


# ---------------------------------------------------------------------------
# Multi-adapter FP32 cohort stacking vs sequential requantization on affine_6b_gs64
# ---------------------------------------------------------------------------


def test_apply_adapter_cohort_f32_beats_sequential_requantization_and_guards_uint16() -> None:
    rng = np.random.default_rng(2027)
    n_out, k_in = 64, 128
    base_f32 = rng.normal(0.0, 0.08, size=(n_out, k_in)).astype(np.float32)
    base_q6 = quantize_affine_gs64(base_f32, bits=6, group_size=64)
    base_deq_f64 = dequantize_affine_gs64(base_q6).astype(np.float64)

    cohort: list[tuple[LoraPatch | LokrPatch, float]] = []
    for idx in range(4):
        rank = 8
        a = rng.normal(0.0, 0.035, size=(rank, k_in)).astype(np.float32)
        b = rng.normal(0.0, 0.035, size=(n_out, rank)).astype(np.float32)
        cohort.append(
            (LoraPatch("blocks.0.attn.to_q.weight", a, b, alpha_scale=1.0), 0.6 + 0.1 * idx)
        )

    lokr = LokrPatch(
        target_key="blocks.0.attn.to_q.weight",
        w1=None,
        w1_a=rng.normal(0.0, 0.12, size=(8, 4)).astype(np.float32),
        w1_b=rng.normal(0.0, 0.12, size=(4, 8)).astype(np.float32),
        w2=rng.normal(0.0, 0.08, size=(8, 16)).astype(np.float32),
        w2_a=None,
        w2_b=None,
        alpha_scale=0.5,
    )
    cohort.append((lokr, 0.8))

    exact_target_f64 = base_deq_f64.copy()
    for patch, scale in cohort:
        exact_target_f64 += patch.materialize_delta_f64(scale=scale)

    cohort_res = apply_adapter_cohort_f32(
        base_q6,
        cohort,
        weight_format="affine_6b_gs64",
        group_size=64,
    )
    assert cohort_res.phases_executed == PATCH_PROTOCOL_PHASES
    assert cohort_res.staging_nbytes == n_out * k_in * 4
    assert cohort_res.patch_count == 5
    assert cohort_res.committed_affine is not None
    assert cohort_res.committed_affine.bits == 6
    assert compute_sqnr_db(exact_target_f64, cohort_res.staged_f32) > 120.0

    seq_q = base_q6
    for patch, scale in cohort:
        step_res = apply_adapter_cohort_f32(
            seq_q,
            [(patch, scale)],
            weight_format="affine_6b_gs64",
            group_size=64,
        )
        assert step_res.committed_affine is not None
        seq_q = step_res.committed_affine
    seq_f32 = dequantize_affine_gs64(seq_q)

    sqnr_cohort = compute_sqnr_db(exact_target_f64, cohort_res.committed_f32)
    sqnr_sequential = compute_sqnr_db(exact_target_f64, seq_f32)
    assert sqnr_cohort > 33.0
    assert sqnr_cohort > sqnr_sequential + 2.5

    res_q4 = apply_adapter_cohort_f32(base_q6, cohort, weight_format="affine_4b_gs64")
    assert res_q4.committed_affine is not None and res_q4.committed_affine.bits == 4
    assert compute_sqnr_db(exact_target_f64, res_q4.committed_f32) > 20.0

    res_bf16 = apply_adapter_cohort_f32(base_f32, cohort, weight_format="bf16")
    assert res_bf16.committed_bf16_u16 is not None
    assert res_bf16.committed_bf16_u16.dtype == np.uint16
    assert (
        compute_sqnr_db(
            base_f32.astype(np.float64)
            + sum(p.materialize_delta_f64(scale=s) for p, s in cohort),
            res_bf16.committed_f32,
        )
        > 48.0
    )

    # Regression guard: raw uint16 BF16 bits must be rejected for non-bf16 formats.
    raw_u16 = f32_to_bf16_u16(base_f32)
    with pytest.raises(ValueError, match="uint16 base_weight is only valid for weight_format='bf16'"):
        apply_adapter_cohort_f32(raw_u16, cohort, weight_format="f32")


# ---------------------------------------------------------------------------
# Python API export_adapter_core round-trip, OpSec audit, & subprocess isolation
# ---------------------------------------------------------------------------


def test_export_adapter_core_roundtrip_opsec_and_subprocess_isolation(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    adapter_path = tmp_path / "portrait_lora.safetensors"
    write_safetensors_numpy(
        adapter_path,
        {
            "transformer.blocks.0.attn.to_q.lora_A.weight": rng.normal(
                0.0, 0.05, size=(8, 128)
            ).astype(np.float32),
            "transformer.blocks.0.attn.to_q.lora_B.weight": rng.normal(
                0.0, 0.05, size=(64, 8)
            ).astype(np.float32),
            "transformer.blocks.0.attn.to_q.alpha": np.asarray(16.0, dtype=np.float32),
            "lycoris_blocks_0_attn_to_v.lokr_w1": rng.normal(0.0, 0.1, size=(8, 8)).astype(
                np.float32
            ),
            "lycoris_blocks_0_attn_to_v.lokr_w2": rng.normal(0.0, 0.1, size=(8, 16)).astype(
                np.float32
            ),
        },
        dtype="BF16",
        dtype_overrides={"transformer.blocks.0.attn.to_q.alpha": "F32"},
    )

    base_manifest_path = tmp_path / "base_manifest.json"
    base_manifest_path.write_text(
        json.dumps(
            {
                "manifest_id": "z-image-turbo-q6",
                "spans": {
                    "blocks.0.attn.to_q.weight": {
                        "base_allocation_id": "weights.dit.0",
                        "byte_offset": 0,
                        "byte_length": 64 * 128 * 2,
                        "shape": [64, 128],
                        "dtype": "affine_6b_gs64",
                        "base_payload_sha256": "1" * 64,
                    },
                    "blocks.0.attn.to_v.weight": {
                        "base_allocation_id": "weights.dit.0",
                        "byte_offset": 16384,
                        "byte_length": 64 * 128 * 2,
                        "shape": [64, 128],
                        "dtype": "affine_6b_gs64",
                        "base_payload_sha256": "2" * 64,
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    spans, manifest_id = load_base_manifest_spans(base_manifest_path)
    assert manifest_id == "z-image-turbo-q6"
    assert len(spans) == 2

    out_dir = tmp_path / "exported_adapter"
    report = export_adapter_core(
        adapter_path=adapter_path,
        base_manifest_path=base_manifest_path,
        out_dir=out_dir,
        adapter_name="portrait-v1",
        adapter_scale=0.85,
        packed_dtype="BF16",
    )
    assert report.plan_json_path.is_file()
    assert report.weights_safetensors_path.is_file()

    plan_text = report.plan_json_path.read_text(encoding="utf-8")
    disk_plan = json.loads(plan_text)
    assert disk_plan == report.plan.to_dict()
    assert disk_plan["adapter_name"] == "portrait-v1"
    assert disk_plan["adapter_kind"] == "mixed"
    assert disk_plan["adapter_scale"] == pytest.approx(0.85)
    assert disk_plan["matched_patch_count"] == 2
    assert disk_plan["cohort_staging_nbytes"] == 64 * 128 * 4
    assert disk_plan["packed_weights_dtype"] == "BF16"
    assert (
        disk_plan["packed_weights_sha256"]
        == hashlib.sha256(report.weights_safetensors_path.read_bytes()).hexdigest()
    )

    # OpSec check: exported public plan JSON & user-facing docstrings must never leak
    # internal grain kernel names, tile/threadgroup sizes, or hardware roofline numbers.
    forbidden_opsec_tokens = (
        *EXPECTED_GRAIN67_ENTRY_POINTS,
        "32x64",
        "32x128",
        "32x256",
        "128T",
        "GB/s",
        "TOPS",
        "TFLOPS",
        "eff TF",
    )
    for token in forbidden_opsec_tokens:
        assert token not in plan_text, f"OpSec leak {token!r} found in exported adapter_plan.json"
        assert token not in (adapter_mod.__doc__ or ""), (
            f"OpSec leak {token!r} found in adapter module docstring"
        )
        for fn in (
            parse_adapter_safetensors,
            bind_adapter_to_base_spans,
            build_adapter_prepared_artifacts,
            export_adapter_core,
        ):
            assert token not in (fn.__doc__ or ""), (
                f"OpSec leak {token!r} found in {fn.__name__} docstring"
            )

    # Reload exported adapter_weights.safetensors cleanly via pure-NumPy parser.
    reloaded = parse_adapter_safetensors(report.weights_safetensors_path)
    assert reloaded.adapter_kind == "mixed"
    assert reloaded.lora_patch_count == 1
    assert reloaded.lokr_patch_count == 1
    assert reloaded.patch_by_key("blocks.0.attn.to_q.weight").alpha_scale == pytest.approx(2.0)
    assert reloaded.patch_by_key("blocks.0.attn.to_v.weight").alpha_scale == pytest.approx(1.0)
    assert reloaded.metadata["adapter_name"] == "portrait-v1"

    # Also test F32 packing and verify unsupported F16 is rejected so every exported
    # plan is consumable by plan_adapter_patch_programs & build_adapter_prepared_artifacts.
    report_f32 = export_adapter_core(
        adapter_path=adapter_path,
        base_manifest_path=base_manifest_path,
        out_dir=tmp_path / "exported_f32",
        packed_dtype="f32",
    )
    assert report_f32.plan.packed_weights_dtype == "F32"
    reloaded_f32 = parse_adapter_safetensors(report_f32.weights_safetensors_path)
    assert len(plan_adapter_patch_programs(report_f32.plan, reloaded_f32, packed_dtype="F32")) == 6

    for bad_dtype in ("F16", "f16"):
        with pytest.raises(ValueError, match="packed_dtype must be 'BF16' or 'F32'"):
            export_adapter_core(
                adapter_path=adapter_path,
                base_manifest_path=base_manifest_path,
                out_dir=tmp_path / f"exported_{bad_dtype}",
                packed_dtype=bad_dtype,
            )

    # Clean subprocess check: offline export must NEVER import heavy ML, sibling, or smelt modules.
    out_sub = tmp_path / "exported_sub"
    probe = (
        "import sys; "
        "from diffusion_alloys.components import export_adapter_core; "
        f"rep = export_adapter_core(adapter_path={str(adapter_path)!r}, "
        f"base_manifest_path={str(base_manifest_path)!r}, out_dir={str(out_sub)!r}); "
        "assert rep.plan.matched_patch_count == 2; "
        "leaked = [m for m in ('torch', 'diffusers', 'transformers', 'alloys', 'smelt') "
        "if m in sys.modules]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess offline adapter export isolation failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Validation error checks & batched 3D LoRA + metadata scale loading
# ---------------------------------------------------------------------------


def test_adapter_parser_validation_errors(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete.safetensors"
    write_safetensors_numpy(
        incomplete,
        {"transformer.blocks.0.attn.to_q.lora_A.weight": np.zeros((4, 16), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="Incomplete LoRA patch"):
        parse_adapter_safetensors(incomplete)

    rank_bad = tmp_path / "rank_bad.safetensors"
    write_safetensors_numpy(
        rank_bad,
        {
            "transformer.blocks.0.attn.to_q.lora_A.weight": np.zeros((4, 16), dtype=np.float32),
            "transformer.blocks.0.attn.to_q.lora_B.weight": np.zeros((16, 8), dtype=np.float32),
        },
    )
    with pytest.raises(ValueError, match="rank/shape mismatch"):
        parse_adapter_safetensors(rank_bad)

    dup_prefix = tmp_path / "dup_prefix.safetensors"
    write_safetensors_numpy(
        dup_prefix,
        {
            "transformer.blocks.0.attn.to_q.lora_A.weight": np.zeros((4, 16), dtype=np.float32),
            "dit.blocks.0.attn.to_q.lora_B.weight": np.zeros((16, 4), dtype=np.float32),
        },
    )
    with pytest.raises(ValueError, match="Conflicting adapter prefixes"):
        parse_adapter_safetensors(dup_prefix)

    unknown = tmp_path / "unknown.safetensors"
    write_safetensors_numpy(
        unknown,
        {"transformer.blocks.0.attn.to_q.hada_w1_a": np.zeros((4, 16), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="Unrecognized or unsupported adapter tensor key"):
        parse_adapter_safetensors(unknown)

    # Dead aliases removed (R1-S2).
    for removed in ("_sha256_file", "load_adapter_patches", "plan_adapter_core"):
        assert not hasattr(adapter_mod, removed)

    # Mismatched LoKR bottleneck ranks when both w1 and w2 are factorized (R1-N4).
    lokr_mismatch = tmp_path / "lokr_rank_mismatch.safetensors"
    write_safetensors_numpy(
        lokr_mismatch,
        {
            "diffusion_model.blocks.0.attn.to_k.lokr_w1_a": np.ones((8, 4), dtype=np.float32),
            "diffusion_model.blocks.0.attn.to_k.lokr_w1_b": np.ones((4, 8), dtype=np.float32),
            "diffusion_model.blocks.0.attn.to_k.lokr_w2_a": np.ones((8, 6), dtype=np.float32),
            "diffusion_model.blocks.0.attn.to_k.lokr_w2_b": np.ones((6, 16), dtype=np.float32),
        },
        dtype="F32",
    )
    with pytest.raises(ValueError, match="mismatched factorized bottleneck ranks"):
        parse_adapter_safetensors(lokr_mismatch)

    # Non-finite weight guard in quantize_affine_gs64 (R1-SF5).
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_w = np.zeros((4, 64), dtype=np.float32)
        bad_w[1, 17] = bad_val
        with pytest.raises(ValueError, match="non-finite weights"):
            quantize_affine_gs64(bad_w, bits=6)
        with pytest.raises(ValueError, match="non-finite weights"):
            quantize_affine_gs64(bad_w, bits=4)

    ok_adapter = tmp_path / "ok.safetensors"
    write_safetensors_numpy(
        ok_adapter,
        {
            "transformer.blocks.0.attn.to_q.lora_A.weight": np.ones((4, 64), dtype=np.float32),
            "transformer.blocks.0.attn.to_q.lora_B.weight": np.ones((32, 4), dtype=np.float32),
        },
    )
    list_manifest = tmp_path / "list_manifest.json"
    list_manifest.write_text(
        json.dumps(
            {
                "core_id": "test-core",
                "target_spans": [
                    {
                        "target_key": "blocks.0.attn.to_q.weight",
                        "base_allocation_id": 1,
                        "byte_offset": 0,
                        "byte_length": 32 * 64 * 2,
                        "shape": [32, 64],
                        "dtype": "bf16",
                        "base_payload_sha256": "f" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = export_adapter_core(
        adapter_path=ok_adapter,
        base_manifest_path=list_manifest,
        out_dir=tmp_path / "list_out",
    )
    assert report.plan.matched_patch_count == 1
    assert report.plan.base_allocation_ids == (1,)


def test_batched_3d_lora_and_metadata_scale_loading(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    a_single = rng.normal(0.0, 0.05, size=(1, 8, 32)).astype(np.float32)
    b_single = rng.normal(0.0, 0.05, size=(1, 48, 8)).astype(np.float32)
    a_mod = rng.normal(0.0, 0.05, size=(3, 8, 32)).astype(np.float32)
    b_mod = rng.normal(0.0, 0.05, size=(3, 16, 8)).astype(np.float32)

    ckpt = tmp_path / "batched_lora.safetensors"
    write_safetensors_numpy(
        ckpt,
        {
            "block.layers.2.attention.linear_qkv.lora_A.weight": a_single,
            "block.layers.2.attention.linear_qkv.lora_B.weight": b_single,
            "block.layers.2.mlp.modality_gate_up_proj.lora_A.weight": a_mod,
            "block.layers.2.mlp.modality_gate_up_proj.lora_B.weight": b_mod,
        },
        dtype="BF16",
        metadata={"lora_rank": "8", "lora_alpha": "2", "scale": "0.25"},
    )

    summary = parse_adapter_safetensors(ckpt)
    assert summary.adapter_kind == "lora"
    assert summary.lora_patch_count == 2
    assert summary.rank_distribution == {8: 2}

    p_qkv = summary.patch_by_key("block.layers.2.attention.linear_qkv.weight")
    assert isinstance(p_qkv, LoraPatch)
    assert p_qkv.groups == 1
    assert p_qkv.lora_a.ndim == 2
    assert p_qkv.target_shape == (48, 32)
    assert p_qkv.alpha_scale == pytest.approx(0.25)

    p_mod = summary.patch_by_key("block.layers.2.mlp.modality_gate_up_proj.weight")
    assert isinstance(p_mod, LoraPatch)
    assert p_mod.groups == 3
    assert p_mod.lora_a.ndim == 3
    assert p_mod.target_shape == (48, 32)
    assert p_mod.alpha_scale == pytest.approx(0.25)

    expected_mod = 0.25 * np.vstack(
        [
            p_mod.lora_b[g].astype(np.float64) @ p_mod.lora_a[g].astype(np.float64)
            for g in range(3)
        ]
    )
    np.testing.assert_allclose(p_mod.materialize_delta_f64(), expected_mod, rtol=1e-12, atol=1e-12)
