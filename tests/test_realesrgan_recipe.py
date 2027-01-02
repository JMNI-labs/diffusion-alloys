"""Comprehensive CPU-only unit & integration tests for the ``RealESRGAN_x2plus`` recipe.

Covers:
1. Recipe registry, arm metadata, and strict offline import isolation.
2. Exact FP64 NumPy Winograd F(2x2, 3x3) equivalence against direct 2D spatial
   convolution (< 1e-12 FP64 error) and bit-exact parity with the C++
   ``esrgan_x2_metal4.mm::transform_wino_weight_f32_to_f16`` layout.
3. Pure-NumPy bounds-checked ``.safetensors`` reader (F32/F16/BF16 support and
   rejection of corrupt headers, OOB offsets, truncated files, and size mismatches).
4. Workspace & tiling planner math across 540p->1080p, 720p->1440p, 1080p->4K,
   and odd input dimensions.
5. Contract-v4 ``build_realesrgan_prepared_artifacts`` validation & protobuf
   roundtrip against ``smelt.preparation`` (when installed).
6. Full synthetic 351-conv-layer (702-tensor) export roundtrip, exact slab
   offset parity between exporter and Contract-v4 operands, and non-overlapping
   DECODE scratch buffer verification.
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

from diffusion_alloys.cli import main as cli_main
from diffusion_alloys.components.safetensors_io import (
    SafetensorsReader,
    f32_to_bf16_bytes,
    write_simple_safetensors,
)
from diffusion_alloys.recipes import (
    REALESRGAN_X2PLUS_RECIPE,
    DiffusionModality,
    DiffusionRecipeStatus,
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    get_recipe,
)
from diffusion_alloys.recipes.realesrgan import (
    GRAIN_KERNEL_CONV_FIRST,
    GRAIN_KERNEL_CONV_LAST_BLEND,
    GRAIN_KERNEL_INPUT_TO_RGB,
    GRAIN_KERNEL_LANCZOS4_H,
    GRAIN_KERNEL_WINO_GEMM_N32,
    GRAIN_KERNEL_WINO_GEMM_N64,
    GRAIN_KERNEL_WINO_IN,
    GRAIN_KERNEL_WINO_OUT,
    GRAIN_WINO2D_LIBRARY,
    REALESRGAN_DEFAULT_LANCZOS_BLEND,
    REALESRGAN_GRAIN_KERNELS,
    REALESRGAN_SLAB_SCHEMA_VERSION,
    REALESRGAN_X2PLUS_GEOMETRY,
    build_realesrgan_prepared_artifacts,
    compute_realesrgan_slab_layout,
    direct_conv2d_3x3_pad1_fp64,
    expected_realesrgan_wino_layers,
    export_realesrgan_x2plus,
    pack_realesrgan_x2plus_slab,
    plan_realesrgan_x2plus,
    read_safetensors_checked,
    transpose_conv_last_weight,
    winograd_conv2d_f2x2_3x3_fp64,
    winograd_transform_weights_f16,
    winograd_transform_weights_f64,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers for writing synthetic safetensors fixtures (reusing safetensors_io)
# ---------------------------------------------------------------------------


def _pack_tensor_entry(dtype_tag: str, arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
    if dtype_tag == "BF16":
        raw = f32_to_bf16_bytes(arr)
    elif dtype_tag == "F16":
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
    elif dtype_tag == "F32":
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    else:
        raise ValueError(f"Unsupported fixture dtype {dtype_tag}")
    return (dtype_tag, tuple(int(d) for d in arr.shape), raw)


def _write_synthetic_full_realesrgan_safetensors(
    path: Path,
    *,
    dtype_tag: str = "F16",
) -> None:
    """Create a complete 351-conv-layer (702-tensor) RealESRGAN_x2plus safetensors file."""
    rng = np.random.default_rng(20270102)
    geom = REALESRGAN_X2PLUS_GEOMETRY

    # Reuse compact deterministic patterns for speed while keeping distinct per-layer values.
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def _add_conv(prefix: str, cin: int, cout: int, scale: float) -> None:
        w = (rng.standard_normal((cout, cin, 3, 3)) * scale).astype(np.float32)
        b = (rng.standard_normal((cout,)) * 0.01).astype(np.float32)
        tensors[f"{prefix}.weight"] = _pack_tensor_entry(dtype_tag, w)
        tensors[f"{prefix}.bias"] = _pack_tensor_entry("F32", b)

    _add_conv("conv_first", geom.unshuffled_channels, geom.num_feat, 0.05)
    _add_conv("conv_last", geom.num_feat, geom.out_channels, 0.05)

    # Pre-generate base random templates per (Cin, Cout) shape so 349 layers build in < 0.2s.
    base_templates: dict[tuple[int, int], np.ndarray] = {}
    for _prefix, cin, cout in expected_realesrgan_wino_layers(geom):
        key = (cin, cout)
        if key not in base_templates:
            base_templates[key] = (
                rng.standard_normal((cout, cin, 3, 3)) * 0.02
            ).astype(np.float32)

    for idx, (prefix, cin, cout) in enumerate(expected_realesrgan_wino_layers(geom)):
        factor = np.float32(1.0 + 0.001 * ((idx % 17) - 8))
        w = base_templates[(cin, cout)] * factor
        b = np.full((cout,), np.float32(0.001 * (idx - 170)), dtype=np.float32)
        tensors[f"{prefix}.weight"] = _pack_tensor_entry(dtype_tag, w)
        tensors[f"{prefix}.bias"] = _pack_tensor_entry("F32", b)

    assert len(tensors) == 702
    write_simple_safetensors(
        path,
        tensors,
        metadata={"format": "synthetic_realesrgan_x2plus", "source_dtype": dtype_tag},
    )


# ---------------------------------------------------------------------------
# 1. Registry & strict offline isolation
# ---------------------------------------------------------------------------


def test_realesrgan_recipe_registration_and_offline_isolation() -> None:
    recipe = get_recipe("realesrgan_x2plus", require_implemented=True)
    assert recipe is REALESRGAN_X2PLUS_RECIPE
    assert recipe.status is DiffusionRecipeStatus.EXPORTER_READY
    assert recipe.modality is DiffusionModality.IMAGE
    assert recipe.canonical_model_id == "xinntao/Real-ESRGAN"
    assert recipe.iteration_bounds.min_steps == 1
    assert recipe.iteration_bounds.default_steps == 1
    assert recipe.iteration_bounds.max_steps == 1
    assert recipe.iteration_bounds.supports_cfg is False
    assert [b.canonical_size for b in recipe.resolution_buckets] == [
        "1920x1080",
        "2560x1440",
        "3840x2160",
    ]
    arm = recipe.get_arm("wino2d_f16")
    assert arm.dit_precision == "wino2d_f16"
    assert arm.stride_align_bytes == 128
    assert arm.payload_align_bytes == 16_384
    assert recipe.build_prepared_artifacts is build_realesrgan_prepared_artifacts

    # OpSec check: public arm description and notes must never leak internal kernel/tile/hardware details
    public_text = " ".join(
        [arm.description, recipe.compact_profile.notes, recipe.notes]
    ).lower()
    for forbidden_tok in ("grain_", "nax", "apple10", "m5 ultra", "slc", "tflops", "threadgroup"):
        assert forbidden_tok not in public_text, (
            f"OpSec violation: {forbidden_tok!r} leaked into public recipe metadata"
        )

    geom = REALESRGAN_X2PLUS_GEOMETRY
    assert geom.total_rdbs == 69
    assert geom.total_rdb_convs == 345
    assert geom.total_wino_layers == 349
    assert geom.total_conv_layers == 351
    assert geom.total_checkpoint_tensors == 702
    assert geom.wino_weights_bytes == 59_310_080  # exact 56.5625 MiB
    assert geom.total_params == 16_703_171
    assert geom.default_lanczos_blend == pytest.approx(0.0)

    # Clean subprocess import check: zero torch/diffusers/transformers/spandrel/cv2/mlx/alloys/smelt
    probe = (
        "import sys; "
        "import diffusion_alloys.recipes.realesrgan as rg; "
        "p = rg.plan_realesrgan_x2plus(1280, 720); "
        "assert p.output_width == 2560 and p.output_height == 1440; "
        "forbidden = ('torch', 'diffusers', 'transformers', 'spandrel', 'cv2', 'mlx', 'alloys', 'smelt'); "
        "leaked = [m for m in forbidden if m in sys.modules]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Offline isolation failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Exact FP64 Winograd F(2x2, 3x3) equivalence & C++ layout parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("height", "width", "cin", "cout"),
    [
        (8, 8, 64, 32),      # even square RDB conv1 shape
        (7, 9, 96, 32),      # odd non-square RDB conv2 shape
        (10, 13, 192, 64),   # RDB conv5 shape
        (6, 5, 64, 64),      # conv_body / conv_up / conv_hr shape
    ],
)
def test_winograd_f2x2_3x3_fp64_equivalence_against_direct_conv2d(
    height: int,
    width: int,
    cin: int,
    cout: int,
) -> None:
    rng = np.random.default_rng(1000 + height * 31 + width * 17 + cin)
    x = rng.standard_normal((height, width, cin), dtype=np.float64)
    w = rng.standard_normal((cout, cin, 3, 3), dtype=np.float64) * 0.25
    b = rng.standard_normal((cout,), dtype=np.float64) * 0.1

    y_direct = direct_conv2d_3x3_pad1_fp64(x, w, bias=b)
    y_wino = winograd_conv2d_f2x2_3x3_fp64(x, w, bias=b)

    assert y_wino.shape == (height, width, cout)
    assert y_wino.dtype == np.float64
    max_abs_err = float(np.max(np.abs(y_direct - y_wino)))
    assert max_abs_err < 1e-12, f"Winograd FP64 max error {max_abs_err:.3e} >= 1e-12"


def test_winograd_transform_matches_esrgan_metal4_scalar_layout_bit_exact() -> None:
    """Verify vectorized U = G @ g @ G^T matches esrgan_x2_metal4.mm bin ordering and values."""
    rng = np.random.default_rng(4242)
    cout, cin = 16, 24
    # Use dyadic-friendly values so FP32 vs FP64 intermediate arithmetic has zero ambiguity.
    w = (rng.integers(-64, 65, size=(cout, cin, 3, 3)) / 128.0).astype(np.float32)

    u_vec_f64 = winograd_transform_weights_f64(w)
    u_vec_f16 = winograd_transform_weights_f16(w)
    assert u_vec_f64.shape == (16, cout, cin)
    assert u_vec_f16.shape == (16, cout, cin)
    assert u_vec_f16.dtype == np.float16

    # Explicit scalar port of esrgan_x2_metal4.mm::transform_wino_weight_f32_to_f16
    u_scalar = np.empty((16, cout, cin), dtype=np.float16)
    for oc in range(cout):
        for ic in range(cin):
            g = w[oc, ic].astype(np.float64)
            t = np.zeros((4, 3), dtype=np.float64)
            t[0, :] = g[0, :]
            t[1, :] = 0.5 * (g[0, :] + g[1, :] + g[2, :])
            t[2, :] = 0.5 * (g[0, :] - g[1, :] + g[2, :])
            t[3, :] = g[2, :]
            for i in range(4):
                u_scalar[i * 4 + 0, oc, ic] = np.float16(t[i, 0])
                u_scalar[i * 4 + 1, oc, ic] = np.float16(0.5 * (t[i, 0] + t[i, 1] + t[i, 2]))
                u_scalar[i * 4 + 2, oc, ic] = np.float16(0.5 * (t[i, 0] - t[i, 1] + t[i, 2]))
                u_scalar[i * 4 + 3, oc, ic] = np.float16(t[i, 2])

    assert np.array_equal(u_vec_f16.view(np.uint16), u_scalar.view(np.uint16))

    # Also verify conv_last [3, 64, 3, 3] -> [3, 9, 64] transpose matches esrgan_x2_metal4.mm
    w_last = rng.standard_normal((3, 64, 3, 3)).astype(np.float32)
    w_last_t = transpose_conv_last_weight(w_last)
    assert w_last_t.shape == (3, 9, 64)
    for oc in range(3):
        for ic in range(64):
            for tap in range(9):
                ky, kx = divmod(tap, 3)
                assert w_last_t[oc, tap, ic] == w_last[oc, ic, ky, kx]


# ---------------------------------------------------------------------------
# 3. Bounds-checked pure-NumPy safetensors reader
# ---------------------------------------------------------------------------


def test_safetensors_reader_f32_f16_bf16_and_corruption_rejection(tmp_path: Path) -> None:
    good_path = tmp_path / "mixed.safetensors"
    arr_f32 = np.array([[1.25, -3.5], [0.0, 7.75]], dtype=np.float32)
    arr_f16 = np.array([0.5, -1.5, 2.25], dtype=np.float16)
    arr_bf16 = np.array([1.0, -2.5, 3.75, 0.125], dtype=np.float32)
    write_simple_safetensors(
        good_path,
        {
            "t_f32": _pack_tensor_entry("F32", arr_f32),
            "t_f16": _pack_tensor_entry("F16", arr_f16),
            "t_bf16": _pack_tensor_entry("BF16", arr_bf16),
        },
        metadata={"origin": "unit_test"},
    )

    tensors, meta, dtypes = read_safetensors_checked(good_path)
    assert meta == {"origin": "unit_test"}
    assert dtypes == {"t_f32": "F32", "t_f16": "F16", "t_bf16": "BF16"}
    assert np.array_equal(tensors["t_f32"], arr_f32)
    assert np.array_equal(tensors["t_f16"], arr_f16.astype(np.float32))
    assert np.array_equal(tensors["t_bf16"], arr_bf16)

    # 1. File too small (< 8 bytes)
    tiny = tmp_path / "tiny.safetensors"
    tiny.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Truncated"):
        SafetensorsReader(tiny)

    # 2. Oversized header_len exceeding file size
    bad_hdr_len = tmp_path / "bad_hdr_len.safetensors"
    bad_hdr_len.write_bytes(struct.pack("<Q", 99999) + b"{}")
    with pytest.raises(ValueError, match="exceeds file size"):
        SafetensorsReader(bad_hdr_len)

    # 3. Out-of-bounds data_offsets (end > payload_size)
    oob_hdr = json.dumps(
        {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    oob_path = tmp_path / "oob.safetensors"
    oob_path.write_bytes(struct.pack("<Q", len(oob_hdr)) + oob_hdr + b"\x00" * 8)
    with pytest.raises(ValueError, match="exceed payload size"):
        read_safetensors_checked(oob_path)

    # 4. Reversed data_offsets (end < start)
    rev_hdr = json.dumps(
        {"w": {"dtype": "F32", "shape": [1], "data_offsets": [8, 4]}}
    ).encode("utf-8")
    rev_path = tmp_path / "rev.safetensors"
    rev_path.write_bytes(struct.pack("<Q", len(rev_hdr)) + rev_hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="exceed payload size"):
        SafetensorsReader(rev_path)

    # 5. Byte length mismatch vs shape*itemsize
    mis_hdr = json.dumps(
        {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 8]}}
    ).encode("utf-8")
    mis_path = tmp_path / "mis.safetensors"
    mis_path.write_bytes(struct.pack("<Q", len(mis_hdr)) + mis_hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="byte length"):
        SafetensorsReader(mis_path)

    # 6. Malformed JSON header
    bad_json = tmp_path / "bad_json.safetensors"
    bad_json.write_bytes(struct.pack("<Q", 5) + b"{bad!")
    with pytest.raises(ValueError):
        SafetensorsReader(bad_json)


# ---------------------------------------------------------------------------
# 4. Planner geometry, workspace sizing, FLOPs & DRAM math
# ---------------------------------------------------------------------------


def test_planner_workspace_and_bucket_math() -> None:
    # Standard 720p -> 1440p (1280x720 -> 2560x1440)
    plan_720p = plan_realesrgan_x2plus(1280, 720, rdb_strip_h=60, target_tiles=65536)
    assert plan_720p.output_width == 2560
    assert plan_720p.output_height == 1440
    assert plan_720p.h_u == 360 and plan_720p.w_u == 640
    assert plan_720p.tile_h_u == 180 and plan_720p.tile_w_u == 320
    assert plan_720p.tiles_u == 180 * 320
    assert plan_720p.rdb_strip_out_h == 60
    assert plan_720p.max_rdb_rows == 68
    assert plan_720p.num_rdb_strips == 6
    assert plan_720p.feat_skip_bytes == 360 * 640 * 64 * 2
    assert plan_720p.rdb_dense_buf_bytes == 4 * (68 * 640 * 32 * 2)
    assert "out_rgb8" not in {r.name for r in plan_720p.scratch_layout.regions}
    assert plan_720p.up1_buf_bytes == 720 * 1280 * 64 * 2
    assert plan_720p.lanczos_blend == pytest.approx(0.0)
    assert plan_720p.lanczos_tmp_bytes == 0
    # Winograd F(2x2, 3x3) yields ~2.25x fewer multiply-adds on 3x3 convolutions
    assert 2.20 <= plan_720p.winograd_arithmetic_speedup <= 2.26
    assert plan_720p.estimated_dram_bytes > plan_720p.weight_slab_bytes

    # Standard 540p -> 1080p and 1080p -> 4K monotonicity
    plan_540p = plan_realesrgan_x2plus(960, 540)
    plan_1080p = plan_realesrgan_x2plus(1920, 1080)
    assert plan_540p.output_width == 1920 and plan_540p.output_height == 1080
    assert plan_1080p.output_width == 3840 and plan_1080p.output_height == 2160
    assert plan_540p.direct_conv_flops < plan_720p.direct_conv_flops < plan_1080p.direct_conv_flops
    assert plan_540p.total_workspace_bytes < plan_720p.total_workspace_bytes < plan_1080p.total_workspace_bytes

    # Explicit opt-in lanczos_blend > 0.0 allocates lanczos_tmp buffer
    plan_lanczos = plan_realesrgan_x2plus(
        1280, 720, rdb_strip_h=60, target_tiles=65536, lanczos_blend=0.30
    )
    assert plan_lanczos.lanczos_blend == pytest.approx(0.30)
    assert plan_lanczos.lanczos_tmp_bytes == 720 * 2560 * 3 * 4
    assert plan_lanczos.total_workspace_bytes == (
        plan_720p.total_workspace_bytes + plan_lanczos.lanczos_tmp_bytes
    )

    # Odd input dimensions reflect-pad to even before pixel_unshuffle(2)
    plan_odd = plan_realesrgan_x2plus(127, 73)
    assert plan_odd.padded_width == 128 and plan_odd.padded_height == 74
    assert plan_odd.w_u == 64 and plan_odd.h_u == 37
    assert plan_odd.output_width == 254 and plan_odd.output_height == 146

    # Odd unshuffled dimensions (10x10 input -> 5x5 unshuffled): single 32ch slice
    # 5 * 5 * 32 * 2 = 1600 B is NOT 128 B-aligned (1600 % 128 == 64), so rdb_dense_buf
    # must reserve 4 * align_up(1600, 128) = 4 * 1664 = 6656 B to keep slice 4 in bounds.
    plan_odd_u = plan_realesrgan_x2plus(10, 10)
    assert plan_odd_u.w_u == 5 and plan_odd_u.h_u == 5
    raw_slice = plan_odd_u.max_rdb_rows * plan_odd_u.w_u * 32 * 2
    assert raw_slice == 1600
    assert raw_slice % METAL4_STRIDE_ALIGN_BYTES != 0
    aligned_slice = (
        (raw_slice + METAL4_STRIDE_ALIGN_BYTES - 1)
        // METAL4_STRIDE_ALIGN_BYTES
        * METAL4_STRIDE_ALIGN_BYTES
    )
    assert aligned_slice == 1664
    assert plan_odd_u.rdb_dense_buf_bytes == 4 * aligned_slice
    rdb_reg = next(r for r in plan_odd_u.scratch_layout.regions if r.name == "rdb_dense_buf")
    assert 3 * aligned_slice + raw_slice <= rdb_reg.byte_length


# ---------------------------------------------------------------------------
# 5. Contract-v4 build_realesrgan_prepared_artifacts & smelt validation
# ---------------------------------------------------------------------------


def test_realesrgan_contract_v4_prepared_artifacts_and_protobuf_roundtrip() -> None:
    smelt_prep = pytest.importorskip("smelt.preparation")
    from smelt.components.capacity import ProgramKind
    from smelt.preparation.contract import (
        _pb_iter_fields,
        decode_diffusion_contract_pb,
        encode_serving_contract_pb,
    )
    from smelt.preparation.diffusion import MediaModality, MediaPixelFormat

    artifacts = build_realesrgan_prepared_artifacts(arm_name="wino2d_f16")
    contract = artifacts.contract

    assert contract.model_contract_version == 4
    assert contract.is_diffusion_only() is True
    assert contract.vocab is None
    assert contract.tiered_slabs == ()
    assert getattr(contract, "tiered_slab_schedule", None) is None
    assert getattr(contract, "tiered_slab_store", None) is None

    diff = contract.diffusion
    assert diff is not None
    assert diff.modality is MediaModality.IMAGE
    assert diff.pixel_format is MediaPixelFormat.RGB8
    assert diff.iterations.min_steps == 1
    assert diff.iterations.default_steps == 1
    assert diff.iterations.max_steps == 1
    assert diff.supports_edits is True
    assert diff.max_reference_media == 1
    assert diff.requires_text_encoder is False
    assert [(b.label, b.width, b.height) for b in diff.buckets] == [
        ("540p-to-1080p", 1920, 1080),
        ("720p-to-1440p", 2560, 1440),
        ("1080p-to-4k", 3840, 2160),
    ]
    assert len(contract.core_parameters) == 1
    assert contract.core_parameters[0].name == "lanczos_blend"
    assert contract.core_parameters[0].default_value == pytest.approx(
        REALESRGAN_DEFAULT_LANCZOS_BLEND
    )

    # Verify VISION + 3x(ENCODE, DENOISE, DECODE) = 10 programs
    assert len(artifacts.catalog.programs) == 10
    decode_progs = [
        p for p in artifacts.catalog.programs if p.signature.kind is ProgramKind.DIFFUSION_DECODE
    ]
    assert len(decode_progs) == 3

    for dec in decode_progs:
        entry_points = {op.entry_point for op in dec.ops}
        assert entry_points == set(REALESRGAN_GRAIN_KERNELS)
        assert all(op.kernel_name == GRAIN_WINO2D_LIBRARY for op in dec.ops)
        # Exact per-kernel counts:
        #   input_to_rgb: 1
        #   conv_first:   1
        #   wino_in:      349
        #   wino_n32:     69 * 4 = 276 (conv1..4 in 69 RDBs)
        #   wino_n64:     69 * 1 + 4 = 73 (conv5 in 69 RDBs + body, up1, up2, hr)
        #   wino_out:     349
        #   lanczos4_h:   1
        #   conv_last:    1
        counts: dict[str, int] = {}
        for op in dec.ops:
            counts[op.entry_point] = counts.get(op.entry_point, 0) + 1
        assert counts[GRAIN_KERNEL_INPUT_TO_RGB] == 1
        assert counts[GRAIN_KERNEL_CONV_FIRST] == 1
        assert counts[GRAIN_KERNEL_WINO_IN] == 349
        assert counts[GRAIN_KERNEL_WINO_GEMM_N32] == 276
        assert counts[GRAIN_KERNEL_WINO_GEMM_N64] == 73
        assert counts[GRAIN_KERNEL_WINO_OUT] == 349
        assert counts[GRAIN_KERNEL_LANCZOS4_H] == 1
        assert counts[GRAIN_KERNEL_CONV_LAST_BLEND] == 1
        # Verify exact threadgroup thread counts match grain.catalog["conv2d_winograd_nax"]
        expected_tg_threads = {
            GRAIN_KERNEL_INPUT_TO_RGB: 256,
            GRAIN_KERNEL_CONV_FIRST: 64,
            GRAIN_KERNEL_WINO_IN: 128,
            GRAIN_KERNEL_WINO_GEMM_N32: 128,
            GRAIN_KERNEL_WINO_GEMM_N64: 128,
            GRAIN_KERNEL_WINO_OUT: 128,
            GRAIN_KERNEL_LANCZOS4_H: 256,
            GRAIN_KERNEL_CONV_LAST_BLEND: 256,
        }
        for op in dec.ops:
            tg_size = op.tg[0] * op.tg[1] * op.tg[2]
            assert tg_size == expected_tg_threads[op.entry_point]
        # Row 0 null row protected
        assert dec.state_accesses[0].offset_bytes == contract.continuation.row_bytes

    # Protobuf wire encode & diffusion contract decode roundtrip (field 4 = version, field 24 = diffusion)
    pb = encode_serving_contract_pb(contract)
    assert len(pb) > 4096
    top_fields = _pb_iter_fields(pb)
    assert [val for fno, wt, val in top_fields if fno == 4 and wt == 0] == [4]
    diff_blobs = [val for fno, wt, val in top_fields if fno == 24 and wt == 2]
    assert len(diff_blobs) == 1
    decoded = decode_diffusion_contract_pb(diff_blobs[0])
    assert decoded == contract.diffusion
    assert smelt_prep.PreparedBuildArtifacts is type(artifacts)


def test_smelt_cli_plan_routes_through_recipe_hook(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("smelt.cli")
    rc = cli_main(["plan", "--recipe", "realesrgan_x2plus", "--arm", "wino2d_f16", "--compact", "off"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "recipe=realesrgan_x2plus" in out
    assert "arm=wino2d_f16" in out
    assert "grain_conv2d_input_to_rgb_f32" in out
    assert "grain_wino2d_gemm_n32_f16" in out
    assert "grain_wino2d_gemm_n64_f16" in out
    assert "grain_conv2d_last_blend_out" in out


# ---------------------------------------------------------------------------
# 6. Full synthetic 351-layer (702-tensor) export roundtrip & CLI
# ---------------------------------------------------------------------------


def test_synthetic_full_realesrgan_export_roundtrip_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_path = tmp_path / "synthetic_realesrgan_x2plus.safetensors"
    _write_synthetic_full_realesrgan_safetensors(ckpt_path, dtype_tag="BF16")

    out_dir = tmp_path / "exported_slab"
    report = export_realesrgan_x2plus(ckpt_path, out_dir)

    assert report.recipe == "realesrgan_x2plus"
    assert report.arm == "wino2d_f16"
    assert report.scale == 2
    assert report.default_lanczos_blend == pytest.approx(0.0)
    assert report.total_conv_layers == 351
    assert report.wino_layers == 349
    assert report.rdb_conv_layers == 345
    assert report.direct_conv_layers == 2
    assert report.source_tensor_count == 702
    assert report.wino_section_offset_bytes == 0
    assert report.wino_section_bytes == 59_310_080  # exact 56.5625 MiB
    assert report.aux_section_offset_bytes % INGOT_PAGE_ALIGN_BYTES == 0
    assert report.slab_bytes % INGOT_PAGE_ALIGN_BYTES == 0
    assert report.slab_path.stat().st_size == report.slab_bytes
    assert len(report.tensors) == 702

    # Verify SHA-256 matches actual slab file on disk
    actual_sha = hashlib.sha256(report.slab_path.read_bytes()).hexdigest()
    assert report.weights_sha256 == actual_sha

    # Every single packed tensor offset is 128-byte aligned and in-bounds
    for entry in report.tensors:
        assert entry.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
        assert entry.aligned_byte_length % METAL4_STRIDE_ALIGN_BYTES == 0
        assert entry.byte_offset + entry.byte_length <= report.slab_bytes

    # Spot-check manifest JSON contents & OpSec compliance
    manifest_text = report.manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert manifest["schema_version"] == REALESRGAN_SLAB_SCHEMA_VERSION
    assert manifest["weights_sha256"] == actual_sha
    assert manifest["scale"] == 2
    assert manifest["default_lanczos_blend"] == pytest.approx(0.0)
    assert manifest["architecture"]["type"] == "RRDBNet"
    assert manifest["architecture"]["num_blocks"] == 23
    assert manifest["layer_counts"]["wino_layers"] == 349
    for forbidden_tok in ("grain_", "nax", "apple10", "m5 ultra", "tflops", "threadgroup"):
        assert forbidden_tok not in manifest_text.lower(), (
            f"OpSec violation: {forbidden_tok!r} leaked into exported manifest.json"
        )

    # Read back a packed Winograd tensor from the .slab file and verify exact match
    src_tensors, _, _ = read_safetensors_checked(ckpt_path)
    slab_bytes_raw = report.slab_path.read_bytes()
    first_rdb_entry = report.tensors[0]
    assert first_rdb_entry.name == "body.0.rdb1.conv1.wino_u"
    packed_u = np.frombuffer(
        slab_bytes_raw[
            first_rdb_entry.byte_offset : first_rdb_entry.byte_offset + first_rdb_entry.byte_length
        ],
        dtype="<f2",
    ).reshape(first_rdb_entry.shape)
    expected_u = winograd_transform_weights_f16(src_tensors["body.0.rdb1.conv1.weight"])
    assert np.array_equal(packed_u.view(np.uint16), expected_u.view(np.uint16))

    # Materialize weights through build_realesrgan_prepared_artifacts(..., checkpoint_path=...)
    pytest.importorskip("smelt.preparation")
    art_with_weights = build_realesrgan_prepared_artifacts(
        arm_name="wino2d_f16",
        checkpoint_path=str(ckpt_path),
    )
    assert "weights.realesrgan_x2plus_wino2d_f16" in art_with_weights.weight_payloads
    payload = art_with_weights.weight_payloads["weights.realesrgan_x2plus_wino2d_f16"]
    assert payload == slab_bytes_raw
    packed_direct, entries_direct, src_count_direct = pack_realesrgan_x2plus_slab(ckpt_path)
    assert packed_direct == slab_bytes_raw
    assert src_count_direct == 702
    assert entries_direct == report.tensors
    del capsys


# ---------------------------------------------------------------------------
# 7. Exact slab offset parity, Winograd Cin grid, and non-overlapping scratch
# ---------------------------------------------------------------------------


def test_realesrgan_slab_layout_exporter_and_contract_v4_exact_offset_parity(
    tmp_path: Path,
) -> None:
    pytest.importorskip("smelt.preparation")
    from smelt.components.capacity import ProgramKind

    ckpt_path = tmp_path / "parity_realesrgan.safetensors"
    _write_synthetic_full_realesrgan_safetensors(ckpt_path, dtype_tag="F16")

    slab_layout = compute_realesrgan_slab_layout(REALESRGAN_X2PLUS_GEOMETRY)
    slab_bytes, entries, src_count = pack_realesrgan_x2plus_slab(ckpt_path)

    assert src_count == 702
    assert len(slab_layout.entries) == 702
    assert len(entries) == 702
    assert len(slab_bytes) == slab_layout.total_slab_bytes

    # 1. Exporter entries match compute_realesrgan_slab_layout() 1:1 (zero overlap, in-bounds)
    prev_end = 0
    for spec, ent in zip(slab_layout.entries, entries, strict=True):
        assert ent.name == spec.name
        assert ent.role == spec.role
        assert ent.dtype == spec.dtype
        assert ent.shape == spec.shape
        assert ent.byte_offset == spec.byte_offset
        assert ent.byte_length == spec.byte_length
        assert ent.aligned_byte_length == spec.aligned_byte_length
        assert ent.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
        assert ent.byte_offset >= prev_end
        assert ent.byte_offset + ent.byte_length <= len(slab_bytes)
        prev_end = ent.byte_offset + ent.aligned_byte_length

    # 2. Every weight & bias operand in Contract-v4 DIFFUSION_DECODE matches slab_layout 1:1
    artifacts = build_realesrgan_prepared_artifacts(arm_name="wino2d_f16")
    weights_alloc = artifacts.storage.by_name("weights.realesrgan_x2plus_wino2d_f16")
    assert weights_alloc.nbytes == slab_layout.total_slab_bytes

    decode_progs = [
        p for p in artifacts.catalog.programs if p.signature.kind is ProgramKind.DIFFUSION_DECODE
    ]
    assert len(decode_progs) == 3

    expected_wino_layers = expected_realesrgan_wino_layers(REALESRGAN_X2PLUS_GEOMETRY)
    for dec in decode_progs:
        bound_weights: dict[str, int] = {}
        wino_in_grid_x: list[int] = []
        for op in dec.ops:
            if op.entry_point == GRAIN_KERNEL_WINO_IN:
                wino_in_grid_x.append(op.grid[0])
            for binding in op.bindings:
                if binding.allocation_id == weights_alloc.id:
                    assert binding.label, f"Missing label on weight binding in {op.entry_point}"
                    assert binding.label not in bound_weights, (
                        f"Duplicate weight binding {binding.label!r} in {dec.name}"
                    )
                    spec = slab_layout.entry(binding.label)
                    assert binding.byte_offset == spec.byte_offset, (
                        f"Offset mismatch for {binding.label!r}: "
                        f"program={binding.byte_offset} != slab={spec.byte_offset}"
                    )
                    assert binding.byte_offset + spec.byte_length <= weights_alloc.nbytes
                    if binding.byte_offset == 0:
                        assert binding.label == "body.0.rdb1.conv1.wino_u"
                    bound_weights[binding.label] = binding.byte_offset

        # All 702 tensors (349 wino_u + conv_first/last weights + 351 biases) bound exactly once
        assert set(bound_weights.keys()) == {e.name for e in slab_layout.entries}

        # Verify incremental Winograd input-transform grid_x:
        # RDB conv1 transforms rdb_in (64ch -> grid_x=2); conv2..conv5 incrementally transform
        # the preceding 32ch slice rdb_x1..rdb_x4 into wino_v[c_v_offset..] (grid_x=1);
        # tail layers transform 64ch -> grid_x=2.
        expected_grid_x = [
            2 if (prefix.endswith(".conv1") or not prefix.startswith("body.")) else 1
            for prefix, _cin, _cout in expected_wino_layers
        ]
        assert wino_in_grid_x == expected_grid_x


def test_realesrgan_decode_scratch_offsets_distinct_and_non_overlapping() -> None:
    pytest.importorskip("smelt.preparation")
    from smelt.components.capacity import ProgramKind

    artifacts = build_realesrgan_prepared_artifacts(arm_name="wino2d_f16")
    scratch_alloc = artifacts.storage.by_name("scratch.realesrgan_workspace")

    # Verify planned scratch regions are 128 B-aligned, pairwise non-overlapping, and in-bounds
    bucket_plans = []
    for bucket in REALESRGAN_X2PLUS_RECIPE.resolution_buckets:
        plan = plan_realesrgan_x2plus(bucket.width // 2, bucket.height // 2)
        bucket_plans.append(plan)
        sc = plan.scratch_layout
        assert sc.total_bytes <= scratch_alloc.nbytes
        assert "out_rgb8" not in {r.name for r in sc.regions}
        prev_end = 0
        for reg in sc.regions:
            assert reg.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
            assert reg.byte_offset >= prev_end
            assert reg.byte_offset + reg.byte_length <= scratch_alloc.nbytes
            prev_end = reg.byte_offset + reg.aligned_byte_length

    # Verify NO dispatch in any VISION or DIFFUSION_DECODE program binds two scratch slots
    # (in particular input and output) to the same scratch offset, every binding is labeled,
    # and every RDB Winograd input-transform source span (Cin up to 192) fits inside its region.
    checked_dispatches = 0
    checked_rdb_wino_in = 0
    decode_idx = 0
    for prog in artifacts.catalog.programs:
        if prog.signature.kind not in (ProgramKind.VISION, ProgramKind.DIFFUSION_DECODE):
            continue
        plan = bucket_plans[decode_idx] if prog.signature.kind == ProgramKind.DIFFUSION_DECODE else None
        if prog.signature.kind == ProgramKind.DIFFUSION_DECODE:
            decode_idx += 1
        regions_by_name = {r.name: r for r in plan.scratch_layout.regions} if plan else {}
        for op in prog.ops:
            scratch_bindings = [
                b for b in op.bindings if b.allocation_id == scratch_alloc.id
            ]
            offsets = [b.byte_offset for b in scratch_bindings]
            for b in scratch_bindings:
                assert b.label, f"Unlabeled scratch binding in {prog.name}:{op.entry_point}"
                assert 0 <= b.byte_offset < scratch_alloc.nbytes
            assert len(offsets) == len(set(offsets)), (
                f"Aliased scratch offsets in {prog.name} op#{op.op_index} "
                f"({op.entry_point}): {[(b.arg_index, b.byte_offset, b.label) for b in scratch_bindings]}"
            )
            if (
                prog.signature.kind == ProgramKind.DIFFUSION_DECODE
                and op.entry_point == "grain_wino2d_in_f16"
                and plan is not None
                and scratch_bindings[0].label.startswith("rdb_x")
            ):
                src_b = scratch_bindings[0]
                reg = regions_by_name["rdb_dense_buf"]
                cin_bound = op.grid[0] * 32
                required_span = plan.max_rdb_rows * plan.w_u * cin_bound * 2
                assert src_b.byte_offset >= reg.byte_offset
                assert src_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
                assert src_b.byte_offset + required_span <= reg.byte_offset + reg.byte_length
                checked_rdb_wino_in += 1
            checked_dispatches += 1

    # Verify exact dense-concat producer->consumer slice chain AND packed binary ABI
    # structs (GrainWino2dInParams <11Ii and GrainWino2dGemmParams <4I) in
    # `artifacts.weight_payloads["abi.wino2d_params"]` for all 5 RDB convs and all 4 tail layers.
    wino_params_alloc = artifacts.storage.by_name("abi.wino2d_params")
    assert "abi.wino2d_params" in artifacts.weight_payloads
    params_blob = artifacts.weight_payloads["abi.wino2d_params"]
    assert len(params_blob) == wino_params_alloc.nbytes

    first_dec = next(
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.DIFFUSION_DECODE
    )
    first_plan = bucket_plans[0]
    slice32_aligned = (
        (first_plan.max_rdb_rows * first_plan.w_u * 32 * 2 + METAL4_STRIDE_ALIGN_BYTES - 1)
        // METAL4_STRIDE_ALIGN_BYTES
        * METAL4_STRIDE_ALIGN_BYTES
    )
    # Op 0: input_to_rgb, Op 1: first_unshuffle, Ops 2..16: body.0.rdb1 conv1..conv5 (3 ops each)
    rdb1_ops = first_dec.ops[2 : 2 + 5 * 3]
    written_slices: list[int] = []
    read_slices: list[int] = []
    v_labels: list[str] = []
    in_param_offsets: list[int] = []
    unpacked_in_triples: list[tuple[int, int, int]] = []
    unpacked_gemm_quads: list[tuple[int, int, int, int]] = []
    for c in range(5):
        op_in, op_gm, op_out = rdb1_ops[3 * c : 3 * c + 3]
        assert op_in.entry_point == "grain_wino2d_in_f16"
        assert op_out.entry_point == "grain_wino2d_out_f16"
        v_labels.append(op_in.bindings[1].label)

        # Unpack real 48-byte GrainWino2dInParams struct from persistent abi.wino2d_params
        p_in_b = op_in.bindings[2]
        assert p_in_b.allocation_id == wino_params_alloc.id
        assert p_in_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
        in_param_offsets.append(p_in_b.byte_offset)
        (
            h_in,
            w_in,
            h_out,
            w_out,
            cin_in,
            v_stride_in,
            c_dst_off,
            ty0,
            strip_h,
            tile_w,
            upsample2x,
            y_in_base,
        ) = struct.unpack_from("<11Ii", params_blob, p_in_b.byte_offset)
        assert (h_in, w_in, h_out, w_out) == (
            first_plan.max_rdb_rows,
            first_plan.w_u,
            first_plan.h_u,
            first_plan.w_u,
        )
        assert (ty0, strip_h, tile_w, upsample2x, y_in_base) == (
            0,
            (first_plan.max_rdb_rows + 1) // 2,
            first_plan.tile_w_u,
            0,
            0,
        )
        assert c_dst_off + cin_in <= v_stride_in
        unpacked_in_triples.append((cin_in, v_stride_in, c_dst_off))

        # Unpack real 16-byte GrainWino2dGemmParams struct from persistent abi.wino2d_params
        p_gm_b = op_gm.bindings[3]
        assert p_gm_b.allocation_id == wino_params_alloc.id
        assert p_gm_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
        tiles_g, cin_g, v_stride_g, cout_g = struct.unpack_from(
            "<4I", params_blob, p_gm_b.byte_offset
        )
        assert tiles_g == first_plan.max_rdb_tiles
        assert cin_g <= v_stride_g
        unpacked_gemm_quads.append((tiles_g, cin_g, v_stride_g, cout_g))

        if c > 0:
            read_slices.append(op_in.bindings[0].byte_offset)
        if c < 4:
            dst_b = [b for b in op_out.bindings if b.allocation_id == scratch_alloc.id][-1]
            written_slices.append(dst_b.byte_offset)

    assert len(set(written_slices)) == 4
    assert len(set(in_param_offsets)) == 5
    assert written_slices == [
        first_plan.scratch_layout.rdb_dense_buf_offset + k * slice32_aligned for k in range(4)
    ]
    assert read_slices == written_slices
    assert v_labels == [
        "wino_v[0:64]",
        "wino_v[64:96]",
        "wino_v[96:128]",
        "wino_v[128:160]",
        "wino_v[160:192]",
    ]
    assert unpacked_in_triples == [
        (64, 192, 0),
        (32, 192, 64),
        (32, 192, 96),
        (32, 192, 128),
        (32, 192, 160),
    ]
    assert unpacked_gemm_quads == [
        (first_plan.max_rdb_tiles, 64, 192, 32),
        (first_plan.max_rdb_tiles, 96, 192, 32),
        (first_plan.max_rdb_tiles, 128, 192, 32),
        (first_plan.max_rdb_tiles, 160, 192, 32),
        (first_plan.max_rdb_tiles, 192, 192, 64),
    ]

    # Verify packed binary GrainWino2dInParams for the 4 tail layers (conv_body, conv_up1, conv_up2, conv_hr)
    tail_start = 2 + 69 * 5 * 3
    tail_ops = first_dec.ops[tail_start : tail_start + 4 * 3]
    tail_up2x_flags: list[int] = []
    for t_idx in range(4):
        op_in, op_gm, _op_out = tail_ops[3 * t_idx : 3 * t_idx + 3]
        assert op_in.entry_point == "grain_wino2d_in_f16"
        assert op_gm.entry_point == "grain_wino2d_gemm_n64_f16"
        unpacked_in = struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
        assert (unpacked_in[4], unpacked_in[5], unpacked_in[6]) == (64, 64, 0)
        tail_up2x_flags.append(unpacked_in[10])
        _t_tiles, t_cin, t_vstride, t_cout = struct.unpack_from(
            "<4I", params_blob, op_gm.bindings[3].byte_offset
        )
        assert (t_cin, t_vstride, t_cout) == (64, 64, 64)
    assert tail_up2x_flags == [0, 1, 1, 0]

    # Verify custom odd-unshuffled bucket (20x20 output -> 10x10 input -> 5x5 unshuffled)
    # builds cleanly through Contract-v4 with slice 4 strictly inside rdb_dense_buf.
    from diffusion_alloys.recipes._types import ResolutionBucket

    odd_artifacts = build_realesrgan_prepared_artifacts(
        arm_name="wino2d_f16",
        buckets=(ResolutionBucket(width=20, height=20, frames=1, label="odd-10x10"),),
    )
    odd_plan = plan_realesrgan_x2plus(10, 10)
    odd_reg = next(r for r in odd_plan.scratch_layout.regions if r.name == "rdb_dense_buf")
    odd_dec = next(
        p for p in odd_artifacts.catalog.programs if p.signature.kind == ProgramKind.DIFFUSION_DECODE
    )
    odd_scratch_alloc = odd_artifacts.storage.by_name("scratch.realesrgan_workspace")
    odd_conv5_in = odd_dec.ops[2 + 4 * 3]
    odd_slice4_off = odd_conv5_in.bindings[0].byte_offset
    assert odd_conv5_in.bindings[0].allocation_id == odd_scratch_alloc.id
    assert odd_slice4_off % METAL4_STRIDE_ALIGN_BYTES == 0
    assert (
        odd_slice4_off + odd_plan.max_rdb_rows * odd_plan.w_u * 32 * 2
        <= odd_reg.byte_offset + odd_reg.byte_length
    )

    # 1 VISION dispatch + 3 buckets * (1 + 1 + 349*3 + 1 + 1 = 1051) DECODE dispatches = 3154
    assert checked_dispatches == 1 + 3 * 1051
    # 3 buckets * 23 blocks * 3 RDBs * 4 dense-concat convs (conv2..conv5) = 828
    assert checked_rdb_wino_in == 3 * 23 * 3 * 4
