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
    assert "in_rgb" not in {r.name for r in plan_720p.scratch_layout.regions}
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
    from smelt.preparation.programs import BarrierKind, OpType

    vis_progs = [
        p for p in artifacts.catalog.programs if p.signature.kind is ProgramKind.VISION
    ]
    assert len(vis_progs) == 1
    assert len(vis_progs[0].ops) == 1
    assert vis_progs[0].ops[0].entry_point == GRAIN_KERNEL_INPUT_TO_RGB
    assert vis_progs[0].ops[0].kernel_name == GRAIN_WINO2D_LIBRARY
    assert vis_progs[0].ops[0].tg == (16, 16, 1)
    assert vis_progs[0].state_accesses[0].offset_bytes == contract.continuation.row_bytes
    assert [r.name for r in contract.continuation.regions] == ["input_rgb_f32"]

    decode_progs = [
        p for p in artifacts.catalog.programs if p.signature.kind is ProgramKind.DIFFUSION_DECODE
    ]
    assert len(decode_progs) == 3

    expected_decode_kernels = set(REALESRGAN_GRAIN_KERNELS) - {GRAIN_KERNEL_INPUT_TO_RGB}
    for bucket, dec in zip(REALESRGAN_X2PLUS_RECIPE.resolution_buckets, decode_progs, strict=True):
        ws = plan_realesrgan_x2plus(bucket.width // 2, bucket.height // 2)
        num_body_strips = (ws.tile_h_u + ws.body_strip_tile_h - 1) // ws.body_strip_tile_h
        num_up1_strips = (ws.h_u + ws.up1_strip_tile_h - 1) // ws.up1_strip_tile_h
        dispatch_ops = [op for op in dec.ops if op.op_type is OpType.COMPUTE_DISPATCH]
        copy_ops = [op for op in dec.ops if op.op_type is OpType.BUFFER_COPY]
        entry_points = {op.entry_point for op in dispatch_ops}
        assert entry_points == expected_decode_kernels
        assert all(op.kernel_name == GRAIN_WINO2D_LIBRARY for op in dispatch_ops)
        assert len(copy_ops) == 2 * ws.num_tail_strips
        # Exact per-kernel counts with single VISION ingest + per-strip DECODE tiling:
        #   conv_first:   1
        #   wino_in:      69*5*num_rdb_strips + num_body_strips + num_up1_strips + 2*num_tail_strips
        #   wino_n32:     69*4*num_rdb_strips (conv1..4 in 69 RDBs)
        #   wino_n64:     69*1*num_rdb_strips + num_body_strips + num_up1_strips + 2*num_tail_strips
        #   wino_out:     same as wino_in
        #   lanczos4_h:   1
        #   conv_last:    num_tail_strips
        expected_wino = (
            69 * 5 * ws.num_rdb_strips
            + num_body_strips
            + num_up1_strips
            + 2 * ws.num_tail_strips
        )
        expected_n32 = 69 * 4 * ws.num_rdb_strips
        expected_n64 = (
            69 * 1 * ws.num_rdb_strips
            + num_body_strips
            + num_up1_strips
            + 2 * ws.num_tail_strips
        )
        counts: dict[str, int] = {}
        for op in dispatch_ops:
            counts[op.entry_point] = counts.get(op.entry_point, 0) + 1
        assert counts.get(GRAIN_KERNEL_INPUT_TO_RGB, 0) == 0
        assert counts[GRAIN_KERNEL_CONV_FIRST] == 1
        assert counts[GRAIN_KERNEL_WINO_IN] == expected_wino
        assert counts[GRAIN_KERNEL_WINO_GEMM_N32] == expected_n32
        assert counts[GRAIN_KERNEL_WINO_GEMM_N64] == expected_n64
        assert counts[GRAIN_KERNEL_WINO_OUT] == expected_wino
        assert counts[GRAIN_KERNEL_LANCZOS4_H] == 1
        assert counts[GRAIN_KERNEL_CONV_LAST_BLEND] == ws.num_tail_strips
        # Verify exact threadgroup thread counts match grain.catalog["conv2d_winograd_nax"]
        expected_tg_threads = {
            GRAIN_KERNEL_CONV_FIRST: 64,
            GRAIN_KERNEL_WINO_IN: 128,
            GRAIN_KERNEL_WINO_GEMM_N32: 128,
            GRAIN_KERNEL_WINO_GEMM_N64: 128,
            GRAIN_KERNEL_WINO_OUT: 128,
            GRAIN_KERNEL_LANCZOS4_H: 256,
            GRAIN_KERNEL_CONV_LAST_BLEND: 256,
        }
        for op in dispatch_ops:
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

    for bucket, dec in zip(REALESRGAN_X2PLUS_RECIPE.resolution_buckets, decode_progs, strict=True):
        ws = plan_realesrgan_x2plus(bucket.width // 2, bucket.height // 2)
        num_body_strips = (ws.tile_h_u + ws.body_strip_tile_h - 1) // ws.body_strip_tile_h
        num_up1_strips = (ws.h_u + ws.up1_strip_tile_h - 1) // ws.up1_strip_tile_h
        bound_weights: dict[str, int] = {}
        weight_use_counts: dict[str, int] = {}
        wino_in_grid_x: list[int] = []
        for op in dec.ops:
            if op.entry_point == GRAIN_KERNEL_WINO_IN:
                wino_in_grid_x.append(op.grid[0])
            for binding in op.bindings:
                if binding.allocation_id == weights_alloc.id:
                    assert binding.label, f"Missing label on weight binding in {op.entry_point}"
                    spec = slab_layout.entry(binding.label)
                    assert binding.byte_offset == spec.byte_offset, (
                        f"Offset mismatch for {binding.label!r}: "
                        f"program={binding.byte_offset} != slab={spec.byte_offset}"
                    )
                    assert binding.byte_offset + spec.byte_length <= weights_alloc.nbytes
                    if binding.byte_offset == 0:
                        assert binding.label == "body.0.rdb1.conv1.wino_u"
                    prev_off = bound_weights.get(binding.label)
                    if prev_off is not None:
                        assert prev_off == binding.byte_offset
                    bound_weights[binding.label] = binding.byte_offset
                    weight_use_counts[binding.label] = weight_use_counts.get(binding.label, 0) + 1

        # All 702 tensors (349 wino_u + conv_first/last weights + 351 biases) bound across strips
        assert set(bound_weights.keys()) == {e.name for e in slab_layout.entries}
        assert weight_use_counts["conv_first.weight"] == 1
        assert weight_use_counts["body.0.rdb1.conv1.wino_u"] == ws.num_rdb_strips
        assert weight_use_counts["conv_body.wino_u"] == num_body_strips
        assert weight_use_counts["conv_up1.wino_u"] == num_up1_strips
        assert weight_use_counts["conv_up2.wino_u"] == ws.num_tail_strips
        assert weight_use_counts["conv_hr.wino_u"] == ws.num_tail_strips
        assert weight_use_counts["conv_last.weight_transposed"] == ws.num_tail_strips

        # Verify incremental Winograd input-transform grid_x across all emitted strips:
        # Each RDB runs num_rdb_strips strips of [2, 1, 1, 1, 1]; tail stages all run grid_x=2.
        expected_grid_x = (
            [2, 1, 1, 1, 1] * (69 * ws.num_rdb_strips)
            + [2] * num_body_strips
            + [2] * num_up1_strips
            + [2, 2] * ws.num_tail_strips
        )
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

    # Verify exact dense-concat producer->consumer slice chain, packed binary ABI
    # structs (GrainWino2dInParams <11Ii, GrainWino2dGemmParams <4I,
    # GrainWino2dOutParams <7Ii2I2f, GrainConv2dLastBlendParams <8If2Ii4I) in
    # `artifacts.weight_payloads["abi.wino2d_params"]`, FULL-FRAME strip coverage
    # (zero truncation), AND strict wino_v / wino_m / strip buffer bounds for EVERY
    # dispatch across ALL buckets!
    wino_params_alloc = artifacts.storage.by_name("abi.wino2d_params")
    assert "abi.wino2d_params" in artifacts.weight_payloads
    params_blob = artifacts.weight_payloads["abi.wino2d_params"]
    assert len(params_blob) == wino_params_alloc.nbytes

    # Verify VISION ingest writes directly to STATE_ROWS (`state.input_rgb_f32`) with
    # packed GrainConv2dInputConvertParams (W, H, 0, 0) in abi.wino2d_params (never
    # uninitialized/seed-bearing abi.scalars@0), and DECODE consumes state.input_rgb_f32
    # directly without re-running input_to_rgb.
    cont_alloc = artifacts.storage.by_name("state.realesrgan_rows")
    scalars_alloc = artifacts.storage.by_name("abi.scalars")
    vis_prog = next(
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.VISION
    )
    vis_dst_b = vis_prog.ops[0].bindings[1]
    assert vis_dst_b.allocation_id == cont_alloc.id
    assert vis_dst_b.byte_offset == artifacts.contract.continuation.row_bytes
    assert vis_dst_b.label == "state.input_rgb_f32"
    vis_p_b = vis_prog.ops[0].bindings[2]
    assert vis_p_b.allocation_id == wino_params_alloc.id
    assert vis_p_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
    max_plan = max(bucket_plans, key=lambda p: p.total_workspace_bytes)
    assert struct.unpack_from("<4I", params_blob, vis_p_b.byte_offset) == (
        max_plan.input_width,
        max_plan.input_height,
        0,
        0,
    )

    from smelt.preparation.programs import BarrierKind, OpType

    decode_progs_all = [
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.DIFFUSION_DECODE
    ]
    for plan, dec in zip(bucket_plans, decode_progs_all, strict=True):
        # Verify DECODE starts at conv_first reading state.input_rgb_f32 directly,
        # and verify FirstUnshuffle (H, W, H_u, W_u) and Lanczos4H (H, W, W_out, 0).
        assert dec.ops[0].entry_point == GRAIN_KERNEL_CONV_FIRST
        assert dec.ops[0].bindings[0].allocation_id == cont_alloc.id
        assert dec.ops[0].bindings[0].byte_offset == artifacts.contract.continuation.row_bytes
        first_unshuf_b = dec.ops[0].bindings[5]
        assert first_unshuf_b.allocation_id == wino_params_alloc.id
        assert struct.unpack_from("<4I", params_blob, first_unshuf_b.byte_offset) == (
            plan.input_height,
            plan.input_width,
            plan.h_u,
            plan.w_u,
        )
        lanczos_op = next(op for op in dec.ops if op.entry_point == GRAIN_KERNEL_LANCZOS4_H)
        assert lanczos_op.bindings[0].allocation_id == cont_alloc.id
        assert lanczos_op.bindings[0].byte_offset == artifacts.contract.continuation.row_bytes
        lanczos_b = lanczos_op.bindings[2]
        assert lanczos_b.allocation_id == wino_params_alloc.id
        assert struct.unpack_from("<4I", params_blob, lanczos_b.byte_offset) == (
            plan.input_height,
            plan.input_width,
            plan.output_width,
            0,
        )
        v_reg = next(r for r in plan.scratch_layout.regions if r.name == "wino_v")
        m_reg = next(r for r in plan.scratch_layout.regions if r.name == "wino_m")
        rdb_reg = next(r for r in plan.scratch_layout.regions if r.name == "rdb_dense_buf")
        num_body_strips = (plan.tile_h_u + plan.body_strip_tile_h - 1) // plan.body_strip_tile_h
        num_up1_strips = (plan.h_u + plan.up1_strip_tile_h - 1) // plan.up1_strip_tile_h

        # 1. Verify EVERY single wino_in / wino_gemm / conv_last dispatch fits strictly
        # inside wino_v, wino_m, and hr_strip_buf (ZERO buffer overrun), and verify
        # runtime CORE_PARAMETER 0 (`lanczos_blend` at abi.scalars@64) is patched into
        # live GrainConv2dLastBlendParams (abi.scalars@128, offsetof==32) before conv_last.
        for op_i, op in enumerate(dec.ops):
            if op.entry_point == GRAIN_KERNEL_WINO_IN:
                p_b = op.bindings[2]
                assert p_b.allocation_id == wino_params_alloc.id
                assert p_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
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
                    _up2x,
                    _y_in_base,
                ) = struct.unpack_from("<11Ii", params_blob, p_b.byte_offset)
                assert cin_in > 0 and cin_in % 8 == 0
                assert v_stride_in % 8 == 0 and c_dst_off % 8 == 0
                assert c_dst_off + cin_in <= v_stride_in
                assert strip_h > 0 and ty0 + strip_h <= (h_out + 1) // 2
                assert tile_w == (w_out + 1) // 2
                tiles_in = strip_h * tile_w
                assert 16 * tiles_in * v_stride_in * 2 <= v_reg.byte_length
                assert h_in > 0 and w_in > 0
            elif op.entry_point in (GRAIN_KERNEL_WINO_GEMM_N32, GRAIN_KERNEL_WINO_GEMM_N64):
                p_b = op.bindings[3]
                assert p_b.allocation_id == wino_params_alloc.id
                assert p_b.byte_offset % METAL4_STRIDE_ALIGN_BYTES == 0
                tiles_g, cin_g, v_stride_g, cout_g = struct.unpack_from(
                    "<4I", params_blob, p_b.byte_offset
                )
                assert tiles_g > 0 and cin_g <= v_stride_g
                assert 16 * tiles_g * v_stride_g * 2 <= v_reg.byte_length
                assert 16 * tiles_g * cout_g * 2 <= m_reg.byte_length
            elif op.entry_point == GRAIN_KERNEL_CONV_LAST_BLEND:
                # Immediately preceded by: (a) 64 B template copy -> scalars@128,
                # (b) 4 B runtime CORE_PARAMETER copy scalars@64 -> scalars@160.
                copy_tmpl = dec.ops[op_i - 2]
                patch_blend = dec.ops[op_i - 1]
                assert copy_tmpl.op_type is OpType.BUFFER_COPY and copy_tmpl.copy_nbytes == 64
                assert copy_tmpl.barrier_before is BarrierKind.DEVICE_FLUSH
                assert copy_tmpl.bindings[0].allocation_id == scalars_alloc.id
                assert copy_tmpl.bindings[0].byte_offset == 128
                assert copy_tmpl.bindings[1].allocation_id == wino_params_alloc.id
                tmpl_off = copy_tmpl.bindings[1].byte_offset
                assert tmpl_off % METAL4_STRIDE_ALIGN_BYTES == 0
                # Verify real smelt -> forge SymbolicOp serialization direction (src -> dst):
                # OpRecord.to_bundle_op() unpacks `dst, src = self.bindings`, so
                # src_allocation_id == wino_params_alloc and dst_allocation_id == scalars_alloc.
                tmpl_cd = copy_tmpl.to_bundle_op()
                assert tmpl_cd["op"] == "buffer_copy"
                assert tmpl_cd["src_allocation_id"] == wino_params_alloc.id
                assert tmpl_cd["src_offset"] == tmpl_off
                assert tmpl_cd["dst_allocation_id"] == scalars_alloc.id
                assert tmpl_cd["dst_offset"] == 128
                assert tmpl_cd["size"] == 64

                assert patch_blend.op_type is OpType.BUFFER_COPY and patch_blend.copy_nbytes == 4
                assert patch_blend.barrier_before is BarrierKind.DEVICE_FLUSH
                assert patch_blend.bindings[0].allocation_id == scalars_alloc.id
                assert patch_blend.bindings[0].byte_offset == 128 + 32
                assert patch_blend.bindings[1].allocation_id == scalars_alloc.id
                assert patch_blend.bindings[1].byte_offset == 64
                patch_cd = patch_blend.to_bundle_op()
                assert patch_cd["op"] == "buffer_copy"
                assert patch_cd["src_allocation_id"] == scalars_alloc.id
                assert patch_cd["src_offset"] == 64
                assert patch_cd["dst_allocation_id"] == scalars_alloc.id
                assert patch_cd["dst_offset"] == 128 + 32
                assert patch_cd["size"] == 4
                assert op.barrier_before is BarrierKind.DEVICE_FLUSH

                p_b = op.bindings[-1]
                assert p_b.allocation_id == scalars_alloc.id
                assert p_b.byte_offset == 128
                (
                    h2,
                    w2,
                    h_out,
                    w_out,
                    h_in,
                    _stride,
                    out_mode,
                    write_f32,
                    _blend,
                    y_s,
                    y_e,
                    y_hr_base,
                    hr_rows,
                    _p0,
                    _p1,
                    _p2,
                ) = struct.unpack_from("<8If2Ii4I", params_blob, tmpl_off)
                assert (h2, w2, h_out, w_out, h_in, out_mode, write_f32) == (
                    4 * plan.h_u,
                    4 * plan.w_u,
                    plan.output_height,
                    plan.output_width,
                    plan.input_height,
                    0,
                    0,
                )
                assert 0 < hr_rows <= plan.max_tail_rows
                assert y_hr_base <= (y_s - 1 if y_s > 0 else 0)
                assert y_hr_base + hr_rows >= min(h2, y_e + 1)

        # 2. Verify FULL-FRAME strip coverage for RDB0 (all strips partition [0, h_u)),
        # conv_body (partitions [0, tile_h_u)), conv_up1 (partitions [0, h_u)),
        # and fused tail conv_last (partitions [0, output_height))!
        rdb0_len = plan.num_rdb_strips * 5 * 3
        rdb0_ops = dec.ops[1 : 1 + rdb0_len]
        rdb0_y_spans: list[tuple[int, int]] = []
        for s in range(plan.num_rdb_strips):
            conv5_out = rdb0_ops[s * 15 + 4 * 3 + 2]
            assert conv5_out.entry_point == GRAIN_KERNEL_WINO_OUT
            out_fields = struct.unpack_from("<7Ii2I2f", params_blob, conv5_out.bindings[-1].byte_offset)
            rdb0_y_spans.append((out_fields[8], out_fields[9]))
        assert rdb0_y_spans[0][0] == 0 and rdb0_y_spans[-1][1] == plan.h_u
        for (a_lo, a_hi), (b_lo, b_hi) in zip(rdb0_y_spans, rdb0_y_spans[1:]):
            assert a_lo < a_hi == b_lo < b_hi

        body_start = 1 + 69 * rdb0_len
        body_ops = dec.ops[body_start : body_start + num_body_strips * 3]
        body_ty_spans: list[tuple[int, int]] = []
        for s in range(num_body_strips):
            op_in = body_ops[3 * s]
            in_f = struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
            assert (in_f[4], in_f[5], in_f[6], in_f[10]) == (64, 64, 0, 0)
            body_ty_spans.append((in_f[7], in_f[7] + in_f[8]))
        assert body_ty_spans[0][0] == 0 and body_ty_spans[-1][1] == plan.tile_h_u
        for (_, a_hi), (b_lo, _) in zip(body_ty_spans, body_ty_spans[1:]):
            assert a_hi == b_lo

        up1_start = body_start + num_body_strips * 3
        up1_ops = dec.ops[up1_start : up1_start + num_up1_strips * 3]
        up1_ty_spans: list[tuple[int, int]] = []
        for s in range(num_up1_strips):
            op_in = up1_ops[3 * s]
            in_f = struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
            assert (in_f[4], in_f[5], in_f[6], in_f[10]) == (64, 64, 0, 1)
            up1_ty_spans.append((in_f[7], in_f[7] + in_f[8]))
        assert up1_ty_spans[0][0] == 0 and up1_ty_spans[-1][1] == plan.h_u
        for (_, a_hi), (b_lo, _) in zip(up1_ty_spans, up1_ty_spans[1:]):
            assert a_hi == b_lo

        tail_start = up1_start + num_up1_strips * 3 + 1  # +1 for lanczos4_h
        tail_ops = dec.ops[tail_start:]
        assert len(tail_ops) == plan.num_tail_strips * 9
        tail_y_spans: list[tuple[int, int]] = []
        for s in range(plan.num_tail_strips):
            up2_in = tail_ops[s * 9 + 0]
            hr_in = tail_ops[s * 9 + 3]
            copy_tmpl = tail_ops[s * 9 + 6]
            patch_blend = tail_ops[s * 9 + 7]
            last_op = tail_ops[s * 9 + 8]
            assert last_op.entry_point == GRAIN_KERNEL_CONV_LAST_BLEND
            up2_f = struct.unpack_from("<11Ii", params_blob, up2_in.bindings[2].byte_offset)
            hr_f = struct.unpack_from("<11Ii", params_blob, hr_in.bindings[2].byte_offset)
            assert (up2_f[4], up2_f[5], up2_f[6], up2_f[10]) == (64, 64, 0, 1)
            assert (hr_f[4], hr_f[5], hr_f[6], hr_f[10]) == (64, 64, 0, 0)
            # Simulate executing the two BUFFER_COPY ops with runtime lanczos_blend=0.30
            sim_scalars = bytearray(256)
            sim_scalars[64:68] = struct.pack("<f", 0.30)
            tmpl_off = copy_tmpl.bindings[1].byte_offset
            dst_t = copy_tmpl.bindings[0].byte_offset
            sim_scalars[dst_t : dst_t + copy_tmpl.copy_nbytes] = params_blob[
                tmpl_off : tmpl_off + copy_tmpl.copy_nbytes
            ]
            dst_p = patch_blend.bindings[0].byte_offset
            src_p = patch_blend.bindings[1].byte_offset
            sim_scalars[dst_p : dst_p + patch_blend.copy_nbytes] = sim_scalars[
                src_p : src_p + patch_blend.copy_nbytes
            ]
            last_f = struct.unpack_from("<8If2Ii4I", sim_scalars, last_op.bindings[-1].byte_offset)
            assert last_f[8] == pytest.approx(0.30)
            tail_y_spans.append((last_f[9], last_f[10]))
        assert tail_y_spans[0][0] == 0 and tail_y_spans[-1][1] == plan.output_height
        for (a_lo, a_hi), (b_lo, b_hi) in zip(tail_y_spans, tail_y_spans[1:]):
            assert a_lo < a_hi == b_lo < b_hi
        assert rdb_reg.byte_length == plan.rdb_dense_buf_bytes

    # Spot-check strip 0 of bucket 0 RDB1 exact dense-concat producer->consumer chain
    first_dec = decode_progs_all[0]
    first_plan = bucket_plans[0]
    slice32_aligned = (
        (first_plan.max_rdb_rows * first_plan.w_u * 32 * 2 + METAL4_STRIDE_ALIGN_BYTES - 1)
        // METAL4_STRIDE_ALIGN_BYTES
        * METAL4_STRIDE_ALIGN_BYTES
    )
    rdb1_s0_ops = first_dec.ops[1 : 1 + 5 * 3]
    written_slices: list[int] = []
    read_slices: list[int] = []
    v_labels: list[str] = []
    in_param_offsets: list[int] = []
    unpacked_in_triples: list[tuple[int, int, int]] = []
    unpacked_gemm_cins: list[tuple[int, int, int]] = []
    for c in range(5):
        op_in, op_gm, op_out = rdb1_s0_ops[3 * c : 3 * c + 3]
        v_labels.append(op_in.bindings[1].label)
        in_param_offsets.append(op_in.bindings[2].byte_offset)
        in_f = struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
        unpacked_in_triples.append((in_f[4], in_f[5], in_f[6]))
        _t, cin_g, v_str_g, cout_g = struct.unpack_from(
            "<4I", params_blob, op_gm.bindings[3].byte_offset
        )
        unpacked_gemm_cins.append((cin_g, v_str_g, cout_g))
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
    assert unpacked_gemm_cins == [
        (64, 192, 32),
        (96, 192, 32),
        (128, 192, 32),
        (160, 192, 32),
        (192, 192, 64),
    ]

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
    odd_conv5_in = odd_dec.ops[1 + 4 * 3]
    odd_slice4_off = odd_conv5_in.bindings[0].byte_offset
    assert odd_conv5_in.bindings[0].allocation_id == odd_scratch_alloc.id
    assert odd_slice4_off % METAL4_STRIDE_ALIGN_BYTES == 0
    assert (
        odd_slice4_off + odd_plan.max_rdb_rows * odd_plan.w_u * 32 * 2
        <= odd_reg.byte_offset + odd_reg.byte_length
    )

    expected_total_dispatches = 1  # VISION
    expected_total_rdb_wino_in = 0
    for plan in bucket_plans:
        nb = (plan.tile_h_u + plan.body_strip_tile_h - 1) // plan.body_strip_tile_h
        nu1 = (plan.h_u + plan.up1_strip_tile_h - 1) // plan.up1_strip_tile_h
        expected_total_dispatches += (
            1 + 69 * plan.num_rdb_strips * 15 + nb * 3 + nu1 * 3 + 1 + plan.num_tail_strips * 9
        )
        expected_total_rdb_wino_in += 23 * 3 * plan.num_rdb_strips * 4
    assert checked_dispatches == expected_total_dispatches
    assert checked_rdb_wino_in == expected_total_rdb_wino_in


def test_realesrgan_abi_structs_match_grain_packers_bit_exact() -> None:
    """Cross-check all 7 packed ABI structs in abi.wino2d_params bit-for-bit against grain#69."""
    pytest.importorskip("smelt.preparation")
    gspec = pytest.importorskip("grain.specialize")
    from smelt.components.capacity import ProgramKind
    from smelt.preparation.programs import BarrierKind, OpType

    artifacts = build_realesrgan_prepared_artifacts(arm_name="wino2d_f16")
    params_blob = artifacts.weight_payloads["abi.wino2d_params"]
    wino_params_alloc = artifacts.storage.by_name("abi.wino2d_params")

    vis_prog = next(
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.VISION
    )
    max_plan = max(
        (plan_realesrgan_x2plus(b.width // 2, b.height // 2) for b in REALESRGAN_X2PLUS_RECIPE.resolution_buckets),
        key=lambda p: p.total_workspace_bytes,
    )
    v_off = vis_prog.ops[0].bindings[2].byte_offset
    assert params_blob[v_off : v_off + 16] == gspec.pack_conv2d_input_convert_params(
        max_plan.input_width, max_plan.input_height
    )

    decode_progs = [
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.DIFFUSION_DECODE
    ]
    for bucket, dec in zip(REALESRGAN_X2PLUS_RECIPE.resolution_buckets, decode_progs, strict=True):
        plan = plan_realesrgan_x2plus(bucket.width // 2, bucket.height // 2)
        checked_kinds: set[str] = {"input_convert"}
        for op_i, op in enumerate(dec.ops):
            if op.op_type is not OpType.COMPUTE_DISPATCH:
                continue
            if op.entry_point == GRAIN_KERNEL_CONV_LAST_BLEND:
                # Template lives in wino_params_alloc via preceding BUFFER_COPY op[op_i - 2],
                # patched at runtime with CORE_PARAMETER 0 via op[op_i - 1].
                off = dec.ops[op_i - 2].bindings[1].byte_offset
                (
                    h2,
                    w2,
                    h_out,
                    w_out,
                    h_in,
                    stride,
                    out_mode,
                    write_f32,
                    blend,
                    y_s,
                    y_e,
                    y_hr_base,
                    hr_rows,
                    _p0,
                    _p1,
                    _p2,
                ) = struct.unpack_from("<8If2Ii4I", params_blob, off)
                assert params_blob[off : off + 64] == gspec.pack_conv2d_last_blend_params(
                    h2,
                    w2,
                    h_out,
                    w_out,
                    h_in,
                    dst_row_stride=stride,
                    out_mode=out_mode,
                    write_f32=write_f32,
                    lanczos_blend=blend,
                    y_out_start=y_s,
                    y_out_end=y_e,
                    y_hr_base=y_hr_base,
                    hr_rows=hr_rows,
                )
                # Also verify runtime patched blend=0.30 matches grain#69 packer bit-for-bit!
                patched = bytearray(params_blob[off : off + 64])
                patched[32:36] = struct.pack("<f", 0.30)
                assert bytes(patched) == gspec.pack_conv2d_last_blend_params(
                    h2,
                    w2,
                    h_out,
                    w_out,
                    h_in,
                    dst_row_stride=stride,
                    out_mode=out_mode,
                    write_f32=write_f32,
                    lanczos_blend=0.30,
                    y_out_start=y_s,
                    y_out_end=y_e,
                    y_hr_base=y_hr_base,
                    hr_rows=hr_rows,
                )
                checked_kinds.add("conv_last")
                continue
            p_b = next(
                (b for b in op.bindings if b.allocation_id == wino_params_alloc.id),
                None,
            )
            assert p_b is not None
            off = p_b.byte_offset
            if op.entry_point == GRAIN_KERNEL_CONV_FIRST:
                h, w, hu, wu = struct.unpack_from("<4I", params_blob, off)
                assert params_blob[off : off + 16] == gspec.pack_conv2d_first_unshuffle_params(
                    h, w, h_u=hu, w_u=wu
                )
                checked_kinds.add("conv_first")
            elif op.entry_point == GRAIN_KERNEL_WINO_IN:
                h_in, w_in, h_out, w_out, cin, v_str, c_off, ty0, sh, tw, up2x, y_base = (
                    struct.unpack_from("<11Ii", params_blob, off)
                )
                assert params_blob[off : off + 48] == gspec.pack_wino2d_in_params(
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    cin,
                    v_stride=v_str,
                    c_dst_off=c_off,
                    ty0=ty0,
                    strip_h=sh,
                    tile_w=tw,
                    upsample2x=up2x,
                    y_in_base=y_base,
                )
                checked_kinds.add("wino_in")
            elif op.entry_point in (GRAIN_KERNEL_WINO_GEMM_N32, GRAIN_KERNEL_WINO_GEMM_N64):
                tiles, cin, v_str, cout = struct.unpack_from("<4I", params_blob, off)
                assert params_blob[off : off + 16] == gspec.pack_wino2d_gemm_params(
                    tiles, cin, cout, v_stride=v_str
                )
                checked_kinds.add("wino_gemm")
            elif op.entry_point == GRAIN_KERNEL_WINO_OUT:
                h_out, w_out, cout, ty0, sh, tw, flags, y_base, y_lo, y_hi, r1, r2 = (
                    struct.unpack_from("<7Ii2I2f", params_blob, off)
                )
                assert params_blob[off : off + 48] == gspec.pack_wino2d_out_params(
                    h_out,
                    w_out,
                    cout,
                    ty0=ty0,
                    strip_h=sh,
                    tile_w=tw,
                    flags=flags,
                    y_out_base=y_base,
                    y_clip_lo=y_lo,
                    y_clip_hi=y_hi,
                    res1_scale=r1,
                    res2_scale=r2,
                )
                checked_kinds.add("wino_out")
            elif op.entry_point == GRAIN_KERNEL_LANCZOS4_H:
                h, w, w_out, _pad = struct.unpack_from("<4I", params_blob, off)
                assert params_blob[off : off + 16] == gspec.pack_lanczos4_h_params(
                    h, w, w_out=w_out
                )
                checked_kinds.add("lanczos4_h")
        assert checked_kinds == {
            "input_convert",
            "conv_first",
            "wino_in",
            "wino_gemm",
            "wino_out",
            "lanczos4_h",
            "conv_last",
        }
        del plan


def test_realesrgan_strip_tiled_schedule_matches_full_frame_fp64() -> None:
    """Execute the unpacked Contract-v4 strip ABI structs in FP64 vs full-frame direct conv2d.

    Exercises multi-strip RDB (including double-residual RDB3, y_in_base, y_out_base,
    y_clip_lo/y_clip_hi, incremental c_dst_off into V_stride=192), strip-tiled conv_body,
    conv_up1 (upsample2x=1), and fused strip-tiled tail (conv_up2 -> conv_hr -> conv_last
    with y_hr_base / hr_rows) and proves < 1e-12 numerical parity with full-frame execution.
    """
    pytest.importorskip("smelt.preparation")
    from diffusion_alloys.recipes._types import ResolutionBucket
    from smelt.components.capacity import ProgramKind

    # 32x64 output -> 16x32 input -> 8x16 unshuffled; rdb_strip_h=6 -> 3 RDB strips,
    # target_tiles=96 -> 2 up1 strips + 4 fused tail strips.
    bucket = ResolutionBucket(width=32, height=64, frames=1, label="strip-num-test")
    artifacts = build_realesrgan_prepared_artifacts(
        arm_name="wino2d_f16",
        buckets=(bucket,),
        rdb_strip_h=6,
        target_tiles=96,
    )
    plan = plan_realesrgan_x2plus(16, 32, rdb_strip_h=6, target_tiles=96)
    assert plan.num_rdb_strips == 3
    assert plan.num_tail_strips >= 2
    num_up1_strips = (plan.h_u + plan.up1_strip_tile_h - 1) // plan.up1_strip_tile_h
    assert num_up1_strips >= 2

    params_blob = artifacts.weight_payloads["abi.wino2d_params"]
    dec = next(
        p for p in artifacts.catalog.programs if p.signature.kind == ProgramKind.DIFFUSION_DECODE
    )

    def _conv3x3_spatial(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        *,
        h_out: int,
        w_out: int,
        ty0: int,
        strip_h: int,
        upsample2x: int,
        y_in_base: int,
        y_out_base: int,
        y_clip_lo: int,
        y_clip_hi: int,
        flags: int,
        res1: np.ndarray | None = None,
        res2: np.ndarray | None = None,
        res1_scale: float = 0.0,
        res2_scale: float = 0.0,
        dst: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact FP64 semantic simulator of grain#69 wino_in -> gemm -> wino_out strip ABI."""
        h_in, w_in, cin = x.shape
        cout = w.shape[0]
        if dst is None:
            dst = np.zeros((h_out, w_out, cout), dtype=np.float64)
        # Extract the exact [y_row_lo, y_row_hi) tile window covered by (ty0, strip_h)
        y_row_lo = 2 * ty0
        y_row_hi = min(h_out, 2 * (ty0 + strip_h))
        for y in range(max(y_row_lo, y_clip_lo), min(y_row_hi, y_clip_hi)):
            for x_pos in range(w_out):
                acc = b.copy()
                for ky in (-1, 0, 1):
                    gy = y + ky
                    if gy < 0 or gy >= h_out:
                        continue
                    sy = (gy // 2) if upsample2x else gy
                    ly = sy - y_in_base
                    if ly < 0 or ly >= h_in:
                        continue
                    for kx in (-1, 0, 1):
                        gx = x_pos + kx
                        if gx < 0 or gx >= w_out:
                            continue
                        sx = (gx // 2) if upsample2x else gx
                        if sx < 0 or sx >= w_in:
                            continue
                        acc += w[:, :, ky + 1, kx + 1] @ x[ly, sx]
                if flags == 1:
                    acc = np.where(acc >= 0.0, acc, 0.2 * acc)
                elif flags == 2:
                    assert res1 is not None
                    acc = res1[y, x_pos] + res1_scale * acc
                elif flags == 4:
                    assert res1 is not None and res2 is not None
                    acc = res2[y, x_pos] + res2_scale * (res1[y, x_pos] + res1_scale * acc)
                dst[y - y_out_base, x_pos] = acc
        return dst

    rng = np.random.default_rng(20270102)
    # 1. Multi-strip RDB3 (double residual, 5 dense-concat convs, V_stride=192)
    x_rrdb_in = rng.standard_normal((plan.h_u, plan.w_u, 64)) * 0.2
    x_rdb2_out = rng.standard_normal((plan.h_u, plan.w_u, 64)) * 0.2
    rdb_ws = [
        rng.standard_normal((cout, cin, 3, 3)) * 0.05
        for cin, cout in REALESRGAN_X2PLUS_GEOMETRY.rdb_channel_pairs
    ]
    rdb_bs = [rng.standard_normal((cout,)) * 0.05 for _, cout in REALESRGAN_X2PLUS_GEOMETRY.rdb_channel_pairs]

    # Full-frame reference RDB3
    cur_cat = x_rdb2_out
    for c_idx in range(4):
        yc = _conv3x3_spatial(
            cur_cat,
            rdb_ws[c_idx],
            rdb_bs[c_idx],
            h_out=plan.h_u,
            w_out=plan.w_u,
            ty0=0,
            strip_h=plan.tile_h_u,
            upsample2x=0,
            y_in_base=0,
            y_out_base=0,
            y_clip_lo=0,
            y_clip_hi=plan.h_u,
            flags=1,
        )
        cur_cat = np.concatenate([cur_cat, yc], axis=-1)
    ref_rdb3 = _conv3x3_spatial(
        cur_cat,
        rdb_ws[4],
        rdb_bs[4],
        h_out=plan.h_u,
        w_out=plan.w_u,
        ty0=0,
        strip_h=plan.tile_h_u,
        upsample2x=0,
        y_in_base=0,
        y_out_base=0,
        y_clip_lo=0,
        y_clip_hi=plan.h_u,
        flags=4,
        res1=x_rdb2_out,
        res2=x_rrdb_in,
        res1_scale=float(np.float32(0.2)),
        res2_scale=float(np.float32(0.2)),
    )

    # Strip-tiled execution driven directly by RDB3's unpacked abi.wino2d_params structs
    rdb_stride = plan.num_rdb_strips * 15
    rdb3_ops = dec.ops[1 + 2 * rdb_stride : 1 + 3 * rdb_stride]
    strip_rdb3_out = np.full((plan.h_u, plan.w_u, 64), np.nan, dtype=np.float64)
    for s in range(plan.num_rdb_strips):
        s_ops = rdb3_ops[s * 15 : (s + 1) * 15]
        # Strip-local 192ch assembled incrementally via (c_dst_off, Cin)
        v_strip: np.ndarray | None = None
        strip_y_base = 0
        strip_rows_s = 0
        x_slices: list[np.ndarray] = []
        for c in range(5):
            op_in, op_gm, op_out = s_ops[3 * c : 3 * c + 3]
            h_in, w_in, h_out, w_out, cin_in, v_str, c_off, ty0, sh, tw, up2x, y_in_b = (
                struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
            )
            _t, cin_g, v_str_g, cout_g = struct.unpack_from(
                "<4I", params_blob, op_gm.bindings[3].byte_offset
            )
            ho_o, wo_o, co_o, ty0_o, sh_o, tw_o, flags, y_out_b, y_lo, y_hi, r1s, r2s = (
                struct.unpack_from("<7Ii2I2f", params_blob, op_out.bindings[-1].byte_offset)
            )
            assert (v_str, v_str_g, ho_o, wo_o, co_o, ty0_o, sh_o, tw_o) == (
                192,
                192,
                h_out,
                w_out,
                cout_g,
                ty0,
                sh,
                tw,
            )
            if c == 0:
                strip_rows_s = y_hi - y_lo
                strip_y_base = y_out_b
                v_strip = np.zeros((strip_rows_s, w_out, v_str), dtype=np.float64)
                # Copy halo window of global x_rdb2_out into v_strip[..., 0:64]
                assert h_in == plan.h_u and y_in_b == 0 and c_off == 0 and cin_in == 64
                v_strip[:, :, 0:64] = x_rdb2_out[y_lo:y_hi, :, :]
                # conv1 reads global x_rdb2_out with y_in_base=0 -> writes strip-local x1
                x_slice = np.zeros((strip_rows_s, w_out, 32), dtype=np.float64)
                _conv3x3_spatial(
                    x_rdb2_out,
                    rdb_ws[0],
                    rdb_bs[0],
                    h_out=h_out,
                    w_out=w_out,
                    ty0=ty0,
                    strip_h=sh,
                    upsample2x=up2x,
                    y_in_base=y_in_b,
                    y_out_base=y_out_b,
                    y_clip_lo=y_lo,
                    y_clip_hi=y_hi,
                    flags=flags,
                    dst=x_slice,
                )
                x_slices.append(x_slice)
            else:
                assert v_strip is not None
                assert h_in == strip_rows_s and y_in_b == strip_y_base
                v_strip[:, :, c_off : c_off + cin_in] = x_slices[c - 1]
                cat_in = v_strip[:, :, :cin_g]
                if c < 4:
                    x_slice = np.zeros((strip_rows_s, w_out, 32), dtype=np.float64)
                    _conv3x3_spatial(
                        cat_in,
                        rdb_ws[c],
                        rdb_bs[c],
                        h_out=h_out,
                        w_out=w_out,
                        ty0=ty0,
                        strip_h=sh,
                        upsample2x=up2x,
                        y_in_base=strip_y_base,
                        y_out_base=y_out_b,
                        y_clip_lo=y_lo,
                        y_clip_hi=y_hi,
                        flags=flags,
                        dst=x_slice,
                    )
                    x_slices.append(x_slice)
                else:
                    assert flags == 4 and y_out_b == 0
                    _conv3x3_spatial(
                        cat_in,
                        rdb_ws[4],
                        rdb_bs[4],
                        h_out=h_out,
                        w_out=w_out,
                        ty0=ty0,
                        strip_h=sh,
                        upsample2x=up2x,
                        y_in_base=strip_y_base,
                        y_out_base=y_out_b,
                        y_clip_lo=y_lo,
                        y_clip_hi=y_hi,
                        flags=flags,
                        res1=x_rdb2_out,
                        res2=x_rrdb_in,
                        res1_scale=r1s,
                        res2_scale=r2s,
                        dst=strip_rdb3_out,
                    )
    assert np.all(np.isfinite(strip_rdb3_out))
    assert float(np.max(np.abs(strip_rdb3_out - ref_rdb3))) < 1e-12

    # 2. Multi-strip conv_up1 (upsample2x=1) + fused tail (conv_up2 -> conv_hr -> conv_last)
    w_up1 = rng.standard_normal((64, 64, 3, 3)) * 0.05
    b_up1 = rng.standard_normal((64,)) * 0.05
    w_up2 = rng.standard_normal((64, 64, 3, 3)) * 0.05
    b_up2 = rng.standard_normal((64,)) * 0.05
    w_hr = rng.standard_normal((64, 64, 3, 3)) * 0.05
    b_hr = rng.standard_normal((64,)) * 0.05
    w_last = rng.standard_normal((3, 64, 3, 3)) * 0.05
    b_last = rng.standard_normal((3,)) * 0.05

    h1, w1 = 2 * plan.h_u, 2 * plan.w_u
    h2, w2 = 4 * plan.h_u, 4 * plan.w_u
    ref_up1 = _conv3x3_spatial(
        ref_rdb3,
        w_up1,
        b_up1,
        h_out=h1,
        w_out=w1,
        ty0=0,
        strip_h=plan.h_u,
        upsample2x=1,
        y_in_base=0,
        y_out_base=0,
        y_clip_lo=0,
        y_clip_hi=h1,
        flags=1,
    )
    ref_up2 = _conv3x3_spatial(
        ref_up1,
        w_up2,
        b_up2,
        h_out=h2,
        w_out=w2,
        ty0=0,
        strip_h=2 * plan.h_u,
        upsample2x=1,
        y_in_base=0,
        y_out_base=0,
        y_clip_lo=0,
        y_clip_hi=h2,
        flags=1,
    )
    ref_hr = _conv3x3_spatial(
        ref_up2,
        w_hr,
        b_hr,
        h_out=h2,
        w_out=w2,
        ty0=0,
        strip_h=2 * plan.h_u,
        upsample2x=0,
        y_in_base=0,
        y_out_base=0,
        y_clip_lo=0,
        y_clip_hi=h2,
        flags=1,
    )
    ref_last = _conv3x3_spatial(
        ref_hr,
        w_last,
        b_last,
        h_out=h2,
        w_out=w2,
        ty0=0,
        strip_h=2 * plan.h_u,
        upsample2x=0,
        y_in_base=0,
        y_out_base=0,
        y_clip_lo=0,
        y_clip_hi=plan.output_height,
        flags=0,
    )[: plan.output_height, : plan.output_width, :]

    # Strip-tiled conv_up1 driven by unpacked ABI structs
    num_body_strips = (plan.tile_h_u + plan.body_strip_tile_h - 1) // plan.body_strip_tile_h
    up1_start = 1 + 69 * rdb_stride + num_body_strips * 3
    up1_ops = dec.ops[up1_start : up1_start + num_up1_strips * 3]
    strip_up1 = np.full((h1, w1, 64), np.nan, dtype=np.float64)
    for s in range(num_up1_strips):
        op_in, _op_gm, op_out = up1_ops[3 * s : 3 * s + 3]
        h_in, w_in, h_out, w_out, _c, _vs, _co, ty0, sh, _tw, up2x, y_in_b = (
            struct.unpack_from("<11Ii", params_blob, op_in.bindings[2].byte_offset)
        )
        _ho, _wo, _co2, _ty0, _sh, _tw2, flags, y_out_b, y_lo, y_hi, _r1, _r2 = (
            struct.unpack_from("<7Ii2I2f", params_blob, op_out.bindings[-1].byte_offset)
        )
        _conv3x3_spatial(
            strip_rdb3_out,
            w_up1,
            b_up1,
            h_out=h_out,
            w_out=w_out,
            ty0=ty0,
            strip_h=sh,
            upsample2x=up2x,
            y_in_base=y_in_b,
            y_out_base=y_out_b,
            y_clip_lo=y_lo,
            y_clip_hi=y_hi,
            flags=flags,
            dst=strip_up1,
        )
    assert np.all(np.isfinite(strip_up1))
    assert float(np.max(np.abs(strip_up1 - ref_up1))) < 1e-12

    # Strip-tiled fused tail (conv_up2 -> conv_hr -> conv_last) driven by unpacked ABI structs
    tail_start = up1_start + num_up1_strips * 3 + 1
    tail_ops = dec.ops[tail_start:]
    strip_last = np.full((plan.output_height, plan.output_width, 3), np.nan, dtype=np.float64)
    for s in range(plan.num_tail_strips):
        up2_in, _u2g, up2_out, hr_in, _hrg, hr_out, copy_tmpl, _patch_b, last_op = tail_ops[
            9 * s : 9 * (s + 1)
        ]
        _h, _w, h_out, w_out, _c, _vs, _co, ty0, sh, _tw, up2x, y_in_b = struct.unpack_from(
            "<11Ii", params_blob, up2_in.bindings[2].byte_offset
        )
        _ho, _wo, _co2, _ty0, _sh, _tw2, flags, y_out_b, y_lo, y_hi, _r1, _r2 = (
            struct.unpack_from("<7Ii2I2f", params_blob, up2_out.bindings[-1].byte_offset)
        )
        s_rows = y_hi - y_lo
        up2_buf = np.zeros((s_rows, w2, 64), dtype=np.float64)
        _conv3x3_spatial(
            strip_up1,
            w_up2,
            b_up2,
            h_out=h_out,
            w_out=w_out,
            ty0=ty0,
            strip_h=sh,
            upsample2x=up2x,
            y_in_base=y_in_b,
            y_out_base=y_out_b,
            y_clip_lo=y_lo,
            y_clip_hi=y_hi,
            flags=flags,
            dst=up2_buf,
        )

        hr_h_in, _hw, hr_ho, hr_wo, _hc, _hvs, _hco, hr_ty0, hr_sh, _htw, hr_up2x, hr_yin_b = (
            struct.unpack_from("<11Ii", params_blob, hr_in.bindings[2].byte_offset)
        )
        _hho, _hwo, _hco2, _hty0, _hsh, _htw2, hr_flags, hr_yout_b, hr_lo, hr_hi, _hr1, _hr2 = (
            struct.unpack_from("<7Ii2I2f", params_blob, hr_out.bindings[-1].byte_offset)
        )
        assert hr_h_in == s_rows and hr_yin_b == y_out_b
        hr_buf = np.zeros((s_rows, w2, 64), dtype=np.float64)
        _conv3x3_spatial(
            up2_buf,
            w_hr,
            b_hr,
            h_out=hr_ho,
            w_out=hr_wo,
            ty0=hr_ty0,
            strip_h=hr_sh,
            upsample2x=hr_up2x,
            y_in_base=hr_yin_b,
            y_out_base=hr_yout_b,
            y_clip_lo=hr_lo,
            y_clip_hi=hr_hi,
            flags=hr_flags,
            dst=hr_buf,
        )

        (
            l_h2,
            l_w2,
            l_hout,
            l_wout,
            _l_hin,
            _l_st,
            _l_om,
            _l_wf,
            _l_bl,
            y_s,
            y_e,
            y_hr_base,
            hr_rows,
            _p0,
            _p1,
            _p2,
        ) = struct.unpack_from("<8If2Ii4I", params_blob, copy_tmpl.bindings[1].byte_offset)
        assert (l_h2, l_w2, l_hout, l_wout, y_hr_base, hr_rows) == (
            h2,
            w2,
            plan.output_height,
            plan.output_width,
            hr_yout_b,
            s_rows,
        )
        # Direct 3x3 conv_last over strip [y_s, y_e) reading strip-local hr_buf[0..hr_rows)
        for y in range(y_s, y_e):
            for x_pos in range(l_wout):
                acc = b_last.copy()
                for ky in (-1, 0, 1):
                    gy = y + ky
                    if gy < 0 or gy >= l_h2:
                        continue
                    ly = gy - y_hr_base
                    assert 0 <= ly < hr_rows
                    for kx in (-1, 0, 1):
                        gx = x_pos + kx
                        if gx < 0 or gx >= l_w2:
                            continue
                        acc += w_last[:, :, ky + 1, kx + 1] @ hr_buf[ly, gx]
                strip_last[y, x_pos] = acc

    assert np.all(np.isfinite(strip_last))
    assert float(np.max(np.abs(strip_last - ref_last))) < 1e-12
