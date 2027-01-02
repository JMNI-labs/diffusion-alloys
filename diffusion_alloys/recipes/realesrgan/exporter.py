"""Pure-NumPy offline Winograd ``F(2x2, 3x3)`` weight exporter for ``RealESRGAN_x2plus``.

Zero heavy ML dependencies (no ``torch``, ``diffusers``, ``transformers``,
``spandrel``, ``cv2``, ``mlx``, or ``alloys``) and zero GPU/Metal calls:
1. Bounds-checked pure-NumPy ``.safetensors`` reader supporting ``F32``, ``F16``,
   and ``BF16`` source weights, rejecting truncated or out-of-bounds headers/offsets.
2. Exact FP64 NumPy Winograd ``F(2x2, 3x3)`` filter transform ``U = G @ g @ G^T``
   packing every 3x3 conv ``[Cout, Cin, 3, 3]`` into ``[16, Cout, Cin]`` FP16
   (~56.56 MiB across all 349 Winograd layers) plus FP32 ``conv_first``,
   transposed ``conv_last``, and all 351 biases into a single 128 B / 16 KiB-aligned
   resident weight slab + JSON manifest with SHA-256 checksums.
3. Exact FP64 Winograd ``F(2x2, 3x3)`` 2D convolution reference (``B^T``, ``G``,
   ``A^T``) for numerical verification against direct spatial 2D convolution.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.safetensors_io import SafetensorsReader
from diffusion_alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
)
from diffusion_alloys.recipes.realesrgan.planner import (
    REALESRGAN_DEFAULT_LANCZOS_BLEND,
    REALESRGAN_X2PLUS_GEOMETRY,
    RealEsrganGeometry,
    compute_realesrgan_slab_layout,
    expected_realesrgan_wino_layers,
)

REALESRGAN_SLAB_SCHEMA_VERSION: str = "superalloy.realesrgan_x2plus_slab.v1"
REALESRGAN_SLAB_FILENAME: str = "realesrgan_x2plus_wino2d_f16.slab"
REALESRGAN_MANIFEST_FILENAME: str = "manifest.json"

_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024

# Exact Winograd F(2x2, 3x3) transform matrices (Lavin & Gray 2016) in FP64.
WINOGRAD_G_FP64: NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

WINOGRAD_BT_FP64: NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

WINOGRAD_AT_FP64: NDArray[np.float64] = np.array(
    [
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Pure-NumPy bounds-checked safetensors reader (delegated to safetensors_io)
# & SHA-256 helper
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_checked(
    path: str | Path,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, str], dict[str, str]]:
    """Read a bounds-checked ``.safetensors`` file into FP32 NumPy arrays via :class:`SafetensorsReader`.

    Supports ``F32``, ``F16``, and ``BF16`` (plus standard numeric dtypes).
    Returns ``(tensors_f32, metadata, source_dtypes)``.
    """
    reader = SafetensorsReader(path)
    tensors: dict[str, NDArray[np.float32]] = {}
    source_dtypes: dict[str, str] = {}

    for key in reader.keys():
        ent = reader.entry(key)
        source_dtypes[key] = ent.dtype
        if ent.dtype in ("BF16", "F32", "F16", "F64"):
            tensors[key] = reader.read_f32(key)
        elif ent.dtype == "BOOL":
            tensors[key] = (
                np.frombuffer(reader.read_raw(key), dtype="?")
                .reshape(ent.shape)
                .astype(np.float32, copy=True)
            )
        else:
            tensors[key] = reader.read_array(key).astype(np.float32, copy=True)

    return tensors, dict(reader.metadata), source_dtypes


# ---------------------------------------------------------------------------
# Exact FP64 Winograd F(2x2, 3x3) transforms & spatial reference
# ---------------------------------------------------------------------------


def winograd_transform_weights_f64(
    weight_oihw: NDArray[np.floating[Any]],
) -> NDArray[np.float64]:
    """Exact FP64 Winograd ``F(2x2, 3x3)`` filter transform ``U = G @ g @ G^T``.

    Converts ``[Cout, Cin, 3, 3]`` spatial weights into C-contiguous
    ``[16, Cout, Cin]`` FP64 Winograd-domain weights with bin index ``i * 4 + j``
    matching ``esrgan_x2_metal4.mm::transform_wino_weight_f32_to_f16``.
    """
    w = np.asarray(weight_oihw, dtype=np.float64)
    if w.ndim != 4 or w.shape[2:] != (3, 3):
        raise ValueError(
            f"Winograd F(2x2, 3x3) filter transform requires shape [Cout, Cin, 3, 3], got {w.shape}"
        )
    cout, cin, _, _ = w.shape
    # t[oc, ic, a, k] = sum_i G[a, i] * g[oc, ic, i, k]
    # u[a, b, oc, ic] = sum_k t[oc, ic, a, k] * G[b, k]
    u_4d = np.einsum("ai,ocij,bj->aboc", WINOGRAD_G_FP64, w, WINOGRAD_G_FP64)
    return np.ascontiguousarray(u_4d.reshape(16, cout, cin), dtype=np.float64)


def winograd_transform_weights_f16(
    weight_oihw: NDArray[np.floating[Any]],
) -> NDArray[np.float16]:
    """Exact FP64 ``U = G @ g @ G^T`` rounded once to ``[16, Cout, Cin]`` FP16."""
    return np.ascontiguousarray(winograd_transform_weights_f64(weight_oihw), dtype=np.float16)


def transpose_conv_last_weight(
    weight_oihw: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Transpose ``conv_last.weight`` from ``[Cout, Cin, 3, 3]`` -> ``[Cout, 9, Cin]``.

    Matches the coalesced 128-bit channel dot-product layout in
    ``esrgan_x2_metal4.mm``: ``dst[(oc * 9 + tap) * Cin + ic] = src[(oc * Cin + ic) * 9 + tap]``.
    """
    w = np.asarray(weight_oihw)
    if w.ndim != 4 or w.shape[2:] != (3, 3):
        raise ValueError(f"conv_last weight must have shape [Cout, Cin, 3, 3], got {w.shape}")
    cout, cin, _, _ = w.shape
    return np.ascontiguousarray(w.reshape(cout, cin, 9).transpose(0, 2, 1))


def direct_conv2d_3x3_pad1_fp64(
    x_hwc: NDArray[np.floating[Any]],
    weight_oihw: NDArray[np.floating[Any]],
    bias: NDArray[np.floating[Any]] | None = None,
) -> NDArray[np.float64]:
    """Exact FP64 direct 3x3 stride-1 zero-padded (pad=1) 2D spatial convolution reference."""
    x = np.asarray(x_hwc, dtype=np.float64)
    w = np.asarray(weight_oihw, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"x_hwc must be 3D [H, W, Cin], got {x.shape}")
    if w.ndim != 4 or w.shape[2:] != (3, 3):
        raise ValueError(f"weight_oihw must be [Cout, Cin, 3, 3], got {w.shape}")
    h, width, cin = x.shape
    cout, w_cin, _, _ = w.shape
    if cin != w_cin:
        raise ValueError(f"Channel mismatch: input Cin={cin} != weight Cin={w_cin}")

    x_pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    out = np.zeros((h, width, cout), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            patch = x_pad[ky : ky + h, kx : kx + width, :]  # [H, W, Cin]
            out += np.einsum("hwc,oc->hwo", patch, w[:, :, ky, kx])
    if bias is not None:
        b = np.asarray(bias, dtype=np.float64)
        if b.shape != (cout,):
            raise ValueError(f"Bias shape {b.shape} != ({cout},)")
        out += b.reshape(1, 1, cout)
    return out


def winograd_conv2d_f2x2_3x3_fp64(
    x_hwc: NDArray[np.floating[Any]],
    weight_oihw: NDArray[np.floating[Any]],
    bias: NDArray[np.floating[Any]] | None = None,
) -> NDArray[np.float64]:
    """Exact FP64 Winograd ``F(2x2, 3x3)`` 2D convolution (``Y = A^T ((G g G^T) * (B^T d B)) A``)."""
    x = np.asarray(x_hwc, dtype=np.float64)
    w = np.asarray(weight_oihw, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"x_hwc must be 3D [H, W, Cin], got {x.shape}")
    h, width, cin = x.shape
    cout = int(w.shape[0])

    tile_h = (h + 1) // 2
    tile_w = (width + 1) // 2
    tiles = tile_h * tile_w

    # Pad top/left by 1, bottom/right by enough to cover 4x4 tiles starting at (2*ty - 1, 2*tx - 1).
    pad_bottom = max(1, tile_h * 2 + 1 - h)
    pad_right = max(1, tile_w * 2 + 1 - width)
    x_pad = np.pad(x, ((1, pad_bottom), (1, pad_right), (0, 0)), mode="constant", constant_values=0.0)

    # Extract [tiles, 4, 4, Cin]
    d = np.empty((tiles, 4, 4, cin), dtype=np.float64)
    t_idx = 0
    for ty in range(tile_h):
        y0 = ty * 2
        for tx in range(tile_w):
            x0 = tx * 2
            d[t_idx] = x_pad[y0 : y0 + 4, x0 : x0 + 4, :]
            t_idx += 1

    # Input transform: V = B^T @ d @ B -> [16, tiles, Cin]
    v_4d = np.einsum("ai,tijc,bj->abtc", WINOGRAD_BT_FP64, d, WINOGRAD_BT_FP64)
    v = v_4d.reshape(16, tiles, cin)

    # Filter transform: U = G @ g @ G^T -> [16, Cout, Cin]
    u = winograd_transform_weights_f64(w)

    # 16 batched GEMMs: M[b] = V[b] @ U[b]^T -> [16, tiles, Cout]
    m = np.einsum("btc,boc->bto", v, u).reshape(4, 4, tiles, cout)

    # Inverse output transform: Y = A^T @ M @ A -> [tiles, 2, 2, Cout]
    y_tiles = np.einsum("ai,ijto,bj->tabo", WINOGRAD_AT_FP64, m, WINOGRAD_AT_FP64)
    out = y_tiles.reshape(tile_h, tile_w, 2, 2, cout).transpose(0, 2, 1, 3, 4).reshape(
        tile_h * 2, tile_w * 2, cout
    )
    out = out[:h, :width, :].copy()
    if bias is not None:
        b = np.asarray(bias, dtype=np.float64)
        if b.shape != (cout,):
            raise ValueError(f"Bias shape {b.shape} != ({cout},)")
        out += b.reshape(1, 1, cout)
    return out


# ---------------------------------------------------------------------------
# Offline slab exporter
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExportedTensorEntry:
    """Metadata and byte offset for a single packed tensor in the resident slab."""

    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]
    byte_offset: int
    byte_length: int
    aligned_byte_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "aligned_byte_length": self.aligned_byte_length,
        }


@dataclass(frozen=True, slots=True)
class RealEsrganExportReport:
    """Immutable export report returned by :func:`export_realesrgan_x2plus`."""

    recipe: str
    arm: str
    source_path: Path
    output_dir: Path
    slab_path: Path
    manifest_path: Path
    slab_bytes: int
    wino_section_offset_bytes: int
    wino_section_bytes: int
    aux_section_offset_bytes: int
    aux_section_bytes: int
    weights_sha256: str
    source_sha256: str
    scale: int
    default_lanczos_blend: float
    total_conv_layers: int
    wino_layers: int
    rdb_conv_layers: int
    direct_conv_layers: int
    source_tensor_count: int
    tensors: tuple[ExportedTensorEntry, ...]
    architecture: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REALESRGAN_SLAB_SCHEMA_VERSION,
            "recipe": self.recipe,
            "arm": self.arm,
            "canonical_model_id": "xinntao/Real-ESRGAN",
            "source_path": str(self.source_path),
            "output_dir": str(self.output_dir),
            "slab_filename": self.slab_path.name,
            "slab_path": str(self.slab_path),
            "manifest_path": str(self.manifest_path),
            "slab_bytes": self.slab_bytes,
            "wino_section_offset_bytes": self.wino_section_offset_bytes,
            "wino_section_bytes": self.wino_section_bytes,
            "aux_section_offset_bytes": self.aux_section_offset_bytes,
            "aux_section_bytes": self.aux_section_bytes,
            "stride_align_bytes": METAL4_STRIDE_ALIGN_BYTES,
            "page_align_bytes": INGOT_PAGE_ALIGN_BYTES,
            "weights_sha256": self.weights_sha256,
            "source_sha256": self.source_sha256,
            "scale": self.scale,
            "default_lanczos_blend": self.default_lanczos_blend,
            "layer_counts": {
                "total_conv_layers": self.total_conv_layers,
                "wino_layers": self.wino_layers,
                "rdb_conv_layers": self.rdb_conv_layers,
                "direct_conv_layers": self.direct_conv_layers,
                "source_tensors": self.source_tensor_count,
            },
            "architecture": self.architecture,
            "tensors": [t.to_dict() for t in self.tensors],
        }


def _require_tensor(
    tensors: dict[str, NDArray[np.float32]],
    name: str,
    expected_shape: tuple[int, ...],
) -> NDArray[np.float32]:
    if name not in tensors:
        raise ValueError(f"Missing required RealESRGAN_x2plus tensor {name!r}")
    arr = tensors[name]
    if tuple(arr.shape) != expected_shape:
        raise ValueError(
            f"Shape mismatch for tensor {name!r}: expected {expected_shape}, got {tuple(arr.shape)}"
        )
    return arr


def pack_realesrgan_x2plus_slab(
    weights_safetensors: str | Path,
    *,
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> tuple[bytes, tuple[ExportedTensorEntry, ...], int]:
    """Pack a ``RealESRGAN_x2plus`` ``.safetensors`` checkpoint into a single 16 KiB-aligned slab.

    Uses :func:`compute_realesrgan_slab_layout` as the single deterministic byte
    layout shared with :func:`build_realesrgan_prepared_artifacts`. Returns
    ``(slab_bytes, entries, source_tensor_count)``.
    """
    src_path = Path(weights_safetensors).resolve()
    tensors, _metadata, _src_dtypes = read_safetensors_checked(src_path)

    nf = geometry.num_feat
    c_unshuf = geometry.unshuffled_channels
    c_out = geometry.out_channels
    slab_layout = compute_realesrgan_slab_layout(geometry)

    conv_first_w = _require_tensor(tensors, "conv_first.weight", (nf, c_unshuf, 3, 3))
    conv_first_b = _require_tensor(tensors, "conv_first.bias", (nf,))
    conv_last_w = _require_tensor(tensors, "conv_last.weight", (c_out, nf, 3, 3))
    conv_last_b = _require_tensor(tensors, "conv_last.bias", (c_out,))

    wino_layer_specs = expected_realesrgan_wino_layers(geometry)
    wino_weights_src: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    for prefix, cin, cout in wino_layer_specs:
        w = _require_tensor(tensors, f"{prefix}.weight", (cout, cin, 3, 3))
        b = _require_tensor(tensors, f"{prefix}.bias", (cout,))
        wino_weights_src[prefix] = (w, b)

    slab_buf = bytearray(slab_layout.total_slab_bytes)
    entries: list[ExportedTensorEntry] = []

    def _write_entry(name: str, raw_bytes: bytes) -> None:
        spec = slab_layout.entry(name)
        if len(raw_bytes) != spec.byte_length:
            raise ValueError(
                f"Packed byte length for {name!r} ({len(raw_bytes)} B) != "
                f"planned slab length ({spec.byte_length} B)"
            )
        end = spec.byte_offset + spec.byte_length
        slab_buf[spec.byte_offset : end] = raw_bytes
        entries.append(
            ExportedTensorEntry(
                name=spec.name,
                role=spec.role,
                dtype=spec.dtype,
                shape=spec.shape,
                byte_offset=spec.byte_offset,
                byte_length=spec.byte_length,
                aligned_byte_length=spec.aligned_byte_length,
            )
        )

    # Section 1: 349 pre-transformed Winograd U[16, Cout, Cin] FP16 tensors
    for prefix, _cin, _cout in wino_layer_specs:
        w_src, _ = wino_weights_src[prefix]
        u_f16 = winograd_transform_weights_f16(w_src)
        _write_entry(f"{prefix}.wino_u", np.ascontiguousarray(u_f16, dtype="<f2").tobytes())

    # Section 2 (16 KiB-aligned): FP32 conv_first, transposed conv_last, and all 351 FP32 biases
    _write_entry("conv_first.weight", np.ascontiguousarray(conv_first_w, dtype="<f4").tobytes())
    _write_entry("conv_first.bias", np.ascontiguousarray(conv_first_b, dtype="<f4").tobytes())
    cl_w_t = transpose_conv_last_weight(conv_last_w)
    _write_entry(
        "conv_last.weight_transposed",
        np.ascontiguousarray(cl_w_t, dtype="<f4").tobytes(),
    )
    _write_entry("conv_last.bias", np.ascontiguousarray(conv_last_b, dtype="<f4").tobytes())

    for prefix, _cin, _cout in wino_layer_specs:
        _, b_src = wino_weights_src[prefix]
        _write_entry(f"{prefix}.bias", np.ascontiguousarray(b_src, dtype="<f4").tobytes())

    return bytes(slab_buf), tuple(entries), len(tensors)


def export_realesrgan_x2plus(
    weights_safetensors: str | Path,
    output_dir: str | Path,
    *,
    default_lanczos_blend: float = REALESRGAN_DEFAULT_LANCZOS_BLEND,
    geometry: RealEsrganGeometry = REALESRGAN_X2PLUS_GEOMETRY,
) -> RealEsrganExportReport:
    """Export a ``RealESRGAN_x2plus`` ``.safetensors`` checkpoint to a single resident Winograd slab.

    Layout of ``realesrgan_x2plus_wino2d_f16.slab`` (128 B per-tensor alignment,
    16 KiB section & file page alignment):
    - **Section 1 (offset 0):** All 349 pre-transformed Winograd ``U[16, Cout, Cin]``
      FP16 weights computed in exact FP64 (59,310,080 B = 56.5625 MiB).
    - **Section 2 (16 KiB-aligned offset):** ``conv_first.weight`` (FP32),
      ``conv_first.bias`` (FP32), transposed ``conv_last.weight`` ``[3, 9, 64]``
      (FP32), ``conv_last.bias`` (FP32), and all 349 Winograd layer biases (FP32).
    - Zero-padded to a 16 KiB page boundary, with SHA-256 checksum written to
      ``manifest.json``.
    """
    if not math.isfinite(default_lanczos_blend) or not (0.0 <= default_lanczos_blend <= 1.0):
        raise ValueError(
            f"default_lanczos_blend must be finite in [0, 1], got {default_lanczos_blend!r}"
        )

    src_path = Path(weights_safetensors).resolve()
    out_dir = Path(output_dir).resolve()
    slab_layout = compute_realesrgan_slab_layout(geometry)
    slab_raw, entries, source_tensor_count = pack_realesrgan_x2plus_slab(
        src_path,
        geometry=geometry,
    )
    source_sha256 = _sha256_file(src_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    slab_path = out_dir / REALESRGAN_SLAB_FILENAME
    manifest_path = out_dir / REALESRGAN_MANIFEST_FILENAME
    slab_path.write_bytes(slab_raw)

    weights_sha256 = hashlib.sha256(slab_raw).hexdigest()
    arch_dict = geometry.to_dict()
    arch_dict["default_lanczos_blend"] = default_lanczos_blend

    report = RealEsrganExportReport(
        recipe="realesrgan_x2plus",
        arm="wino2d_f16",
        source_path=src_path,
        output_dir=out_dir,
        slab_path=slab_path,
        manifest_path=manifest_path,
        slab_bytes=len(slab_raw),
        wino_section_offset_bytes=slab_layout.wino_section_offset_bytes,
        wino_section_bytes=slab_layout.wino_section_bytes,
        aux_section_offset_bytes=slab_layout.aux_section_offset_bytes,
        aux_section_bytes=slab_layout.aux_section_bytes,
        weights_sha256=weights_sha256,
        source_sha256=source_sha256,
        scale=geometry.scale,
        default_lanczos_blend=default_lanczos_blend,
        total_conv_layers=geometry.total_conv_layers,
        wino_layers=geometry.total_wino_layers,
        rdb_conv_layers=geometry.total_rdb_convs,
        direct_conv_layers=2,
        source_tensor_count=source_tensor_count,
        tensors=entries,
        architecture=arch_dict,
    )
    manifest_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
