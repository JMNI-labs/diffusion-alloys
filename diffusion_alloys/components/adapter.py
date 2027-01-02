"""Offline pure-Python + NumPy LoRA / LoKR Dynamic Weight-Patching Adapter Core exporter.

Offline LoRA / LoKR normalization, base-span binding, FP32 cohort patching
reference, and ``superalloy`` Dynamic Weight-Patching Adapter Core artifact
preparation inspired by Luke Alonso (``@lukealonso``) and NVIDIA Hyperflare
(``NVIDIA/hyperflare-inference#1676``, ``#1695``, Apache-2.0), implemented
clean-room in pure Python + NumPy for Apple Silicon Metal 4 ``superalloy``
cores.

Strictly offline-isolated:
- Zero imports of ``torch``, ``diffusers``, ``transformers``, or ``alloys``.
- Zero environment-variable toggles and zero plugin discovery.
- 100% CPU-only pure Python + NumPy; ``smelt`` is imported lazily only inside
  :func:`build_adapter_prepared_artifacts`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from diffusion_alloys.components.safetensors_io import (
    SafetensorsReader,
    bf16_bytes_to_f32,
    f32_to_bf16_bytes,
    f32_to_bf16_u16,
    write_simple_safetensors,
)

_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024

_NUMPY_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.bool_): "BOOL",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint16): "U16",
    np.dtype(np.int16): "I16",
    np.dtype(np.float16): "F16",
    np.dtype(np.uint32): "U32",
    np.dtype(np.int32): "I32",
    np.dtype(np.float32): "F32",
    np.dtype(np.uint64): "U64",
    np.dtype(np.int64): "I64",
    np.dtype(np.float64): "F64",
}

_SAFETENSORS_WRITE_DTYPES: dict[str, str | None] = {
    "BOOL": "?",
    "U8": "<u1",
    "I8": "<i1",
    "U16": "<u2",
    "I16": "<i2",
    "F16": "<f2",
    "BF16": None,
    "U32": "<u4",
    "I32": "<i4",
    "F32": "<f4",
    "U64": "<u8",
    "I64": "<i8",
    "F64": "<f8",
}


def bf16_u16_to_f32(u16: NDArray[np.uint16]) -> NDArray[np.float32]:
    """Decode raw little-endian BF16 ``uint16`` values to exact ``float32``."""
    arr = np.ascontiguousarray(u16, dtype="<u2")
    return bf16_bytes_to_f32(arr.tobytes(), arr.shape)


def bf16_roundtrip_f32(arr: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Round a floating-point array to BF16 precision and return as ``float32``."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file in 4 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header_validated(
    path: str | Path,
) -> tuple[dict[str, Any], int, int]:
    """Read and bounds-check a ``.safetensors`` JSON header via :class:`SafetensorsReader`.

    Returns ``(header_dict, header_len, file_bytes)``.
    """
    reader = SafetensorsReader(path)
    header: dict[str, Any] = {}
    if reader.metadata:
        header["__metadata__"] = dict(reader.metadata)
    for key in reader.keys():
        ent = reader.entry(key)
        header[key] = {
            "dtype": ent.dtype,
            "shape": list(ent.shape),
            "data_offsets": [ent.data_start, ent.data_end],
        }
    file_bytes = reader.path.stat().st_size
    header_len = reader._data_offset - 8
    return header, header_len, file_bytes


def read_safetensors_f32(
    path: str | Path,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, str], dict[str, str]]:
    """Read a bounds-checked ``.safetensors`` file into ``float32`` arrays via :class:`SafetensorsReader`."""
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


def write_safetensors_numpy(
    path: str | Path,
    tensors: Mapping[str, NDArray[Any]],
    *,
    dtype: str | None = None,
    dtype_overrides: Mapping[str, str] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write NumPy arrays to a deterministic ``.safetensors`` file via :func:`write_simple_safetensors`."""
    overrides = dtype_overrides or {}
    packed: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for key in sorted(tensors.keys()):
        arr = np.asarray(tensors[key])
        target_tag = overrides.get(key, dtype)
        if target_tag is None:
            native = np.dtype(arr.dtype)
            if native not in _NUMPY_TO_SAFETENSORS_DTYPE:
                raise ValueError(f"Unsupported NumPy dtype {native} for tensor {key!r}")
            target_tag = _NUMPY_TO_SAFETENSORS_DTYPE[native]
        else:
            target_tag = target_tag.upper()

        if target_tag not in _SAFETENSORS_WRITE_DTYPES:
            raise ValueError(
                f"Unsupported safetensors write dtype {target_tag!r} for tensor {key!r}"
            )

        if target_tag == "BF16":
            raw_bytes = f32_to_bf16_bytes(arr.astype(np.float32, copy=False))
        else:
            np_dtype_str = _SAFETENSORS_WRITE_DTYPES[target_tag]
            assert np_dtype_str is not None
            raw_bytes = np.ascontiguousarray(arr, dtype=np_dtype_str).tobytes()

        packed[key] = (target_tag, tuple(int(d) for d in arr.shape), raw_bytes)

    meta_dict = {str(k): str(v) for k, v in sorted(metadata.items())} if metadata else None
    out = write_simple_safetensors(path, packed, metadata=meta_dict)
    return out.stat().st_size

ADAPTER_CORE_PLAN_SCHEMA: str = "superalloy.adapter_core_plan.v1"
ADAPTER_WEIGHTS_SCHEMA: str = "superalloy.adapter_weights.v1"
PATCH_PROTOCOL_PHASES: tuple[str, str, str] = (
    "PATCH_BEGIN",
    "PATCH_ACCUMULATE",
    "PATCH_COMMIT",
)

# Internal alignment constant matching superalloy ingot persistent weight pages.
_INGOT_PAGE_ALIGN_BYTES: int = 16_384

# Internal verbatim `grain` adapter patch catalog bindings (never emitted to
# public manifest/plan JSON metadata).
GRAIN_ADAPTER_LIBRARY: str = "adapter_patch"
GRAIN_ADAPTER_THREADS_PER_TG: int = 128

GRAIN_KERNEL_PATCH_BEGIN_BF16: str = "adapter_patch_begin_bf16_to_f32"
GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64: str = "adapter_patch_begin_affine_w6_gs64_to_f32"
GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64: str = "adapter_patch_begin_affine_w4_gs64_to_f32"
GRAIN_KERNEL_PATCH_ACCUMULATE_LORA: str = "adapter_patch_accumulate_lora_f32"
GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR: str = "adapter_patch_accumulate_lokr_f32"
GRAIN_KERNEL_PATCH_COMMIT_BF16: str = "adapter_patch_commit_f32_to_bf16"
GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64: str = "adapter_patch_commit_f32_to_affine_w6_gs64"
GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64: str = "adapter_patch_commit_f32_to_affine_w4_gs64"

ADAPTER_GRAIN_KERNELS: tuple[str, ...] = (
    GRAIN_KERNEL_PATCH_BEGIN_BF16,
    GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64,
    GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64,
    GRAIN_KERNEL_PATCH_ACCUMULATE_LORA,
    GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR,
    GRAIN_KERNEL_PATCH_COMMIT_BF16,
    GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64,
    GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64,
)

# ABI flags matching `include/grain/abi/adapter.h`.
GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF: int = 1 << 0
GRAIN_ADAPTER_FLAG_AB_BF16: int = 1 << 1

_BEGIN_COMMIT_STRUCT = struct.Struct("<8I")  # GrainAdapterBeginCommitParams (32 B)
_LORA_ACCUM_STRUCT = struct.Struct("<8If3I")  # GrainAdapterLoraAccumParams (48 B)
_LOKR_ACCUM_STRUCT = struct.Struct("<10IfI")  # GrainAdapterLokrAccumParams (48 B)

_sha256_file = sha256_file

# Wrapper and denoiser root prefixes stripped during canonical key normalization.
_STRIP_DOT_PREFIXES: tuple[str, ...] = (
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "dit.",
    "unet.",
    "lora_transformer.",
    "lora_dit.",
    "lora_unet.",
    "lycoris.",
)

_STRIP_UNDERSCORE_PREFIXES: tuple[str, ...] = (
    "lora_transformer_",
    "lora_dit_",
    "lora_unet_",
    "lycoris_",
)

# Text-encoder Kohya prefixes mapped to distinct canonical namespaces so dual/triple
# text encoders never collide.
_TEXT_ENCODER_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("lora_te1.", "text_encoder."),
    ("lora_te1_", "text_encoder."),
    ("lora_te2.", "text_encoder_2."),
    ("lora_te2_", "text_encoder_2."),
    ("lora_te3.", "text_encoder_3."),
    ("lora_te3_", "text_encoder_3."),
    ("lora_te.", "text_encoder."),
    ("lora_te_", "text_encoder."),
)

_PEFT_LORA_RE = re.compile(r"^(?P<stem>.+)\.lora_(?P<side>[ABab])(?:\.[^.]+)?\.weight$")
_LOKR_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lokr_w1_a.weight", "w1_a"),
    (".lokr_w1_a", "w1_a"),
    (".lokr_w1_b.weight", "w1_b"),
    (".lokr_w1_b", "w1_b"),
    (".lokr_w2_a.weight", "w2_a"),
    (".lokr_w2_a", "w2_a"),
    (".lokr_w2_b.weight", "w2_b"),
    (".lokr_w2_b", "w2_b"),
    (".lokr_w1.weight", "w1"),
    (".lokr_w1", "w1"),
    (".lokr_w2.weight", "w2"),
    (".lokr_w2", "w2"),
)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad_to_page(payload: bytes) -> bytes:
    rem = len(payload) % _INGOT_PAGE_ALIGN_BYTES
    if rem == 0 and payload:
        return payload
    pad = _INGOT_PAGE_ALIGN_BYTES - rem if payload else _INGOT_PAGE_ALIGN_BYTES
    return payload + bytes(pad)


def _canonicalize_base_dtype(raw_dtype: str) -> str:
    norm = raw_dtype.strip().lower()
    aliases = {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "affine_6b_gs64": "affine_6b_gs64",
        "affine_w6_gs64": "affine_6b_gs64",
        "w6_gs64": "affine_6b_gs64",
        "affine_4b_gs64": "affine_4b_gs64",
        "affine_w4_gs64": "affine_4b_gs64",
        "w4_gs64": "affine_4b_gs64",
    }
    if norm not in aliases:
        raise ValueError(
            f"Unsupported base weight dtype {raw_dtype!r} for adapter patch program generation "
            "(expected 'bf16', 'affine_6b_gs64', or 'affine_4b_gs64')"
        )
    return aliases[norm]


# ---------------------------------------------------------------------------
# ABI Parameter Struct Packers (verbatim match to `grain/abi/adapter.h`)
# ---------------------------------------------------------------------------


def pack_adapter_begin_commit_params(
    n: int,
    k: int,
    weight_stride: int,
    staging_stride: int,
    scale_stride: int = 0,
    group_size: int = 0,
    flags: int = 0,
    *,
    bits: int | None = None,
) -> bytes:
    """Pack ``GrainAdapterBeginCommitParams`` (32 B, little-endian ``<8I``)."""
    if n <= 0 or k <= 0:
        raise ValueError(f"Adapter begin/commit requires N > 0 and K > 0, got N={n}, K={k}")
    if staging_stride < k:
        raise ValueError(f"staging_stride ({staging_stride}) must be >= K ({k})")
    if flags != 0:
        raise ValueError(f"Adapter begin/commit flags are reserved and must be 0, got {flags}")
    if group_size not in (0, 1, 64):
        raise ValueError(f"Unsupported adapter group_size={group_size} (expected 0, 1, or 64)")
    if group_size in (0, 1):
        if weight_stride < k:
            raise ValueError(f"BF16 adapter weight_stride ({weight_stride}) must be >= K ({k})")
    else:
        if (k % 64) != 0:
            raise ValueError(f"Affine gs=64 adapter patch requires K % 64 == 0, got K={k}")
        min_scales = k // 64
        if scale_stride < min_scales:
            raise ValueError(f"scale_stride ({scale_stride}) must be >= K/64 ({min_scales})")
        if bits is None or bits == 6:
            min_words = min_scales * 12
        elif bits == 4:
            min_words = min_scales * 8
        else:
            raise ValueError(f"Unsupported affine adapter bits={bits} (expected 4 or 6)")
        if weight_stride < min_words:
            raise ValueError(
                f"Affine gs=64 adapter weight_stride ({weight_stride}) must be >= {min_words}"
            )
    return _BEGIN_COMMIT_STRUCT.pack(
        n, k, weight_stride, staging_stride, scale_stride, group_size, flags, 0
    )


def pack_adapter_lora_accum_params(
    n: int,
    k: int,
    rank: int,
    staging_stride: int,
    b_stride: int,
    a_stride: int,
    scale: float = 1.0,
    *,
    scale_index: int = 0,
    scale_from_buf: bool = False,
    ab_bf16: bool = False,
    flags: int = 0,
) -> bytes:
    """Pack ``GrainAdapterLoraAccumParams`` (48 B, little-endian ``<8If3I``)."""
    if n <= 0 or k <= 0 or rank <= 0:
        raise ValueError(f"Adapter LoRA requires N, K, rank > 0, got N={n}, K={k}, rank={rank}")
    if staging_stride < k:
        raise ValueError(f"staging_stride ({staging_stride}) must be >= K ({k})")
    if b_stride < rank:
        raise ValueError(f"b_stride ({b_stride}) must be >= rank ({rank})")
    if a_stride < k:
        raise ValueError(f"a_stride ({a_stride}) must be >= K ({k})")
    if not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    eff_flags = (
        flags
        | (GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF if scale_from_buf else 0)
        | (GRAIN_ADAPTER_FLAG_AB_BF16 if ab_bf16 else 0)
    )
    return _LORA_ACCUM_STRUCT.pack(
        n,
        k,
        rank,
        staging_stride,
        b_stride,
        a_stride,
        eff_flags,
        scale_index,
        float(scale),
        0,
        0,
        0,
    )


def pack_adapter_lokr_accum_params(
    n1: int,
    n2: int,
    k1: int,
    k2: int,
    staging_stride: int,
    w1_stride: int,
    w2_stride: int,
    scale: float = 1.0,
    *,
    scale_index: int = 0,
    scale_from_buf: bool = False,
    ab_bf16: bool = False,
    flags: int = 0,
) -> bytes:
    """Pack ``GrainAdapterLokrAccumParams`` (48 B, little-endian ``<10IfI``)."""
    if n1 <= 0 or n2 <= 0 or k1 <= 0 or k2 <= 0:
        raise ValueError(
            f"Adapter LoKR requires n1, n2, k1, k2 > 0, got ({n1}, {n2}, {k1}, {k2})"
        )
    k = k1 * k2
    if staging_stride < k:
        raise ValueError(f"staging_stride ({staging_stride}) must be >= k1*k2 ({k})")
    if w1_stride < k1:
        raise ValueError(f"w1_stride ({w1_stride}) must be >= k1 ({k1})")
    if w2_stride < k2:
        raise ValueError(f"w2_stride ({w2_stride}) must be >= k2 ({k2})")
    if not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    eff_flags = (
        flags
        | (GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF if scale_from_buf else 0)
        | (GRAIN_ADAPTER_FLAG_AB_BF16 if ab_bf16 else 0)
    )
    return _LOKR_ACCUM_STRUCT.pack(
        n1,
        n2,
        k1,
        k2,
        staging_stride,
        w1_stride,
        w2_stride,
        eff_flags,
        scale_index,
        0,
        float(scale),
        0,
    )


# ---------------------------------------------------------------------------
# Canonical key prefix normalization
# ---------------------------------------------------------------------------


def normalize_adapter_target_key(
    raw_key: str,
    *,
    ensure_weight_suffix: bool = True,
) -> str:
    """Normalize PEFT, Kohya, LyCORIS, and Diffusers key prefixes to canonical form.

    Strips wrapper/root prefixes (``base_model.model.``, ``transformer.``,
    ``dit.``, ``diffusion_model.``, ``unet.``, ``lora_transformer_``,
    ``lora_unet_``, ``lycoris_``, etc.) while preserving distinct text-encoder
    namespaces (``lora_te_`` / ``lora_te1_`` -> ``text_encoder.``,
    ``lora_te2_`` -> ``text_encoder_2.``, ``lora_te3_`` -> ``text_encoder_3.``).
    """
    key = raw_key.strip()
    if not key:
        raise ValueError("Adapter target key must be non-empty")

    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_DOT_PREFIXES:
            if key.startswith(prefix) and len(key) > len(prefix):
                key = key[len(prefix) :]
                changed = True
                break
        if changed:
            continue
        if key.startswith("model.") and any(
            key[6:].startswith(p)
            for p in ("diffusion_model.", "transformer.", "dit.", "unet.")
        ):
            key = key[6:]
            changed = True
            continue
        for prefix in _STRIP_UNDERSCORE_PREFIXES:
            if key.startswith(prefix) and len(key) > len(prefix):
                key = key[len(prefix) :]
                changed = True
                break
        if changed:
            continue
        for prefix, canonical_ns in _TEXT_ENCODER_PREFIX_MAP:
            if key.startswith(prefix) and len(key) > len(prefix):
                key = canonical_ns + key[len(prefix) :]
                changed = True
                break

    if ensure_weight_suffix and not key.endswith(".weight"):
        key = f"{key}.weight"
    elif not ensure_weight_suffix and key.endswith(".weight"):
        key = key[: -len(".weight")]

    return key


def _flatten_key_for_kohya_match(canonical_key: str) -> str:
    """Return a Kohya underscore-flattened form of a canonical tensor key."""
    stem = canonical_key[:-7] if canonical_key.endswith(".weight") else canonical_key
    return stem.replace(".", "_")


# ---------------------------------------------------------------------------
# Normalized LoRA & LoKR Patch Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoraPatch:
    """Normalized low-rank LoRA patch ``delta = alpha_scale * (lora_b @ lora_a)``.

    Supports both standard 2D factors (``lora_a: [rank, in_features]``,
    ``lora_b: [out_features, rank]``) and batched/grouped 3D factors
    (``lora_a: [groups, rank, in_features]``, ``lora_b: [groups, out_per_group, rank]``)
    whose groups stack contiguously along axis 0 of the target weight
    ``[groups * out_per_group, in_features]``.
    """

    target_key: str
    lora_a: NDArray[np.float32]
    lora_b: NDArray[np.float32]
    alpha_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.target_key:
            raise ValueError("LoraPatch.target_key must be non-empty")
        if self.lora_a.ndim == 2 and self.lora_b.ndim == 2:
            r_a, k_in = self.lora_a.shape
            n_out, r_b = self.lora_b.shape
            if r_a <= 0 or k_in <= 0 or n_out <= 0 or r_a != r_b:
                raise ValueError(
                    f"LoraPatch {self.target_key!r} rank/shape mismatch: "
                    f"lora_a={self.lora_a.shape}, lora_b={self.lora_b.shape}"
                )
        elif self.lora_a.ndim == 3 and self.lora_b.ndim == 3:
            g_a, r_a, k_in = self.lora_a.shape
            g_b, n_g, r_b = self.lora_b.shape
            if g_a <= 0 or g_a != g_b or r_a <= 0 or k_in <= 0 or n_g <= 0 or r_a != r_b:
                raise ValueError(
                    f"LoraPatch {self.target_key!r} batched 3D shape mismatch: "
                    f"lora_a={self.lora_a.shape}, lora_b={self.lora_b.shape}"
                )
        else:
            raise ValueError(
                f"LoraPatch {self.target_key!r} requires matching 2D or batched 3D lora_a/lora_b; "
                f"got lora_a={self.lora_a.shape}, lora_b={self.lora_b.shape}"
            )
        if not math.isfinite(self.alpha_scale):
            raise ValueError(
                f"LoraPatch {self.target_key!r} alpha_scale must be finite, got {self.alpha_scale}"
            )

    @property
    def kind(self) -> str:
        return "lora"

    @property
    def groups(self) -> int:
        return int(self.lora_a.shape[0]) if self.lora_a.ndim == 3 else 1

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[1]) if self.lora_a.ndim == 3 else int(self.lora_a.shape[0])

    @property
    def out_features(self) -> int:
        if self.lora_b.ndim == 3:
            return int(self.lora_b.shape[0] * self.lora_b.shape[1])
        return int(self.lora_b.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.lora_a.shape[-1])

    @property
    def target_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def param_count(self) -> int:
        return int(self.lora_a.size + self.lora_b.size)

    def materialize_delta_f64(self, *, scale: float = 1.0) -> NDArray[np.float64]:
        """Compute exact FP64 dense delta ``(alpha_scale * scale) * (B @ A)``."""
        eff_scale = float(self.alpha_scale) * float(scale)
        if self.lora_a.ndim == 3:
            delta_3d = np.einsum(
                "gnr,grk->gnk",
                self.lora_b.astype(np.float64),
                self.lora_a.astype(np.float64),
            )
            return eff_scale * delta_3d.reshape(self.out_features, self.in_features)
        return eff_scale * (
            self.lora_b.astype(np.float64) @ self.lora_a.astype(np.float64)
        )

    def materialize_delta_f32(self, *, scale: float = 1.0) -> NDArray[np.float32]:
        """Compute FP32 dense delta ``(alpha_scale * scale) * (B @ A)``."""
        return self.materialize_delta_f64(scale=scale).astype(np.float32)


@dataclass(frozen=True, slots=True)
class LokrPatch:
    """Normalized Kronecker LoKR patch ``delta = alpha_scale * kron(W1, W2)``.

    Supports both full factors (``w1``, ``w2``) and low-rank factorized
    Kronecker factors (``w1 = w1_a @ w1_b``, ``w2 = w2_a @ w2_b``).
    """

    target_key: str
    w1: NDArray[np.float32] | None
    w1_a: NDArray[np.float32] | None
    w1_b: NDArray[np.float32] | None
    w2: NDArray[np.float32] | None
    w2_a: NDArray[np.float32] | None
    w2_b: NDArray[np.float32] | None
    alpha_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.target_key:
            raise ValueError("LokrPatch.target_key must be non-empty")
        if not math.isfinite(self.alpha_scale):
            raise ValueError(
                f"LokrPatch {self.target_key!r} alpha_scale must be finite, got {self.alpha_scale}"
            )
        self._validate_factor("w1", self.w1, self.w1_a, self.w1_b)
        self._validate_factor("w2", self.w2, self.w2_a, self.w2_b)

    def _validate_factor(
        self,
        label: str,
        full: NDArray[np.float32] | None,
        fa: NDArray[np.float32] | None,
        fb: NDArray[np.float32] | None,
    ) -> None:
        has_full = full is not None
        has_fact = fa is not None or fb is not None
        if has_full and has_fact:
            raise ValueError(
                f"LokrPatch {self.target_key!r} cannot specify both full {label} "
                f"and factorized {label}_a/{label}_b"
            )
        if not has_full and not has_fact:
            raise ValueError(
                f"LokrPatch {self.target_key!r} missing factor {label} "
                f"(need {label} or {label}_a + {label}_b)"
            )
        if has_full:
            assert full is not None
            if full.ndim != 2 or full.shape[0] <= 0 or full.shape[1] <= 0:
                raise ValueError(
                    f"LokrPatch {self.target_key!r} {label} must be non-empty 2D, "
                    f"got {full.shape}"
                )
        else:
            if fa is None or fb is None:
                raise ValueError(
                    f"LokrPatch {self.target_key!r} incomplete factorized {label}: "
                    f"got {label}_a={'present' if fa is not None else 'missing'}, "
                    f"{label}_b={'present' if fb is not None else 'missing'}"
                )
            if fa.ndim != 2 or fb.ndim != 2:
                raise ValueError(
                    f"LokrPatch {self.target_key!r} {label}_a/{label}_b must be 2D; "
                    f"got {fa.shape}, {fb.shape}"
                )
            if (
                fa.shape[0] <= 0
                or fa.shape[1] <= 0
                or fb.shape[1] <= 0
                or fa.shape[1] != fb.shape[0]
            ):
                raise ValueError(
                    f"LokrPatch {self.target_key!r} {label}_a/{label}_b rank mismatch: "
                    f"{fa.shape} vs {fb.shape}"
                )

    @property
    def kind(self) -> str:
        return "lokr"

    @property
    def rank(self) -> int:
        """Low-rank bottleneck dimension (0 for full unfactorized Kronecker factors)."""
        if self.w2_a is not None:
            return int(self.w2_a.shape[1])
        if self.w1_a is not None:
            return int(self.w1_a.shape[1])
        return 0

    @property
    def w1_shape(self) -> tuple[int, int]:
        if self.w1 is not None:
            return (int(self.w1.shape[0]), int(self.w1.shape[1]))
        assert self.w1_a is not None and self.w1_b is not None
        return (int(self.w1_a.shape[0]), int(self.w1_b.shape[1]))

    @property
    def w2_shape(self) -> tuple[int, int]:
        if self.w2 is not None:
            return (int(self.w2.shape[0]), int(self.w2.shape[1]))
        assert self.w2_a is not None and self.w2_b is not None
        return (int(self.w2_a.shape[0]), int(self.w2_b.shape[1]))

    @property
    def out_features(self) -> int:
        return self.w1_shape[0] * self.w2_shape[0]

    @property
    def in_features(self) -> int:
        return self.w1_shape[1] * self.w2_shape[1]

    @property
    def target_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def param_count(self) -> int:
        total = 0
        for arr in (self.w1, self.w1_a, self.w1_b, self.w2, self.w2_a, self.w2_b):
            if arr is not None:
                total += int(arr.size)
        return total

    def effective_w1_f64(self) -> NDArray[np.float64]:
        if self.w1 is not None:
            return self.w1.astype(np.float64)
        assert self.w1_a is not None and self.w1_b is not None
        return self.w1_a.astype(np.float64) @ self.w1_b.astype(np.float64)

    def effective_w2_f64(self) -> NDArray[np.float64]:
        if self.w2 is not None:
            return self.w2.astype(np.float64)
        assert self.w2_a is not None and self.w2_b is not None
        return self.w2_a.astype(np.float64) @ self.w2_b.astype(np.float64)

    def materialize_delta_f64(self, *, scale: float = 1.0) -> NDArray[np.float64]:
        """Compute exact FP64 dense Kronecker delta ``(alpha_scale * scale) * kron(W1, W2)``."""
        eff_scale = float(self.alpha_scale) * float(scale)
        return eff_scale * np.kron(self.effective_w1_f64(), self.effective_w2_f64())

    def materialize_delta_f32(self, *, scale: float = 1.0) -> NDArray[np.float32]:
        """Compute FP32 dense Kronecker delta ``(alpha_scale * scale) * kron(W1, W2)``."""
        return self.materialize_delta_f64(scale=scale).astype(np.float32)


AdapterPatch = LoraPatch | LokrPatch


# ---------------------------------------------------------------------------
# Adapter checkpoint parser & validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterCheckpointSummary:
    """Validated summary of a parsed LoRA / LoKR ``.safetensors`` checkpoint."""

    path: Path
    patches: tuple[AdapterPatch, ...]
    adapter_kind: str
    source_formats: tuple[str, ...]
    tensor_count: int
    total_params: int
    lora_patch_count: int
    lokr_patch_count: int
    rank_distribution: dict[int, int]
    metadata: dict[str, str]
    source_dtypes: dict[str, int]
    sha256_hex: str

    def patch_by_key(self, target_key: str) -> AdapterPatch:
        canonical = normalize_adapter_target_key(target_key)
        for patch in self.patches:
            if patch.target_key == target_key or patch.target_key == canonical:
                return patch
        raise KeyError(f"Adapter patch not found for target key {target_key!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "adapter_kind": self.adapter_kind,
            "source_formats": list(self.source_formats),
            "tensor_count": self.tensor_count,
            "patch_count": len(self.patches),
            "lora_patch_count": self.lora_patch_count,
            "lokr_patch_count": self.lokr_patch_count,
            "total_params": self.total_params,
            "rank_distribution": {str(k): v for k, v in sorted(self.rank_distribution.items())},
            "source_dtypes": dict(sorted(self.source_dtypes.items())),
            "sha256_hex": self.sha256_hex,
            "metadata": dict(sorted(self.metadata.items())),
        }


def _classify_adapter_tensor_key(raw_key: str) -> tuple[str, str, str]:
    """Return ``(raw_stem, role, source_format)`` for an adapter tensor key."""
    m = _PEFT_LORA_RE.match(raw_key)
    if m is not None:
        side = m.group("side").upper()
        return m.group("stem"), ("lora_a" if side == "A" else "lora_b"), "peft"

    if raw_key.endswith(".lora_down.weight"):
        return raw_key[: -len(".lora_down.weight")], "lora_a", "kohya"
    if raw_key.endswith(".lora_up.weight"):
        return raw_key[: -len(".lora_up.weight")], "lora_b", "kohya"
    if raw_key.endswith(".lora.down.weight"):
        return raw_key[: -len(".lora.down.weight")], "lora_a", "diffusers"
    if raw_key.endswith(".lora.up.weight"):
        return raw_key[: -len(".lora.up.weight")], "lora_b", "diffusers"

    for suffix, role in _LOKR_SUFFIXES:
        if raw_key.endswith(suffix):
            return raw_key[: -len(suffix)], role, "lokr"

    if raw_key.endswith(".alpha"):
        return raw_key[: -len(".alpha")], "alpha", "alpha"
    if raw_key.endswith(".lora_alpha"):
        return raw_key[: -len(".lora_alpha")], "alpha", "alpha"

    raise ValueError(
        f"Unrecognized or unsupported adapter tensor key {raw_key!r}; "
        "expected PEFT (lora_A/lora_B), Kohya/Diffusers (lora_down/lora_up), "
        "or LoKR (lokr_w1/lokr_w2/w1_a/w1_b/w2_a/w2_b) tensors"
    )


def _extract_scalar_alpha(arr: NDArray[np.float32], raw_key: str) -> float:
    if arr.size != 1:
        raise ValueError(
            f"Alpha tensor {raw_key!r} must contain exactly 1 scalar, got shape {arr.shape}"
        )
    val = float(arr.reshape(-1)[0])
    if not math.isfinite(val):
        raise ValueError(f"Alpha tensor {raw_key!r} must be finite, got {val}")
    return val


def parse_adapter_safetensors(path: str | Path) -> AdapterCheckpointSummary:
    """Parse and validate a LoRA or LoKR ``.safetensors`` checkpoint in pure NumPy.

    Normalizes PEFT, Kohya/LyCORIS, and Diffusers key prefixes, validates shapes
    and rank consistency across all factor pairs, and resolves ``alpha_scale =
    alpha / rank`` (defaulting ``alpha = rank`` -> ``1.0`` when absent, or
    falling back to file-level ``__metadata__`` ``scale`` / ``lora_alpha``).
    """
    p = Path(path)
    tensors, metadata, source_dtypes_by_key = read_safetensors_f32(p)
    if not tensors:
        raise ValueError(f"Adapter safetensors file contains no tensors: {p}")

    grouped: dict[str, dict[str, Any]] = {}
    canonical_to_raw_stem: dict[str, str] = {}
    formats_seen: set[str] = set()

    for raw_key, arr in tensors.items():
        raw_stem, role, src_fmt = _classify_adapter_tensor_key(raw_key)
        canonical_key = normalize_adapter_target_key(raw_stem, ensure_weight_suffix=True)

        prev_stem = canonical_to_raw_stem.get(canonical_key)
        if prev_stem is not None and prev_stem != raw_stem:
            raise ValueError(
                f"Conflicting adapter prefixes normalize to the same canonical target "
                f"{canonical_key!r}: {prev_stem!r} vs {raw_stem!r}"
            )
        canonical_to_raw_stem[canonical_key] = raw_stem

        bucket = grouped.setdefault(canonical_key, {})
        if role in bucket:
            raise ValueError(
                f"Duplicate {role!r} tensor for canonical target {canonical_key!r}: {raw_key!r}"
            )
        bucket[role] = _extract_scalar_alpha(arr, raw_key) if role == "alpha" else arr
        if src_fmt != "alpha":
            formats_seen.add(src_fmt)

    patches: list[AdapterPatch] = []
    lora_count = 0
    lokr_count = 0
    rank_dist: dict[int, int] = {}

    meta_scale: float | None = None
    meta_alpha: float | None = None
    if "scale" in metadata:
        parsed_scale = float(metadata["scale"])
        if not math.isfinite(parsed_scale):
            raise ValueError(f"Non-finite metadata scale in {p}: {metadata['scale']!r}")
        meta_scale = parsed_scale
    if "lora_alpha" in metadata:
        parsed_alpha = float(metadata["lora_alpha"])
        if not math.isfinite(parsed_alpha):
            raise ValueError(f"Non-finite metadata lora_alpha in {p}: {metadata['lora_alpha']!r}")
        meta_alpha = parsed_alpha

    for canonical_key in sorted(grouped.keys()):
        bucket = grouped[canonical_key]
        has_lora = "lora_a" in bucket or "lora_b" in bucket
        has_lokr = any(k in bucket for k in ("w1", "w1_a", "w1_b", "w2", "w2_a", "w2_b"))
        if has_lora and has_lokr:
            raise ValueError(
                f"Target {canonical_key!r} mixes LoRA and LoKR tensors in the same patch"
            )
        if not has_lora and not has_lokr:
            raise ValueError(
                f"Orphan alpha tensor with no adapter weights for target {canonical_key!r}"
            )

        alpha_val: float | None = bucket.get("alpha")
        if has_lora:
            if "lora_a" not in bucket or "lora_b" not in bucket:
                missing = "lora_a" if "lora_a" not in bucket else "lora_b"
                raise ValueError(
                    f"Incomplete LoRA patch for {canonical_key!r}: missing {missing}"
                )
            lora_a = bucket["lora_a"]
            lora_b = bucket["lora_b"]
            if lora_a.ndim == 3 and lora_b.ndim == 3:
                if lora_a.shape[0] <= 0 or lora_a.shape[0] != lora_b.shape[0]:
                    raise ValueError(
                        f"Invalid batched 3D LoRA group dim for {canonical_key!r}: "
                        f"lora_a={lora_a.shape}, lora_b={lora_b.shape}"
                    )
                if lora_a.shape[0] == 1:
                    lora_a = lora_a[0]
                    lora_b = lora_b[0]
                    rank = int(lora_a.shape[0])
                else:
                    rank = int(lora_a.shape[1])
            elif lora_a.ndim == 2 and lora_b.ndim == 2 and lora_a.shape[0] > 0:
                rank = int(lora_a.shape[0])
            else:
                raise ValueError(
                    f"Invalid LoRA lora_a/lora_b shapes {lora_a.shape}/{lora_b.shape} "
                    f"for {canonical_key!r}"
                )
            if alpha_val is not None:
                alpha_scale = alpha_val / float(rank)
            elif meta_scale is not None:
                alpha_scale = meta_scale
            elif meta_alpha is not None:
                alpha_scale = meta_alpha / float(rank)
            else:
                alpha_scale = 1.0
            patch: AdapterPatch = LoraPatch(
                target_key=canonical_key,
                lora_a=lora_a,
                lora_b=lora_b,
                alpha_scale=alpha_scale,
            )
            lora_count += 1
        else:
            w1 = bucket.get("w1")
            w1_a = bucket.get("w1_a")
            w1_b = bucket.get("w1_b")
            w2 = bucket.get("w2")
            w2_a = bucket.get("w2_a")
            w2_b = bucket.get("w2_b")
            probe = LokrPatch(
                target_key=canonical_key,
                w1=w1,
                w1_a=w1_a,
                w1_b=w1_b,
                w2=w2,
                w2_a=w2_a,
                w2_b=w2_b,
                alpha_scale=1.0,
            )
            rank = probe.rank
            if alpha_val is not None:
                denom = float(rank) if rank > 0 else 1.0
                alpha_scale = alpha_val / denom
                patch = replace(probe, alpha_scale=alpha_scale)
            else:
                patch = probe
            lokr_count += 1

        patches.append(patch)
        rank_dist[patch.rank] = rank_dist.get(patch.rank, 0) + 1

    if lora_count > 0 and lokr_count > 0:
        adapter_kind = "mixed"
    elif lokr_count > 0:
        adapter_kind = "lokr"
    else:
        adapter_kind = "lora"

    dtype_counts: dict[str, int] = {}
    for dt in source_dtypes_by_key.values():
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    return AdapterCheckpointSummary(
        path=p,
        patches=tuple(patches),
        adapter_kind=adapter_kind,
        source_formats=tuple(sorted(formats_seen)),
        tensor_count=len(tensors),
        total_params=sum(patch.param_count for patch in patches),
        lora_patch_count=lora_count,
        lokr_patch_count=lokr_count,
        rank_distribution=dict(sorted(rank_dist.items())),
        metadata=metadata,
        source_dtypes=dict(sorted(dtype_counts.items())),
        sha256_hex=sha256_file(p),
    )


load_adapter_patches = parse_adapter_safetensors


# ---------------------------------------------------------------------------
# Base-Span Binding & Offline Adapter Core Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterTargetSpan:
    """Base core tensor span metadata read from a base manifest (zero base weight reads).

    For group-quantized affine weights (``affine_6b_gs64`` / ``affine_4b_gs64``),
    optional ``scales_*`` and ``biases_*`` span metadata binds the companion
    per-group scale and bias planes alongside the packed weight words.
    """

    base_allocation_id: str | int
    byte_offset: int
    byte_length: int
    shape: tuple[int, ...]
    dtype: str
    base_payload_sha256: str = ""
    scales_allocation_id: str | int | None = None
    scales_byte_offset: int | None = None
    scales_byte_length: int | None = None
    scales_payload_sha256: str = ""
    biases_allocation_id: str | int | None = None
    biases_byte_offset: int | None = None
    biases_byte_length: int | None = None
    biases_payload_sha256: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.base_allocation_id, bool) or (
            isinstance(self.base_allocation_id, str) and not self.base_allocation_id
        ):
            raise ValueError("AdapterTargetSpan.base_allocation_id must be a non-empty str or int")
        if self.byte_offset < 0:
            raise ValueError(f"byte_offset must be >= 0, got {self.byte_offset}")
        if self.byte_length <= 0:
            raise ValueError(f"byte_length must be > 0, got {self.byte_length}")
        if not self.shape or any(d <= 0 for d in self.shape):
            raise ValueError(f"shape must contain positive dims, got {self.shape}")
        if not self.dtype:
            raise ValueError("AdapterTargetSpan.dtype must be non-empty")
        for label, alloc_id, off, length in (
            (
                "scales",
                self.scales_allocation_id,
                self.scales_byte_offset,
                self.scales_byte_length,
            ),
            (
                "biases",
                self.biases_allocation_id,
                self.biases_byte_offset,
                self.biases_byte_length,
            ),
        ):
            present = [x is not None for x in (alloc_id, off, length)]
            if any(present) and not all(present):
                raise ValueError(
                    f"AdapterTargetSpan {label} companion span must specify all of "
                    f"{label}_allocation_id, {label}_byte_offset, and {label}_byte_length"
                )
            if all(present):
                assert off is not None and length is not None
                if off < 0 or length <= 0:
                    raise ValueError(
                        f"AdapterTargetSpan {label} span requires byte_offset >= 0 and "
                        f"byte_length > 0, got offset={off}, length={length}"
                    )

    @property
    def has_affine_aux_spans(self) -> bool:
        return (
            self.scales_allocation_id is not None
            and self.biases_allocation_id is not None
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdapterTargetSpan:
        raw_shape = data["shape"]
        if not isinstance(raw_shape, (list, tuple)):
            raise ValueError(f"AdapterTargetSpan shape must be a list/tuple, got {raw_shape!r}")
        alloc_id = data["base_allocation_id"]
        if isinstance(alloc_id, bool) or not isinstance(alloc_id, (str, int)):
            raise ValueError(f"base_allocation_id must be str or int, got {alloc_id!r}")
        return cls(
            base_allocation_id=alloc_id,
            byte_offset=int(data["byte_offset"]),
            byte_length=int(data["byte_length"]),
            shape=tuple(int(d) for d in raw_shape),
            dtype=str(data["dtype"]),
            base_payload_sha256=str(data.get("base_payload_sha256", "")),
            scales_allocation_id=data.get("scales_allocation_id"),
            scales_byte_offset=(
                int(data["scales_byte_offset"])
                if data.get("scales_byte_offset") is not None
                else None
            ),
            scales_byte_length=(
                int(data["scales_byte_length"])
                if data.get("scales_byte_length") is not None
                else None
            ),
            scales_payload_sha256=str(data.get("scales_payload_sha256", "")),
            biases_allocation_id=data.get("biases_allocation_id"),
            biases_byte_offset=(
                int(data["biases_byte_offset"])
                if data.get("biases_byte_offset") is not None
                else None
            ),
            biases_byte_length=(
                int(data["biases_byte_length"])
                if data.get("biases_byte_length") is not None
                else None
            ),
            biases_payload_sha256=str(data.get("biases_payload_sha256", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "base_allocation_id": self.base_allocation_id,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "base_payload_sha256": self.base_payload_sha256,
        }
        if self.scales_allocation_id is not None:
            out["scales_allocation_id"] = self.scales_allocation_id
            out["scales_byte_offset"] = self.scales_byte_offset
            out["scales_byte_length"] = self.scales_byte_length
            out["scales_payload_sha256"] = self.scales_payload_sha256
        if self.biases_allocation_id is not None:
            out["biases_allocation_id"] = self.biases_allocation_id
            out["biases_byte_offset"] = self.biases_byte_offset
            out["biases_byte_length"] = self.biases_byte_length
            out["biases_payload_sha256"] = self.biases_payload_sha256
        return out


@dataclass(frozen=True, slots=True)
class AdapterBaseSpan:
    """Bound adapter patch descriptor tied to an exact base core weight span."""

    target_key: str
    adapter_key: str
    patch_kind: str
    base_allocation_id: str | int
    byte_offset: int
    byte_length: int
    shape: tuple[int, int]
    base_dtype: str
    base_payload_sha256: str
    rank: int
    alpha_scale: float
    effective_scale: float
    adapter_param_count: int
    staging_nbytes: int
    scales_allocation_id: str | int | None = None
    scales_byte_offset: int | None = None
    scales_byte_length: int | None = None
    scales_payload_sha256: str = ""
    biases_allocation_id: str | int | None = None
    biases_byte_offset: int | None = None
    biases_byte_length: int | None = None
    biases_payload_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_key": self.target_key,
            "adapter_key": self.adapter_key,
            "patch_kind": self.patch_kind,
            "base_allocation_id": self.base_allocation_id,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "shape": [self.shape[0], self.shape[1]],
            "base_dtype": self.base_dtype,
            "base_payload_sha256": self.base_payload_sha256,
            "rank": self.rank,
            "alpha_scale": self.alpha_scale,
            "effective_scale": self.effective_scale,
            "adapter_param_count": self.adapter_param_count,
            "staging_nbytes": self.staging_nbytes,
        }
        if self.scales_allocation_id is not None:
            out["scales_allocation_id"] = self.scales_allocation_id
            out["scales_byte_offset"] = self.scales_byte_offset
            out["scales_byte_length"] = self.scales_byte_length
            out["scales_payload_sha256"] = self.scales_payload_sha256
        if self.biases_allocation_id is not None:
            out["biases_allocation_id"] = self.biases_allocation_id
            out["biases_byte_offset"] = self.biases_byte_offset
            out["biases_byte_length"] = self.biases_byte_length
            out["biases_payload_sha256"] = self.biases_payload_sha256
        return out


@dataclass(frozen=True, slots=True)
class AdapterPlanIssue:
    """Diagnostic record emitted when a patch fails strict base-span binding."""

    adapter_key: str
    reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_key": self.adapter_key,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class AdapterCorePlan:
    """Offline signed-patching adapter core plan ready for ``smelt`` export."""

    adapter_name: str
    adapter_kind: str
    adapter_scale: float
    source_adapter_path: str
    source_adapter_sha256: str
    base_manifest_id: str
    packed_weights_filename: str
    packed_weights_dtype: str
    packed_weights_sha256: str
    spans: tuple[AdapterBaseSpan, ...]
    unmatched_targets: tuple[AdapterPlanIssue, ...]
    shape_mismatches: tuple[AdapterPlanIssue, ...]
    matched_patch_count: int
    total_patch_count: int
    total_adapter_params: int
    cohort_staging_nbytes: int
    total_base_span_bytes: int
    base_allocation_ids: tuple[str | int, ...]
    rank_distribution: dict[int, int]
    schema_version: str = ADAPTER_CORE_PLAN_SCHEMA
    patch_protocol: tuple[str, str, str] = PATCH_PROTOCOL_PHASES

    def to_dict(self) -> dict[str, Any]:
        """Serialize user-facing adapter plan metadata (zero internal kernel/hardware details)."""
        return {
            "schema_version": self.schema_version,
            "adapter_name": self.adapter_name,
            "adapter_kind": self.adapter_kind,
            "adapter_scale": self.adapter_scale,
            "source_adapter_path": self.source_adapter_path,
            "source_adapter_sha256": self.source_adapter_sha256,
            "base_manifest_id": self.base_manifest_id,
            "packed_weights_filename": self.packed_weights_filename,
            "packed_weights_dtype": self.packed_weights_dtype,
            "packed_weights_sha256": self.packed_weights_sha256,
            "patch_protocol": list(self.patch_protocol),
            "matched_patch_count": self.matched_patch_count,
            "total_patch_count": self.total_patch_count,
            "total_adapter_params": self.total_adapter_params,
            "cohort_staging_nbytes": self.cohort_staging_nbytes,
            "total_base_span_bytes": self.total_base_span_bytes,
            "base_allocation_ids": list(self.base_allocation_ids),
            "rank_distribution": {str(k): v for k, v in sorted(self.rank_distribution.items())},
            "spans": [s.to_dict() for s in self.spans],
            "unmatched_targets": [u.to_dict() for u in self.unmatched_targets],
            "shape_mismatches": [m.to_dict() for m in self.shape_mismatches],
        }


def load_base_manifest_spans(
    manifest_path: str | Path,
) -> tuple[dict[str, AdapterTargetSpan], str]:
    """Load base core tensor span metadata from a JSON manifest (zero base weight reads).

    Accepts manifests structured with:
    - ``{"spans": {key: {...}}, "manifest_id": "..."}``
    - ``{"tensors": {key: {...}}}``
    - ``{"target_spans": [{"target_key": "...", ...}, ...]}``
    - or a flat mapping ``{key: {...}}``.
    """
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Base manifest not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Base manifest must be a JSON object: {p}")

    manifest_id = str(
        raw.get("manifest_id")
        or raw.get("core_id")
        or raw.get("identity")
        or raw.get("model_id")
        or p.stem
    )

    spans: dict[str, AdapterTargetSpan] = {}
    if isinstance(raw.get("spans"), dict):
        for key, entry in raw["spans"].items():
            spans[str(key)] = AdapterTargetSpan.from_dict(entry)
    elif isinstance(raw.get("tensors"), dict):
        for key, entry in raw["tensors"].items():
            spans[str(key)] = AdapterTargetSpan.from_dict(entry)
    elif isinstance(raw.get("target_spans"), list):
        for item in raw["target_spans"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid target_spans entry in {p}: {item!r}")
            key = str(item.get("target_key") or item.get("key") or item.get("name") or "")
            if not key:
                raise ValueError(f"target_spans entry missing target_key in {p}: {item!r}")
            spans[key] = AdapterTargetSpan.from_dict(item)
    else:
        for key, entry in raw.items():
            if isinstance(entry, dict) and "base_allocation_id" in entry:
                spans[str(key)] = AdapterTargetSpan.from_dict(entry)

    if not spans:
        raise ValueError(f"No AdapterTargetSpan entries found in base manifest: {p}")
    return spans, manifest_id


def _build_span_lookup_indexes(
    target_span_map: Mapping[str, AdapterTargetSpan],
) -> tuple[
    dict[str, tuple[str, AdapterTargetSpan]],
    dict[str, tuple[str, AdapterTargetSpan]],
    dict[str, list[tuple[str, AdapterTargetSpan]]],
]:
    exact_idx: dict[str, tuple[str, AdapterTargetSpan]] = {}
    canonical_idx: dict[str, tuple[str, AdapterTargetSpan]] = {}
    flattened_idx: dict[str, list[tuple[str, AdapterTargetSpan]]] = {}

    for raw_key, span in target_span_map.items():
        pair = (raw_key, span)
        exact_idx[raw_key] = pair
        canon = normalize_adapter_target_key(raw_key, ensure_weight_suffix=True)
        canonical_idx.setdefault(canon, pair)
        flat = _flatten_key_for_kohya_match(canon)
        flattened_idx.setdefault(flat, []).append(pair)

    return exact_idx, canonical_idx, flattened_idx


def _resolve_target_span(
    adapter_key: str,
    exact_idx: Mapping[str, tuple[str, AdapterTargetSpan]],
    canonical_idx: Mapping[str, tuple[str, AdapterTargetSpan]],
    flattened_idx: Mapping[str, list[tuple[str, AdapterTargetSpan]]],
) -> tuple[str, AdapterTargetSpan] | None:
    if adapter_key in exact_idx:
        return exact_idx[adapter_key]
    canon = normalize_adapter_target_key(adapter_key, ensure_weight_suffix=True)
    if canon in canonical_idx:
        return canonical_idx[canon]
    no_weight = canon[:-7] if canon.endswith(".weight") else canon
    if no_weight in exact_idx:
        return exact_idx[no_weight]
    flat = _flatten_key_for_kohya_match(canon)
    candidates = flattened_idx.get(flat)
    if candidates is not None and len(candidates) == 1:
        return candidates[0]
    return None


def _validate_non_overlapping_base_spans(spans: Sequence[AdapterBaseSpan]) -> None:
    ranges_by_alloc: dict[str | int, list[tuple[int, int, str]]] = {}
    for s in spans:
        ranges_by_alloc.setdefault(s.base_allocation_id, []).append(
            (s.byte_offset, s.byte_offset + s.byte_length, s.target_key)
        )
        if s.scales_allocation_id is not None:
            assert s.scales_byte_offset is not None and s.scales_byte_length is not None
            ranges_by_alloc.setdefault(s.scales_allocation_id, []).append(
                (
                    s.scales_byte_offset,
                    s.scales_byte_offset + s.scales_byte_length,
                    f"{s.target_key} (scales)",
                )
            )
        if s.biases_allocation_id is not None:
            assert s.biases_byte_offset is not None and s.biases_byte_length is not None
            ranges_by_alloc.setdefault(s.biases_allocation_id, []).append(
                (
                    s.biases_byte_offset,
                    s.biases_byte_offset + s.biases_byte_length,
                    f"{s.target_key} (biases)",
                )
            )
    for alloc_id, intervals in ranges_by_alloc.items():
        intervals.sort()
        for idx in range(1, len(intervals)):
            prev_start, prev_end, prev_name = intervals[idx - 1]
            cur_start, cur_end, cur_name = intervals[idx]
            if cur_start < prev_end:
                raise ValueError(
                    f"Overlapping base weight spans on allocation {alloc_id!r}: "
                    f"{prev_name} [{prev_start}, {prev_end}) overlaps "
                    f"{cur_name} [{cur_start}, {cur_end})"
                )


def bind_adapter_to_base_spans(
    checkpoint: AdapterCheckpointSummary | str | Path,
    target_span_map: Mapping[str, AdapterTargetSpan],
    *,
    adapter_name: str | None = None,
    adapter_scale: float = 1.0,
    base_manifest_id: str = "",
    packed_weights_filename: str = "adapter_weights.safetensors",
    packed_weights_dtype: str = "BF16",
    strict: bool = True,
) -> AdapterCorePlan:
    """Bind every patch in an adapter checkpoint to exact base-core spans (zero base reads).

    Computes per-span :class:`AdapterBaseSpan` descriptors, rejects overlapping
    base spans, and sizes the cohort FP32 staging buffer
    (``cohort_staging_nbytes = max(numel * 4)``) required for anti-compounding
    multi-adapter ``PATCH_BEGIN -> PATCH_ACCUMULATE -> PATCH_COMMIT``.
    """
    if not math.isfinite(adapter_scale):
        raise ValueError(f"adapter_scale must be finite, got {adapter_scale}")

    summary = (
        checkpoint
        if isinstance(checkpoint, AdapterCheckpointSummary)
        else parse_adapter_safetensors(checkpoint)
    )
    resolved_name = adapter_name or summary.path.stem
    exact_idx, canonical_idx, flattened_idx = _build_span_lookup_indexes(target_span_map)

    matched_spans: list[AdapterBaseSpan] = []
    unmatched: list[AdapterPlanIssue] = []
    mismatches: list[AdapterPlanIssue] = []
    matched_rank_dist: dict[int, int] = {}
    matched_params = 0

    for patch in summary.patches:
        found = _resolve_target_span(
            patch.target_key, exact_idx, canonical_idx, flattened_idx
        )
        if found is None:
            unmatched.append(
                AdapterPlanIssue(
                    adapter_key=patch.target_key,
                    reason="unmatched_target",
                    detail=(
                        f"Adapter target {patch.target_key!r} (shape={patch.target_shape}) "
                        "not found in base manifest target_span_map"
                    ),
                )
            )
            continue

        matched_base_key, base_span = found
        if tuple(base_span.shape) != patch.target_shape:
            mismatches.append(
                AdapterPlanIssue(
                    adapter_key=patch.target_key,
                    reason="shape_mismatch",
                    detail=(
                        f"Adapter target {patch.target_key!r} -> base {matched_base_key!r}: "
                        f"adapter delta shape {patch.target_shape} != "
                        f"base span shape {base_span.shape}"
                    ),
                )
            )
            continue

        out_dim, in_dim = patch.target_shape
        staging_nbytes = out_dim * in_dim * 4
        matched_spans.append(
            AdapterBaseSpan(
                target_key=matched_base_key,
                adapter_key=patch.target_key,
                patch_kind=patch.kind,
                base_allocation_id=base_span.base_allocation_id,
                byte_offset=base_span.byte_offset,
                byte_length=base_span.byte_length,
                shape=(out_dim, in_dim),
                base_dtype=base_span.dtype,
                base_payload_sha256=base_span.base_payload_sha256,
                rank=patch.rank,
                alpha_scale=patch.alpha_scale,
                effective_scale=patch.alpha_scale * float(adapter_scale),
                adapter_param_count=patch.param_count,
                staging_nbytes=staging_nbytes,
                scales_allocation_id=base_span.scales_allocation_id,
                scales_byte_offset=base_span.scales_byte_offset,
                scales_byte_length=base_span.scales_byte_length,
                scales_payload_sha256=base_span.scales_payload_sha256,
                biases_allocation_id=base_span.biases_allocation_id,
                biases_byte_offset=base_span.biases_byte_offset,
                biases_byte_length=base_span.biases_byte_length,
                biases_payload_sha256=base_span.biases_payload_sha256,
            )
        )
        matched_rank_dist[patch.rank] = matched_rank_dist.get(patch.rank, 0) + 1
        matched_params += patch.param_count

    if strict and (unmatched or mismatches):
        details = [issue.detail for issue in (*unmatched, *mismatches)]
        raise ValueError(
            f"Adapter core planning failed with {len(unmatched)} unmatched target(s) "
            f"and {len(mismatches)} shape mismatch(es):\n" + "\n".join(f"  - {d}" for d in details)
        )

    matched_spans.sort(key=lambda s: s.target_key)
    _validate_non_overlapping_base_spans(matched_spans)

    alloc_id_set: set[str | int] = set()
    total_base_bytes = 0
    for s in matched_spans:
        alloc_id_set.add(s.base_allocation_id)
        total_base_bytes += s.byte_length
        if s.scales_allocation_id is not None and s.scales_byte_length is not None:
            alloc_id_set.add(s.scales_allocation_id)
            total_base_bytes += s.scales_byte_length
        if s.biases_allocation_id is not None and s.biases_byte_length is not None:
            alloc_id_set.add(s.biases_allocation_id)
            total_base_bytes += s.biases_byte_length

    alloc_ids_unique = sorted(
        alloc_id_set,
        key=lambda x: (0, int(x)) if isinstance(x, int) else (1, str(x)),
    )

    return AdapterCorePlan(
        adapter_name=resolved_name,
        adapter_kind=summary.adapter_kind,
        adapter_scale=float(adapter_scale),
        source_adapter_path=str(summary.path),
        source_adapter_sha256=summary.sha256_hex,
        base_manifest_id=base_manifest_id,
        packed_weights_filename=packed_weights_filename,
        packed_weights_dtype=packed_weights_dtype.upper(),
        packed_weights_sha256="",
        spans=tuple(matched_spans),
        unmatched_targets=tuple(unmatched),
        shape_mismatches=tuple(mismatches),
        matched_patch_count=len(matched_spans),
        total_patch_count=len(summary.patches),
        total_adapter_params=matched_params,
        cohort_staging_nbytes=max((s.staging_nbytes for s in matched_spans), default=0),
        total_base_span_bytes=total_base_bytes,
        base_allocation_ids=tuple(alloc_ids_unique),
        rank_distribution=dict(sorted(matched_rank_dist.items())),
    )


plan_adapter_core = bind_adapter_to_base_spans


# ---------------------------------------------------------------------------
# Offline Program Specification & `smelt` PreparedBuildArtifacts Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterDispatchSpec:
    """Single compute dispatch inside a dynamic weight-patching program."""

    library: str
    entry_point: str
    grid: tuple[int, int, int]
    tg: tuple[int, int, int]
    params_bytes: bytes
    staging_byte_offset: int = 0
    factor_group_index: int = 0


@dataclass(frozen=True, slots=True)
class AdapterProgramSpec:
    """Offline program specification for one phase of a bound adapter target span."""

    name: str
    phase: str  # "PATCH_BEGIN" | "PATCH_ACCUMULATE" | "PATCH_COMMIT"
    patch_target: str
    base_dtype: str
    dispatches: tuple[AdapterDispatchSpec, ...]


def plan_adapter_patch_programs(
    plan: AdapterCorePlan,
    checkpoint: AdapterCheckpointSummary,
    *,
    packed_dtype: str = "BF16",
) -> tuple[AdapterProgramSpec, ...]:
    """Build deterministic ``PATCH_BEGIN`` / ``PATCH_ACCUMULATE`` / ``PATCH_COMMIT`` program specs.

    Every entry-point name, launch grid, threadgroup shape, and ABI parameter
    struct payload is validated offline in pure Python + NumPy without requiring
    ``smelt`` or GPU access.
    """
    dtype_upper = packed_dtype.upper()
    if dtype_upper not in ("BF16", "F32"):
        raise ValueError(
            f"Patch program factor dtype must be 'BF16' or 'F32', got {packed_dtype!r}"
        )
    ab_bf16 = dtype_upper == "BF16"
    patch_by_adapter_key = {p.target_key: p for p in checkpoint.patches}
    programs: list[AdapterProgramSpec] = []
    tg = (GRAIN_ADAPTER_THREADS_PER_TG, 1, 1)

    for idx, span in enumerate(plan.spans):
        patch = patch_by_adapter_key[span.adapter_key]
        n_out, k_in = span.shape
        base_dtype = _canonicalize_base_dtype(span.base_dtype)
        safe_id = f"t{idx:04d}"

        if base_dtype == "bf16":
            begin_ep = GRAIN_KERNEL_PATCH_BEGIN_BF16
            commit_ep = GRAIN_KERNEL_PATCH_COMMIT_BF16
            begin_grid = (_div_ceil(k_in, 512), n_out, 1)
            commit_grid = (_div_ceil(k_in, 512), n_out, 1)
            bc_params = pack_adapter_begin_commit_params(
                n=n_out,
                k=k_in,
                weight_stride=k_in,
                staging_stride=k_in,
                scale_stride=0,
                group_size=0,
                flags=0,
            )
        elif base_dtype == "affine_6b_gs64":
            if (k_in % 64) != 0:
                raise ValueError(
                    f"Affine 6-bit gs=64 span {span.target_key!r} requires K % 64 == 0, got K={k_in}"
                )
            num_groups = k_in // 64
            begin_ep = GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64
            commit_ep = GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64
            begin_grid = (_div_ceil(n_out * num_groups, 32), 1, 1)
            commit_grid = (_div_ceil(n_out * num_groups, 4), 1, 1)
            bc_params = pack_adapter_begin_commit_params(
                n=n_out,
                k=k_in,
                weight_stride=num_groups * 12,
                staging_stride=k_in,
                scale_stride=num_groups,
                group_size=64,
                flags=0,
                bits=6,
            )
        else:
            if (k_in % 64) != 0:
                raise ValueError(
                    f"Affine 4-bit gs=64 span {span.target_key!r} requires K % 64 == 0, got K={k_in}"
                )
            num_groups = k_in // 64
            begin_ep = GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64
            commit_ep = GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64
            begin_grid = (_div_ceil(n_out * num_groups, 32), 1, 1)
            commit_grid = (_div_ceil(n_out * num_groups, 4), 1, 1)
            bc_params = pack_adapter_begin_commit_params(
                n=n_out,
                k=k_in,
                weight_stride=num_groups * 8,
                staging_stride=k_in,
                scale_stride=num_groups,
                group_size=64,
                flags=0,
                bits=4,
            )

        programs.append(
            AdapterProgramSpec(
                name=f"patch_begin_{safe_id}",
                phase="PATCH_BEGIN",
                patch_target=span.target_key,
                base_dtype=base_dtype,
                dispatches=(
                    AdapterDispatchSpec(
                        library=GRAIN_ADAPTER_LIBRARY,
                        entry_point=begin_ep,
                        grid=begin_grid,
                        tg=tg,
                        params_bytes=bc_params,
                    ),
                ),
            )
        )

        acc_dispatches: list[AdapterDispatchSpec] = []
        if isinstance(patch, LoraPatch):
            groups = patch.groups
            n_per_group = n_out // groups
            rank = patch.rank
            for g in range(groups):
                lora_params = pack_adapter_lora_accum_params(
                    n=n_per_group,
                    k=k_in,
                    rank=rank,
                    staging_stride=k_in,
                    b_stride=rank,
                    a_stride=k_in,
                    scale=1.0,
                    scale_index=0,
                    scale_from_buf=True,
                    ab_bf16=ab_bf16,
                )
                acc_dispatches.append(
                    AdapterDispatchSpec(
                        library=GRAIN_ADAPTER_LIBRARY,
                        entry_point=GRAIN_KERNEL_PATCH_ACCUMULATE_LORA,
                        grid=(_div_ceil(k_in, 64), _div_ceil(n_per_group, 32), 1),
                        tg=tg,
                        params_bytes=lora_params,
                        staging_byte_offset=g * n_per_group * k_in * 4,
                        factor_group_index=g,
                    )
                )
        else:
            n1, k1 = patch.w1_shape
            n2, k2 = patch.w2_shape
            lokr_params = pack_adapter_lokr_accum_params(
                n1=n1,
                n2=n2,
                k1=k1,
                k2=k2,
                staging_stride=k1 * k2,
                w1_stride=k1,
                w2_stride=k2,
                scale=1.0,
                scale_index=0,
                scale_from_buf=True,
                ab_bf16=ab_bf16,
            )
            acc_dispatches.append(
                AdapterDispatchSpec(
                    library=GRAIN_ADAPTER_LIBRARY,
                    entry_point=GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR,
                    grid=(_div_ceil(k1 * k2, 512), n1 * n2, 1),
                    tg=tg,
                    params_bytes=lokr_params,
                )
            )

        programs.append(
            AdapterProgramSpec(
                name=f"patch_accumulate_{safe_id}",
                phase="PATCH_ACCUMULATE",
                patch_target=span.target_key,
                base_dtype=base_dtype,
                dispatches=tuple(acc_dispatches),
            )
        )

        programs.append(
            AdapterProgramSpec(
                name=f"patch_commit_{safe_id}",
                phase="PATCH_COMMIT",
                patch_target=span.target_key,
                base_dtype=base_dtype,
                dispatches=(
                    AdapterDispatchSpec(
                        library=GRAIN_ADAPTER_LIBRARY,
                        entry_point=commit_ep,
                        grid=commit_grid,
                        tg=tg,
                        params_bytes=bc_params,
                    ),
                ),
            )
        )

    return tuple(programs)


def _encode_factor_bytes(arr_f64: NDArray[np.float64], packed_dtype: str) -> bytes:
    f32 = np.ascontiguousarray(arr_f64, dtype=np.float32)
    if packed_dtype == "BF16":
        return f32_to_bf16_bytes(f32)
    return f32.astype("<f4", copy=False).tobytes()


def _parse_sha256_32b(hex_digest: str, label: str) -> bytes:
    if not hex_digest:
        raise ValueError(f"{label} requires a 64-hex-char SHA-256 base payload commitment")
    try:
        raw = bytes.fromhex(hex_digest)
    except ValueError as exc:
        raise ValueError(f"{label} has invalid hex SHA-256 {hex_digest!r}") from exc
    if len(raw) != 32:
        raise ValueError(f"{label} SHA-256 must decode to 32 bytes, got {len(raw)}")
    return raw


def _require_int_alloc_id(alloc_id: str | int, label: str) -> int:
    if isinstance(alloc_id, bool) or not isinstance(alloc_id, int) or alloc_id <= 0:
        raise ValueError(
            f"{label} must be a positive integer base AllocationId for smelt export, got {alloc_id!r}"
        )
    return alloc_id


def build_adapter_prepared_artifacts(
    checkpoint: AdapterCheckpointSummary | str | Path,
    target_span_map: Mapping[str, AdapterTargetSpan],
    *,
    base_model_identity: str,
    adapter_name: str | None = None,
    adapter_scale: float = 1.0,
    source_base_core_id: bytes | str = b"",
    packed_dtype: str = "BF16",
    hardware_identity: str = "apple10-metal4",
    recipe_name: str = "dynamic-adapter",
    signing_key_hex: str | None = None,
    publisher_id: str | None = None,
    strict: bool = True,
) -> Any:
    """Build validated ``smelt.preparation.PreparedBuildArtifacts`` for a dynamic adapter core.

    Lazily imports ``smelt.preparation`` (requiring ``JMNI-labs/superalloy#64``
    adapter core contract types) and emits:
    - ``CoreStorage`` holding 16 KiB-aligned packed adapter factor buffers and
      the retained runtime scale slot (zero relocations, disjoint IDs from base
      and staging allocations).
    - ``ProgramCatalog`` containing paired ``PATCH_BEGIN`` / ``PATCH_ACCUMULATE``
      / ``PATCH_COMMIT`` programs referencing verbatim ``grain`` entry points.
    - Validated ``ServingContractSpec`` carrying ``AdapterInfoSpec`` and
      non-overlapping ``AdapterBaseSpanSpec`` descriptors.
    """
    try:
        from smelt.components.capacity import ProgramKind, VisionCapacity
        from smelt.components.state import ContinuationPoolLayout
        from smelt.preparation import (
            AdapterBaseSpanSpec,
            AdapterInfoSpec,
            CacheGeometryContract,
            CoreStorage,
            FrontendContract,
            PreparedBuildArtifacts,
            ProgramCatalog,
            ProgramRecorder,
            ProgramSignature,
            RebuildManifest,
            ServingContractSpec,
            SymbolicArgBinding,
            ValueSourceKind,
        )
    except ImportError as exc:
        raise RuntimeError(
            "build_adapter_prepared_artifacts requires superalloy's smelt preparation "
            "package with Dynamic Weight-Patching Adapter Core support "
            "(Depends-On: JMNI-labs/superalloy#64)."
        ) from exc

    if not hasattr(ProgramKind, "PATCH_BEGIN") or not hasattr(ValueSourceKind, "ADAPTER_SCALE"):
        raise RuntimeError(
            "Installed 'smelt' does not expose PATCH_BEGIN / ADAPTER_SCALE "
            "(Depends-On: JMNI-labs/superalloy#64)."
        )

    dtype_upper = packed_dtype.upper()
    if dtype_upper not in ("BF16", "F32"):
        raise ValueError(
            f"build_adapter_prepared_artifacts supports packed_dtype 'BF16' or 'F32', "
            f"got {packed_dtype!r}"
        )

    summary = (
        checkpoint
        if isinstance(checkpoint, AdapterCheckpointSummary)
        else parse_adapter_safetensors(checkpoint)
    )
    plan = bind_adapter_to_base_spans(
        summary,
        target_span_map,
        adapter_name=adapter_name,
        adapter_scale=adapter_scale,
        base_manifest_id=base_model_identity,
        packed_weights_dtype=dtype_upper,
        strict=strict,
    )
    if not plan.spans:
        raise ValueError("Cannot build adapter core artifacts with zero matched target spans")

    program_specs = plan_adapter_patch_programs(plan, summary, packed_dtype=dtype_upper)
    patch_by_adapter_key = {p.target_key: p for p in summary.patches}

    # Collect every mutated base span (including affine scales/biases companion spans).
    base_span_specs: list[Any] = []
    base_alloc_ids: set[int] = set()
    span_base_ids: list[tuple[int, int | None, int | None]] = []

    for span in plan.spans:
        base_dtype = _canonicalize_base_dtype(span.base_dtype)
        w_alloc_id = _require_int_alloc_id(
            span.base_allocation_id, f"span {span.target_key!r} base_allocation_id"
        )
        w_sha = _parse_sha256_32b(
            span.base_payload_sha256, f"span {span.target_key!r} base_payload_sha256"
        )
        base_alloc_ids.add(w_alloc_id)
        base_span_specs.append(
            AdapterBaseSpanSpec(
                base_allocation_id=w_alloc_id,
                byte_offset=span.byte_offset,
                byte_length=span.byte_length,
                base_payload_sha256=w_sha,
            )
        )

        s_alloc_id: int | None = None
        b_alloc_id: int | None = None
        if base_dtype in ("affine_6b_gs64", "affine_4b_gs64"):
            if span.scales_allocation_id is None or span.biases_allocation_id is None:
                raise ValueError(
                    f"Affine span {span.target_key!r} ({base_dtype}) requires companion "
                    "scales_* and biases_* span metadata for smelt artifact generation"
                )
            assert (
                span.scales_byte_offset is not None
                and span.scales_byte_length is not None
                and span.biases_byte_offset is not None
                and span.biases_byte_length is not None
            )
            s_alloc_id = _require_int_alloc_id(
                span.scales_allocation_id, f"span {span.target_key!r} scales_allocation_id"
            )
            b_alloc_id = _require_int_alloc_id(
                span.biases_allocation_id, f"span {span.target_key!r} biases_allocation_id"
            )
            s_sha = _parse_sha256_32b(
                span.scales_payload_sha256, f"span {span.target_key!r} scales_payload_sha256"
            )
            b_sha = _parse_sha256_32b(
                span.biases_payload_sha256, f"span {span.target_key!r} biases_payload_sha256"
            )
            base_alloc_ids.add(s_alloc_id)
            base_alloc_ids.add(b_alloc_id)
            base_span_specs.append(
                AdapterBaseSpanSpec(
                    base_allocation_id=s_alloc_id,
                    byte_offset=span.scales_byte_offset,
                    byte_length=span.scales_byte_length,
                    base_payload_sha256=s_sha,
                )
            )
            base_span_specs.append(
                AdapterBaseSpanSpec(
                    base_allocation_id=b_alloc_id,
                    byte_offset=span.biases_byte_offset,
                    byte_length=span.biases_byte_length,
                    base_payload_sha256=b_sha,
                )
            )
        span_base_ids.append((w_alloc_id, s_alloc_id, b_alloc_id))

    # Build local CoreStorage with IDs guaranteed disjoint from base_alloc_ids.
    storage = CoreStorage(rank=0)
    small_base_ids = [bid for bid in base_alloc_ids if bid <= 4096]
    if small_base_ids:
        target_pad = max(small_base_ids)
        with storage.transient_scope("reserve_base_allocation_ids") as scope:
            pad_idx = 0
            while True:
                rec = scope.allocate(f"_reserve_base_id_{pad_idx}", 128)
                pad_idx += 1
                if rec.id >= target_pad:
                    break

    def _alloc_persistent_disjoint(
        name: str, payload: bytes, *, storage_dtype: str, shape: tuple[int, ...]
    ) -> Any:
        padded = _pad_to_page(payload)
        rec = storage.allocate_persistent(
            name, len(padded), dtype=storage_dtype, shape=shape
        )
        if rec.id in base_alloc_ids:
            raise ValueError(
                f"Adapter local allocation ID {rec.id} collided with base allocation IDs; "
                "base_allocation_id must be <= 4096 or non-overlapping with local IDs"
            )
        return rec, padded

    storage_dtype = "bf16" if dtype_upper == "BF16" else "fp32"
    elem_bytes = 2 if dtype_upper == "BF16" else 4
    weight_payloads: dict[str, bytes] = {}

    scale_alloc = storage.allocate_retained("adapter.scale", 256, dtype="fp32")
    if scale_alloc.id in base_alloc_ids:
        raise ValueError(
            f"Retained adapter scale allocation ID {scale_alloc.id} collided with base allocations"
        )

    factor_allocs: list[tuple[Any, Any, int, int]] = []
    for idx, span in enumerate(plan.spans):
        patch = patch_by_adapter_key[span.adapter_key]
        safe_id = f"t{idx:04d}"
        if isinstance(patch, LoraPatch):
            # Fold alpha_scale into B so runtime ADAPTER_SCALE dynamically scales
            # `s * (alpha_scale * B @ A)` for any runtime scale `s`.
            b_scaled = patch.lora_b.astype(np.float64) * float(patch.alpha_scale)
            a_raw = patch.lora_a.astype(np.float64)
            b_bytes = _encode_factor_bytes(b_scaled, dtype_upper)
            a_bytes = _encode_factor_bytes(a_raw, dtype_upper)
            b_name = f"adapter.{safe_id}.lora_b"
            a_name = f"adapter.{safe_id}.lora_a"
            b_rec, b_padded = _alloc_persistent_disjoint(
                b_name, b_bytes, storage_dtype=storage_dtype, shape=tuple(patch.lora_b.shape)
            )
            a_rec, a_padded = _alloc_persistent_disjoint(
                a_name, a_bytes, storage_dtype=storage_dtype, shape=tuple(patch.lora_a.shape)
            )
            weight_payloads[b_name] = b_padded
            weight_payloads[a_name] = a_padded
            n_per_group = span.shape[0] // patch.groups
            b_group_stride_bytes = n_per_group * patch.rank * elem_bytes
            a_group_stride_bytes = patch.rank * span.shape[1] * elem_bytes
            factor_allocs.append((b_rec, a_rec, b_group_stride_bytes, a_group_stride_bytes))
        else:
            # Materialize effective W1/W2 (folding alpha_scale into W1).
            w1_scaled = patch.effective_w1_f64() * float(patch.alpha_scale)
            w2_raw = patch.effective_w2_f64()
            w1_bytes = _encode_factor_bytes(w1_scaled, dtype_upper)
            w2_bytes = _encode_factor_bytes(w2_raw, dtype_upper)
            w1_name = f"adapter.{safe_id}.lokr_w1"
            w2_name = f"adapter.{safe_id}.lokr_w2"
            w1_rec, w1_padded = _alloc_persistent_disjoint(
                w1_name, w1_bytes, storage_dtype=storage_dtype, shape=patch.w1_shape
            )
            w2_rec, w2_padded = _alloc_persistent_disjoint(
                w2_name, w2_bytes, storage_dtype=storage_dtype, shape=patch.w2_shape
            )
            weight_payloads[w1_name] = w1_padded
            weight_payloads[w2_name] = w2_padded
            factor_allocs.append((w1_rec, w2_rec, 0, 0))

    local_alloc_ids = {rec.id for rec in storage.exportable_allocations()}
    staging_allocation_id = max(base_alloc_ids | local_alloc_ids) + 1

    phase_to_kind = {
        "PATCH_BEGIN": ProgramKind.PATCH_BEGIN,
        "PATCH_ACCUMULATE": ProgramKind.PATCH_ACCUMULATE,
        "PATCH_COMMIT": ProgramKind.PATCH_COMMIT,
    }
    catalog = ProgramCatalog()

    for idx, span in enumerate(plan.spans):
        w_alloc_id, s_alloc_id, b_alloc_id = span_base_ids[idx]
        f1_rec, f2_rec, f1_g_stride, f2_g_stride = factor_allocs[idx]
        triplet = program_specs[idx * 3 : (idx + 1) * 3]

        for prog_spec in triplet:
            kind = phase_to_kind[prog_spec.phase]
            rec = ProgramRecorder(
                ProgramSignature(
                    name=prog_spec.name,
                    kind=kind,
                    batch_capacity=1,
                    token_capacity=0,
                    state_rows_per_request=0,
                    patch_target=prog_spec.patch_target,
                )
            )
            if prog_spec.phase == "PATCH_ACCUMULATE":
                rec.bind_input(scale_alloc.id, ValueSourceKind.ADAPTER_SCALE)

            for disp in prog_spec.dispatches:
                if prog_spec.phase == "PATCH_BEGIN":
                    if prog_spec.base_dtype == "bf16":
                        bindings = (
                            SymbolicArgBinding.buffer(0, w_alloc_id, span.byte_offset),
                            SymbolicArgBinding.buffer(1, staging_allocation_id, 0),
                        )
                    else:
                        assert (
                            s_alloc_id is not None
                            and b_alloc_id is not None
                            and span.scales_byte_offset is not None
                            and span.biases_byte_offset is not None
                        )
                        bindings = (
                            SymbolicArgBinding.buffer(0, w_alloc_id, span.byte_offset),
                            SymbolicArgBinding.buffer(1, s_alloc_id, span.scales_byte_offset),
                            SymbolicArgBinding.buffer(2, b_alloc_id, span.biases_byte_offset),
                            SymbolicArgBinding.buffer(3, staging_allocation_id, 0),
                        )
                elif prog_spec.phase == "PATCH_ACCUMULATE":
                    bindings = (
                        SymbolicArgBinding.buffer(
                            0, staging_allocation_id, disp.staging_byte_offset
                        ),
                        SymbolicArgBinding.buffer(
                            1, f1_rec.id, disp.factor_group_index * f1_g_stride
                        ),
                        SymbolicArgBinding.buffer(
                            2, f2_rec.id, disp.factor_group_index * f2_g_stride
                        ),
                        SymbolicArgBinding.buffer(3, scale_alloc.id, 0),
                    )
                else:
                    if prog_spec.base_dtype == "bf16":
                        bindings = (
                            SymbolicArgBinding.buffer(0, staging_allocation_id, 0),
                            SymbolicArgBinding.buffer(1, w_alloc_id, span.byte_offset),
                        )
                    else:
                        assert (
                            s_alloc_id is not None
                            and b_alloc_id is not None
                            and span.scales_byte_offset is not None
                            and span.biases_byte_offset is not None
                        )
                        bindings = (
                            SymbolicArgBinding.buffer(0, staging_allocation_id, 0),
                            SymbolicArgBinding.buffer(1, w_alloc_id, span.byte_offset),
                            SymbolicArgBinding.buffer(2, s_alloc_id, span.scales_byte_offset),
                            SymbolicArgBinding.buffer(3, b_alloc_id, span.biases_byte_offset),
                        )

                rec.dispatch(
                    disp.library,
                    disp.entry_point,
                    grid=disp.grid,
                    tg=disp.tg,
                    bindings=bindings,
                    params_bytes=disp.params_bytes,
                )

            catalog.add_program(rec.finalize())

    contract = ServingContractSpec(
        model_id=plan.adapter_name,
        identity=f"{plan.adapter_name}-adapter",
        vocab=None,
        sampling_defaults=None,
        vision=VisionCapacity(),
        frontend=FrontendContract(),
        cache_geometry=CacheGeometryContract(
            page_tokens=0, planes=(), row_plane_name="", row_bytes=0
        ),
        continuation=ContinuationPoolLayout(total_rows=1, execution_rows=0, row_bytes=0),
        max_active=1,
        max_sequence_tokens=1,
        prefill_chunk_size=0,
        page_tokens=0,
        completion_token_capacity=0,
        state_rows_per_request=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("export", "--adapter", plan.adapter_name),
            recipe_name=recipe_name,
            arm_name=dtype_upper.lower(),
            model_id=plan.adapter_name,
            hardware_identity=hardware_identity,
        ),
        adapter=AdapterInfoSpec(
            base_model_identity=base_model_identity,
            adapter_name=plan.adapter_name,
            source_base_core_id=source_base_core_id,
            default_scale=plan.adapter_scale,
            staging_allocation_id=staging_allocation_id,
            staging_nbytes=plan.cohort_staging_nbytes,
        ),
        adapter_base_spans=tuple(base_span_specs),
    )
    contract.validate(storage)

    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads=weight_payloads,
        inspection_summary={
            "adapter_name": plan.adapter_name,
            "adapter_kind": plan.adapter_kind,
            "matched_patch_count": plan.matched_patch_count,
            "cohort_staging_nbytes": plan.cohort_staging_nbytes,
            "total_adapter_params": plan.total_adapter_params,
        },
        signing_key_hex=signing_key_hex,
        publisher_id=publisher_id,
    )


# ---------------------------------------------------------------------------
# Offline Adapter Core Exporter (adapter_plan.json + adapter_weights.safetensors)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterExportReport:
    """Artifacts and summary produced by :func:`export_adapter_core`."""

    plan: AdapterCorePlan
    out_dir: Path
    plan_json_path: Path
    weights_safetensors_path: Path
    packed_weights_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "plan_json_path": str(self.plan_json_path),
            "weights_safetensors_path": str(self.weights_safetensors_path),
            "packed_weights_bytes": self.packed_weights_bytes,
            "plan": self.plan.to_dict(),
        }


def export_adapter_core(
    *,
    adapter_path: str | Path,
    base_manifest_path: str | Path,
    out_dir: str | Path,
    adapter_name: str | None = None,
    adapter_scale: float = 1.0,
    packed_dtype: str = "BF16",
    strict: bool = True,
) -> AdapterExportReport:
    """Validate and export an offline ``superalloy`` adapter core bundle.

    Writes:
    - ``<out_dir>/adapter_weights.safetensors``: canonicalized packed adapter
      factors (with FP32 ``.alpha`` scalars) written in pure Python + NumPy.
    - ``<out_dir>/adapter_plan.json``: signed base-span plan including cohort
      FP32 ``staging_nbytes`` and SHA-256 digests (zero base weight reads,
      zero internal kernel or hardware metadata).
    """
    dtype_upper = packed_dtype.upper()
    if dtype_upper not in ("BF16", "F16", "F32"):
        raise ValueError(
            f"packed_dtype must be one of 'BF16', 'F16', or 'F32'; got {packed_dtype!r}"
        )

    summary = parse_adapter_safetensors(adapter_path)
    target_span_map, base_manifest_id = load_base_manifest_spans(base_manifest_path)
    plan = bind_adapter_to_base_spans(
        summary,
        target_span_map,
        adapter_name=adapter_name,
        adapter_scale=adapter_scale,
        base_manifest_id=base_manifest_id,
        packed_weights_filename="adapter_weights.safetensors",
        packed_weights_dtype=dtype_upper,
        strict=strict,
    )

    patch_by_adapter_key: dict[str, AdapterPatch] = {
        patch.target_key: patch for patch in summary.patches
    }
    packed_tensors: dict[str, NDArray[Any]] = {}
    dtype_overrides: dict[str, str] = {}

    for span in plan.spans:
        patch = patch_by_adapter_key[span.adapter_key]
        stem = normalize_adapter_target_key(span.target_key, ensure_weight_suffix=False)
        if isinstance(patch, LoraPatch):
            packed_tensors[f"{stem}.lora_A.weight"] = patch.lora_a
            packed_tensors[f"{stem}.lora_B.weight"] = patch.lora_b
            alpha_scalar = np.asarray(patch.alpha_scale * float(patch.rank), dtype=np.float32)
            alpha_key = f"{stem}.alpha"
            packed_tensors[alpha_key] = alpha_scalar
            dtype_overrides[alpha_key] = "F32"
        else:
            if patch.w1 is not None:
                packed_tensors[f"{stem}.lokr_w1"] = patch.w1
            else:
                assert patch.w1_a is not None and patch.w1_b is not None
                packed_tensors[f"{stem}.lokr_w1_a"] = patch.w1_a
                packed_tensors[f"{stem}.lokr_w1_b"] = patch.w1_b
            if patch.w2 is not None:
                packed_tensors[f"{stem}.lokr_w2"] = patch.w2
            else:
                assert patch.w2_a is not None and patch.w2_b is not None
                packed_tensors[f"{stem}.lokr_w2_a"] = patch.w2_a
                packed_tensors[f"{stem}.lokr_w2_b"] = patch.w2_b
            denom = float(patch.rank) if patch.rank > 0 else 1.0
            alpha_scalar = np.asarray(patch.alpha_scale * denom, dtype=np.float32)
            alpha_key = f"{stem}.alpha"
            packed_tensors[alpha_key] = alpha_scalar
            dtype_overrides[alpha_key] = "F32"

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    weights_path = out_path / "adapter_weights.safetensors"
    packed_bytes = write_safetensors_numpy(
        weights_path,
        packed_tensors,
        dtype=dtype_upper,
        dtype_overrides=dtype_overrides,
        metadata={
            "schema": ADAPTER_WEIGHTS_SCHEMA,
            "adapter_name": plan.adapter_name,
            "adapter_kind": plan.adapter_kind,
            "adapter_scale": f"{plan.adapter_scale:.10g}",
            "packed_dtype": dtype_upper,
            "base_manifest_id": base_manifest_id,
        },
    )
    weights_sha256 = sha256_file(weights_path)
    final_plan = replace(plan, packed_weights_sha256=weights_sha256)

    plan_path = out_path / "adapter_plan.json"
    plan_path.write_text(
        json.dumps(final_plan.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return AdapterExportReport(
        plan=final_plan,
        out_dir=out_path,
        plan_json_path=plan_path,
        weights_safetensors_path=weights_path,
        packed_weights_bytes=packed_bytes,
    )


# ---------------------------------------------------------------------------
# Reference FP32 Multi-Adapter Stacking Helper (PATCH_BEGIN -> ACCUMULATE -> COMMIT)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AffineQuantizedWeight:
    """Affine asymmetric group-quantized weight (``gs=64``, 6-bit or 4-bit)."""

    qweight: NDArray[np.uint8]    # [N, K] integer codes in [0, 2**bits - 1]
    scales: NDArray[np.float16]   # [N, K // group_size] per-group FP16 scale
    biases: NDArray[np.float16]   # [N, K // group_size] per-group FP16 zero/min bias
    bits: int
    group_size: int = 64

    def __post_init__(self) -> None:
        if self.bits not in (4, 6):
            raise ValueError(f"AffineQuantizedWeight supports bits in (4, 6), got {self.bits}")
        if self.group_size <= 0:
            raise ValueError(f"group_size must be > 0, got {self.group_size}")
        if self.qweight.ndim != 2:
            raise ValueError(f"qweight must be 2D [N, K], got {self.qweight.shape}")
        n, k = self.qweight.shape
        if k <= 0 or (k % self.group_size) != 0:
            raise ValueError(
                f"qweight K={k} must be a positive multiple of group_size={self.group_size}"
            )
        expected_g_shape = (n, k // self.group_size)
        if self.scales.shape != expected_g_shape or self.biases.shape != expected_g_shape:
            raise ValueError(
                f"scales {self.scales.shape} and biases {self.biases.shape} must match "
                f"{expected_g_shape}"
            )


@dataclass(frozen=True, slots=True)
class AdapterCohortResult:
    """Output of :func:`apply_adapter_cohort_f32` after ``PATCH_BEGIN -> ACCUMULATE -> COMMIT``."""

    weight_format: str
    committed_f32: NDArray[np.float32]
    staged_f32: NDArray[np.float32]
    committed_affine: AffineQuantizedWeight | None
    committed_bf16_u16: NDArray[np.uint16] | None
    staging_nbytes: int
    patch_count: int
    phases_executed: tuple[str, str, str] = PATCH_PROTOCOL_PHASES


def quantize_affine_gs64(
    weight: NDArray[np.floating[Any]],
    *,
    bits: int = 6,
    group_size: int = 64,
) -> AffineQuantizedWeight:
    """Quantize a 2D ``[N, K]`` weight into affine asymmetric ``gs=64`` 6-bit or 4-bit."""
    if bits not in (4, 6):
        raise ValueError(f"quantize_affine_gs64 supports bits in (4, 6), got {bits}")
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {w.shape}")
    n, k = w.shape
    if k <= 0 or (k % group_size) != 0:
        raise ValueError(f"K={k} must be a positive multiple of group_size={group_size}")

    qmax = float((1 << bits) - 1)
    groups = w.reshape(n, k // group_size, group_size)
    w_min = np.min(groups, axis=-1)
    w_max = np.max(groups, axis=-1)

    biases_f16 = w_min.astype(np.float16)
    biases_f32 = biases_f16.astype(np.float32)
    span = np.maximum(w_max - biases_f32, 0.0)

    raw_scale = np.where(span > 0.0, span / qmax, 1.0)
    scales_f16 = raw_scale.astype(np.float16)
    min_pos_f16 = np.nextafter(np.float16(0.0), np.float16(1.0))
    scales_f16 = np.where(
        (span > 0.0) & (scales_f16.astype(np.float32) == 0.0),
        min_pos_f16,
        scales_f16,
    ).astype(np.float16)
    scales_f32 = np.where(
        scales_f16.astype(np.float32) > 0.0,
        scales_f16.astype(np.float32),
        1.0,
    )

    q = np.clip(
        np.rint((groups - biases_f32[..., np.newaxis]) / scales_f32[..., np.newaxis]),
        0.0,
        qmax,
    ).astype(np.uint8)
    return AffineQuantizedWeight(
        qweight=q.reshape(n, k),
        scales=scales_f16,
        biases=biases_f16,
        bits=bits,
        group_size=group_size,
    )


def dequantize_affine_gs64(packed: AffineQuantizedWeight) -> NDArray[np.float32]:
    """Dequantize an :class:`AffineQuantizedWeight` back to ``float32``."""
    n, k = packed.qweight.shape
    gs = packed.group_size
    q = packed.qweight.reshape(n, k // gs, gs).astype(np.float32)
    scales = packed.scales.astype(np.float32)[..., np.newaxis]
    biases = packed.biases.astype(np.float32)[..., np.newaxis]
    return (q * scales + biases).reshape(n, k).astype(np.float32, copy=False)


def compute_sqnr_db(
    reference: NDArray[np.floating[Any]],
    approx: NDArray[np.floating[Any]],
) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB (FP64 accumulation)."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(approx, dtype=np.float64)
    if ref.shape != est.shape:
        raise ValueError(f"Shape mismatch for SQNR: {ref.shape} vs {est.shape}")
    signal_power = float(np.sum(ref * ref))
    noise = ref - est
    noise_power = float(np.sum(noise * noise))
    if noise_power == 0.0:
        return math.inf
    if signal_power == 0.0:
        return -math.inf
    return 10.0 * math.log10(signal_power / noise_power)


def apply_adapter_cohort_f32(
    base_weight: NDArray[Any] | AffineQuantizedWeight,
    patches_with_scales: Sequence[tuple[AdapterPatch, float] | AdapterPatch],
    *,
    weight_format: str = "bf16",
    group_size: int = 64,
) -> AdapterCohortResult:
    """Pure-NumPy reference for anti-compounding multi-adapter FP32 cohort patching.

    Executes the exact 3-stage signed weight-patching protocol:
    1. ``PATCH_BEGIN``: dequantize (affine 6-bit/4-bit ``gs=64``) or copy/decode
       (BF16 / FP32) the base weight span into an FP32 staging buffer
       (``numel * 4`` bytes).
    2. ``PATCH_ACCUMULATE``: sum all stacked LoRA and LoKR deltas with per-adapter
       scales directly in FP32 with zero intermediate requantization.
    3. ``PATCH_COMMIT``: perform a single final write/quantization back to
       ``affine_6b_gs64``, ``affine_4b_gs64``, ``bf16``, or ``f32``.
    """
    fmt = weight_format.strip().lower()
    if fmt not in ("bf16", "affine_6b_gs64", "affine_4b_gs64", "f32"):
        raise ValueError(
            f"Unsupported weight_format {weight_format!r}; expected one of "
            "'bf16', 'affine_6b_gs64', 'affine_4b_gs64', or 'f32'"
        )

    if isinstance(base_weight, AffineQuantizedWeight):
        staging_f32 = dequantize_affine_gs64(base_weight).astype(np.float32, copy=True)
    else:
        arr = np.asarray(base_weight)
        if arr.ndim != 2:
            raise ValueError(f"base_weight must be 2D [N, K], got shape {arr.shape}")
        if arr.dtype == np.uint16:
            if fmt != "bf16":
                raise ValueError(
                    f"uint16 base_weight is only valid for weight_format='bf16', got {weight_format!r}"
                )
            staging_f32 = bf16_u16_to_f32(arr).copy()
        else:
            staging_f32 = arr.astype(np.float32, copy=True)

    for item in patches_with_scales:
        if isinstance(item, tuple):
            patch, scale = item
        else:
            patch, scale = item, 1.0
        if not math.isfinite(scale):
            raise ValueError(f"Adapter scale must be finite, got {scale}")
        if patch.target_shape != staging_f32.shape:
            raise ValueError(
                f"Patch {patch.target_key!r} delta shape {patch.target_shape} != "
                f"base_weight shape {staging_f32.shape}"
            )
        staging_f32 = staging_f32 + patch.materialize_delta_f32(scale=scale)

    committed_affine: AffineQuantizedWeight | None = None
    committed_bf16_u16: NDArray[np.uint16] | None = None

    if fmt == "affine_6b_gs64":
        committed_affine = quantize_affine_gs64(staging_f32, bits=6, group_size=group_size)
        committed_f32 = dequantize_affine_gs64(committed_affine)
    elif fmt == "affine_4b_gs64":
        committed_affine = quantize_affine_gs64(staging_f32, bits=4, group_size=group_size)
        committed_f32 = dequantize_affine_gs64(committed_affine)
    elif fmt == "bf16":
        committed_bf16_u16 = f32_to_bf16_u16(staging_f32)
        committed_f32 = bf16_u16_to_f32(committed_bf16_u16)
    else:
        committed_f32 = staging_f32.copy()

    return AdapterCohortResult(
        weight_format=fmt,
        committed_f32=committed_f32,
        staged_f32=staging_f32,
        committed_affine=committed_affine,
        committed_bf16_u16=committed_bf16_u16,
        staging_nbytes=int(staging_f32.nbytes),
        patch_count=len(patches_with_scales),
        phases_executed=PATCH_PROTOCOL_PHASES,
    )


__all__ = [
    "ADAPTER_CORE_PLAN_SCHEMA",
    "ADAPTER_GRAIN_KERNELS",
    "ADAPTER_WEIGHTS_SCHEMA",
    "GRAIN_ADAPTER_FLAG_AB_BF16",
    "GRAIN_ADAPTER_FLAG_SCALE_FROM_BUF",
    "GRAIN_ADAPTER_LIBRARY",
    "GRAIN_ADAPTER_THREADS_PER_TG",
    "GRAIN_KERNEL_PATCH_ACCUMULATE_LOKR",
    "GRAIN_KERNEL_PATCH_ACCUMULATE_LORA",
    "GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W4_GS64",
    "GRAIN_KERNEL_PATCH_BEGIN_AFFINE_W6_GS64",
    "GRAIN_KERNEL_PATCH_BEGIN_BF16",
    "GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W4_GS64",
    "GRAIN_KERNEL_PATCH_COMMIT_AFFINE_W6_GS64",
    "GRAIN_KERNEL_PATCH_COMMIT_BF16",
    "PATCH_PROTOCOL_PHASES",
    "AdapterBaseSpan",
    "AdapterCheckpointSummary",
    "AdapterCohortResult",
    "AdapterCorePlan",
    "AdapterDispatchSpec",
    "AdapterExportReport",
    "AdapterPatch",
    "AdapterPlanIssue",
    "AdapterProgramSpec",
    "AdapterTargetSpan",
    "AffineQuantizedWeight",
    "LokrPatch",
    "LoraPatch",
    "apply_adapter_cohort_f32",
    "bf16_bytes_to_f32",
    "bf16_roundtrip_f32",
    "bf16_u16_to_f32",
    "bind_adapter_to_base_spans",
    "build_adapter_prepared_artifacts",
    "compute_sqnr_db",
    "dequantize_affine_gs64",
    "export_adapter_core",
    "f32_to_bf16_bytes",
    "f32_to_bf16_u16",
    "load_adapter_patches",
    "load_base_manifest_spans",
    "normalize_adapter_target_key",
    "pack_adapter_begin_commit_params",
    "pack_adapter_lokr_accum_params",
    "pack_adapter_lora_accum_params",
    "parse_adapter_safetensors",
    "plan_adapter_core",
    "plan_adapter_patch_programs",
    "quantize_affine_gs64",
    "read_safetensors_f32",
    "read_safetensors_header_validated",
    "sha256_file",
    "write_safetensors_numpy",
]
