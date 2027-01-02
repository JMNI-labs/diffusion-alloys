"""Pure-NumPy safetensors reader & BF16 conversion utilities (zero ``torch`` dependency).

Supports single-file ``.safetensors`` and HuggingFace sharded
``model.safetensors.index.json`` checkpoint directories with strict header
bounds checking so ``diffusion-alloys`` stays 100% free of ``torch``,
``diffusers``, ``transformers``, and ``alloys``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SAFETENSORS_MAX_HEADER_BYTES: int = 100 * 1024 * 1024  # 100 MiB hard ceiling
_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024

_DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

_NUMPY_DIRECT_DTYPES: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}

_NUMPY_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
    dt: tag for tag, dt in _NUMPY_DIRECT_DTYPES.items()
}


def bf16_bytes_to_f32(raw: bytes | memoryview, shape: tuple[int, ...]) -> NDArray[np.float32]:
    """Decode raw little-endian ``BF16`` bytes into an exact ``float32`` NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def bf16_u16_to_f32(u16: NDArray[np.uint16]) -> NDArray[np.float32]:
    """Decode raw little-endian BF16 ``uint16`` values to exact ``float32``."""
    arr = np.ascontiguousarray(u16, dtype="<u2")
    return bf16_bytes_to_f32(arr.tobytes(), arr.shape)


def f32_to_bf16_u16(arr: NDArray[np.floating]) -> NDArray[np.uint16]:
    """Convert a floating-point NumPy array to IEEE round-to-nearest-even ``BF16`` ``uint16``."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even: preserve NaNs, add rounding bias for normal/inf values.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def f32_to_bf16_bytes(arr: NDArray[np.floating]) -> bytes:
    """Convert a floating-point NumPy array directly to little-endian ``BF16`` bytes."""
    return f32_to_bf16_u16(arr).astype("<u2", copy=False).tobytes()


def bf16_roundtrip_f32(arr: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Round a floating-point array to BF16 precision and return as ``float32``."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def sha256_file(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a file in 4 MiB chunks."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class SafetensorEntry:
    """Metadata for one tensor inside a ``.safetensors`` file."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start


class SafetensorsReader:
    """Bounds-checked pure-Python/NumPy reader for a single ``.safetensors`` file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Safetensors file not found: {self.path}")
        file_size = self.path.stat().st_size
        if file_size < 8:
            raise ValueError(f"Truncated safetensors file ({file_size} bytes): {self.path}")

        with self.path.open("rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            if header_len == 0 or header_len > SAFETENSORS_MAX_HEADER_BYTES:
                raise ValueError(
                    f"Safetensors header length {header_len} out of bounds "
                    f"(1..{SAFETENSORS_MAX_HEADER_BYTES}) in {self.path}"
                )
            if 8 + header_len > file_size:
                raise ValueError(
                    f"Safetensors header ({8 + header_len} bytes) exceeds file size "
                    f"({file_size} bytes) in {self.path}"
                )
            raw_header = f.read(header_len)

        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors JSON header in {self.path}")

        self._data_offset: int = 8 + header_len
        self._payload_size: int = file_size - self._data_offset
        self.metadata: dict[str, str] = {}
        self._entries: dict[str, SafetensorEntry] = {}

        for key, value in header.items():
            if key == "__metadata__":
                if isinstance(value, dict):
                    self.metadata = {str(k): str(v) for k, v in value.items()}
                continue
            if not isinstance(value, dict):
                raise ValueError(f"Malformed tensor header entry {key!r} in {self.path}")
            dtype = str(value["dtype"])
            if dtype not in _DTYPE_ITEMSIZE:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
            shape = tuple(int(d) for d in value["shape"])
            offsets = value["data_offsets"]
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"Invalid data_offsets for {key!r} in {self.path}")
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end < start or end > self._payload_size:
                raise ValueError(
                    f"Tensor {key!r} offsets [{start}, {end}) exceed payload size "
                    f"{self._payload_size} in {self.path}"
                )
            numel = 1
            for d in shape:
                if d < 0:
                    raise ValueError(f"Negative dimension in tensor {key!r}: {shape}")
                numel *= d
            expected_bytes = numel * _DTYPE_ITEMSIZE[dtype]
            if (end - start) != expected_bytes:
                raise ValueError(
                    f"Tensor {key!r} byte length {end - start} != expected {expected_bytes} "
                    f"for shape {shape} dtype {dtype}"
                )
            self._entries[key] = SafetensorEntry(
                name=key,
                dtype=dtype,
                shape=shape,
                data_start=start,
                data_end=end,
            )

    @property
    def data_offset(self) -> int:
        """Byte offset in the file where tensor payload data begins (``8 + header_len``)."""
        return self._data_offset

    def keys(self) -> tuple[str, ...]:
        return tuple(self._entries.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def entry(self, name: str) -> SafetensorEntry:
        try:
            return self._entries[name]
        except KeyError as exc:
            raise KeyError(f"Tensor {name!r} not found in {self.path}") from exc

    def read_raw(self, name: str) -> bytes:
        ent = self.entry(name)
        with self.path.open("rb") as f:
            f.seek(self._data_offset + ent.data_start)
            data = f.read(ent.nbytes)
        if len(data) != ent.nbytes:
            raise IOError(f"Short read for tensor {name!r} in {self.path}")
        return data

    def read_f32(self, name: str) -> NDArray[np.float32]:
        ent = self.entry(name)
        raw = self.read_raw(name)
        if ent.dtype == "BF16":
            return bf16_bytes_to_f32(raw, ent.shape)
        if ent.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(ent.shape).copy()
        if ent.dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(ent.shape).astype(np.float32)
        if ent.dtype == "F64":
            return np.frombuffer(raw, dtype="<f8").reshape(ent.shape).astype(np.float32)
        raise ValueError(f"Cannot decode non-floating tensor {name!r} ({ent.dtype}) as float32")

    def read_array(self, name: str) -> NDArray[Any]:
        ent = self.entry(name)
        raw = self.read_raw(name)
        if ent.dtype == "BF16":
            return bf16_bytes_to_f32(raw, ent.shape)
        dt = _NUMPY_DIRECT_DTYPES.get(ent.dtype)
        if dt is None:
            raise ValueError(f"Unsupported direct NumPy read dtype {ent.dtype!r} for {name!r}")
        return np.frombuffer(raw, dtype=dt).reshape(ent.shape).copy()


class CheckpointTensorStore:
    """Unified pure-NumPy tensor loader across single-file or sharded HF safetensors dirs."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.directory}")

        self._readers: dict[Path, SafetensorsReader] = {}
        self._weight_map: dict[str, Path] = {}

        root_resolved = self.directory.resolve()
        index_candidates = sorted(self.directory.glob("*.safetensors.index.json"))
        if index_candidates:
            index_data = json.loads(index_candidates[0].read_text(encoding="utf-8"))
            wmap = index_data.get("weight_map", {})
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"Empty or malformed weight_map in {index_candidates[0]}")
            for tensor_name, shard_rel in wmap.items():
                shard_path = (root_resolved / str(shard_rel)).resolve()
                if not shard_path.is_relative_to(root_resolved):
                    raise ValueError(
                        f"Shard path {shard_rel!r} for tensor {tensor_name!r} "
                        f"escapes checkpoint root {root_resolved}"
                    )
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing shard {shard_path} for tensor {tensor_name!r}")
                self._weight_map[str(tensor_name)] = shard_path
        else:
            shards = sorted(self.directory.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {self.directory}")
            for shard_path in shards:
                reader = self._get_reader(shard_path)
                for key in reader.keys():
                    self._weight_map[key] = shard_path

    def _get_reader(self, shard_path: Path) -> SafetensorsReader:
        reader = self._readers.get(shard_path)
        if reader is None:
            reader = SafetensorsReader(shard_path)
            self._readers[shard_path] = reader
        return reader

    def keys(self) -> tuple[str, ...]:
        return tuple(self._weight_map.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._weight_map

    def entry(self, name: str) -> SafetensorEntry:
        shard_path = self._weight_map[name]
        return self._get_reader(shard_path).entry(name)

    def read_raw(self, name: str) -> bytes:
        shard_path = self._weight_map[name]
        return self._get_reader(shard_path).read_raw(name)

    def read_f32(self, name: str) -> NDArray[np.float32]:
        shard_path = self._weight_map[name]
        return self._get_reader(shard_path).read_f32(name)


def write_simple_safetensors(
    path: str | Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a standard gap-free ``.safetensors`` file (used for tests & local packing)."""
    out = Path(path)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        start = cursor
        end = cursor + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, end],
        }
        chunks.append(raw)
        cursor = end
    raw_header = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        for c in chunks:
            f.write(c)
    return out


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
            le_dtype = np.dtype(arr.dtype).newbyteorder("<")
            if le_dtype not in _NUMPY_TO_SAFETENSORS_DTYPE:
                raise ValueError(f"Unsupported NumPy dtype {arr.dtype} for tensor {key!r}")
            target_tag = _NUMPY_TO_SAFETENSORS_DTYPE[le_dtype]
        else:
            target_tag = target_tag.upper()

        if target_tag == "BF16":
            raw_bytes = f32_to_bf16_bytes(arr.astype(np.float32, copy=False))
        else:
            np_dtype = _NUMPY_DIRECT_DTYPES.get(target_tag)
            if np_dtype is None:
                raise ValueError(
                    f"Unsupported safetensors write dtype {target_tag!r} for tensor {key!r}"
                )
            raw_bytes = np.ascontiguousarray(arr, dtype=np_dtype).tobytes()

        packed[key] = (target_tag, tuple(int(d) for d in arr.shape), raw_bytes)

    meta_dict = {str(k): str(v) for k, v in sorted(metadata.items())} if metadata else None
    out = write_simple_safetensors(path, packed, metadata=meta_dict)
    return out.stat().st_size


__all__ = [
    "CheckpointTensorStore",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "SafetensorEntry",
    "SafetensorsReader",
    "bf16_bytes_to_f32",
    "bf16_roundtrip_f32",
    "bf16_u16_to_f32",
    "f32_to_bf16_bytes",
    "f32_to_bf16_u16",
    "sha256_file",
    "write_safetensors_numpy",
    "write_simple_safetensors",
]
