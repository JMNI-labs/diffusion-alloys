"""Offline 16 KiB-aligned tiered-slab exporter for Sand.ai MAGI-2.

Packages an on-disk MAGI-2 checkpoint directory (``layer_00..39.safetensors`` +
``adapters.safetensors``) into a verified ``superalloy`` diffusion core bundle:
- ``serving_contract.pb``: Contract-v4 ``ServingContract`` protobuf with
  orthogonal 16 KiB-aligned ``TieredSlabDesc`` entries and real SHA-256 digests,
- ``slabs/layer_XX.safetensors`` & ``adapters.safetensors``: 16 KiB-aligned
  external slab files (symlinked when already page-aligned and allowed, or
  zero-padded to a 16 KiB boundary otherwise),
- ``manifest.json``: OpSec-clean public bundle manifest containing only model
  identity, arm metadata, pinned ``adapters_shard`` and per-layer slab digests,
  and public VAE architecture geometry (zero internal kernel names, tile sizes,
  or hardware roofline numbers).

Strictly offline-isolated: zero imports of ``torch``, ``diffusers``,
``transformers``, ``mlx``, or ``alloys``, and zero environment-variable toggles.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from diffusion_alloys.components.safetensors_io import SafetensorsReader
from diffusion_alloys.components.state import align_up
from diffusion_alloys.recipes._types import INGOT_PAGE_ALIGN_BYTES
from diffusion_alloys.recipes.magi2.geometry import (
    MAGI2_AUDIO_VAE_SPEC,
    MAGI2_GEOMETRY,
    MAGI2_VIDEO_VAE_SPEC,
    M5_ULTRA_WORKING_SET_BYTES,
    Magi2Geometry,
)
from diffusion_alloys.recipes.magi2.planner import build_prepared_artifacts

_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB streaming SHA-256 buffer


@dataclass(frozen=True, slots=True)
class SafetensorsShardSummary:
    """Lightweight header summary read without loading tensor payloads."""

    path: Path
    file_bytes: int
    aligned_bytes: int
    tensor_count: int


@dataclass(frozen=True, slots=True)
class Magi2AdapterBundleRecord:
    """Exported 16 KiB-aligned pinned ``adapters.safetensors`` bundle shard record."""

    slab_id: int
    allocation_name: str
    relative_path: str
    source_bytes: int
    byte_length: int
    tensor_count: int
    sha256_hex: str
    pin_resident: bool
    symlinked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "allocation_name": self.allocation_name,
            "relative_path": self.relative_path,
            "source_bytes": self.source_bytes,
            "byte_length": self.byte_length,
            "tensor_count": self.tensor_count,
            "sha256_hex": self.sha256_hex,
            "pin_resident": self.pin_resident,
            "symlinked": self.symlinked,
        }


@dataclass(frozen=True, slots=True)
class ExportedSlabRecord:
    """Single exported 16 KiB-aligned per-layer slab written into a diffusion core."""

    slab_id: int
    layer_index: int
    name: str
    relative_path: str
    source_bytes: int
    aligned_bytes: int
    sha256_hex: str
    pin_resident: bool
    tensor_count: int
    symlinked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "layer_index": self.layer_index,
            "name": self.name,
            "relative_path": self.relative_path,
            "source_bytes": self.source_bytes,
            "aligned_bytes": self.aligned_bytes,
            "sha256_hex": self.sha256_hex,
            "pin_resident": self.pin_resident,
            "tensor_count": self.tensor_count,
            "symlinked": self.symlinked,
        }


@dataclass(frozen=True, slots=True)
class Magi2ExportReport:
    """OpSec-clean public summary returned by :func:`export_magi2_diffusion_core`."""

    model_id: str
    recipe_name: str
    arm_name: str
    ckpt_dir: Path
    out_dir: Path
    contract_pb_path: Path
    manifest_json_path: Path
    slabs: tuple[ExportedSlabRecord, ...]
    total_aligned_bytes: int
    resident_slab_count: int
    streamed_slab_count: int
    adapters_shard: Magi2AdapterBundleRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "recipe_name": self.recipe_name,
            "arm_name": self.arm_name,
            "ckpt_dir": str(self.ckpt_dir),
            "out_dir": str(self.out_dir),
            "contract_pb_path": str(self.contract_pb_path),
            "manifest_json_path": str(self.manifest_json_path),
            "total_aligned_bytes": self.total_aligned_bytes,
            "resident_slab_count": self.resident_slab_count,
            "streamed_slab_count": self.streamed_slab_count,
            "video_vae_spec": MAGI2_VIDEO_VAE_SPEC.to_dict(),
            "audio_vae_spec": MAGI2_AUDIO_VAE_SPEC.to_dict(),
            "adapters_shard": (
                self.adapters_shard.to_dict() if self.adapters_shard is not None else None
            ),
            "slabs": [s.to_dict() for s in self.slabs],
        }


def _sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of ``path`` in 4 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: str | Path) -> SafetensorsShardSummary:
    """Read and validate a ``.safetensors`` file header and data_offsets bounds."""
    reader = SafetensorsReader(path)
    file_bytes = reader.path.stat().st_size
    return SafetensorsShardSummary(
        path=reader.path,
        file_bytes=file_bytes,
        aligned_bytes=align_up(file_bytes, INGOT_PAGE_ALIGN_BYTES),
        tensor_count=len(reader.keys()),
    )


def _stage_aligned_slab(
    src: Path,
    dst: Path,
    *,
    allow_symlink: bool,
    compute_sha256: bool,
) -> tuple[int, int, str, bool]:
    """Ensure ``dst`` is a 16 KiB-aligned slab file and return ``(src_b, aligned_b, sha256, symlinked)``."""
    src_bytes = src.stat().st_size
    aligned_bytes = align_up(src_bytes, INGOT_PAGE_ALIGN_BYTES)
    pad_bytes = aligned_bytes - src_bytes
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if pad_bytes == 0 and allow_symlink:
        os.symlink(src.resolve(), dst)
        sha_hex = _sha256_file(dst) if compute_sha256 else ""
        return src_bytes, aligned_bytes, sha_hex, True

    h = hashlib.sha256() if compute_sha256 else None
    with src.open("rb") as fin, dst.open("wb") as fout:
        while True:
            chunk = fin.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            fout.write(chunk)
            if h is not None:
                h.update(chunk)
        if pad_bytes > 0:
            zeros = b"\x00" * pad_bytes
            fout.write(zeros)
            if h is not None:
                h.update(zeros)
    sha_hex = h.hexdigest() if h is not None else ""
    return src_bytes, aligned_bytes, sha_hex, False


def export_magi2_diffusion_core(
    *,
    ckpt_dir: str | Path,
    out_dir: str | Path,
    arm_name: str = "w6a16_sage2",
    working_set_bytes: int = M5_ULTRA_WORKING_SET_BYTES,
    allow_symlink: bool = True,
    compute_sha256: bool = True,
    geometry: Magi2Geometry = MAGI2_GEOMETRY,
) -> Magi2ExportReport:
    """Export a validated 16 KiB-aligned MAGI-2 diffusion core bundle for ``superalloy``.

    Reads headers of all 40 ``layer_00..39.safetensors`` shards plus
    ``adapters.safetensors`` in ``ckpt_dir``, stages 16 KiB-aligned external
    slabs under ``out_dir/slabs/`` and ``out_dir/adapters.safetensors`` with
    optional streaming SHA-256 digests, updates every ``TieredSlabDesc`` in the
    Contract-v4 ``ServingContractSpec``, and writes ``serving_contract.pb`` +
    OpSec-clean ``manifest.json``.
    """
    from smelt.preparation import TieredSlabDesc, encode_serving_contract_pb

    from diffusion_alloys.recipes import MAGI2_RECIPE

    ckpt_path = Path(ckpt_dir).resolve()
    out_path = Path(out_dir).resolve()
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    # Validate all 40 layer shards and adapters.safetensors before touching out_dir.
    summaries: dict[int, SafetensorsShardSummary] = {}
    for layer_idx in range(geometry.num_layers):
        shard_path = ckpt_path / f"layer_{layer_idx:02d}.safetensors"
        summaries[layer_idx] = read_safetensors_header(shard_path)
    adapters_summary = read_safetensors_header(ckpt_path / "adapters.safetensors")

    out_path.mkdir(parents=True, exist_ok=True)
    slabs_dir = out_path / "slabs"
    slabs_dir.mkdir(parents=True, exist_ok=True)

    artifacts = build_prepared_artifacts(
        arm_name=arm_name,
        working_set_bytes=working_set_bytes,
        checkpoint_path=ckpt_path,
        geometry=geometry,
    )

    exported_records: list[ExportedSlabRecord] = []
    updated_slab_descs: list[TieredSlabDesc] = []
    adapters_record: Magi2AdapterBundleRecord | None = None
    total_aligned_bytes = 0

    for desc in artifacts.contract.tiered_slabs:
        if desc.name == "weights.adapters":
            rel_path = "adapters.safetensors"
            dst_path = out_path / rel_path
            src_b, aligned_b, sha_hex, symlinked = _stage_aligned_slab(
                adapters_summary.path,
                dst_path,
                allow_symlink=allow_symlink,
                compute_sha256=compute_sha256,
            )
            total_aligned_bytes += aligned_b
            new_desc = TieredSlabDesc(
                id=desc.id,
                name=desc.name,
                layer_index=desc.layer_index,
                byte_length=aligned_b,
                shard_filename=rel_path,
                data_offset=0,
                shard_sha256=sha_hex,
                pin_resident=True,
            )
            new_desc.validate()
            updated_slab_descs.append(new_desc)
            adapters_record = Magi2AdapterBundleRecord(
                slab_id=desc.id,
                allocation_name=desc.name,
                relative_path=rel_path,
                source_bytes=src_b,
                byte_length=aligned_b,
                tensor_count=adapters_summary.tensor_count,
                sha256_hex=sha_hex,
                pin_resident=True,
                symlinked=symlinked,
            )
            continue

        layer_idx = desc.layer_index
        summary = summaries[layer_idx]
        rel_path = f"slabs/layer_{layer_idx:02d}.safetensors"
        dst_path = out_path / rel_path
        src_b, aligned_b, sha_hex, symlinked = _stage_aligned_slab(
            summary.path,
            dst_path,
            allow_symlink=allow_symlink,
            compute_sha256=compute_sha256,
        )
        total_aligned_bytes += aligned_b
        new_desc = TieredSlabDesc(
            id=desc.id,
            name=desc.name,
            layer_index=layer_idx,
            byte_length=aligned_b,
            shard_filename=rel_path,
            data_offset=0,
            shard_sha256=sha_hex,
            pin_resident=desc.pin_resident,
        )
        new_desc.validate()
        updated_slab_descs.append(new_desc)
        exported_records.append(
            ExportedSlabRecord(
                slab_id=desc.id,
                layer_index=layer_idx,
                name=desc.name,
                relative_path=rel_path,
                source_bytes=src_b,
                aligned_bytes=aligned_b,
                sha256_hex=sha_hex,
                pin_resident=desc.pin_resident,
                tensor_count=summary.tensor_count,
                symlinked=symlinked,
            )
        )

    if adapters_record is None:
        raise RuntimeError("Prepared MAGI-2 contract is missing pinned weights.adapters slab")

    final_contract = replace(artifacts.contract, tiered_slabs=tuple(updated_slab_descs))
    final_contract.validate(artifacts.storage)

    contract_pb = encode_serving_contract_pb(final_contract)
    contract_pb_path = out_path / "serving_contract.pb"
    contract_pb_path.write_bytes(contract_pb)

    resident_count = sum(1 for r in exported_records if r.pin_resident)
    streamed_count = len(exported_records) - resident_count

    report = Magi2ExportReport(
        model_id=MAGI2_RECIPE.canonical_model_id,
        recipe_name=MAGI2_RECIPE.name,
        arm_name=arm_name,
        ckpt_dir=ckpt_path,
        out_dir=out_path,
        contract_pb_path=contract_pb_path,
        manifest_json_path=out_path / "manifest.json",
        slabs=tuple(exported_records),
        total_aligned_bytes=total_aligned_bytes,
        resident_slab_count=resident_count,
        streamed_slab_count=streamed_count,
        adapters_shard=adapters_record,
    )
    manifest_payload: dict[str, Any] = report.to_dict()
    manifest_payload["working_set_bytes"] = working_set_bytes
    manifest_payload["serving_contract_pb_bytes"] = len(contract_pb)
    report.manifest_json_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
