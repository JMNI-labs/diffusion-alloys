"""Lossless compact tensor codec policy encoding verified ``superalloy-lossless`` laws.

Verified codec assignments:
- BF16 weights / VAEs / text encoders: ``BF16-ExpPairHuff-v2``
- FP8 / MXFP8 weights: ``FP8-ExpPairHuff-4x``
- Block scales: ``UE8M0-4b`` / ``UE8M0-2b`` and ``E4M3-6b`` / ``E4M3-5b``
- ``E2M1`` 4-bit nibbles: explicit NO-GO -> ``RAW`` passthrough in every mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

CODEC_RAW: str = "RAW"
CODEC_BF16_EXP_PAIR_HUFF_V2: str = "BF16-ExpPairHuff-v2"
CODEC_FP8_EXP_PAIR_HUFF_4X: str = "FP8-ExpPairHuff-4x"
CODEC_UE8M0_4B: str = "UE8M0-4b"
CODEC_UE8M0_2B: str = "UE8M0-2b"
CODEC_E4M3_6B: str = "E4M3-6b"
CODEC_E4M3_5B: str = "E4M3-5b"

_E2M1_DTYPES: frozenset[str] = frozenset(
    {
        "e2m1",
        "fp4",
        "fp4_e2m1",
        "mxfp4_nibble",
        "nvfp4_nibble",
        "e2m1_nibble",
    }
)
_INT8_PAYLOAD_DTYPES: frozenset[str] = frozenset(
    {
        "int8",
        "i8",
        "w8a8",
        "w8a8_rot",
        "w8a8_g128",
    }
)
_NIBBLE_ROLES: frozenset[str] = frozenset(
    {
        "nibble",
        "nibbles",
        "e2m1_nibble",
        "quant_nibble",
        "fp4_nibble",
    }
)
_SCALE_ROLES: frozenset[str] = frozenset(
    {
        "scale",
        "scales",
        "block_scale",
        "block_scales",
        "weight_scale",
        "weight_scales",
    }
)
_BF16_DTYPES: frozenset[str] = frozenset({"bf16", "bfloat16"})
_FP8_WEIGHT_DTYPES: frozenset[str] = frozenset(
    {"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "mxfp8"}
)
_UE8M0_DTYPES: frozenset[str] = frozenset({"ue8m0", "e8m0", "mxfp_scale"})
_E4M3_SCALE_DTYPES: frozenset[str] = frozenset(
    {"e4m3", "e4m3_scale", "fp8_e4m3", "fp8_e4m3fn", "fp8_e4m3_scale", "nvfp4_scale"}
)


class CompactMode(StrEnum):
    """Lossless compact export policy tiers."""

    OFF = "off"
    SCALES = "scales"
    AUTO = "auto"
    MAX = "max"


@dataclass(frozen=True, slots=True)
class TensorCodecChoice:
    """Resolved lossless codec decision for a single tensor role and dtype."""

    role: str
    dtype: str
    mode: CompactMode
    codec: str
    compressed: bool
    reason: str

    def __post_init__(self) -> None:
        if not self.role or not self.dtype or not self.codec:
            raise ValueError("TensorCodecChoice role, dtype, and codec must be non-empty")
        if self.compressed and self.codec == CODEC_RAW:
            raise ValueError("TensorCodecChoice with codec='RAW' cannot set compressed=True")
        if not self.compressed and self.codec != CODEC_RAW:
            raise ValueError("TensorCodecChoice with non-RAW codec must set compressed=True")


def resolve_tensor_codec(
    role: str,
    dtype: str,
    mode: CompactMode | str,
) -> TensorCodecChoice:
    """Resolve the lossless compact codec for ``(role, dtype, mode)``.

    Enforces the verified ``superalloy-lossless`` policy:
    - ``E2M1`` 4-bit nibbles are unconditionally routed to ``RAW`` passthrough
      (NO-GO for entropy coding) even under ``CompactMode.MAX``.
    - ``CompactMode.OFF`` disables compression across all tensors.
    - ``CompactMode.SCALES`` compresses only ``UE8M0`` (``UE8M0-4b``) and
      ``E4M3`` block scales (``E4M3-6b``).
    - ``CompactMode.AUTO`` adds ``BF16-ExpPairHuff-v2`` for BF16 weights/VAEs
      and ``FP8-ExpPairHuff-4x`` for FP8/MXFP8 tensors alongside ``UE8M0-4b`` /
      ``E4M3-6b`` scales.
    - ``CompactMode.MAX`` uses highest-density scale packing (``UE8M0-2b`` /
      ``E4M3-5b``) plus ``BF16-ExpPairHuff-v2`` and ``FP8-ExpPairHuff-4x``.
    """
    if not isinstance(role, str) or not role.strip():
        raise ValueError(f"role must be a non-empty string, got {role!r}")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")

    if isinstance(mode, CompactMode):
        resolved_mode = mode
    elif isinstance(mode, str):
        try:
            resolved_mode = CompactMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"invalid compact mode {mode!r}: expected one of 'off', 'scales', 'auto', 'max' (strict lowercase)"
            ) from exc
    else:
        raise ValueError(
            f"invalid compact mode {mode!r}: expected CompactMode or strict lowercase str"
        )
    role_norm = role.strip().lower()
    dtype_norm = dtype.strip().lower()

    # Law 1: E2M1 4-bit nibbles are strictly NO-GO (high entropy, raw passthrough only).
    if dtype_norm in _E2M1_DTYPES or role_norm in _NIBBLE_ROLES:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_RAW,
            compressed=False,
            reason="E2M1 4-bit nibbles are NO-GO for lossless entropy coding; RAW passthrough required",
        )

    # Law 1b: Symmetric INT8 weight payloads (including rotated W8A8) are NO-GO for entropy coding.
    if dtype_norm in _INT8_PAYLOAD_DTYPES:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_RAW,
            compressed=False,
            reason="INT8 payloads are NO-GO for lossless entropy coding; RAW passthrough required",
        )

    # Law 2: CompactMode.OFF forces RAW passthrough everywhere.
    if resolved_mode is CompactMode.OFF:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_RAW,
            compressed=False,
            reason="compact mode is off",
        )

    # Law 3: Block scales (active in SCALES, AUTO, and MAX).
    is_scale = (
        role_norm in _SCALE_ROLES
        or dtype_norm in _UE8M0_DTYPES
        or dtype_norm in {"e4m3_scale", "fp8_e4m3_scale", "nvfp4_scale"}
    )
    if is_scale:
        if dtype_norm in _UE8M0_DTYPES:
            codec = CODEC_UE8M0_2B if resolved_mode is CompactMode.MAX else CODEC_UE8M0_4B
            return TensorCodecChoice(
                role=role_norm,
                dtype=dtype_norm,
                mode=resolved_mode,
                codec=codec,
                compressed=True,
                reason=f"UE8M0 block scale compression ({codec})",
            )
        if dtype_norm in _E4M3_SCALE_DTYPES:
            codec = CODEC_E4M3_5B if resolved_mode is CompactMode.MAX else CODEC_E4M3_6B
            return TensorCodecChoice(
                role=role_norm,
                dtype=dtype_norm,
                mode=resolved_mode,
                codec=codec,
                compressed=True,
                reason=f"E4M3 block scale compression ({codec})",
            )
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_RAW,
            compressed=False,
            reason=f"uncompressed scale dtype {dtype_norm!r}",
        )

    # Law 4: CompactMode.SCALES leaves all non-scale tensors RAW.
    if resolved_mode is CompactMode.SCALES:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_RAW,
            compressed=False,
            reason="compact mode 'scales' only compresses block scales",
        )

    # Law 5: AUTO and MAX compress BF16 and FP8/MXFP8 weights/VAEs/encoders.
    if dtype_norm in _BF16_DTYPES:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
            compressed=True,
            reason="BF16 exponent-pair Huffman lossless compression",
        )

    if dtype_norm in _FP8_WEIGHT_DTYPES:
        return TensorCodecChoice(
            role=role_norm,
            dtype=dtype_norm,
            mode=resolved_mode,
            codec=CODEC_FP8_EXP_PAIR_HUFF_4X,
            compressed=True,
            reason="FP8/MXFP8 exponent-pair 4x Huffman lossless compression",
        )

    return TensorCodecChoice(
        role=role_norm,
        dtype=dtype_norm,
        mode=resolved_mode,
        codec=CODEC_RAW,
        compressed=False,
        reason=f"no verified lossless compact codec for dtype {dtype_norm!r}",
    )
