"""Exact stateless Philox-4x32-10 PRNG and FP64 Box-Muller normal reference.

Follows Salmon et al. (SC11, Random123) bit-for-bit in pure NumPy uint32/uint64
arithmetic so it serves as the exact FP64 reference for ``grain`` MSL Philox
noise-generation kernels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

PHILOX_M4x32_0: int = 0xD2511F53
PHILOX_M4x32_1: int = 0xCD9E8D57
PHILOX_W32_0: int = 0x9E3779B9
PHILOX_W32_1: int = 0xBB67AE85
PHILOX_ROUNDS: int = 10

_MASK32: np.uint64 = np.uint64(0xFFFFFFFF)
_U64_LIMIT: int = 1 << 64
_INV_2_32: float = 1.0 / 4294967296.0


def _validate_u64(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < _U64_LIMIT):
        raise ValueError(f"{name} must be an unsigned 64-bit integer, got {value!r}")
    return value


def _normalize_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        dims = (shape,)
    elif isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        dims = tuple(shape)
    else:
        raise ValueError(f"shape must be an int or sequence of ints, got {shape!r}")

    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"All shape dimensions must be non-negative ints, got {dims!r}")
    return dims


def philox4x32_10(counters: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Evaluate exact stateless 10-round ``Philox-4x32-10`` over uint32 blocks.

    Parameters
    ----------
    counters:
        Array of shape ``(..., 4)`` interpretable as ``uint32``.
    keys:
        Array of shape ``(..., 2)`` interpretable as ``uint32``, broadcastable
        to ``counters.shape[:-1] + (2,)``.

    Returns
    -------
    np.ndarray
        ``uint32`` array of shape ``broadcast_batch_shape + (4,)``.
    """
    c_arr = np.asarray(counters, dtype=np.uint32)
    k_arr = np.asarray(keys, dtype=np.uint32)
    if c_arr.ndim < 1 or c_arr.shape[-1] != 4:
        raise ValueError(f"counters must have trailing dimension 4, got shape {c_arr.shape}")
    if k_arr.ndim < 1 or k_arr.shape[-1] != 2:
        raise ValueError(f"keys must have trailing dimension 2, got shape {k_arr.shape}")

    batch_shape = np.broadcast_shapes(c_arr.shape[:-1], k_arr.shape[:-1])
    c_bc = np.broadcast_to(c_arr, batch_shape + (4,))
    k_bc = np.broadcast_to(k_arr, batch_shape + (2,))

    # Use uint64 intermediates with explicit 32-bit masking to avoid uint32
    # overflow warnings under `pytest -W error`.
    c0 = c_bc[..., 0].astype(np.uint64, copy=True)
    c1 = c_bc[..., 1].astype(np.uint64, copy=True)
    c2 = c_bc[..., 2].astype(np.uint64, copy=True)
    c3 = c_bc[..., 3].astype(np.uint64, copy=True)
    k0 = k_bc[..., 0].astype(np.uint64, copy=True)
    k1 = k_bc[..., 1].astype(np.uint64, copy=True)

    m0 = np.uint64(PHILOX_M4x32_0)
    m1 = np.uint64(PHILOX_M4x32_1)
    w0 = np.uint64(PHILOX_W32_0)
    w1 = np.uint64(PHILOX_W32_1)

    for round_idx in range(PHILOX_ROUNDS):
        prod0 = m0 * c0
        prod1 = m1 * c2
        hi0 = prod0 >> np.uint64(32)
        lo0 = prod0 & _MASK32
        hi1 = prod1 >> np.uint64(32)
        lo1 = prod1 & _MASK32

        new_c0 = (hi1 ^ c1 ^ k0) & _MASK32
        new_c1 = lo1
        new_c2 = (hi0 ^ c3 ^ k1) & _MASK32
        new_c3 = lo0
        c0, c1, c2, c3 = new_c0, new_c1, new_c2, new_c3

        if round_idx + 1 < PHILOX_ROUNDS:
            k0 = (k0 + w0) & _MASK32
            k1 = (k1 + w1) & _MASK32

    out = np.empty(batch_shape + (4,), dtype=np.uint32)
    out[..., 0] = c0.astype(np.uint32)
    out[..., 1] = c1.astype(np.uint32)
    out[..., 2] = c2.astype(np.uint32)
    out[..., 3] = c3.astype(np.uint32)
    return out


def philox_randn_fp64(
    shape: int | Sequence[int],
    seed: int,
    offset: int = 0,
) -> np.ndarray:
    """Generate deterministic, lane-independent standard normal FP64 samples.

    Uses ``Philox-4x32-10`` blocks indexed by ``offset + block_index`` (each
    block generates 4 elements via two independent Box-Muller pairs). Shifting
    ``offset`` by ``k`` blocks produces bit-identical values to slicing a
    larger draw starting at element ``4 * k``.
    """
    dims = _normalize_shape(shape)
    seed_u64 = _validate_u64("seed", seed)
    offset_u64 = _validate_u64("offset", offset)

    total = math.prod(dims)
    if total == 0:
        return np.empty(dims, dtype=np.float64)

    num_blocks = (total + 3) // 4
    if offset_u64 + num_blocks > _U64_LIMIT:
        raise ValueError(
            f"offset ({offset_u64}) + num_blocks ({num_blocks}) exceeds uint64 range"
        )

    block_ids = np.uint64(offset_u64) + np.arange(num_blocks, dtype=np.uint64)
    counters = np.zeros((num_blocks, 4), dtype=np.uint32)
    counters[:, 0] = (block_ids & _MASK32).astype(np.uint32)
    counters[:, 1] = (block_ids >> np.uint64(32)).astype(np.uint32)

    keys = np.array(
        [[seed_u64 & 0xFFFFFFFF, (seed_u64 >> 32) & 0xFFFFFFFF]],
        dtype=np.uint32,
    )
    words = philox4x32_10(counters, keys)

    # Map each uint32 word into the open interval (0, 1) symmetrically so
    # log(u) is always finite and never diverges at 0.
    u = (words.astype(np.float64) + 0.5) * _INV_2_32

    r0 = np.sqrt(-2.0 * np.log(u[:, 0]))
    theta0 = (2.0 * math.pi) * u[:, 1]
    r1 = np.sqrt(-2.0 * np.log(u[:, 2]))
    theta1 = (2.0 * math.pi) * u[:, 3]

    normals = np.empty((num_blocks, 4), dtype=np.float64)
    normals[:, 0] = r0 * np.cos(theta0)
    normals[:, 1] = r0 * np.sin(theta0)
    normals[:, 2] = r1 * np.cos(theta1)
    normals[:, 3] = r1 * np.sin(theta1)

    return np.ascontiguousarray(normals.reshape(-1)[:total].reshape(dims))
