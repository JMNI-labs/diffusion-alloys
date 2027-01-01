"""Offline Rectified-Flow / Flow-Matching schedule and FP64 step reference math."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

_ALLOWED_SCHEDULE_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {np.dtype(np.float32), np.dtype(np.float64)}
)


@dataclass(frozen=True, slots=True)
class FlowScheduleConfig:
    """Immutable schedule parameters for a device-resident flow-matching sigma table."""

    num_steps: int
    shift: float = 1.0
    terminal: float = 0.0
    sigma_max: float = 1.0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if isinstance(self.num_steps, bool) or not isinstance(self.num_steps, int) or self.num_steps < 1:
            raise ValueError(f"num_steps must be an integer >= 1, got {self.num_steps!r}")
        if not math.isfinite(self.shift) or self.shift <= 0.0:
            raise ValueError(f"shift must be finite and > 0.0, got {self.shift!r}")
        if not math.isfinite(self.sigma_max) or not (0.0 < self.sigma_max <= 1.0):
            raise ValueError(f"sigma_max must be in (0.0, 1.0], got {self.sigma_max!r}")
        if not math.isfinite(self.terminal) or not (0.0 <= self.terminal < self.sigma_max):
            raise ValueError(
                f"terminal must be in [0.0, sigma_max={self.sigma_max}), got {self.terminal!r}"
            )
        resolved_dtype = np.dtype(self.dtype)
        if resolved_dtype not in _ALLOWED_SCHEDULE_DTYPES:
            raise ValueError(
                f"dtype must be 'float32' or 'float64', got {self.dtype!r}"
            )

    def build_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Materialize ``(sigmas, dts)`` according to this schedule configuration."""
        return build_shifted_sigma_table(
            num_steps=self.num_steps,
            shift=self.shift,
            terminal=self.terminal,
            sigma_max=self.sigma_max,
            dtype=self.dtype,
        )


def build_shifted_sigma_table(
    num_steps: int,
    shift: float = 1.0,
    terminal: float = 0.0,
    *,
    sigma_max: float = 1.0,
    dtype: np.dtype[Any] | type[np.floating[Any]] | str = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build device-resident ``(sigmas, dts)`` tables for shifted flow matching.

    Computes the shifted time grid in FP64 using the standard flow-matching
    resolution shift ``sigma(t) = (shift * t) / (1 + (shift - 1) * t)`` over
    ``num_steps + 1`` endpoints from ``sigma_max`` to ``0.0``. When
    ``terminal > 0.0`` and ``num_steps > 1``, the active non-zero sigmas
    ``sigmas[:-1]`` are stretched so that the last active step lands exactly on
    ``terminal`` while keeping ``sigmas[0]`` and ``sigmas[-1] == 0.0`` fixed.

    Returns ``(sigmas, dts)`` where:
    - ``sigmas`` has shape ``(num_steps + 1,)``, strictly decreasing to ``0.0``.
    - ``dts = sigmas[1:] - sigmas[:-1]`` has shape ``(num_steps,)`` (negative
      deltas so ``x_{i+1} = x_i + dt_i * v_i`` integrates from noise to data).
    """
    resolved_dtype = np.dtype(dtype)
    if resolved_dtype not in _ALLOWED_SCHEDULE_DTYPES:
        raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

    cfg = FlowScheduleConfig(
        num_steps=num_steps,
        shift=shift,
        terminal=terminal,
        sigma_max=sigma_max,
        dtype=resolved_dtype.name,
    )

    t = np.linspace(cfg.sigma_max, 0.0, cfg.num_steps + 1, dtype=np.float64)
    sigmas = (cfg.shift * t) / (1.0 + (cfg.shift - 1.0) * t)

    if cfg.terminal > 0.0 and cfg.num_steps > 1:
        top = sigmas[0]
        span = top - sigmas[-2]
        if span <= 0.0:
            raise ValueError("Degenerate sigma schedule before terminal stretch")
        target_span = top - cfg.terminal
        sigmas[:-1] = top - (top - sigmas[:-1]) * (target_span / span)

    sigmas[-1] = 0.0
    dts = sigmas[1:] - sigmas[:-1]

    return (
        np.ascontiguousarray(sigmas, dtype=resolved_dtype),
        np.ascontiguousarray(dts, dtype=resolved_dtype),
    )


def euler_step_fp64(
    latent: np.ndarray,
    velocity: np.ndarray,
    dt: float | np.floating[Any],
) -> np.ndarray:
    """Reference FP64 first-order flow-matching Euler update ``x + dt * v``."""
    x = np.asarray(latent, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    if x.shape != v.shape:
        raise ValueError(
            f"latent shape {x.shape} does not match velocity shape {v.shape}"
        )
    dt_f64 = float(dt)
    if not math.isfinite(dt_f64):
        raise ValueError(f"dt must be finite, got {dt!r}")
    return x + np.float64(dt_f64) * v


def apply_cfg_fp64(
    v_cond: np.ndarray,
    v_uncond: np.ndarray,
    guidance_scale: float,
) -> np.ndarray:
    """Reference FP64 Classifier-Free Guidance: ``v_uncond + s * (v_cond - v_uncond)``."""
    vc = np.asarray(v_cond, dtype=np.float64)
    vu = np.asarray(v_uncond, dtype=np.float64)
    if vc.shape != vu.shape:
        raise ValueError(
            f"v_cond shape {vc.shape} does not match v_uncond shape {vu.shape}"
        )
    scale = float(guidance_scale)
    if not math.isfinite(scale):
        raise ValueError(f"guidance_scale must be finite, got {guidance_scale!r}")
    if scale == 1.0:
        return vc.copy()
    return vu + np.float64(scale) * (vc - vu)
