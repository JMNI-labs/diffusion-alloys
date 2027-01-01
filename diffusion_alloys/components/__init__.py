"""Pure NumPy/Python offline diffusion components for ``diffusion-alloys``."""

from __future__ import annotations

from diffusion_alloys.components.compact import (
    CODEC_BF16_EXP_PAIR_HUFF_V2,
    CODEC_E4M3_5B,
    CODEC_E4M3_6B,
    CODEC_FP8_EXP_PAIR_HUFF_4X,
    CODEC_RAW,
    CODEC_UE8M0_2B,
    CODEC_UE8M0_4B,
    CompactMode,
    TensorCodecChoice,
    resolve_tensor_codec,
)
from diffusion_alloys.components.flow_matching import (
    FlowScheduleConfig,
    apply_cfg_fp64,
    build_shifted_sigma_table,
    euler_step_fp64,
)
from diffusion_alloys.components.philox import (
    PHILOX_M4x32_0,
    PHILOX_M4x32_1,
    PHILOX_ROUNDS,
    PHILOX_W32_0,
    PHILOX_W32_1,
    philox4x32_10,
    philox_randn_fp64,
)
from diffusion_alloys.components.resolutions import (
    Resolution,
    group_shared_denoise_buckets,
    latent_token_count,
    parse_resolution,
    snap_resolution,
)
from diffusion_alloys.components.state import (
    STATE_ROW_ALIGN_BYTES,
    DiffusionStateLayout,
    PlacedStateRegion,
    StateRegionSpec,
    align_up,
    build_diffusion_state_layout,
)

__all__ = [
    "CODEC_BF16_EXP_PAIR_HUFF_V2",
    "CODEC_E4M3_5B",
    "CODEC_E4M3_6B",
    "CODEC_FP8_EXP_PAIR_HUFF_4X",
    "CODEC_RAW",
    "CODEC_UE8M0_2B",
    "CODEC_UE8M0_4B",
    "CompactMode",
    "DiffusionStateLayout",
    "FlowScheduleConfig",
    "PHILOX_M4x32_0",
    "PHILOX_M4x32_1",
    "PHILOX_ROUNDS",
    "PHILOX_W32_0",
    "PHILOX_W32_1",
    "PlacedStateRegion",
    "Resolution",
    "STATE_ROW_ALIGN_BYTES",
    "StateRegionSpec",
    "TensorCodecChoice",
    "align_up",
    "apply_cfg_fp64",
    "build_diffusion_state_layout",
    "build_shifted_sigma_table",
    "euler_step_fp64",
    "group_shared_denoise_buckets",
    "latent_token_count",
    "parse_resolution",
    "philox4x32_10",
    "philox_randn_fp64",
    "resolve_tensor_codec",
    "snap_resolution",
]
