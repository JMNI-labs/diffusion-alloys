"""Sand.ai MAGI-2 (482B / 27B-active) official diffusion recipe package."""

from diffusion_alloys.recipes.magi2.exporter import (
    ExportedSlabRecord,
    Magi2AdapterBundleRecord,
    Magi2ExportReport,
    SafetensorsShardSummary,
    export_magi2_diffusion_core,
    read_safetensors_header,
)
from diffusion_alloys.recipes.magi2.geometry import (
    M5_ULTRA_NVME_4T_GBPS,
    M5_ULTRA_WORKING_SET_BYTES,
    MAGI2_AUDIO_VAE_SPEC,
    MAGI2_GEOMETRY,
    MAGI2_VIDEO_VAE_SPEC,
    Magi2AudioVaeSpec,
    Magi2Geometry,
    Magi2SlabEntry,
    Magi2TieredSlabPlan,
    Magi2VideoVaeSpec,
    build_magi2_state_layout,
    plan_magi2_tiered_slabs,
)
from diffusion_alloys.recipes.magi2.planner import (
    M5_ULTRA_256GB_HARDWARE_PROFILE,
    MAGI2_AUDIO_VAE_KERNELS,
    MAGI2_GRAIN_KERNEL_DISPATCH,
    MAGI2_SAGE2_PIPELINE_KERNELS,
    MAGI2_VIDEO_VAE_KERNELS,
    build_prepared_artifacts,
)

__all__ = [
    "ExportedSlabRecord",
    "M5_ULTRA_256GB_HARDWARE_PROFILE",
    "M5_ULTRA_NVME_4T_GBPS",
    "M5_ULTRA_WORKING_SET_BYTES",
    "MAGI2_AUDIO_VAE_KERNELS",
    "MAGI2_AUDIO_VAE_SPEC",
    "MAGI2_GEOMETRY",
    "MAGI2_GRAIN_KERNEL_DISPATCH",
    "MAGI2_SAGE2_PIPELINE_KERNELS",
    "MAGI2_VIDEO_VAE_KERNELS",
    "MAGI2_VIDEO_VAE_SPEC",
    "Magi2AdapterBundleRecord",
    "Magi2AudioVaeSpec",
    "Magi2ExportReport",
    "Magi2Geometry",
    "Magi2SlabEntry",
    "Magi2TieredSlabPlan",
    "Magi2VideoVaeSpec",
    "SafetensorsShardSummary",
    "build_magi2_state_layout",
    "build_prepared_artifacts",
    "export_magi2_diffusion_core",
    "plan_magi2_tiered_slabs",
    "read_safetensors_header",
]
