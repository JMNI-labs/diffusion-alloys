"""Explicit official diffusion recipe registry for ``diffusion-alloys``.

Zero plugin discovery and zero heavy runtime imports: every roadmap recipe is
registered explicitly in ``DIFFUSION_RECIPES`` as pure immutable metadata.
"""

from __future__ import annotations

from diffusion_alloys.components.compact import (
    CODEC_BF16_EXP_PAIR_HUFF_V2,
    CODEC_E4M3_5B,
    CODEC_FP8_EXP_PAIR_HUFF_4X,
    CODEC_RAW,
    CODEC_UE8M0_2B,
    CODEC_UE8M0_4B,
    CompactMode,
)
from diffusion_alloys.recipes._types import (
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    CompactProfile,
    DiffusionModality,
    DiffusionQuantArm,
    DiffusionRecipeDeclaration,
    DiffusionRecipeStatus,
    IterationBoundsSpec,
    ResolutionBucket,
)

_STANDARD_IMAGE_BUCKETS: tuple[ResolutionBucket, ...] = (
    ResolutionBucket(1024, 1024, label="1:1"),
    ResolutionBucket(1280, 768, label="5:3-landscape"),
    ResolutionBucket(768, 1280, label="3:5-portrait"),
    ResolutionBucket(1344, 768, label="7:4-landscape"),
    ResolutionBucket(768, 1344, label="4:7-portrait"),
    ResolutionBucket(512, 512, label="1:1-preview"),
)

_AUDIO_VIDEO_BUCKETS: tuple[ResolutionBucket, ...] = (
    ResolutionBucket(
        width=1280,
        height=720,
        frames=81,
        fps=24.0,
        audio_sample_rate=44_100,
        label="720p-landscape-81f",
    ),
    ResolutionBucket(
        width=720,
        height=1280,
        frames=81,
        fps=24.0,
        audio_sample_rate=44_100,
        label="720p-portrait-81f",
    ),
    ResolutionBucket(
        width=832,
        height=480,
        frames=81,
        fps=24.0,
        audio_sample_rate=44_100,
        label="480p-landscape-81f",
    ),
)

Z_IMAGE_TURBO_RECIPE = DiffusionRecipeDeclaration(
    name="z_image_turbo",
    rung=0,
    stage="rung-0",
    milestone="R0",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    canonical_model_id="Tongyi-MAI/Z-Image-Turbo",
    pipeline_classes=("ZImagePipeline",),
    dit_architecture="6B S3-DiT (Single-Stream Diffusion Transformer)",
    text_encoder="Qwen3-4B",
    vae_architecture="16ch AutoencoderKL (8x spatial)",
    iteration_bounds=IterationBoundsSpec(
        default_steps=8,
        min_steps=4,
        max_steps=16,
        default_guidance_scale=1.0,
        min_guidance_scale=1.0,
        max_guidance_scale=1.0,
        default_shift=3.0,
        supports_cfg=False,
        source="Tongyi-MAI/Z-Image-Turbo model card (8-step distilled flow-matching)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="bf16",
            description="Reference BF16 S3-DiT + BF16 Qwen3-4B + BF16 VAE with lossless compact weights",
            dit_precision="bf16",
            text_encoder_precision="bf16",
            vae_precision="bf16",
            weight_group_size=None,
            weight_bits_per_param=16.0,
            scale_dtype=None,
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 S3-DiT + MXFP8 Qwen3-4B + BF16 VAE with lossless compact weights",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        text_encoder_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
        notes="Rung 0 single-stream bring-up target.",
    ),
    implemented_module=None,
    notes="Rung 0 bring-up: 6B S3-DiT + Qwen3-4B, 8-step distilled image generation.",
)

QWEN_IMAGE_21_TURBO_RECIPE = DiffusionRecipeDeclaration(
    name="qwen_image_21_turbo",
    rung=1,
    stage="rung-1",
    milestone="R1",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    canonical_model_id="Qwen/Qwen-Image-2.1-Turbo",
    pipeline_classes=("QwenImagePipeline",),
    dit_architecture="7B Causal-MMDiT",
    text_encoder="Qwen3-VL-8B",
    vae_architecture="Qwen-Image RGBA AutoencoderKL (8x spatial)",
    supports_rgba=True,
    iteration_bounds=IterationBoundsSpec(
        default_steps=8,
        min_steps=4,
        max_steps=16,
        default_guidance_scale=1.0,
        min_guidance_scale=1.0,
        max_guidance_scale=1.0,
        default_shift=3.0,
        supports_cfg=False,
        source="Qwen/Qwen-Image-2.1-Turbo model card (8-step distilled RGBA)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="bf16",
            description="Reference BF16 Causal-MMDiT + BF16 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="bf16",
            text_encoder_precision="bf16",
            vae_precision="bf16",
            weight_group_size=None,
            weight_bits_per_param=16.0,
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 Causal-MMDiT + MXFP8 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        text_encoder_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 1: 7B Causal-MMDiT + Qwen3-VL-8B, 8 steps, image + RGBA transparency.",
)

QWEN_IMAGE_21_RECIPE = DiffusionRecipeDeclaration(
    name="qwen_image_21",
    rung=1,
    stage="rung-1",
    milestone="R1",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    canonical_model_id="Qwen/Qwen-Image-2.1",
    pipeline_classes=("QwenImagePipeline",),
    dit_architecture="7B Causal-MMDiT",
    text_encoder="Qwen3-VL-8B",
    vae_architecture="Qwen-Image RGBA AutoencoderKL (8x spatial)",
    supports_rgba=True,
    iteration_bounds=IterationBoundsSpec(
        default_steps=28,
        min_steps=12,
        max_steps=50,
        default_guidance_scale=4.0,
        min_guidance_scale=1.0,
        max_guidance_scale=12.0,
        default_shift=3.0,
        supports_cfg=True,
        source="Qwen/Qwen-Image-2.1 model card (28-step CFG flow-matching + RGBA)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="bf16",
            description="Reference BF16 Causal-MMDiT + BF16 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="bf16",
            text_encoder_precision="bf16",
            vae_precision="bf16",
            weight_group_size=None,
            weight_bits_per_param=16.0,
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 Causal-MMDiT + MXFP8 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        text_encoder_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 1: 7B Causal-MMDiT + Qwen3-VL-8B, 28 steps with CFG, image + RGBA.",
)

QWEN_IMAGE_EDIT_RECIPE = DiffusionRecipeDeclaration(
    name="qwen_image_edit",
    rung=1,
    stage="rung-1",
    milestone="R1",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE_EDIT,
    canonical_model_id="Qwen/Qwen-Image-Edit",
    pipeline_classes=("QwenImageEditPipeline",),
    dit_architecture="7B Causal-MMDiT (conditioned image-edit)",
    text_encoder="Qwen3-VL-8B",
    vae_architecture="Qwen-Image RGBA AutoencoderKL (8x spatial)",
    supports_rgba=True,
    supports_multi_ref=True,
    iteration_bounds=IterationBoundsSpec(
        default_steps=28,
        min_steps=8,
        max_steps=50,
        default_guidance_scale=4.0,
        min_guidance_scale=1.0,
        max_guidance_scale=12.0,
        default_shift=3.0,
        supports_cfg=True,
        source="Qwen/Qwen-Image-Edit model card (image-edit + RGBA)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="bf16",
            description="Reference BF16 Qwen-Image-Edit + BF16 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="bf16",
            text_encoder_precision="bf16",
            vae_precision="bf16",
            weight_group_size=None,
            weight_bits_per_param=16.0,
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 Qwen-Image-Edit + MXFP8 Qwen3-VL-8B + BF16 RGBA VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        text_encoder_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 1: Qwen-Image-Edit with RGBA transparency and reference-image conditioning.",
)

MINIMAX_H3_IMAGE_RECIPE = DiffusionRecipeDeclaration(
    name="minimax_h3_image",
    rung=2,
    stage="rung-2",
    milestone="R2",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    supported_modalities=(DiffusionModality.IMAGE, DiffusionModality.IMAGE_EDIT),
    canonical_model_id="MiniMaxAI/MiniMax-H3-Image",
    pipeline_classes=("MiniMaxH3ImagePipeline",),
    dit_architecture="33B H3 Diffusion Transformer",
    text_encoder="Qwen3-VL-32B",
    vae_architecture="16ch AutoencoderKL (8x spatial)",
    supports_multi_ref=True,
    iteration_bounds=IterationBoundsSpec(
        default_steps=6,
        min_steps=4,
        max_steps=16,
        default_guidance_scale=1.0,
        min_guidance_scale=1.0,
        max_guidance_scale=5.0,
        default_shift=3.0,
        supports_cfg=False,
        source="MiniMaxAI/MiniMax-H3-Image model card (6-step image & multi-ref edit)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 33B DiT + MXFP8 Qwen3-VL-32B + BF16 VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp4",
            description="OCP MXFP4 33B DiT + MXFP4 Qwen3-VL-32B + BF16 VAE (E2M1 nibbles RAW)",
            dit_precision="mxfp4",
            text_encoder_precision="mxfp4",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=4.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_FP8_EXP_PAIR_HUFF_4X,
        text_encoder_codec=CODEC_FP8_EXP_PAIR_HUFF_4X,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 2: 33B DiT + Qwen3-VL-32B, 6 steps, text-to-image and multi-ref image editing.",
)

FLUX2_KLEIN_RECIPE = DiffusionRecipeDeclaration(
    name="flux2_klein",
    rung=2,
    stage="rung-2",
    milestone="R2",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    canonical_model_id="black-forest-labs/FLUX.2-klein-4B",
    pipeline_classes=("Flux2Pipeline",),
    dit_architecture="4B MM-DiT",
    text_encoder="Qwen3-4B",
    vae_architecture="FLUX.2 32ch AutoencoderKL (8x spatial)",
    iteration_bounds=IterationBoundsSpec(
        default_steps=4,
        min_steps=4,
        max_steps=8,
        default_guidance_scale=1.0,
        min_guidance_scale=1.0,
        max_guidance_scale=4.0,
        default_shift=1.0,
        supports_cfg=False,
        source="black-forest-labs/FLUX.2-klein-4B model card (4-8 step distilled MM-DiT)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="bf16",
            description="Reference BF16 4B MM-DiT + BF16 text encoder + BF16 VAE",
            dit_precision="bf16",
            text_encoder_precision="bf16",
            vae_precision="bf16",
            weight_group_size=None,
            weight_bits_per_param=16.0,
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 4B MM-DiT + MXFP8 text encoder + BF16 VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        text_encoder_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 2: 4B MM-DiT, 4-8 steps, fast compact image generation.",
)

FLUX2_DEV_RECIPE = DiffusionRecipeDeclaration(
    name="flux2_dev",
    rung=2,
    stage="rung-2",
    milestone="R2",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.IMAGE,
    canonical_model_id="black-forest-labs/FLUX.2-dev",
    pipeline_classes=("Flux2Pipeline",),
    dit_architecture="32B MM-DiT",
    text_encoder="Mistral Small 3.1",
    vae_architecture="FLUX.2 32ch AutoencoderKL (8x spatial)",
    iteration_bounds=IterationBoundsSpec(
        default_steps=28,
        min_steps=16,
        max_steps=50,
        default_guidance_scale=3.5,
        min_guidance_scale=1.0,
        max_guidance_scale=10.0,
        default_shift=3.0,
        supports_cfg=True,
        source="black-forest-labs/FLUX.2-dev model card (28-step guidance-distilled MM-DiT)",
    ),
    resolution_buckets=_STANDARD_IMAGE_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="mxfp8",
            description="OCP MXFP8 32B MM-DiT + MXFP8 Mistral Small 3.1 + BF16 VAE",
            dit_precision="mxfp8",
            text_encoder_precision="mxfp8",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=8.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="mxfp4",
            description="OCP MXFP4 32B MM-DiT + MXFP4 Mistral Small 3.1 + BF16 VAE (E2M1 nibbles RAW)",
            dit_precision="mxfp4",
            text_encoder_precision="mxfp4",
            vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=4.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_FP8_EXP_PAIR_HUFF_4X,
        text_encoder_codec=CODEC_FP8_EXP_PAIR_HUFF_4X,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
    ),
    implemented_module=None,
    notes="Rung 2: 32B MM-DiT + Mistral Small 3.1 text encoder, 28 steps.",
)

MAGI2_PREVIEW_RECIPE = DiffusionRecipeDeclaration(
    name="magi2_preview",
    rung=2,
    stage="rung-2",
    milestone="R2",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.AUDIO_VIDEO,
    canonical_model_id="sand-ai/MAGI-2-preview",
    pipeline_classes=("Magi2AudioVideoPipeline",),
    dit_architecture="114B / 6B-active MoE DiT",
    text_encoder="Qwen3.5-27B",
    vae_architecture="Wan2.2 / TurboVAED (8x spatial, 4x temporal)",
    audio_vae_architecture="EAR_VAE",
    iteration_bounds=IterationBoundsSpec(
        default_steps=16,
        min_steps=8,
        max_steps=32,
        default_guidance_scale=5.0,
        min_guidance_scale=1.0,
        max_guidance_scale=12.0,
        default_shift=5.0,
        supports_cfg=True,
        source="sand-ai/MAGI-2-preview model card (16-step joint audio-video MoE DiT)",
    ),
    resolution_buckets=_AUDIO_VIDEO_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="mxfp4",
            description="OCP MXFP4 114B MoE DiT + MXFP4 Qwen3.5-27B + BF16 Wan2.2/TurboVAED + BF16 EAR_VAE",
            dit_precision="mxfp4",
            text_encoder_precision="mxfp4",
            vae_precision="bf16",
            audio_vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=4.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.AUTO,
        ),
        DiffusionQuantArm(
            name="nvfp4",
            description="NVFP4 114B MoE DiT + NVFP4 Qwen3.5-27B + BF16 VAEs (E2M1 nibbles RAW, E4M3 scales compact)",
            dit_precision="nvfp4",
            text_encoder_precision="nvfp4",
            vae_precision="bf16",
            audio_vae_precision="bf16",
            weight_group_size=16,
            weight_bits_per_param=4.5,
            scale_dtype="e4m3",
            compact_mode=CompactMode.MAX,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.AUTO,
        dit_codec=CODEC_RAW,
        text_encoder_codec=CODEC_RAW,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        audio_vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=CODEC_UE8M0_4B,
        nibble_codec=CODEC_RAW,
        notes="E2M1 4-bit nibbles stay RAW; block scales and BF16 VAEs use lossless compact codecs.",
    ),
    implemented_module=None,
    notes="Rung 2: 114B/6B-active MoE DiT + Qwen3.5-27B + Wan2.2/TurboVAED + EAR_VAE, 16 steps audio-video.",
)

MAGI2_RECIPE = DiffusionRecipeDeclaration(
    name="magi2",
    rung=3,
    stage="rung-3",
    milestone="R3",
    status=DiffusionRecipeStatus.PLANNED,
    modality=DiffusionModality.AUDIO_VIDEO,
    canonical_model_id="sand-ai/MAGI-2",
    pipeline_classes=("Magi2AudioVideoPipeline",),
    dit_architecture="482B / 27B-active 40L H=6144 Multi-Head Latent MoE DiT",
    text_encoder="Qwen3.5-27B",
    vae_architecture="Wan2.2 / TurboVAED (8x spatial, 4x temporal)",
    audio_vae_architecture="EAR_VAE",
    iteration_bounds=IterationBoundsSpec(
        default_steps=16,
        min_steps=8,
        max_steps=32,
        default_guidance_scale=5.0,
        min_guidance_scale=1.0,
        max_guidance_scale=12.0,
        default_shift=5.0,
        supports_cfg=True,
        source="sand-ai/MAGI-2 target spec (482B/27B-active 40L H=6144 Multi-Head Latent MoE DiT)",
    ),
    resolution_buckets=_AUDIO_VIDEO_BUCKETS,
    quant_arms=(
        DiffusionQuantArm(
            name="sinter_4bit",
            description="4-bit Sinter Multi-Head Latent MoE DiT + 4-bit Qwen3.5-27B + lossless-compact BF16 VAEs",
            dit_precision="sinter_4bit",
            text_encoder_precision="sinter_4bit",
            vae_precision="bf16",
            audio_vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=4.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.MAX,
        ),
        DiffusionQuantArm(
            name="mxfp4",
            description="OCP MXFP4 482B MoE DiT + MXFP4 Qwen3.5-27B + lossless-compact BF16 VAEs (E2M1 nibbles RAW)",
            dit_precision="mxfp4",
            text_encoder_precision="mxfp4",
            vae_precision="bf16",
            audio_vae_precision="bf16",
            weight_group_size=32,
            weight_bits_per_param=4.25,
            scale_dtype="ue8m0",
            compact_mode=CompactMode.MAX,
        ),
        DiffusionQuantArm(
            name="nvfp4",
            description="NVFP4 482B MoE DiT + NVFP4 Qwen3.5-27B + lossless-compact BF16 VAEs (E2M1 nibbles RAW)",
            dit_precision="nvfp4",
            text_encoder_precision="nvfp4",
            vae_precision="bf16",
            audio_vae_precision="bf16",
            weight_group_size=16,
            weight_bits_per_param=4.5,
            scale_dtype="e4m3",
            compact_mode=CompactMode.MAX,
        ),
    ),
    compact_profile=CompactProfile(
        mode=CompactMode.MAX,
        dit_codec=CODEC_RAW,
        text_encoder_codec=CODEC_RAW,
        vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        audio_vae_codec=CODEC_BF16_EXP_PAIR_HUFF_V2,
        scale_codec=f"{CODEC_UE8M0_2B}/{CODEC_E4M3_5B}",
        nibble_codec=CODEC_RAW,
        notes="Rung 3 Final Goal: 4-bit Sinter/MXFP4/NVFP4 with E2M1 nibbles RAW and lossless compact scales + BF16 VAEs.",
    ),
    implemented_module=None,
    notes="Rung 3 Final Goal: 482B/27B-active 40L H=6144 Multi-Head Latent MoE DiT + Qwen3.5-27B + Wan2.2/TurboVAED + EAR_VAE.",
)


DIFFUSION_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = (
    Z_IMAGE_TURBO_RECIPE,
    QWEN_IMAGE_21_TURBO_RECIPE,
    QWEN_IMAGE_21_RECIPE,
    QWEN_IMAGE_EDIT_RECIPE,
    MINIMAX_H3_IMAGE_RECIPE,
    FLUX2_KLEIN_RECIPE,
    FLUX2_DEV_RECIPE,
    MAGI2_PREVIEW_RECIPE,
    MAGI2_RECIPE,
)

VERIFIED_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = tuple(
    r for r in DIFFUSION_RECIPES if r.status is DiffusionRecipeStatus.VERIFIED
)

EXPORTER_READY_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = tuple(
    r for r in DIFFUSION_RECIPES if r.status is DiffusionRecipeStatus.EXPORTER_READY
)

SPEC_ONLY_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = tuple(
    r for r in DIFFUSION_RECIPES if r.status is DiffusionRecipeStatus.SPEC_ONLY
)

IMPLEMENTED_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = tuple(
    r for r in DIFFUSION_RECIPES if r.is_implemented
)

PLANNED_RECIPES: tuple[DiffusionRecipeDeclaration, ...] = tuple(
    r for r in DIFFUSION_RECIPES if r.status is DiffusionRecipeStatus.PLANNED
)


def get_recipe(
    name: str,
    *,
    require_implemented: bool = False,
) -> DiffusionRecipeDeclaration:
    """Look up an official diffusion recipe by exact registered name."""
    for recipe in DIFFUSION_RECIPES:
        if recipe.name == name:
            if require_implemented and not recipe.is_implemented:
                raise NotImplementedError(
                    f"Recipe {name!r} is registered as a {recipe.milestone} ({recipe.stage}) "
                    f"planned stub and is not yet implemented"
                )
            return recipe
    available = ", ".join(r.name for r in DIFFUSION_RECIPES)
    raise KeyError(f"Unknown diffusion recipe {name!r} (registered: {available})")


def recipes_by_modality(
    modality: DiffusionModality | str,
    *,
    recipes: tuple[DiffusionRecipeDeclaration, ...] = DIFFUSION_RECIPES,
) -> tuple[DiffusionRecipeDeclaration, ...]:
    """Filter recipes supporting ``modality`` (including multi-modal image/edit recipes)."""
    resolved = (
        modality
        if isinstance(modality, DiffusionModality)
        else DiffusionModality(modality.strip().lower())
    )
    return tuple(r for r in recipes if r.supports_modality(resolved))


__all__ = [
    "CompactProfile",
    "DIFFUSION_RECIPES",
    "DiffusionModality",
    "DiffusionQuantArm",
    "DiffusionRecipeDeclaration",
    "DiffusionRecipeStatus",
    "EXPORTER_READY_RECIPES",
    "FLUX2_DEV_RECIPE",
    "FLUX2_KLEIN_RECIPE",
    "IMPLEMENTED_RECIPES",
    "INGOT_PAGE_ALIGN_BYTES",
    "IterationBoundsSpec",
    "MAGI2_PREVIEW_RECIPE",
    "MAGI2_RECIPE",
    "METAL4_STRIDE_ALIGN_BYTES",
    "MINIMAX_H3_IMAGE_RECIPE",
    "PLANNED_RECIPES",
    "QWEN_IMAGE_21_RECIPE",
    "QWEN_IMAGE_21_TURBO_RECIPE",
    "QWEN_IMAGE_EDIT_RECIPE",
    "ResolutionBucket",
    "SPEC_ONLY_RECIPES",
    "VERIFIED_RECIPES",
    "Z_IMAGE_TURBO_RECIPE",
    "get_recipe",
    "recipes_by_modality",
]
