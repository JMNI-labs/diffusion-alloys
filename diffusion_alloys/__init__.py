"""Official diffusion model recipes, offline components, and FP64 references for superalloy."""

from __future__ import annotations

from diffusion_alloys.recipes import (
    CompactProfile,
    DIFFUSION_RECIPES,
    DiffusionModality,
    DiffusionQuantArm,
    DiffusionRecipeDeclaration,
    DiffusionRecipeStatus,
    IMPLEMENTED_RECIPES,
    IterationBoundsSpec,
    PLANNED_RECIPES,
    ResolutionBucket,
    get_recipe,
    recipes_by_modality,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CompactProfile",
    "DIFFUSION_RECIPES",
    "DiffusionModality",
    "DiffusionQuantArm",
    "DiffusionRecipeDeclaration",
    "DiffusionRecipeStatus",
    "IMPLEMENTED_RECIPES",
    "IterationBoundsSpec",
    "PLANNED_RECIPES",
    "ResolutionBucket",
    "get_recipe",
    "recipes_by_modality",
]
