"""CLI entry point for ``diffusion-alloys``.

Passes the explicit ``DIFFUSION_RECIPES`` tuple directly to ``smelt.cli.main``
without plugin discovery or environment-variable toggles. Provides standalone
offline ``--list-recipes`` inspection with ``--implemented-only``,
``--modality``, and ``--json`` filters without importing ``torch``,
``diffusers``, ``transformers``, or ``alloys``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from diffusion_alloys.recipes import (
    DIFFUSION_RECIPES,
    IMPLEMENTED_RECIPES,
    DiffusionModality,
    DiffusionRecipeDeclaration,
    DiffusionRecipeStatus,
    recipes_by_modality,
)


def _serialize_recipe(recipe: DiffusionRecipeDeclaration) -> dict[str, Any]:
    return {
        "name": recipe.name,
        "rung": recipe.rung,
        "stage": recipe.stage,
        "milestone": recipe.milestone,
        "status": recipe.status.value,
        "modality": recipe.modality.value,
        "supported_modalities": [m.value for m in recipe.supported_modalities],
        "canonical_model_id": recipe.canonical_model_id,
        "pipeline_classes": list(recipe.pipeline_classes),
        "dit_architecture": recipe.dit_architecture,
        "text_encoder": recipe.text_encoder,
        "vae_architecture": recipe.vae_architecture,
        "audio_vae_architecture": recipe.audio_vae_architecture,
        "supports_rgba": recipe.supports_rgba,
        "supports_multi_ref": recipe.supports_multi_ref,
        "implemented_module": recipe.implemented_module,
        "quant_arms": [arm.name for arm in recipe.quant_arms],
        "iteration_bounds": {
            "default_steps": recipe.iteration_bounds.default_steps,
            "min_steps": recipe.iteration_bounds.min_steps,
            "max_steps": recipe.iteration_bounds.max_steps,
            "default_guidance_scale": recipe.iteration_bounds.default_guidance_scale,
            "min_guidance_scale": recipe.iteration_bounds.min_guidance_scale,
            "max_guidance_scale": recipe.iteration_bounds.max_guidance_scale,
            "default_shift": recipe.iteration_bounds.default_shift,
            "supports_cfg": recipe.iteration_bounds.supports_cfg,
            "source": recipe.iteration_bounds.source,
        },
        "resolution_buckets": [b.canonical_size for b in recipe.resolution_buckets],
        "compact_profile": {
            "mode": recipe.compact_profile.mode.value,
            "dit_codec": recipe.compact_profile.dit_codec,
            "text_encoder_codec": recipe.compact_profile.text_encoder_codec,
            "vae_codec": recipe.compact_profile.vae_codec,
            "audio_vae_codec": recipe.compact_profile.audio_vae_codec,
            "scale_codec": recipe.compact_profile.scale_codec,
            "nibble_codec": recipe.compact_profile.nibble_codec,
        },
        "notes": recipe.notes,
    }


def _format_recipe_table(recipes: Sequence[DiffusionRecipeDeclaration]) -> str:
    lines = [
        f"{'NAME':<20} {'STATUS':<14} {'RUNG':<5} {'MODALITY':<12} "
        f"{'STEPS':<6} {'ARMS':<24} {'MODEL'}",
        "-" * 116,
    ]
    for recipe in recipes:
        arms = ",".join(arm.name for arm in recipe.quant_arms) if recipe.quant_arms else "-"
        rung_label = f"R{recipe.rung}"
        lines.append(
            f"{recipe.name:<20} {recipe.status.value:<14} {rung_label:<5} "
            f"{recipe.modality.value:<12} {recipe.iteration_bounds.default_steps:<6} "
            f"{arms:<24} {recipe.canonical_model_id}"
        )
    verified = sum(1 for r in recipes if r.status is DiffusionRecipeStatus.VERIFIED)
    exporter_ready = sum(
        1 for r in recipes if r.status is DiffusionRecipeStatus.EXPORTER_READY
    )
    spec_only = sum(1 for r in recipes if r.status is DiffusionRecipeStatus.SPEC_ONLY)
    planned = sum(1 for r in recipes if r.status is DiffusionRecipeStatus.PLANNED)
    lines.append("")
    lines.append(
        f"Summary: {len(recipes)} total ({verified} verified, "
        f"{exporter_ready} exporter-ready, {spec_only} spec-only, {planned} planned)"
    )
    return "\n".join(lines)


def _build_diagnostic_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffusion-alloys",
        description=(
            "superalloy official diffusion recipe runner. Forwards preparation "
            "commands to smelt.cli.main with the explicit DIFFUSION_RECIPES registry."
        ),
        add_help=True,
    )
    parser.add_argument(
        "--list-recipes",
        action="store_true",
        help="List all explicitly registered diffusion recipes and exit.",
    )
    parser.add_argument(
        "--implemented-only",
        action="store_true",
        help="With --list-recipes, show only implemented recipes.",
    )
    parser.add_argument(
        "--modality",
        choices=tuple(m.value for m in DiffusionModality),
        default=None,
        help="With --list-recipes, filter by generation modality.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --list-recipes, emit machine-readable JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``diffusion-alloys`` console script."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    if "--list-recipes" in args_list:
        parser = _build_diagnostic_parser()
        parsed = parser.parse_args(args_list)
        selected: tuple[DiffusionRecipeDeclaration, ...] = (
            IMPLEMENTED_RECIPES if parsed.implemented_only else DIFFUSION_RECIPES
        )
        if parsed.modality is not None:
            selected = recipes_by_modality(parsed.modality, recipes=selected)

        if parsed.json:
            payload = {
                "recipes": [_serialize_recipe(r) for r in selected],
                "total_count": len(selected),
                "verified_count": sum(
                    1 for r in selected if r.status is DiffusionRecipeStatus.VERIFIED
                ),
                "exporter_ready_count": sum(
                    1
                    for r in selected
                    if r.status is DiffusionRecipeStatus.EXPORTER_READY
                ),
                "spec_only_count": sum(
                    1 for r in selected if r.status is DiffusionRecipeStatus.SPEC_ONLY
                ),
                "implemented_count": sum(1 for r in selected if r.is_implemented),
                "planned_count": sum(
                    1 for r in selected if r.status is DiffusionRecipeStatus.PLANNED
                ),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(_format_recipe_table(selected))
        return 0

    try:
        import smelt.cli as smelt_cli  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        if not args_list or args_list[0] in ("-h", "--help"):
            _build_diagnostic_parser().print_help()
            return 0
        print(
            "diffusion-alloys: 'smelt' is not installed in this Python environment. "
            "Install superalloy's 'smelt' package to run preparation commands, "
            "or run 'diffusion-alloys --list-recipes' to inspect registered recipes.",
            file=sys.stderr,
        )
        return 2

    result = smelt_cli.main(args_list, recipes=DIFFUSION_RECIPES)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
