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


def _run_export_ingot(argv: Sequence[str]) -> int:
    """Export a signed executable Metal 4 diffusion ingot directly via ``smelt`` + ``crucible``."""
    from pathlib import Path

    import numpy as np

    from diffusion_alloys.banner import print_export_banner
    from diffusion_alloys.components.compact import CompactMode
    from diffusion_alloys.components.resolutions import parse_resolution
    from diffusion_alloys.recipes.qwen_image_21_exporter import Qwen21ModelConfig
    from diffusion_alloys.recipes.qwen_image_21_metal4 import (
        ExecutableIngotBuildConfig,
        build_qwen21_executable_artifacts,
    )

    parser = argparse.ArgumentParser(
        prog="diffusion-alloys export-ingot",
        description="Export a signed executable Metal 4 diffusion ingot for superalloy run.",
    )
    parser.add_argument(
        "--recipe",
        choices=("qwen_image_21_turbo",),
        default="qwen_image_21_turbo",
        help="Executable diffusion recipe to export.",
    )
    parser.add_argument("--grain-root", required=True, help="Path to the sibling grain checkout.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="HuggingFace checkpoint directory (omit for seeded synthetic test export).",
    )
    parser.add_argument("--output", required=True, help="Destination directory for the signed ingot.")
    parser.add_argument(
        "--arm",
        choices=("w8a8_rot", "w8a8_two_rot", "w8a8_g128", "bf16"),
        default="w8a8_rot",
        help="DiT quantization arm.",
    )
    parser.add_argument(
        "--text-arm",
        choices=("w8a8_two_rot", "bf16"),
        default="w8a8_two_rot",
        help="Text-encoder quantization arm.",
    )
    parser.add_argument(
        "--buckets",
        default="1024x1024,1280x768,768x1280,512x512",
        help="Comma-separated WxH resolution buckets sharing one set of weights.",
    )
    parser.add_argument(
        "--max-text-tokens",
        type=int,
        default=256,
        help="Maximum prompt token capacity.",
    )
    parser.add_argument(
        "--compact",
        choices=("off", "scales", "auto", "max"),
        default="auto",
        help="Lossless weight compaction mode.",
    )
    parser.add_argument(
        "--act-rms",
        default=None,
        help="Optional .npz file mapping DiT site names (e.g. b5.down) to calibrated activation RMS vectors.",
    )
    parser.add_argument(
        "--publisher-id",
        default="jmni-dev",
        help="Publisher namespace embedded in the signed claim.",
    )
    parser.add_argument(
        "--signing-key-hex",
        default=None,
        help="Optional 32-byte Ed25519 private key hex (generates a local keypair + dev_publisher.json if omitted).",
    )
    parser.add_argument(
        "--no-fuse-pre-quant",
        action="store_true",
        help="Disable fused AdaLN/SwiGLU+FWHT128 activation quantizers.",
    )
    parser.add_argument(
        "--no-editing",
        action="store_true",
        help="Export text-to-image only (omit Qwen3-VL ViT and 16x RGBA VAE encoder).",
    )
    parser.add_argument(
        "--max-vision-patches",
        type=int,
        default=4096,
        help="Maximum 16x16 vision/VAE patch budget for reference images (4096 = 1024x1024).",
    )
    parsed = parser.parse_args(argv)

    try:
        import superalloy_crucible as crucible  # type: ignore[import-not-found]
        from smelt.preparation.runtime_core import (  # type: ignore[import-not-found]
            IngotOutputFormat,
            RuntimeCoreExporter,
        )
        from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        print(
            f"diffusion-alloys export-ingot: missing runtime build dependency ({exc.name}). "
            "Install superalloy 'smelt' and 'superalloy_crucible' first.",
            file=sys.stderr,
        )
        return 2

    bucket_pairs = tuple(
        (res.width, res.height)
        for token in parsed.buckets.split(",")
        if token.strip()
        for res in (parse_resolution(token.strip()),)
    )
    if not bucket_pairs:
        raise ValueError("At least one WxH bucket must be supplied via --buckets")

    act_rms_by_site = None
    if parsed.act_rms is not None:
        with np.load(Path(parsed.act_rms), allow_pickle=False) as npz:
            act_rms_by_site = {k: npz[k].astype(np.float64) for k in npz.files}

    generated_pk_hex: str | None = None
    sk_hex = parsed.signing_key_hex
    if sk_hex is None:
        sk_hex, generated_pk_hex = crucible.generate_ed25519_keypair()

    class _Apple10Profile:
        name = M5_PRO_ROOFLINE_PROFILE.name
        hw_model = M5_PRO_ROOFLINE_PROFILE.hw_model
        gpu_family = M5_PRO_ROOFLINE_PROFILE.gpu_family
        msl_version = M5_PRO_ROOFLINE_PROFILE.msl_version
        submission = M5_PRO_ROOFLINE_PROFILE.submission
        hardware_identity = "apple10"

    ecfg = ExecutableIngotBuildConfig(
        model=Qwen21ModelConfig(max_text_tokens=int(parsed.max_text_tokens)),
        arm_name=parsed.arm,
        text_arm=parsed.text_arm,
        compact_mode=CompactMode(parsed.compact),
        buckets=bucket_pairs,
        fuse_dit_pre_quant=not parsed.no_fuse_pre_quant,
        enable_editing=not parsed.no_editing,
        max_vision_patches=int(parsed.max_vision_patches),
    )
    out_dir = Path(parsed.output)
    print_export_banner(
        detail_line_1=(
            f"Exporting {parsed.recipe} · arm={parsed.arm} · "
            f"text={parsed.text_arm} · compact={parsed.compact}"
        ),
        detail_line_2=(
            f"Buckets: {','.join(f'{w}x{h}' for w, h in bucket_pairs)} · "
            f"edit={'on' if not parsed.no_editing else 'off'} -> {out_dir}"
        ),
    )
    exporter = RuntimeCoreExporter(device=_Apple10Profile())
    res = exporter.export(
        recipe_name=parsed.recipe,
        arm_name=parsed.arm,
        build_fn=lambda _loader, dev: build_qwen21_executable_artifacts(
            grain_root=parsed.grain_root,
            checkpoint_dir=parsed.checkpoint,
            config=ecfg,
            act_rms_by_site=act_rms_by_site,
            device=dev,
            signing_key_hex=sk_hex,
            publisher_id=parsed.publisher_id,
        ),
        output_path=out_dir,
        output_format=IngotOutputFormat.DIRECTORY,
        signing_key_hex=sk_hex,
        publisher_id=parsed.publisher_id,
        use_crucible=True,
        compact=parsed.compact,
    )

    if generated_pk_hex is not None:
        trust_path = out_dir / "dev_publisher.json"
        trust_path.write_text(
            json.dumps(
                {
                    "publishers": [
                        {
                            "name": "Local Dev Publisher",
                            "namespace": parsed.publisher_id,
                            "public_key": generated_pk_hex,
                            "development": False,
                        }
                    ]
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(
        json.dumps(
            {
                "output": str(out_dir),
                "recipe": parsed.recipe,
                "arm": parsed.arm,
                "text_arm": parsed.text_arm,
                "buckets": [f"{w}x{h}" for (w, h) in bucket_pairs],
                "used_crucible": bool(res.used_crucible),
                "emitted_files": len(res.emitted_files),
                "total_bytes": total_bytes,
            },
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``diffusion-alloys`` console script."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] == "export-ingot":
        return _run_export_ingot(args_list[1:])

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
