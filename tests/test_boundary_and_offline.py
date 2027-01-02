"""Boundary enforcement and strict offline import isolation tests for ``diffusion-alloys``.

Verifies:
1. Zero imports of ``alloys`` anywhere in ``diffusion_alloys/`` or ``pyproject.toml``.
2. Zero environment-variable toggles (``.environ`` / ``.getenv``) anywhere in ``diffusion_alloys/``.
3. Zero plugin discovery (``entry_points`` / ``iter_modules``) anywhere in ``diffusion_alloys/``.
4. Strict offline import isolation: importing ``diffusion_alloys.recipes`` and
   running ``diffusion_alloys.cli.main(["--list-recipes", "--json"])`` never
   imports ``torch``, ``diffusers``, ``transformers``, or ``alloys``.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "diffusion_alloys"

FORBIDDEN_PACKAGE_IMPORTS: frozenset[str] = frozenset({"alloys"})
FORBIDDEN_HEAVY_OFFLINE_IMPORTS: frozenset[str] = frozenset(
    {"torch", "diffusers", "transformers", "spandrel", "cv2", "mlx", "alloys"}
)
FORBIDDEN_ENV_ATTRIBUTES: frozenset[str] = frozenset({"environ", "getenv"})
FORBIDDEN_DISCOVERY_NAMES: frozenset[str] = frozenset({"entry_points", "iter_modules"})


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.py") if "__pycache__" not in p.parts
    )


def _extract_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                roots.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            func_name = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in {"import_module", "__import__"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    roots.add(arg0.value.split(".", 1)[0])
    return roots


def test_no_alloys_imports_anywhere_in_package() -> None:
    """Option-A DAG invariant: ``diffusion_alloys`` must have zero dependency on ``alloys``."""
    py_files = _iter_python_files(PACKAGE_ROOT)
    assert py_files, "Expected Python modules under diffusion_alloys/"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = _extract_imported_roots(tree)
        bad = imported & FORBIDDEN_PACKAGE_IMPORTS
        if bad:
            violations.append(f"{path.relative_to(REPO_ROOT)}: imports {sorted(bad)}")
    assert not violations, "Forbidden imports detected:\n" + "\n".join(violations)


def test_no_env_var_toggles_in_package() -> None:
    """Zero environment-variable toggles: forbid ``.environ`` and ``.getenv`` across ``diffusion_alloys/``."""
    violations: list[str] = []
    for path in _iter_python_files(PACKAGE_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ENV_ATTRIBUTES:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: forbidden attribute .{node.attr}"
                )
            elif isinstance(node, ast.ImportFrom) and node.module == "os":
                for alias in node.names:
                    if alias.name in FORBIDDEN_ENV_ATTRIBUTES:
                        violations.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno}: forbidden import os.{alias.name}"
                        )
    assert not violations, "Forbidden env-var access detected:\n" + "\n".join(violations)


def test_no_plugin_discovery_in_package() -> None:
    """Zero plugin discovery: forbid ``entry_points`` and ``iter_modules`` across ``diffusion_alloys/``."""
    violations: list[str] = []
    for path in _iter_python_files(PACKAGE_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_DISCOVERY_NAMES:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: forbidden .{node.attr}"
                )
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_DISCOVERY_NAMES:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: forbidden {node.id}"
                )
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in FORBIDDEN_DISCOVERY_NAMES:
                        violations.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno}: forbidden import {alias.name}"
                        )
    assert not violations, "Forbidden plugin discovery detected:\n" + "\n".join(violations)


def test_no_heavy_ml_imports_in_offline_modules() -> None:
    """Offline modules (recipes, components, cli) must not import torch/diffusers/transformers."""
    violations: list[str] = []
    for path in _iter_python_files(PACKAGE_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = _extract_imported_roots(tree)
        bad = imported & FORBIDDEN_HEAVY_OFFLINE_IMPORTS
        if bad:
            violations.append(f"{path.relative_to(REPO_ROOT)}: imports {sorted(bad)}")
    assert not violations, "Forbidden heavy imports in offline modules:\n" + "\n".join(violations)


def test_pyproject_dependency_boundaries() -> None:
    """``pyproject.toml`` must never depend on ``alloys`` and must keep heavy deps out of core runtime."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "diffusion-alloys"

    core_deps = [
        re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].strip().lower()
        for dep in project.get("dependencies", [])
    ]
    assert "alloys" not in core_deps
    for heavy in ("torch", "diffusers", "transformers"):
        assert heavy not in core_deps, f"Heavy dep {heavy!r} must stay in [prepare] extra"

    optional = project.get("optional-dependencies", {})
    for extra_name, extra_deps in optional.items():
        pkgs = [
            re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].strip().lower()
            for dep in extra_deps
        ]
        assert "alloys" not in pkgs, f"Extra {extra_name!r} must not depend on alloys"


def test_offline_runtime_import_isolation_in_process_and_subprocess(capsys) -> None:
    """Importing ``diffusion_alloys.recipes`` and running ``cli.main(['--list-recipes', '--json'])``
    must not load ``torch``, ``diffusers``, ``transformers``, or ``alloys``.
    """
    import diffusion_alloys
    import diffusion_alloys.cli as cli
    import diffusion_alloys.components
    import diffusion_alloys.recipes

    assert diffusion_alloys.__version__ == "0.1.0"
    assert len(diffusion_alloys.recipes.DIFFUSION_RECIPES) == 10
    assert diffusion_alloys.components.STATE_ROW_ALIGN_BYTES == 256

    rc = cli.main(["--list-recipes", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["total_count"] == 10
    for forbidden in FORBIDDEN_HEAVY_OFFLINE_IMPORTS:
        assert forbidden not in sys.modules, f"{forbidden!r} leaked into sys.modules"

    # Also verify in a completely clean Python subprocess so earlier test imports cannot mask leaks.
    probe = (
        "import json, sys; "
        "import diffusion_alloys.recipes, diffusion_alloys.cli; "
        "rc = diffusion_alloys.cli.main(['--list-recipes', '--json']); "
        "assert rc == 0; "
        "leaked = [m for m in ('torch', 'diffusers', 'transformers', 'spandrel', 'cv2', 'mlx', 'alloys') if m in sys.modules]; "
        "assert not leaked, f'leaked modules: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess isolation failed:\n{proc.stderr}"


def test_export_banner_renders_mac_metal_engine_to_stderr_only() -> None:
    """Export banner must render the 3D cube + MAC-METAL ENGINE to stderr without ANSI when non-TTY."""
    import io

    from diffusion_alloys.banner import CUBE_LINES, format_export_banner, print_export_banner

    plain = format_export_banner(
        detail_line_1="Exporting qwen_image_21_turbo",
        detail_line_2="Buckets: 1024x1024",
        use_color=False,
    )
    assert "MAC-METAL ENGINE" in plain
    assert "Exporting qwen_image_21_turbo" in plain
    assert "\x1b[" not in plain
    assert len(plain.splitlines()) == len(CUBE_LINES)

    colored = format_export_banner(use_color=True)
    assert "\x1b[" in colored
    assert "MAC-METAL ENGINE" in colored

    buf = io.StringIO()
    print_export_banner(stream=buf)
    assert "MAC-METAL ENGINE" in buf.getvalue()
    assert "\x1b[" not in buf.getvalue()
