# Working on `diffusion-alloys`

Official image, image-edit, and audio-video diffusion model recipes, reusable
offline components, and FP64 numerical references for `superalloy` on Apple
silicon.

## Ownership Boundary & Option-A DAG

`diffusion-alloys` is an Option-A parallel sibling to `alloys` at the top of
the acyclic three-repo stack:

```text
grain (leaf, private)  ←  superalloy  ←  diffusion-alloys
```

- **`diffusion-alloys` MUST have ZERO dependency on `alloys`.** Never import
  `alloys` anywhere in source, tests, or `pyproject.toml`. Enforced by
  `tests/test_boundary_and_offline.py`.
- **`diffusion-alloys`** owns diffusion model declarations, checkpoint key
  mapping, iteration/CFG bounds, resolution bucket catalogs, multi-modal
  `STATE_ROWS` layouts, lossless compact codec selection, FP64 numerical
  references (Philox-4x32-10, flow-matching Euler/CFG), and diffusion
  qualification drivers.
- **Core `smelt`** (in [`JMNI-labs/superalloy`](https://github.com/JMNI-labs/superalloy))
  owns model-independent preparation, tuning, storage lifetime planning
  (`CoreStorage`), `MTL4Archive` export, and the `forge`-ABI interface modules.
  `smelt` and `grain` must never import `diffusion-alloys`.
- **[`JMNI-labs/grain`](https://github.com/JMNI-labs/grain)** (leaf repo) owns
  the MSL 4.1 (`MTLLanguageVersion4_1`) + `MetalPerformancePrimitives` GPU
  kernel implementations. `diffusion-alloys` passes the explicit
  `DIFFUSION_RECIPES` tuple directly to `smelt.cli.main(...)` without plugin
  discovery.

## Strict Offline Planning & Import Isolation

- `diffusion_alloys/recipes/`, `diffusion_alloys/components/`, `recipe.py`,
  `parameters.py`, and `diffusion_alloys/cli.py` MUST remain strictly offline
  and lightweight:
  - Importing `diffusion_alloys.recipes` or running `--list-recipes` MUST NOT
    import `torch`, `diffusers`, `transformers`, or `alloys`, and MUST NOT touch
    Metal/GPU.
  - Heavy weight-loading dependencies (`torch`, `diffusers`, `transformers`)
    belong exclusively in the optional `[project.optional-dependencies].prepare`
    extra and may only be imported inside checkpoint weight-materialization
    entrypoints.

## Non-Negotiable Rules

- **Zero environment-variable behavior toggles.** Never read `os.environ` or
  `os.getenv` to alter behavior. All configuration belongs in frozen recipe
  declarations, config files, or CLI flags.
- **Zero plugin discovery.** Never call `importlib.metadata.entry_points` or
  `pkgutil.iter_modules`. Register every recipe explicitly in
  `DIFFUSION_RECIPES`.
- **Zero model-specific branches in `forge`.** Express resolution buckets,
  multi-modal `STATE_ROWS` regions, step schedules, and codec bindings strictly
  through `PreparedContract` data.
- **Lossless compact codec laws (`superalloy-lossless`):**
  - BF16 weights/VAEs/text encoders → `BF16-ExpPairHuff-v2`
  - FP8 / MXFP8 weights → `FP8-ExpPairHuff-4x`
  - Block scales → `UE8M0-2b/4b` and `E4M3-5b/6b`
  - `E2M1` 4-bit nibbles → **NO-GO (`RAW` passthrough only)** — never attempt
    entropy coding on 4-bit nibbles.
- **Every referenced `grain` kernel name must exist verbatim** in
  `grain.catalog.list_entry_points()`.
- **Preserve checkpoint fidelity.** Never silently drop a model subsystem (VAE
  alpha/RGBA channel, audio VAE, multi-ref conditioning, MoE routers, or
  calibrated scales).

## HuggingFace & Public Model Card OpSec

Public HuggingFace model cards, release notes, and exported public metadata for
diffusion ingots MUST NOT disclose proprietary internal implementation details:

- Never publish `grain` MSL kernel names, tile/threadgroup sizes, register
  layouts, custom compression bitstream/codec internals, or internal Apple
  silicon roofline/microbenchmark ceilings in public model cards.
- Public cards document only the upstream model identity, license/attribution,
  supported resolutions/steps/modalities, quantization arm name, and user-facing
  `superalloy` CLI commands.

## Worktree, PR, and Git Conventions

- **Single trunk (`main`), PR-only:** Never commit directly to `main`. Branch
  off `origin/main` in a linked worktree (`feat/<model>-<slug>`,
  `fix/<scope>-<slug>`, `perf/<scope>-<slug>`) and open focused, squash-merged
  PRs targeting `main`.
- **Bottom-up DAG PR merge order:** Cross-repo changes MUST merge strictly
  bottom-up: `grain` → `superalloy` → `diffusion-alloys`. Link upstream
  prerequisites (`Depends on JMNI-labs/grain#N`,
  `Depends on JMNI-labs/superalloy#M`).
- **Required PR description (4 ordered questions):**
  1. Why is this change proposed?
  2. What exactly changed?
  3. What benefit or result is claimed?
  4. What evidence supports those claims (FP64 reference parity, test pass
     counts, hardware config, reproduction commands)?
- **Git author identity:** `Nero <7368070+nero-@users.noreply.github.com>`.

## Verification

```sh
uv run --python 3.12 pytest -W error
PYTHONPATH=. python3 -m diffusion_alloys.cli --list-recipes
```
