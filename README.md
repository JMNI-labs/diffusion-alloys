# `diffusion-alloys`

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Official image, image-edit, and audio-video diffusion model recipes, reusable
offline components, and FP64 numerical references for preparing runtime cores
served by [superalloy](https://github.com/JMNI-labs/superalloy) on Apple silicon.

`diffusion-alloys` is a standalone parallel recipe repository at the top of the
Superalloy acyclic DAG:

```text
grain (private · JMNI Labs LLC)  ←  superalloy  ←  diffusion-alloys
```

It has **zero dependency on `alloys`** (the private LLM/VLM recipe repository).

## Design Principles

- **Prepare in Python; serve from Rust.**
  Recipes map real checkpoints, select Apple10 quantization arms and lossless
  compact weight codecs, lay out multi-modal `STATE_ROWS`, bind `grain` MSL 4.1
  kernels, and export signed `ingot` cores through `smelt` and
  `superalloy_crucible`. `forge` serves the exported core with no Python.
- **Strict offline import isolation.**
  Importing `diffusion_alloys.recipes`, `diffusion_alloys.components`, or
  running `diffusion-alloys --list-recipes` never imports `torch`, `diffusers`,
  `transformers`, or `alloys`, and never touches Metal/GPU.
- **Zero environment-variable behavior toggles and zero plugin discovery.**
  All configuration lives in frozen recipe declarations, config files, or CLI
  flags, and `diffusion_alloys.cli` passes the explicit `DIFFUSION_RECIPES`
  tuple directly to `smelt.cli.main`.
- **Preserve checkpoint fidelity and lossless compact laws.**
  Lossless compact weight compression applies `BF16-ExpPairHuff-v2` to BF16
  weights/VAEs, `FP8-ExpPairHuff-4x` to FP8/MXFP8 tensors, and `UE8M0-2b/4b` /
  `E4M3-5b/6b` to block scales, while strictly keeping `E2M1` 4-bit nibbles as
  uncompressed `RAW` passthrough.

## Repository Layout

- `diffusion_alloys/recipes/` — Explicit roadmap registry (`DIFFUSION_RECIPES`)
  covering Rung 0 through Rung 3:
  - **Rung 0:** `z_image_turbo` (`Tongyi-MAI/Z-Image-Turbo`)
  - **Rung 1:** `qwen_image_21_turbo`, `qwen_image_21`, `qwen_image_edit`
  - **Rung 2:** `minimax_h3_image`, `flux2_klein`, `flux2_dev`, `magi2_preview`
  - **Rung 3 (Final Goal):** `magi2` (`sand-ai/MAGI-2`, 482B / 27B-active audio-video MoE DiT)
- `diffusion_alloys/components/` — Pure NumPy/Python offline building blocks:
  - `resolutions.py`: resolution parsing, bucket snapping, shared `DIFFUSION_DENOISE` latent-token grouping.
  - `flow_matching.py`: shifted flow-matching sigma/dt tables, FP64 Euler step, FP64 CFG combiner.
  - `philox.py`: exact stateless `Philox-4x32-10` PRNG and FP64 Box-Muller normal generator.
  - `state.py`: 256-byte-aligned flat `STATE_ROWS` layout with immutable null row 0 and multi-modal regions.
  - `compact.py`: lossless compact codec resolver (`off`, `scales`, `auto`, `max`) with explicit E2M1 nibble NO-GO.
- `tests/` — AST boundary enforcement, offline import isolation, and component unit tests.

## Usage

```sh
diffusion-alloys --list-recipes
diffusion-alloys --list-recipes --modality audio-video --json
uv run --python 3.12 pytest -W error
```

When `smelt` is installed in the same environment, preparation subcommands
(`plan`, `export`, `debug-serve`, `rebuild`) forward directly to
`smelt.cli.main(..., recipes=DIFFUSION_RECIPES)`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [CLA.md](CLA.md), and [AGENTS.md](AGENTS.md)
for pull request workflow, CLA sign-off, AI policy, and verification gates.

## License

Copyright © 2026–2027 **JMNI Labs LLC** (<https://superalloy.dev>).

Dual-licensed under the **GNU Affero General Public License v3.0 or later**
([`LICENSE`](LICENSE)) or a **Commercial License** from JMNI Labs LLC
([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)) for proprietary and
closed-source network deployments.
