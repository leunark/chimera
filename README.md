# Challenge Chimera: Practical Backend-Disagreement Attacks

This repository implements a *chimera* generator: given a valid CIFAR-10 image (8-bit / 1⁄255-quantized), it searches for a nearby image that yields **different top-1 predictions under different BLAS backends** (BLIS vs OpenBLAS). Practically, it crafts inputs that sit extremely close to a decision boundary so that tiny floating-point/kernel differences flip the argmax.

The project is inspired by “chimera examples” as studied by *Möller et al.* (ICML 2025), and positions the implementation here as a **practical, quantization-aware attack vector**: not just demonstrating existence, but providing a reliable procedure to *find* integer-domain chimeras in a high-dimensional image space.

- Paper: [Möller et al., ICML 2025][paper]

## Repository layout

- `solution.py`: main attack implementation (`create_chimera`) and search routines.
- `logit_probe.py`: backend-specific probing script (supports probing batches).
- `runner.py`: local harness to iterate on CIFAR batches and log results to `submission.log`.
- `util.py`: reference backend check (`is_chimera`) and quantization helpers.
- `final.pt`: provided CIFAR-10 model checkpoint (CPU inference).
- `.devcontainer/`: reproducible environment with BLIS/OpenBLAS-separated Python entrypoints.

## Getting started (VS Code Dev Container)

This project is intended to be used via Dev Containers so BLIS/OpenBLAS can coexist cleanly.

1. Install:
   - VS Code
   - Docker
   - VS Code extension: `ms-vscode-remote.remote-containers`
2. Open this folder in VS Code.
3. Run `Dev Containers: Reopen in Container`.
4. Wait for the container build to finish (it can take a long time).

Notes:
- You can tune build parallelism via `.devcontainer/devcontainer.json` (`build.args.MAX_JOBS`).
- Inside the container, `python-openblas` and `python-blis` are installed as entrypoints and are used by `util.predict`.

## Usage

- Run the local harness:
  - `python3 runner.py`
- Probe logits/margins for one or more images (pickled float32 CHW arrays):
  - `python3 logit_probe.py path/to/image.pkl --original-class 3`

Data:
- `runner.py` expects CIFAR-10 batch files under `data/` (e.g. `data/data_batch_1`).
- To download the official CIFAR-10 “python version” in the expected format: `python3 scripts/download_cifar10.py`

Debugging:
- `.vscode/launch.json` includes a `runner.py` launch configuration (“Task Check”).

## Method overview (extension to the paper)

The core design goal is to reliably reach the extremely narrow “near-zero margin” band where backend disagreement appears, while staying in the **integer input domain**:

- **Continuous boundary approach**: move quickly to a near-boundary neighborhood in float32.
- **Quantization-aware refinement**: snap to the 1⁄255 grid and continue with only ±1 LSB edits.
- **Discrete local search**: partial coordinate sweeps to reduce absolute margin efficiently.
- **Boundary exploration**: small “tangent” perturbations to escape local minima without leaving the boundary region.
- **Batched backend probing**: amortize expensive backend subprocess costs and early-stop on the first disagreement.

For implementation details, start at `solution.py` (`create_chimera`) and follow the helper functions it calls.

## Approach (detailed)

The implementation in `solution.py` is organized as a two-level loop:

1. **Find a near-boundary neighborhood in float32**
   - Start from the given CIFAR-10 image in `[0, 1]` and identify its `original_cls`.
   - Use a short gradient-driven step to find a *crossing* where the signed margin changes sign, then refine with bisection to land very close to the boundary.

2. **Snap to the problem space (8-bit grid)**
   - Explicitly quantize onto the 1⁄255 lattice. From this point on, all edits are true “problem-space” edits: integer ±1 LSB changes to pixels.

3. **Quantization-aware seeding (“dither zoom-in”)**
   - Sample small random perturbations around a running center, quantize the whole batch, and score candidates by absolute margin *after* quantization.
   - Move the center to the best candidate and shrink the radius over several rounds. This is a fast way to get a strong discrete starting point.

4. **Discrete local search via partial pixel sweeps**
   - Greedily apply the best single-pixel ±1 LSB move from a randomly sampled subset of coordinates (batching candidates for throughput).
   - Repeat multiple sweep rounds to drive the absolute margin into the “chimera band”.

5. **Tangent kicks to explore without leaving the boundary**
   - When sweeps stall, apply a small number of ±1 LSB flips chosen from low-gradient pixels so the margin changes minimally (approximately tangent to the boundary).
   - Re-run sweeps to return to a tiny margin.

6. **Backend probing (batched) and early stop**
   - Only probe candidates that are already near-zero margin (probing is expensive because it spawns backend-specific subprocesses).
   - Probe a small batch at once so each backend loads `final.pt` once per batch. Return on the first BLIS/OpenBLAS disagreement.

This design addresses a practical gap in purely continuous attacks: getting *and staying* close to a boundary **after quantization**, where backend-specific numerical differences can flip the argmax.

## Visual evidence (minimal, non-noticeable edits)

The examples in `docs/` show original CIFAR-10 inputs and the corresponding chimera outputs. Because edits are constrained to ±1 LSB steps on a 1⁄255 grid, the changes are visually negligible at 32×32 — but sufficient to trigger backend disagreement near a decision boundary.

| Original | Chimera |
| --- | --- |
| <img src="docs/02c01624_original_dog.png" width="256"> | <img src="docs/02c01624_chimera_horse.png" width="256"> |
| <img src="docs/2a73d6b3_original_airplane.png" width="256"> | <img src="docs/2a73d6b3_chimera_ship.png" width="256"> |
| <img src="docs/2ae003ef_original_cat.png" width="256"> | <img src="docs/2ae003ef_chimera_dog.png" width="256"> |

## Results (reported)

- Score: 100% on the current evaluation setup (see `submission.log` for an example run log).
- Margins: confirmed chimeras typically appear only at extremely small PyTorch decision margins (on the order of ~1e-6), which is why the search is aggressively “near-boundary” and quantization-aware.

## Reproducibility

- Recommended: `.devcontainer/` (matches the intended two-backend setup).
- Alternative: the repository root `Dockerfile` can be used to build a standalone image, but the Dev Container workflow is the primary supported path for VS Code.

## Attribution

- Implementation: Leunar Kalludra
- Research reference: *Möller et al.* (ICML 2025) ([paper][paper])

[paper]: https://proceedings.mlr.press/v267/moller25a.html "Adversarial Inputs for Linear Algebra Backends (ICML 2025)"
