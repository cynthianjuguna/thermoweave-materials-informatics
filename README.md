# ThermoWeave • Thermal transport in digital composites

What changes when we rearrange a fixed amount of conducting material? This project computes a full 3 × 3 effective thermal-conductivity tensor from a binary voxel map, checks the result against reference problems, and tests how well a smaller set of image measurements predicts directional conductivity.

![Three matched phase maps and flux slices](figures/microstructure.png)

**At 50% conducting phase and 16:1 conductivity contrast**, the mean relative x conductivity went from 5.17 in the isotropic family to 6.83 for x-aligned structures and 3.83 for structures extended in the yz plane. The differences are estimates for the specified synthetic structures. They are not measurements of a named material.

[Six-page report](ThermoWeave_Report.pdf) · [Derivations](docs/methods.md) · [Data dictionary](docs/data.md) · [Review exercises](docs/review.md)

## Run locally

Use Python 3.12. The commands below work from the extracted project root on macOS and Linux. NumPy, SciPy, Matplotlib and ReportLab are the only direct package dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make quick
python -m therm --family fibrous --size 32 --contrast 16 --phi 0.5 --output local/demo
```

The last command prints the tensor, eigenvalues, material sensitivity and numerical checks. It saves a phase map and full-precision fields. Choose a fresh output directory for each run. To analyze another binary volume, supply an equally spaced 3D NumPy array of zero and one labels.

```bash
python -m therm --input local/demo/phase.npy --contrast 8 --output local/second-contrast
```

The solver assumes periodic continuation of the volume. Inspect unmatched edges and voxel spacing before interpreting data obtained from microscopy. The low phase has unit conductivity. Multiply the normalized tensor by the actual low-phase conductivity only if the phase contrast and model assumptions are appropriate.

## Which download do I need?

- **Full edition** includes 144 compressed field archives. Run `make verify` before changing them. The archive audit checks their SHA-256 digests, geometry, stored fluxes and reconstructed response.
- **GitHub edition** includes all source, tests, tables, representative slices, figures and the report. Use `make reproduce` in a separate working copy to regenerate the full dataset. Allow at least 500 MB free in addition to the Python environment.
- Both editions support `make test quick figures` without regenerating the main study. The quick check creates three small volumes under quick/. The figures target regenerates the report from the included summaries.

## What to review

| Python module | Engineering decision |
|---|---|
| [geometry](therm/geometry.py) | Rank-thresholded periodic Gaussian fields, direction-specific descriptors and matched seeds |
| [solver](therm/solver.py) | Harmonic face coefficients and matrix-free preconditioned conjugate gradients |
| [validation](therm/validation.py) | Independent sparse assembly, exact laminates, refinement and analytical derivatives |
| [informatics](therm/informatics.py) | Grouped nested validation, physically bounded ridge regression, paired uncertainty and design screening |
| [challenge](therm/challenge.py) | Frozen predictions on tilted microstructures at a new contrast and two new volume fractions |
| [audit](therm/audit.py) | Physical and file-integrity checks on the complete archive |
| [tests](tests) | 27 tests for physics, inference and local data import |

## What generalizes?

![Held-out prediction and errors](figures/prediction.png)

Image features reduced the held-seed mean absolute error from 0.368 to 0.048. The same model class gave 0.087 on a separate tilted dataset. New contrast, orientation and phase fraction change together in that experiment. It cannot identify which one accounts for the loss of accuracy. See [benchmark tables](results/metrics.csv) and [tilted predictions](results/challenge.csv).

## Reproduction notes

The baseline used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and ReportLab 4.4.10. The Makefile limits common numerical backends to one thread. The tests use the standard unittest runner. GitHub Actions is configured for a smoke test on Python 3.12. Only local runs have been verified.

Run the full rebuild in a new copy. It replaces generated results and creates a new digest manifest. Preserve the supplied archive for comparison. Digests validate supplied bytes. They need not be identical after rebuilding with a different numerical environment. Inspect numerical residuals, independent reference errors and paired comparisons when comparing research results.

## Scope and provenance

This AI-generated reference implementation was prepared for Cynthia to review, reproduce and extend. All inputs and outcomes are synthetic. It makes no claim of independent authorship, publication, employment experience or experimental validation. Document personal contributions separately. A useful first independent contribution is to implement a finite interfacial resistance and derive a new laminate test before running the study again.
