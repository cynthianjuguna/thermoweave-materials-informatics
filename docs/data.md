# Data dictionary

## Raw archives

The full edition has one NPZ per material case. For example, fields/s00_fibrous_p50_r16.npz represents seed zero, the x-elongated family, 50% high-conductivity phase and high/low contrast 16. All main fields use 32 voxels per axis. Load with NumPy and allow_pickle=False.

| Key | Shape | Interpretation |
|---|---|---|
| phase | 32 × 32 × 32 | Boolean indicator with true for the more conductive phase |
| corrector | 3 × 32 × 32 × 32 | Float32 periodic solution for each loading direction |
| flux | 3 × 3 × 32 × 32 × 32 | Float32 local field, indexed by loading direction, face normal and x,y,z |
| tensor | 3 × 3 | Float64 response indexed by face normal first and loading direction second |
| contrast | scalar | High-phase conductivity divided by low-phase conductivity |

The flux mean must be transposed to recover the tensor. Primary calculations were performed in float64. Archive fields use float32 to reduce storage. The individual-run CLI writes full precision and saves phase.npy separately.

```python
import numpy as np

with np.load("fields/s00_fibrous_p50_r16.npz", allow_pickle=False) as d:
    q = d["flux"].astype(float)
    K = q.mean(axis=(2, 3, 4)).T
    np.testing.assert_allclose(K, d["tensor"], rtol=0, atol=1e-6)
    print("Applied x gradient, mean response", K[:, 0])
```

## Tables in results/

| File | Contents |
|---|---|
| directions.csv | 432 directional records. Only the morphology descriptors, phi and contrast are model inputs. Flux statistics and iteration counts are outputs. |
| tensors.csv | 144 full tensors, eigenvalue extrema, anisotropy ratio, normalized conservation and work errors |
| paired.csv | 36 paired contrasts by fraction, ratio, direction and orientation |
| residuals.json | Relative PCG residuals, in load order x, y, z |
| reference.csv | 12 laminate checks and four independent direct comparisons. For direct rows axis stores the realization ID. |
| sensitivity.csv | 27 analytical derivatives and central-difference controls |
| refinement.csv | 36 tensor summaries for nine fixed geometries and four grids. The first relative change is undefined. |
| predictions.csv | Out-of-fold predictions for each directional row under two outer group designs |
| metrics.csv | MAE, RMSE, largest absolute error, percentage error and coefficient of determination |
| folds.csv | Selected penalties, inner error and outer error for each learned model and held group |
| challenge.csv | Independent tilted test descriptors, predicted and computed responses and off-diagonal Kxy |
| designs.csv | Nine designs at contrast 16, minimum observed Kxx, concentration indicator and nondominated flag |
| slices.npz | Small midplane images to regenerate the first figure in the source-only edition |
| audit.json | Archived field count, total compressed field bytes and maximum validation errors |
| sha256.json | Checksums for the 144 original NPZ files |

Every structure, field and measurement in the package is synthetic. There are no credentials, external data downloads or Materials Project API requirements.
