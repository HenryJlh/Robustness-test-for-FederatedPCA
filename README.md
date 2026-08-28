# Robustness Test for Federated PCA

Notebook experiments on **principal component analysis under a federated split**, and on how
robust the resulting subspace is when the input images are degraded. Originally an SRTP
undergraduate research project (spring/summer 2022).

The question driving the experiments: if PCA is computed across several clients that never
share raw samples, how much recognition accuracy is lost relative to centralised PCA — and
does the federated subspace degrade faster when inputs are noisy?

## Notebooks

| Notebook | What it does |
|---|---|
| `average_figure_recognition.ipynb` | Baseline centralised PCA on MNIST. Builds the eigen-digit basis, projects/reconstructs, and classifies by nearest neighbour in the subspace (Euclidean `dist_metric`). Also sweeps the number of components needed to preserve a target variance ratio. |
| `Fed PCA experiment.ipynb` | Federated PCA on MNIST. Each client computes local statistics (`client_P` local covariance, `client_AP` local projection), and the server aggregates them under several schemes — `P_COV` (sum client covariances, then `eigh`), `AP_Stack` (vertically stack client projections, then `eigh`), and `AP_COV`. Compares the aggregated subspaces against the centralised baseline. |
| `PCA robustness test.ipynb` | Robustness study on a face dataset (eigenfaces). Reads images with `read_images()`, builds the PCA basis, and inspects reconstruction and nearest-neighbour recognition as the input degrades. Emits `python_pca_eigenfaces.png`. |

## Method

1. **Flatten** each image into a row of the data matrix (`as_row_matrix`).
2. **Decompose** — mean-centre, form the covariance (or Gram matrix when `n < d`), take `numpy.linalg.eigh`, keep the top-`k` eigenvectors. `get_number_of_components_to_preserve_variance` picks `k` from a variance threshold.
3. **Aggregate** (federated case only) — combine per-client covariances or per-client projections on the server without moving raw samples.
4. **Classify** — `project` into the subspace, then nearest neighbour under Euclidean distance; `reconstruct` for the visual comparisons.

## Requirements

```
numpy
matplotlib
scipy
imageio
Pillow
```

## Datasets (not included)

- **MNIST** — the raw IDX archives (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-*`), read directly with `gzip`.
- **Face dataset** — an ORL/AT&T-style set of per-subject image folders, loaded by `read_images()`.

## Known limitations

- Dataset paths are **hardcoded absolute Windows paths** (e.g. `C:/Users/.../minst数据集/`). Repoint them before running.
- No `requirements.txt`, no seeding, and results are read off inline plots rather than written to a metrics file.
- The eigendecomposition is dense and in-memory, so it does not scale past small image sets.

## Status

Archived coursework/research code, unmaintained since 2024. Kept for reference.
