# Case Study 01: 2D Stoichiometry Manifold & Aclonal Spatial Coherence

## Biological Question

In polyclonal populations expressing two-component MinDE reaction-diffusion oscillators, each cell oscillates at a characteristic frequency that depends on both:

1. **Intrinsic protein stoichiometry (`dF_stoich`)**: the local expression levels of MinD (`D`) and MinE (`E`), captured by the empirical 2D surface `F_ref(D, E)` and the log expression ratio `log2(E / D)`.
2. **Extrinsic microenvironment (`dF_manifold`)**: frequency deviations away from the stoichiometry expectation caused by local cell-cell coupling, mechanical geometry, or tissue-scale gradients.

A key challenge in polyclonal monolayers is distinguishing true intercellular synchronization from clonal relatedness (adjacent sister cells inheriting similar `D` and `E` levels). This case study demonstrates how to:

- Fit a 2D `(D, E) -> Frequency` reference manifold (`cellstream.manifolds.fit_reference_manifold`) and demodulate each cell's frequency into intrinsic (`dF_stoich`) and extrinsic (`dF_manifold`) components (`apply_manifold_demodulation`).
- Quantify Crofton morphology and **aclonal spatial neighborhood coherence** (`c_aclonal`, restricted to neighboring cells whose stoichiometry differs by `|Delta log2(E/D)| > min_stoich_diff`) via `cellstream.workflows.stemcell_manifold.compute_spatial_coherence_and_geometry`.
- Extend the Base Case `01` `.toml` workflow (`fm_barcodes_vocoder`) cleanly with a `[[jobs]] type = "custom"` Python hook (`pipeline_with_hook.toml` + `manifold_hook.py`).

## Base Case Built On

- **Base Case `01` (`fm_barcodes_vocoder`)**: `../../base_cases/01_fm_barcodes_and_vocoder/example_timeseries_mini_0.tif` (`361 x 2 x 250 x 250`, Channel 0 = MinE, Channel 1 = MinD carrier).
- **Attached Masks (from Base Case `02`)**: `../../base_cases/02_biosensor_lock_in_with_masks/example_timeseries_mini_0_masks.tif`.

## How to Run

### 1. Standalone Headless Python Script

```bash
MPLCONFIGDIR=/tmp/mpl python run_case_study_01.py
```

Outputs written to `./outputs/`:
- `case_study_01_manifold_and_coherence.png`: 4-panel diagnostic figure (2D `(D, E)` manifold surface, `log2(E/D)` stoichiometry decomposition, spatial residual map `dF_manifold`, and spatial aclonal coherence map `c_aclonal`).
- `case_study_01_summary.csv`: Per-cell stoichiometry, demodulated frequency shifts, Crofton geometry, and spatial coherence metrics.

### 2. Interactive Executed Notebook

Open [case_study_01.ipynb](./case_study_01.ipynb) in JupyterLab or VS Code to walk through each analysis step interactively with embedded plots.

### 3. Declarative `.toml` Pipeline with a `type = "custom"` Hook

Run the Base Case `01` workflow extended with `./manifold_hook.py:attach_manifold_and_coherence`:

```bash
cellstream run pipeline_with_hook.toml --dry-run
cellstream run pipeline_with_hook.toml
```

This executes Phase Vocoder feature extraction and mask-free FM domain segmentation, then passes the resulting Zarr store and table into `manifold_hook.py` to produce `./outputs/toml_hook/manifold_coherence_cells.parquet` and `./outputs/toml_hook/hook_manifold_summary.png`.
