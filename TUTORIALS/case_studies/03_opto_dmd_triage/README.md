# Case Study 03: Optogenetic DMD Zone Partitioning & PRE/ON/POST Triage

## Biological Question

Digital Micromirror Device (DMD) optogenetics enables patterned light stimulation of selected cells or subcellular regions within an oscillating monolayer. Quantifying optogenetic responses reliably requires two safeguards:

1. **Optical scatter guard-band exclusion**: light diffraction and scattering create a halo around illuminated DMD polygons. Excluding an 8-pixel guard band around the illuminated boundary separates strictly stimulated pixels (`IN_ROI`), unstimulated halves of partially lit cells (`OUT_ROI`), and truly unilluminated neighbor cells (`DARK_CONTROL`) that serve as an internal QC control for stray light or focal drift.
2. **Piecewise epoch Phase Vocoder triage (`PRE` / `ON` / `POST`)**: comparing median frequency (`freq_ratio = f_ON / f_PRE`) and physical amplitude (`amp_ratio = A_ON / A_PRE`) independently inside each stimulation epoch prevents spectral smearing across light-switching transitions and classifies each cell or zone into quantitative response phenotypes (`FM_SPEEDUP`, `AM_DROP_FM_SPEEDUP`, `FM_SLOWDOWN`, `AM_ATTENUATION`, `WAVE_SILENCE`, `NO_CLEAR_EFFECT`).

This case study demonstrates `rasterize_dmd_rois` and `partition_dmd_zones` from `cellstream.workflows.opto_triage` directly on the public monolayer recording `example_timeseries_mini_0.tif` with synthetic Nikon-format DMD polygons and a reversible ON-epoch optogenetic perturbation inside the illuminated zones so it runs completely standalone with zero external files.

## Base Case Built On

- **Base Case `01` (`fm_barcodes_vocoder`)**: `../../base_cases/01_fm_barcodes_and_vocoder/example_timeseries_mini_0.tif` (`361 x 2 x 250 x 250`, Channel 1 = MinD carrier).
- **Attached Masks (from Base Case `02`)**: `../../base_cases/02_biosensor_lock_in_with_masks/example_timeseries_mini_0_masks.tif`.

## How to Run

### 1. Standalone Headless Python Script

```bash
MPLCONFIGDIR=/tmp/mpl python run_case_study_03.py
```

Outputs written to `./outputs/`:
- `case_study_03_opto_dmd_triage.png`: 4-panel diagnostic figure (DMD zone partition with 8-px scatter guard band, `ON - PRE` spatial frequency-shift map, `PRE / ON / POST` zone frequency trajectories, and per-cell amplitude-ratio vs. frequency-ratio triage scatter).
- `case_study_03_triage_summary.csv`: Per-cell `PRE`, `ON`, and `POST` frequencies, amplitudes, ratios, spatial zone assignment, and triage phenotype calls.

### 2. Interactive Executed Notebook

Open [case_study_03.ipynb](./case_study_03.ipynb) to run each step interactively with inline diagnostic plots.
