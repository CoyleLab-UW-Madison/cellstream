# Tutorial 01 — Interactive FFT Frequency Barcodes & Time-Resolved CWT Overlay

**Video walkthrough:** [tutorial_01_fft_and_cwt_barcodes.mp4](./tutorial_01_fft_and_cwt_barcodes.mp4)

This folder contains everything needed to run the Tutorial 01 MinE/MinD frequency-barcoding workflow (`example_timeseries_mini_0.tif`, `361` frames, `Ch 0 = MinE`, `Ch 1 = MinD`) across all three `cellstream` interfaces: **GUI**, **Python**, and **declarative `.toml` CLI**.

## Contents

- `tutorial_01_fft_and_cwt_barcodes.mp4` — Call-and-Response GUI tutorial video (`1920×1080`, 30 fps)
- `example_timeseries_mini_0.tif` & `example_timeseries_mini_0_masks.tif` — Symlinks to raw movie and cell masks
- `run_tutorial_01.py` — Standalone Python analysis (**beyond the GUI video**: adds per-cell dominant frequency mapping, stoichiometry vs. frequency scatter, and CWT trajectories) + `--gui` interactive launcher
- `tutorial_01_pipeline.toml` & `tutorial_01_hooks.py` — Declarative CLI pipeline (`ingest` → `vocoder` → `fft` → `cwt` → `custom` plotting hook)
- `record_tutorial_01_video.py` — Headless `napari-cellstream` automation script that rendered `tutorial_01_fft_and_cwt_barcodes.mp4`

## Three Ways to Run

### 1. Interactive GUI (`napari-cellstream`)
Watch [tutorial_01_fft_and_cwt_barcodes.mp4](./tutorial_01_fft_and_cwt_barcodes.mp4) (`Open Movie` in `Auto` mode with live `dt: 1.00 s`, `Shift + Click` pixel inspection, `Sync Band -> Transforms`, False-Color Spectra, clean 4D CWT `freq`-over-`amp` overlay, and `Write to Zarr` / `Export .toml`) or launch `napari` preloaded in grayscale contrast `(132, 860)` on `Channel 1 (MinD)`:

```bash
python run_tutorial_01.py --gui
```

### 2. Python Script (Full Field + Post-GUI Single-Cell Analysis)
Reproduces GUI FFT + False-Color Spectra + GPU CWT, then extracts single-cell stats against `example_timeseries_mini_0_masks.tif`:

```bash
python run_tutorial_01.py
```

Outputs in `./outputs/`:
- `tutorial_01_cwt.zarr` — Full-field CWT arrays (`amp`, `freq`, `z_score`)
- `tutorial_01_summary.png` — 4-panel GUI summary (Raw MinD, FFT Slice, False-Color Barcode, CWT Overlay)
- `tutorial_01_single_cell_summary.csv` — Per-cell frequency, Z-score, MinE/MinD stoichiometry, phase offset & CWT metrics
- `tutorial_01_single_cell_barcodes.png` — 4-panel post-GUI single-cell plot (frequency map, distribution, stoichiometry scatter, CWT ridges)

### 3. Declarative `.toml` CLI Pipeline

```bash
python -m cellstream.cli run tutorial_01_pipeline.toml --dry-run
python -m cellstream.cli run tutorial_01_pipeline.toml
```

Outputs in `./outputs/toml_pipeline/`:
- `example_timeseries_mini_0.zarr` — Shared Zarr workspace with `raw_timeseries`, `vocoder/*`, `fft/*`, and `cwt/*`
- `example_timeseries_mini_0_cells.parquet` (or `.csv`) & `high_snr_barcode_cells.parquet` (or `.csv`)
- `toml_vocoder_diagnostics.png` — 4-panel Phase Vocoder frequency, SNR, phase offset & stoichiometry plot
