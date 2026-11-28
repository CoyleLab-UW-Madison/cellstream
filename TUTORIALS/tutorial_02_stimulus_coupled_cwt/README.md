# Tutorial 02 — Stimulus-Induced Co-Oscillation & Carrier-Locked CWT

**Video walkthrough:** [tutorial_02_stimulus_coupled_cwt.mp4](./tutorial_02_stimulus_coupled_cwt.mp4)

This tutorial uses the registered stimulus dataset `timeseries_for_cwt.tif` (`261` frames, `3` channels: `Ch 0 = minD carrier`, `Ch 1 = pkc_activity`, `Ch 2 = pka_activity`) across all three `cellstream` workflows (**GUI**, **Python**, and **declarative `.toml` CLI**).

## Contents

- `tutorial_02_stimulus_coupled_cwt.mp4` — Call-and-Response GUI tutorial video (`1920×1080`, 30 fps)
- `timeseries_for_cwt.tif` & `timeseries_masks_for_cwt.tif` — Symlinks to the 3-channel movie and dynamic track masks
- `downstream_single_cell_analysis.py` — Post-GUI (or standalone) single-cell extraction producing time-course curves, fold-change summaries, and a 4-panel deep-dive figure (+ `--gui` interactive launcher)
- `tutorial_02_pipeline.toml` & `tutorial_02_hooks.py` — Declarative CLI pipeline (`ingest` → `coupled_cwt` → pixelwise `cwt` with `beta=6` → `custom` report hook)
- `record_tutorial_02_video.py` — Headless `napari-cellstream` automation script that rendered `tutorial_02_stimulus_coupled_cwt.mp4`

## Three Ways to Run

### 1. Interactive GUI (`napari-cellstream`)
Watch [tutorial_02_stimulus_coupled_cwt.mp4](./tutorial_02_stimulus_coupled_cwt.mp4) or launch `napari` preloaded in grayscale contrast `(150, 1550)` on `Channel 0 (minD)`:

```bash
python downstream_single_cell_analysis.py --gui
```

Key GUI steps covered in the video:
1. Click **Open Movie** (`Auto` mode, auto-detected `dt: 3.00 s`) and compare constitutive `Channel 0 (minD)` vs. agonist-activated `Channel 2 (PKA)` at `frame ~61`.
2. `Shift + Click` clean pixel `(131, 98)` to examine Time, FFT (`~70 mHz`), and CWT (`beta = 60`).
3. Lower Morse wavelet `beta` (`60 → 6`) in **Spectrum Settings** for sharper onset timing.
4. Run GPU **Generate CWT Features** (`carrier_channel = 0`, `scales 30–90`, `blocks = 64`), outputting clean 4D `(T, C, Y, X)` viewer overlays.
5. Clear the 4D CWT layers, double-click `0 → amp` (`cyan`) and `2 → amp` (`magenta`, `additive`) in **Results History**, and export via **Write to Zarr** (`./outputs/cwt_stimulus_result.zarr`) and **Export .toml** (`./outputs/tutorial_02_gui_export.toml`).

### 2. Python Post-GUI / Standalone Single-Cell Analysis
Reads `./outputs/cwt_stimulus_result.zarr` if present (or computes it cleanly if run standalone):

```bash
python downstream_single_cell_analysis.py
```

Outputs in `./outputs/`:
- `single_cell_stimulus_trajectories.csv` — Time-resolved CWT amplitude & Z-score per cell and channel
- `single_cell_fold_change_summary.csv` — Pre- vs. post-agonist amplitude fold changes (`Cell 6` `minD = 0.99×` vs. `PKA = 4.92×`)
- `single_cell_stimulus_response.png` — 3-channel single-cell CWT amplitude curves
- `single_cell_coupling_deep_dive.png` — 4-panel spatial PKA fold-change map, channel bar comparison, `PKA` Z-score kymograph & carrier ridge stability

### 3. Declarative `.toml` CLI Pipeline

```bash
python -m cellstream.cli run tutorial_02_pipeline.toml --dry-run
python -m cellstream.cli run tutorial_02_pipeline.toml
```

Outputs in `./outputs/toml_pipeline/`:
- `timeseries_for_cwt.zarr` — Shared Zarr store with `raw_timeseries`, `masks`, `coupled_cwt/*`, `wave_enhanced_4ch`, and pixelwise `beta=6` `cwt/*`
- `timeseries_for_cwt_coupling_cells.parquet` (or `.csv`) & `agonist_responder_summary.parquet` (or `.csv`)
- `toml_coupled_responder_report.png` — 4-panel Morlet lock-in amplitude, coupled PKA peak/coherence bar chart & pre/post cyan+magenta composites
