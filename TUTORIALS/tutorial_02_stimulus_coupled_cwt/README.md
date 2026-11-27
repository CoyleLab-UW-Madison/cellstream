# Tutorial 02 — Stimulus-Induced Co-Oscillation & Carrier-Locked CWT

**Video walkthrough:** [tutorial_02_stimulus_coupled_cwt.mp4](./tutorial_02_stimulus_coupled_cwt.mp4)

This tutorial uses the registered stimulus dataset `timeseries_for_cwt.tif` (`261` frames, `3` channels: `Ch 0 = minD carrier`, `Ch 1 = pkc_activity`, `Ch 2 = pka_activity`) to show how CWT resolves time-varying agonist-induced signaling coupled to a constitutive oscillatory carrier, and how to export results for single-cell trajectory quantification.

## Contents

- `tutorial_02_stimulus_coupled_cwt.mp4` — Call-and-Response GUI tutorial video (`1920×1080`, 30 fps)
- `timeseries_for_cwt.tif` — Symlink to the 3-channel registered stimulus movie (`(261, 3, 192, 183)`)
- `timeseries_masks_for_cwt.tif` — Symlink to dynamic single-cell track masks (`(261, 192, 183)`)
- `downstream_single_cell_analysis.py` — Loads the Zarr store exported by GUI **Write to Zarr** (or computes it if run standalone), extracts per-cell CWT trajectories with `extract_cwt_cellstreams`, and outputs `outputs/single_cell_stimulus_trajectories.csv` and `outputs/single_cell_stimulus_response.png`
- `record_tutorial_02_video.py` — Headless `napari-cellstream` automation script that rendered `tutorial_02_stimulus_coupled_cwt.mp4`

## Interactive GUI Workflow Summary

1. **Constitutive Carrier vs. Stimulus Responder (`Grayscale`)**: Open `timeseries_for_cwt.tif`, inspect `Channel 0 (minD)` (`(150, 1550)`, `16 fps`) to verify continuous oscillations throughout the movie, then switch to `Channel 2 (PKA)` (`(11500, 31000)`) and observe co-oscillations erupting after agonist addition (`frame ~61`).
2. **Pixel Inspector (`Shift + Click`)**: Inspect clean pixel `(131, 98)` across **Time**, **FFT** (`~70 mHz` shared carrier frequency), and **CWT (`gmw`, `beta = 60`)**.
3. **Tune Wavelet `beta` (`60 → 6`)**: Lower `beta` in **Spectrum Settings** so the Generalized Morse Wavelet sharpens in time, pinpointing the crisp `frame 61` PKA activation onset.
4. **Carrier-Locked Whole-Field CWT**: In **Generate CWT features**, set `min_scale = 30`, `max_scale = 90`, `carrier_channel = 0`, `blocks = 64`, `use_gpu = True` (inheriting `beta = 6`) and run CWT.
5. **Power Onset & Dual-Color Additive Composite**: View constitutive `amp` on `Channel 0` vs. agonist turn-on on `Channel 2`, then clear the 5D stack, double-click `0 → amp` (`cyan`) and `2 → amp` (`magenta`, `additive` blending) in **Results History**, and play through `frame 61`.
6. **Export to Zarr**: Select `CWT_Result_1` and click **Write to Zarr** (`./outputs/cwt_stimulus_result.zarr`), then run downstream single-cell analysis:

```bash
python downstream_single_cell_analysis.py
```
