# Base Case 03: Dual-Phase 2x2 Unmixing (Front Seat vs Back Seat)

This tutorial demonstrates closed-form **2x2 oblique phase-division unmixing** of two wave-coupled PKA biosensor configurations sharing a single GFP readout channel (`PKA_GFP_475`) across two OME-TIFF datasets in `./data/` and `./masks/`:

- `data/front_seat_pka_2ch.ome.tif` (`241 x 2 x 240 x 240`, `dt = 2.00 s`, `MinD_555`, `PKA_GFP_475`, embedded OME camera delays `[0.0, 0.0659]` s) + `masks/front_seat_pka_2ch_masks.tif` (`54` cells)
- `data/back_seat_pka_3ch.ome.tif` (`193 x 3 x 240 x 240`, `dt = 2.50 s`, `MinD_555`, `PKA_GFP_475`, `MinE_DAPI`, embedded OME camera delays `[0.0, 0.0659, 0.1569]` s) + `masks/back_seat_pka_3ch_masks.tif` (`28` cells)

## Biological Overview

A MinDE traveling wave offers two distinct, phase-separated riding seats within each wave cycle: the **Front Seat** (synchronous with the MinD carpet at `0 deg`) and the **Back Seat** (recruited to the trailing MinE ring around `-34 deg`). Because both seats are non-orthogonal (`cos(-34 deg) = 0.83`), a raw in-phase Lock-In projection (`X`) experiences substantial bleed-through from Back Seat cargo into the Front Seat channel.

`cellstream` separates both seats cleanly in three stages:
1. **Fourier camera-delay compensation (`lag_align`)**: Automatically reads the exact exposure-midpoint delays embedded in OME metadata (`65.9 ms` for `PKA_GFP_475`, `156.9 ms` for `MinE_DAPI`) and shifts channels in Fourier space so hardware acquisition lag does not bias phase angles.
2. **Phase Vocoder + Spatial Lock-In (`fft` with `vocoder = true`, `lock_in = true`)**: Extracts carrier-amplitude-weighted single-cell Cartesian Lock-In phasors `(lock_in_x, lock_in_y)` over `15-65 mHz`.
3. **Closed-form 2x2 oblique unmixing (`dual_phase_unmix` / `cs.unmix_dual_phase`)**: Inverts the `2 x 2` phase-projection matrix `[[cos(theta_1), cos(theta_2)], [sin(theta_1), sin(theta_2)]]` to orthogonalize Front Seat (`seat_1_amp`) and Back Seat (`seat_2_amp`) amplitudes with an analytical variance inflation factor (`VIF = 1 / |sin(theta_2 - theta_1)| = 1.79` at `34 deg`). When a third channel records live MinE (`back_seat_pka_3ch`), the same operator supports live per-cell second-carrier calibration (`dual_phase_unmix_live_3ch`) guarded by `min_sep_deg = 10.0`.

## Files in This Folder

| File | Purpose |
| :--- | :--- |
| [pipeline.toml](./pipeline.toml) | Minimal declarative CLI pipeline (`lag_align` + `fft` + `dual_phase_unmix`, `output_mode = "compact"`). |
| [run_tutorial_03.py](./run_tutorial_03.py) | Step-by-step typed Python script processing both datasets plus live 3-channel Ch2 unmixing, with `--gui` launcher. |
| [tutorial_03.ipynb](./tutorial_03.ipynb) | Executed narrative Jupyter notebook with inline 2-panel comparison plots and CLI parity verification. |
| [tutorial_03.mp4](./tutorial_03.mp4) | Companion screen-capture walkthrough in `napari-cellstream`. |

## Quick Start (CLI and Python)

Run the declarative TOML pipeline across both movies in `./data/` directly from this folder:

```bash
cellstream run pipeline.toml
```

Or invoke the CLI module explicitly in a conda environment:

```bash
python -m cellstream.cli run pipeline.toml
```

Run the equivalent step-by-step Python script (including live 3-channel Ch2 MinE unmixing):

```bash
python run_tutorial_03.py
```

Launch `napari` with `SpectralWidget` and both OME-TIFF movies and masks preloaded:

```bash
python run_tutorial_03.py --gui
```

## Interactive `napari-cellstream` GUI Workflow

You can assemble this workflow manually inside `napari-cellstream` and export a reproducible `.toml` that matches `pipeline.toml`:

1. **Open a movie and attach its mask**:
   - Click **Open Movie** (`Auto` or `In-Memory`) and select `data/front_seat_pka_2ch.ome.tif` (or `data/back_seat_pka_3ch.ome.tif`). Confirm the `dt` chip auto-populates from OME metadata (`2.00 s` or `2.50 s`).
   - Open **Masks & Aggregate -> Attach Masks**, select the matching file in `masks/`, and click **Attach Masks to Workspace**.
2. **Compensate OME camera delays**:
   - Open **Preprocess -> Lag Align Channels**, set the reference channel to `0` (`MinD_555`), and click **Lag-Align Channels (Fourier)**.
3. **Compute Phase Vocoder + Lock-In phasors**:
   - Open **Spectral -> FFT Features**, check **use frequency (mHz)** (`min_freq_mhz = 15.0`, `max_freq_mhz = 65.0`), set **carrier channel** to `0`, keep **use phase vocoder (sub-bin + CFAR)** enabled, check **return lock-in**, and click **Generate FFT Features**.
4. **Run 2x2 Dual-Phase Unmixing**:
   - Highlight the FFT entry in **Results History**, open **Spectral -> Dual-Phase Unmix (Pixels)**, set **readout channel** to `1` (`PKA_GFP_475`), **seat 1 angle (deg)** to `0.0`, **seat 2 basis source** to **Fixed Angle** (`-34.0 deg`) — or switch to **Live 2nd Carrier Channel** (`2nd carrier channel = 2`) on `back_seat_pka_3ch` — and click **Unmix Dual-Phase Maps**.
   - Open **Masks & Aggregate -> Extract Single-Cell Data** (or click **Explore Cells**) to inspect `seat_1_amp` vs `seat_2_amp` in Single-Cell Explorer.
5. **Reproduce `pipeline.toml` or apply built-in presets**:
   - Highlight the Workspace root in **Results History** and click **Export .toml** to reproduce [pipeline.toml](./pipeline.toml).
   - Built-in one-click presets under **Load / Apply .toml -> Starter Presets (.toml)**:
     - **03 - Dual-Phase 2x2 Unmix (Fixed -34 deg)** (CLI preset ID: `dual_phase_unmix`)
     - **03b - Dual-Phase 2x2 Unmix (Live 2nd Carrier Ch2)** (CLI preset ID: `dual_phase_unmix_live_3ch`)

## Expected Outputs

- `./outputs/dual_phase_unmix/front_seat_pka_2ch.zarr` and `back_seat_pka_3ch.zarr`: Compact Zarr stores (`~4.9 MB` and `~7.3 MB`, timeseries omitted) containing `fft/*`, `dual_phase/seat_1`, `dual_phase/seat_2`, `dual_phase/vif`, `masks`, `cell_traces`, and embedded `tables/fft_cells`.
- `./outputs/dual_phase_unmix/*_fft_cells.parquet` (or `.csv` fallback if `pyarrow` is absent): Single-cell tables with `seat_1_amp`, `seat_2_amp`, `seat_1_dff_pct`, `seat_2_dff_pct`, `seat_2_theta_deg`, and `vif`.
- `./outputs/tutorial_03_dual_phase_diagnostic.png`: 2-panel comparison of raw Lock-In `(X, Y)` tilted rays vs orthogonalized `(seat_1, seat_2)` coordinates from `run_tutorial_03.py`.
