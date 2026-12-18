# Base Case 02: Biosensor Lock-In with Attached Masks

This tutorial demonstrates quantitative single-cell **Spatial Lock-In** demodulation using external cell segmentation masks (`example_timeseries_mini_0.tif` + `example_timeseries_mini_0_masks.tif`, `361 x 2 x 250 x 250`, `dt = 1.00 s`, Channel 1 = MinD carrier, Channel 0 = MinE / biosensor readout).

## Biological Overview

When measuring a wave-coupled signaling reporter or biosensor in a second fluorescence channel, the biologically informative oscillation is often superimposed on a bright, non-oscillating cytosolic baseline and shot noise. Averaging fluorescence across an entire cell mask cancels traveling waves because opposite poles oscillate out of phase.

`cellstream` resolves this in two steps:
1. **Fourier channel lag alignment (`lag_align`)**: Removes sub-frame sequential acquisition delays (`channel_delays_s`) between channels in Fourier space so hardware timing offsets do not corrupt biological phase measurements.
2. **Carrier-Weighted Spatial Lock-In (`fft` with `vocoder = true`, `lock_in = true`)**: Demodulates every pixel in the biosensor channel against the local MinD carrier frequency and phase, then averages the signed Cartesian phasors `(X, Y)` across each attached cell mask weighted by the local carrier wave amplitude. Coherent biological coupling adds constructively across the cell while incoherent noise averages toward zero, returning both coupling amplitude (`lock_in_mean`) and carrier-relative phase lag (`lock_in_phase_mean`).

## Files in This Folder

| File | Purpose |
| :--- | :--- |
| [pipeline.toml](./pipeline.toml) | Minimal declarative CLI pipeline (`lag_align` + `fft`, `output_mode = "compact"`). |
| [run_tutorial_02.py](./run_tutorial_02.py) | Step-by-step typed Python script mirroring `pipeline.toml`, plus `--gui` napari launcher. |
| [tutorial_02.ipynb](./tutorial_02.ipynb) | Executed narrative Jupyter notebook with inline diagnostic figures and CLI parity check. |
| [tutorial_02.mp4](./tutorial_02.mp4) | Companion screen-capture walkthrough in `napari-cellstream`. |

## Quick Start (CLI and Python)

Run the declarative TOML pipeline directly from this folder:

```bash
cellstream run pipeline.toml
```

Or invoke the CLI module explicitly in a conda environment:

```bash
python -m cellstream.cli run pipeline.toml
```

Run the equivalent step-by-step Python script (outputs written to `./outputs/`):

```bash
python run_tutorial_02.py
```

Launch `napari` with `SpectralWidget` and both the movie and attached masks preloaded:

```bash
python run_tutorial_02.py --gui
```

## Interactive `napari-cellstream` GUI Workflow

You can assemble this workflow manually inside `napari-cellstream` and export a reproducible `.toml` that matches `pipeline.toml`:

1. **Open the movie**: Click **Open Movie** (`Auto` or `In-Memory`) and select `../../../examples/images/example_timeseries_mini_0.tif` (or launch via `python run_tutorial_02.py --gui`). Confirm the `dt` chip reads `1.00 s`.
2. **Attach external segmentation masks**:
   - Open the **Masks & Aggregate** tab and choose **Attach Masks**.
   - Select **From File (TIFF / PNG / NPY)**, browse to `../../../examples/masks/example_timeseries_mini_0_masks.tif`, and click **Attach Masks to Workspace**.
3. **Align inter-channel camera delays**:
   - Open the **Preprocess** tab and choose **Lag Align Channels**.
   - Set the reference channel to `1` (MinD carrier) and click **Lag-Align Channels (Fourier)**.
4. **Compute Phase Vocoder + Spatial Lock-In maps**:
   - Open the **Spectral** tab and choose **FFT Features**.
   - Check **use frequency (mHz)** and set `min_freq_mhz = 16.0`, `max_freq_mhz = 85.0`.
   - Enable **Query Carrier Features (2D Maps)**, set **carrier channel** to `1`, keep **use phase vocoder (sub-bin + CFAR)** enabled, and check **return lock-in**.
   - Click **Generate FFT Features**.
5. **Aggregate per-cell Lock-In profiles**:
   - Open **Masks & Aggregate -> Extract Single-Cell Data** with the FFT result highlighted in **Results History** and click **Extract Single-Cell Data**.
   - Click **Explore Cells** to inspect single-cell coupling amplitudes, phase lags, and bidirectional FOV cell traces.
6. **Reproduce `pipeline.toml` or apply the built-in preset**:
   - Highlight the Workspace root in **Results History** and click **Export .toml** to export a reproducible `cellstream run` pipeline matching [pipeline.toml](./pipeline.toml).
   - To run the same recipe in one click after opening a movie and attaching masks, click **Load / Apply .toml -> Starter Presets (.toml) -> 02 - Biosensor Lock-In (Attached Masks)** (CLI preset ID: `biosensor_lock_in`, configurable via `cellstream init biosensor_lock_in`).

## Expected Outputs

- `./outputs/biosensor_lock_in/example_timeseries_mini_0.zarr`: Compact Zarr store (`~6.9 MB`, timeseries omitted) containing `fft/*` maps, attached `masks`, `cell_traces`, and embedded `tables/fft_cells`.
- `./outputs/biosensor_lock_in/example_timeseries_mini_0_fft_cells.parquet` (or `.csv` fallback if `pyarrow` is absent): Single-cell Phase Vocoder and Spatial Lock-In summary table.
- `./outputs/tutorial_02_lock_in_diagnostic.png`: 3-panel summary figure from `run_tutorial_02.py`.
