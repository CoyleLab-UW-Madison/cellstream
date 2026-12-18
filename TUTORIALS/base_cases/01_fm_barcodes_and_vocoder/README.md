# Base Case 01: Mask-Free FM Barcodes and Phase Vocoder

This tutorial introduces mask-free single-cell oscillation profiling on a two-channel MinDE traveling-wave movie (`example_timeseries_mini_0.tif`, `361 x 2 x 250 x 250`, `dt = 1.00 s`, Channel 0 = MinE, Channel 1 = MinD carrier).

## Biological Overview

Each MinDE-expressing cell establishes a distinct, stable traveling-wave oscillation frequency determined by its local MinD-to-MinE stoichiometry and geometry. Because neighboring cells oscillate at slightly different frequencies in the `16-85 mHz` band, the carrier frequency field itself acts as a spatial **FM barcode**.

Using the 2-subwindow Hann **Phase Vocoder** (`vocoder = true`), `cellstream` resolves sub-bin pixelwise oscillation frequencies (`mHz`) together with main-lobe-excluded CFAR spectral SNR (`queried_z_score`) and carrier-locked complex demodulation (`lock_in`). Adjacent cells with sharp frequency cliffs are then separated directly from the MinD carrier frequency landscape via iso-frequency domain segmentation (`segment_domains` / `cs.segment_fm_barcodes`), without requiring Cellpose or manual cell masks.

## Files in This Folder

| File | Purpose |
| :--- | :--- |
| [pipeline.toml](./pipeline.toml) | Minimal declarative CLI pipeline (`fft` + `segment_domains`, `output_mode = "compact"`). |
| [run_tutorial_01.py](./run_tutorial_01.py) | Step-by-step typed Python script mirroring `pipeline.toml`, plus `--gui` napari launcher. |
| [tutorial_01.ipynb](./tutorial_01.ipynb) | Executed narrative Jupyter notebook with inline diagnostic figures and CLI parity check. |
| [tutorial_01.mp4](./tutorial_01.mp4) | Companion screen-capture walkthrough in `napari-cellstream`. |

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
python run_tutorial_01.py
```

Launch `napari` with `SpectralWidget` and `example_timeseries_mini_0.tif` preloaded:

```bash
python run_tutorial_01.py --gui
```

## Interactive `napari-cellstream` GUI Workflow

You can assemble this workflow manually inside `napari-cellstream` and export a reproducible `.toml` that matches `pipeline.toml`:

1. **Open the movie**: Click **Open Movie** (`Auto` or `In-Memory`) and select `../../../examples/images/example_timeseries_mini_0.tif` (or launch via `python run_tutorial_01.py --gui`). Confirm the `dt` chip reads `1.00 s`.
2. **Inspect a carrier pixel (optional)**: `Shift+Click` an oscillating cell in the canvas to inspect its time trace and power spectrum in the **Pixel Inspector**, then click **Sync Band -> Transforms** to populate the `mHz` search window.
3. **Run Phase Vocoder + Lock-In FFT**:
   - Open the **Spectral** tab and choose **FFT Features**.
   - Check **use frequency (mHz)** and set `min_freq_mhz = 16.0`, `max_freq_mhz = 85.0`.
   - Enable **Query Carrier Features (2D Maps)**, set **carrier channel** to `1` (MinD), keep **use phase vocoder (sub-bin + CFAR)** enabled, and check **return lock-in**.
   - Click **Generate FFT Features**.
4. **Auto-segment FM barcode domains**:
   - Open the **Masks & Aggregate** tab and choose **FM Auto-Segment (2D)**.
   - Set **carrier channel** to `1` and click **Auto-Segment FM Barcodes**.
   - Inspect the resulting `FM_Masks` Labels layer and double-click the single-cell table in **Results History** (or click **Explore Cells**) to browse single-cell spectra and lock-in phase lags.
5. **Reproduce `pipeline.toml` or apply the built-in preset**:
   - Highlight the Workspace root in **Results History** and click **Export .toml** to write a reproducible `cellstream run` configuration equivalent to [pipeline.toml](./pipeline.toml).
   - To run the same recipe in one click on any newly opened movie, click **Load / Apply .toml -> Starter Presets (.toml) -> 01 - Mask-Free FM Barcodes + Phase Vocoder** (CLI preset ID: `fm_barcodes_vocoder`, configurable via `cellstream init fm_barcodes_vocoder`).

## Expected Outputs

- `./outputs/fm_barcodes/example_timeseries_mini_0.zarr`: Compact Zarr store (`~6.9 MB`, timeseries omitted) containing `fft/raw_timeseries/*` maps, auto-segmented `masks`, `cell_traces`, and embedded `tables/fft_cells`.
- `./outputs/fm_barcodes/example_timeseries_mini_0_fm_masks.tif`: 2D integer label mask of iso-frequency oscillatory domains.
- `./outputs/fm_barcodes/example_timeseries_mini_0_fft_cells.parquet` (or `.csv` fallback if `pyarrow` is absent): Single-cell frequency, CFAR Z-score, amplitude, and Spatial Lock-In summary table.
- `./outputs/tutorial_01_fm_barcodes_diagnostic.png`: 3-panel summary figure from `run_tutorial_01.py`.
