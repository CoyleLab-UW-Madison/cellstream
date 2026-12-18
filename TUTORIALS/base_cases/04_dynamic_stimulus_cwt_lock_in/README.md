# Base Case 04: Dynamic Stimulus `split_at` CWT and Spatial Lock-In

## Biological Overview

This tutorial analyzes an acute agonist-stimulation experiment (`timeseries_for_cwt.tif`, `261 x 3 x 192 x 183`, `dt = 3.00 s`) paired with dynamic single-cell segmentation masks (`timeseries_masks_for_cwt.tif`):

- **Channel 0 (`MinD` carrier):** Genetically encoded oscillatory carrier (`30 to 95 mHz`).
- **Channels 1 and 2 (signaling reporters):** Downstream biosensors that couple to the carrier wave after agonist addition at **frame 61** (~183 s).

Two core `cellstream` mechanisms are demonstrated:

1. **Seam-safe `split_at = 61` CWT:** The wavelet transform and temporal lock-in smoothing run independently on frames `[0, 61)` and `[61, 261)`, preventing large post-stimulus transients from bleeding backward across the stimulation boundary.
2. **Carrier-Weighted Spatial Lock-In:** Pixel-level complex phasors are weighted by local carrier amplitude and coherently averaged within each cell mask before taking the magnitude, suppressing random-phase baseline shot noise and sharpening the stimulus-evoked step response.

## Declarative CLI Pipeline

Run the canonical minimal pipeline (`pipeline.toml`, corresponding to built-in preset `dynamic_cwt_lock_in`):

```bash
cellstream run pipeline.toml
# or
python -m cellstream.cli run pipeline.toml
```

This streams the movie in compact mode (`output_mode = "compact"`), performs automatic lag alignment (`lag_align`), runs the split CWT with Spatial Lock-In (`cwt`), and writes a compact `.zarr` store plus the single-cell trajectory table (`timeseries_for_cwt_cwt_cells.parquet`, or `.csv` when no parquet engine is installed) under `./outputs/dynamic_cwt/`.

## Interactive `napari-cellstream` GUI Assembly

### Option A: One-Click Built-In Preset
1. Open napari (`napari` or `python run_tutorial_04.py --gui`) and launch `Plugins -> napari-cellstream: cellstream spectral analyzer`.
2. Load `../../../examples/cwt/timeseries_for_cwt.tif` via **Open Movie** and load `../../../examples/cwt/timeseries_masks_for_cwt.tif` as a `Labels` layer (or launch via `python run_tutorial_04.py --gui`). Verify `dt (s)` reads `3.00`.
3. Click **`Load / Apply .toml`** -> **`Starter Presets (.toml)`** -> **`04 - Dynamic Stimulus CWT + Lock-In`** (`dynamic_cwt_lock_in`), set `min_freq_mhz = 30.0`, `max_freq_mhz = 95.0`, and `split_at = 61`, and click Apply (or select **Load `.toml` file...** to load `./pipeline.toml` directly).

### Option B: Step-by-Step Manual Assembly
1. `Shift + Click` an oscillating cell in the **Pixel Inspector** to inspect the `30 to 95 mHz` carrier ridge, then click **`Sync Band -> Transforms`**.
2. Open the **`Spectral`** tab -> **`CWT Features`**: check **`use frequency (mHz)`**, set `30.0` to `95.0 mHz`, `carrier_channel = 0`, `split_at = 61`, enable Lock-In, and click **`Generate CWT Features`**.
3. Open **`Masks & Aggregate`** -> **`Extract Single-Cell Data`** to aggregate Spatial Lock-In trajectories over `timeseries_masks_for_cwt`, inspect results in **`Explore Cells`**, and click **`Export .toml`** to reproduce the CLI config.

## Files in This Folder

- [pipeline.toml](./pipeline.toml) — Canonical minimal declarative pipeline (`dynamic_cwt_lock_in`).
- [run_tutorial_04.py](./run_tutorial_04.py) — Linear typed Python script (`--gui` launches napari).
- [tutorial_04.ipynb](./tutorial_04.ipynb) — Executed interactive Jupyter notebook with inline figures.
