# Base Case 05: Long-Movie Lazy Streaming, Windowed Vocoder Scout, STFT and FM Tracking

## Biological Overview

This tutorial processes a 22-hour live-cell recording (`u2os_nls_minde_22h.ome.tif`, `9,901 x 240 x 240`, `dt = 8.0 s`, `0.46 um/px`) of U2OS cells expressing nuclear-localized `nls-MinDE`. Over multi-hour timescales, individual cells undergo slow frequency drift, interphase frequency-modulation breathing, mitotic division, and post-mitotic oscillation transitions while slowly photobleaching and migrating across the field of view.

Key `cellstream` capabilities demonstrated here:

1. **Zero-RAM lazy streaming:** `cs.open_stream` and `cs.LazyMovieStream` open multi-hour OME-TIFF recordings without loading full stacks into RAM, supporting single-pixel trace inspection and bounded downsampling.
2. **Rolling high-pass STFT (`detrend_window = 15`):** Removes slow baseline drift before sliding-window spectral demodulation (`10 to 62 mHz`, `n_fft = 256`).
3. **Windowed FM domain segmentation and lineage tracking:** `cs.segment_fm_barcodes_timeseries` segments oscillating cells across rolling temporal windows, and `cs.track_fm_barcodes` links domains in joint `(y, x, f*)` space.

## Declarative CLI Pipeline

Validate or run the canonical minimal pipeline (`pipeline.toml`, corresponding to built-in preset `long_movie_stft_fm`):

```bash
cellstream run pipeline.toml --dry-run
cellstream run pipeline.toml
# or
python -m cellstream.cli run pipeline.toml --dry-run
```

The pipeline chains `ingest` (`downsample_by = 0.5`) -> `windowed_vocoder` (`window_s = 360.0`, `step_s = 180.0`, `10 to 62 mHz`) -> `stft` (`n_fft = 256`, `hop_length = 4`, `detrend_window = 15`, `lock_in = true`) in compact streaming mode (`output_mode = "compact"`).

## Interactive `napari-cellstream` GUI Assembly

### Option A: One-Click Built-In Preset
1. Open napari (`napari` or `python run_tutorial_05.py --gui`) and launch `Plugins -> napari-cellstream: cellstream spectral analyzer`.
2. In **Open Movie**, select **`Lazy Stream`** mode and open `u2os_nls_minde_22h.ome.tif` (`dt = 8.0 s`).
3. Click **`Load / Apply .toml`** -> **`Starter Presets (.toml)`** -> **`05 - Long Movie STFT + Lock-In`** (`long_movie_stft_fm`), adjust `min_freq_mhz = 10.0`, `max_freq_mhz = 62.0`, `n_fft = 256`, and apply (or load `./pipeline.toml` directly via **Load `.toml` file...**).

### Option B: Step-by-Step Manual Assembly
1. `Shift + Click` an active cell in **Pixel Inspector** to inspect raw slow drift vs. the `10 to 62 mHz` oscillatory ridge, then click **`Sync Band -> Transforms`**.
2. Open the **`Long Movie`** tab -> **`Wave Navigator Scout`** (`window_s = 360`, `step_s = 180`, `10 to 62 mHz`, `downsample_by = 0.5`) to map active oscillatory epochs, and optionally materialize a region with **`Extract Stream ROI`**.
3. Open **`Spectral`** -> **`STFT Features`** (`10 to 62 mHz`, `n_fft = 256`, `hop_length = 4`, `detrend_window = 15`, Lock-In enabled), then run **`Masks & Aggregate`** -> **`FM Auto-Segment (2D / Timeseries + LAP)`** and **`Export .toml`**.

## Files in This Folder

- [pipeline.toml](./pipeline.toml) — Canonical minimal declarative pipeline (`long_movie_stft_fm`).
- [run_tutorial_05.py](./run_tutorial_05.py) — Linear typed Python script (`--gui` opens the lazy stream in napari).
- [tutorial_05.ipynb](./tutorial_05.ipynb) — Executed interactive Jupyter notebook with inline figures.
- [tutorial_05.mp4](./tutorial_05.mp4) — Recorded `napari-cellstream` GUI walkthrough video.
- [prepare_data.py](./prepare_data.py) — Dataset preparation and synthetic benchmark generator.
