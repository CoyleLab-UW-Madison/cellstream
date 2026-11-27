# Tutorial 01 — Interactive FFT Frequency Barcodes & Time-Resolved CWT Overlay

**Video walkthrough:** [tutorial_01_fft_and_cwt_barcodes.mp4](./tutorial_01_fft_and_cwt_barcodes.mp4)

This folder contains everything needed to follow Tutorial 01 directly using `example_timeseries_mini_0.tif` (`361` frames, `2` channels: `Ch 0 = MinE`, `Ch 1 = MinD`).

## Contents

- `tutorial_01_fft_and_cwt_barcodes.mp4` — Full Call-and-Response GUI tutorial video (`1920×1080`, 30 fps)
- `example_timeseries_mini_0.tif` — Symlink to the 2-channel raw MinE/MinD time-series (`(361, 2, 250, 250)`)
- `example_timeseries_mini_0_masks.tif` — Symlink to companion single-cell masks
- `run_tutorial_01.py` — Standalone script reproducing the Tutorial 01 FFT + False-Color + CWT workflow (supports `--gui` to launch interactive `napari-cellstream`)
- `record_tutorial_01_video.py` — Self-contained script that drove `napari-cellstream` headlessly to record `tutorial_01_fft_and_cwt_barcodes.mp4`

## Interactive GUI Workflow Summary

1. **Grayscale Inspection & Playback**: Open `example_timeseries_mini_0.tif` via **Load Image**, switch to `Channel 1 (MinD)`, tune grayscale contrast to `(132, 860)`, set playback to `15 fps`, and zoom (`~3.6×`) onto clean central cells.
2. **Pixel Inspector (`Shift + Click`)**: Click a clean interior pixel (`(139, 117)`) to inspect **Time Domain** (`~17 s` cycle), **FFT Spectrum** (`~58 mHz` peak; signal band `18–85 mHz` = `bins 6–30`), and **CWT Scalogram** (wavelet scale ridge `~103`, range `90–145`).
3. **Whole-Field FFT & Frequency Skimming**: Zoom back to `1.0×`, expand **Generate FFT features**, set `max_bin = 40`, enable GPU, run **Generate FFT features**, isolate `FFT_z_score` (`gray`, contrast `(0.8, 6.2)`), and scrub bins `6 → 29` to see overlapping cells light up by frequency.
4. **False-Color Spectra**: Under **Image Toolbox → False-Color Spectra**, set `min_slice = 6`, `max_slice = 30`, `axis = 0`, `colormap = "turbo"` to produce a segmentation-free frequency-barcoded RGB map.
5. **Time-Resolved CWT & Overlay**: Expand **Generate CWT features**, set `min_scale = 90`, `max_scale = 145`, `carrier_channel = 1`, `blocks = 128`, run **Generate CWT Features**, style `amp` in `gray` `(0.03, 0.48)`, place `freq` (`turbo`, `(92, 136)`) above `amp` at `opacity = 0.42`, and export via **Results History → Write to Zarr**.

## Quickstart from This Folder

```bash
# Run headless Python pipeline -> writes ./outputs/tutorial_01_cwt.zarr & tutorial_01_summary.png
python run_tutorial_01.py

# Or open napari-cellstream interactively with example_timeseries_mini_0.tif preloaded
python run_tutorial_01.py --gui
```
