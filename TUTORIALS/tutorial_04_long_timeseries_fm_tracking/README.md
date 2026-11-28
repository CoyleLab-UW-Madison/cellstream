# Tutorial 04 — Long-Timeseries Lazy Streaming, Wave Navigator Scout, GPU STFT & FM Ridge Tracking

**Video walkthrough:** [tutorial_04_long_timeseries_fm_tracking.mp4](./tutorial_04_long_timeseries_fm_tracking.mp4)

This tutorial demonstrates how to explore, scout, detrend, and quantify a **22-hour live-cell timelapse** (`u2os_nls_minde_22h.ome.tif`, `9,901 × 240 × 240`, `uint16`, `dt = 8.0 s`, `0.46 um/px`, `~2.28 GB` as `float32`) across all three `cellstream` workflows (**GUI**, **Python**, and **declarative `.toml` CLI**).

## Biological Phenomenon

A dividing U2OS cell expressing `nls-MinDE` progresses through:
1. **Pre-mitotic interphase (`0–13.7 h`)**: steady intranuclear breathing (`~40 mHz` carrier) modulated across ~60–90 min cycles on top of slow multi-hour nuclear accumulation drift.
2. **Mitotic cleavage (`~13.8 h`)**: nuclear envelope breakdown (NEBD), transient cytoplasmic wave dilution, and division into **Twin Sister Daughters**.
3. **Post-mitotic flash trains (`14–22 h`)**: dramatic repeating cytoplasmic & nuclear sawtooth FM excursions (`50 <-> 22 mHz`).

## Dataset Preparation

`u2os_nls_minde_22h.ome.tif` is `.gitignore`d locally and generated via:

```bash
python prepare_tutorial_04_data.py
```

Pass `--synthetic` if you want to generate a standalone synthetic 22-hour twin-daughter FM movie when no archival TIFF is available.

## Three Ways to Run

### 1. Interactive GUI (`napari-cellstream`)
Watch [tutorial_04_long_timeseries_fm_tracking.mp4](./tutorial_04_long_timeseries_fm_tracking.mp4) (`1920×1080`, 30 fps) or launch `napari` pre-loaded lazily with bounded RAM:

```bash
python run_tutorial_04.py --gui
```

Key GUI steps covered in the video:
1. Click **Open Movie** (`Auto -> Lazy Stream`, auto-detected `dt: 8.00 s`) to attach all `9,901` frames in `< 1 s` without loading the full array into memory, tune contrast `(175, 295)`, scrub past cleavage (`~13.8 h`), and play Twin-Sister waves.
2. `Shift + Click` clean interior pixel `(92, 99)` to inspect how slow `< 4 mHz` drift dominates the raw FFT, then toggle **High-Pass Detrend** (`Win = 15`) and switch Spectrogram to **STFT (mHz)** to reveal the `~40 mHz` plateau and post-mitotic `50 <-> 22 mHz` sawtooth ridges.
3. Open **Long Movie → Wave Navigator Scout** (`window = 360 s`, `step = 180 s`, `0.5x`, GPU) to scan all `449` windows and pinpoint oscillating daughters.
4. Draw a cyan `Twin_Sisters_ROI` rectangle, click **Grab Bounds from Shapes / View** inside **Extract Stream ROI** (`y=36..180, x=44..188`), expand **Generate STFT features** (`n_fft = 256`, `hop = 4`, `detrend_window = 15`, GPU, clean 4D output layers), and run **FM Ridge & Flash Tracker** to render `FM_Barcode_Movie_RGB`.
5. Extract the post-mitotic flash epoch (`frames 6400..9901`, `128×128`), tune Morse wavelet `beta → 12` (`nv = 16`), run GPU **Generate CWT Features** with `use_mhz_band = True` (`14–58 mHz`, `detrend = 15`), and overlay `freq` (`turbo`, `opacity = 0.44`) over grayscale wave `amp`.
6. Select `STFT_Result_1` in **Results History** and export via **Write to Zarr** (`./outputs/twin_sisters_22h_stft.zarr`) and **Export .toml** (`./outputs/tutorial_04_gui_export.toml`).

### 2. Python Post-GUI / Standalone Analysis

```bash
python run_tutorial_04.py
```

Outputs in `./outputs/`:
- `python_run/twin_sisters_22h_stft_lineage.csv` — Mother (`0–13.8 h`), Sister A, and Sister B Otsu-cleaned FM trajectories and Markov state labels (`Quiet`, `Phase1_Flat`, `Phase2_Throb`, `Phase3_Flash`).
- `python_run/post_mitotic_cwt_flashes.csv` — Post-mitotic (`14.2–22 h`) responsive CWT (`beta = 12`) wave amplitudes and instantaneous flash frequencies.
- `tutorial_04_scout_and_stft_overview.png` — 4-panel Pixel detrending vs. raw FFT, 22-hour pixel STFT spectrogram, Wave Navigator Scout spatial heatmap, and global active wave trajectory.
- `tutorial_04_22h_fm_lineage_and_cwt_flashes.png` — 4-panel division STFT triptych, Mother → Twin-Daughter FM lineage curves, GPU CWT (`beta = 12`) flash excursions, and limit-cycle amplitude-frequency scatter.

### 3. Declarative `.toml` CLI Pipeline

```bash
python -m cellstream.cli run tutorial_04_pipeline.toml --dry-run
python -m cellstream.cli run tutorial_04_pipeline.toml
```

Runs `ingest` (`downsample_by = 0.5`) → `windowed_vocoder` (`360 s / 180 s`) → GPU `stft` (`n_fft = 256, hop = 4, detrend = 15`) → `custom` hook (`tutorial_04_hooks.py:summarize_22h_fm_modulation_and_flashes`), outputting `./outputs/toml_22h_fm_modulation_report.png`, `./outputs/toml_22h_fm_summary.csv`, and shared Zarr arrays under `./outputs/toml_run/zarr/`.
