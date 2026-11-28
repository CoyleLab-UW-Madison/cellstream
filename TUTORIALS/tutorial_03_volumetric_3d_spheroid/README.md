# Tutorial 03 — 3D Volumetric SPIM Spheroid: Drift Correction, Memory-Safe FM Barcoding & Raycast Rendering

**Video walkthrough:** [tutorial_03_volumetric_3d_spheroid.mp4](./tutorial_03_volumetric_3d_spheroid.mp4)

This tutorial walks through volumetric 5D `(T, Z, C, Y, X)` timeseries analysis using an active Day-10 MCF10A spheroid SPIM acquisition (`d10_s2_starved_EGF`: `802` volumes × `34` Z-planes × `2` channels where `Ch 0 / C01 = 488 nm ERK-KTR reporter` and `Ch 1 / C02 = 561 nm mCherry-MinD carrier`, `dt = 8.98 s`, `3.87 s` `C02` Z-sweep lag, voxel spacing `2.5 × 0.8125 × 0.8125 um`, `1.3 GB` raw Flamingo TIFF sequence) across all three `cellstream` workflows (**GUI**, **Python**, and **declarative `.toml` CLI**).

## Dataset Preparation

First materialize the local Flamingo SPIM folder (`d10_s2_starved_EGF_spim/`, `.gitignore`d locally so no 1.3 GB raw binary enters git):

```bash
python prepare_tutorial_03_data.py
```

*(Note: `run_tutorial_03.py` also invokes `prepare_tutorial_03_data.py` automatically if `d10_s2_starved_EGF_spim/` does not yet exist.)*

## Contents

- `tutorial_03_volumetric_3d_spheroid.mp4` — Call-and-Response GUI tutorial video (`1920×1080`, 30 fps)
- `prepare_tutorial_03_data.py` — Builds the local 802-frame, 34-Z-plane Flamingo SPIM directory preserving the `d10_s2_starved_EGF` physics, lag, dark offset, and 3D specimen drift
- `run_tutorial_03.py` — Standalone/post-GUI 5D workflow (`--gui` preloads `napari` + `3D Tools`, or headless generates 3D registration CSV, domain table, optical slice comparison & 4-panel 3D showcase)
- `tutorial_03_pipeline.toml` & `tutorial_03_hooks.py` — Declarative CLI pipeline (`ingest` → `register` → `lag_align` → `vocoder` → `segment_domains` → `coupled_cwt` → `viz3d` → `custom` cohort report hook)
- `record_tutorial_03_video.py` — Headless `napari-cellstream` automation script that rendered `tutorial_03_volumetric_3d_spheroid.mp4`

## Three Ways to Run

### 1. Interactive GUI (`napari-cellstream` + `3D Tools`)
Watch [tutorial_03_volumetric_3d_spheroid.mp4](./tutorial_03_volumetric_3d_spheroid.mp4) or launch `napari` pre-loaded via `load_volumetric_stream` with the **3D Tools** tab selected:

```bash
python run_tutorial_03.py --gui
```

Key GUI steps covered in the video:
1. Click **Open Movie** (`Auto -> 3D / SPIM`, auto-detected `dt: 8.98 s` for bounded streaming, dark-offset estimation, and smart tissue bbox crop `(802, 34, 2, 137, 139)`), switch to `Channel 1 (MinD carrier)` at contrast `(35, 420)`, play sequential frames (`7 fps`, `t_stride=1`) in 2D slices and toggle **3D Volume** orbit to watch `MinD` waves propagate across the 3D surface, then `Shift + Click` `(Z=7, 46, 88)` to inspect `Ch 0 (ERK-KTR)` and `Ch 1 (MinD)` (`~41.5 mHz`) in the Pixel Inspector.
2. Scrub the `Time` slider (`0 → 801 → 0`) at fixed `Z=7` to uncover severe multi-axis specimen drift (`~10 um` in `X`, `~4.7 um` in `Z`).
3. Run **3D Tools -> 3D Z-Stack Registration (dZ, dY, dX)** (`reg_channel = 0`, `temporal_block_s = 30.0`, `upsample_factor = 6`, `align_channel_lag = True`), inspect the wave-stabilized `MinD` stack, and re-check the `120-min` single-voxel spectrum (`41.5 mHz` locked continuously).
4. Run **3D Tools -> 3D Volumetric FM Barcode** targeting oscillatory `Ch 1 (MinD carrier)` (`33.0–46.5 mHz`, `z_thresh = 4.5`, `z_slab_size = 6` Z-slices/batch to cap GPU/host memory cleanly).
5. Remove the 5D stacks to align axes onto `Z` and scrub **top → bottom** through crackle-free `3D_FM_slices` optical planes.
6. Run **3D Tools -> 3D Raycast & Turntable** (`cutaway_turntable`, `90° wedge`, `turbo`) for the interactive 3D cutaway spin, then switch to **3D Tools -> 3D Cutaway Wave Playback** to play **both** live 3D wave overlays right inside `napari`:
   - `fm_wave_cutaway` (`Ch 1 = MinD`, polar sub-frame interpolation): luminous translucent `MinD` waves sweeping over the 90° FM-barcoded scaffold
   - `responder_wave_cutaway` (`Ch 0 = ERK-KTR`, `coolwarm_heated`, `stride=3`): multicellular `ERK-KTR` waves igniting from cool sapphire troughs into fiery crimson & gold crests inside the cutaway sphere
7. Select `Vocoder_3D_Result_1` and click **Write to Zarr** and **Export .toml** (`./outputs/tutorial_03_gui_export.toml`).

### 2. Python Standalone / Post-GUI 3D Analysis

```bash
python run_tutorial_03.py
```

Outputs in `./outputs/`:
- `tutorial_03_shifts_3d.csv` — Frame-by-frame `(dZ, dY, dX)` registration telemetry (`max |dZ| = 1.87 planes / 4.68 um`, `|dY| = 3.25 px / 2.64 um`, `|dX| = 12.37 px / 10.05 um`)
- `tutorial_03_3d_domains.csv` — `41` segmented 3D `MinD` carrier cellular domains (`109,073` voxels, median `40.53 mHz`, peak `Z = 37.23`)
- `tutorial_03_drift_and_slices.png` — Pre/post-registration `MinD` kymographs (drift removal + stabilized wave stripes) & depth-resolved optical slices (`Z = 6, 13, 19, 26`)
- `tutorial_03_3d_showcase.png` — 4-panel optical slice, full Beer-Lambert raycast, 90° cutaway wedge & smoked-glass X-ray view
- `tutorial_03_3d_cutaway_waves.png` — 2×4 time-lapse montage of `fm_wave_cutaway` (`MinD` translucent overlay) and `responder_wave_cutaway` (`ERK-KTR` cool-warm heated waves)

### 3. Declarative `.toml` CLI Pipeline

```bash
python -m cellstream.cli run tutorial_03_pipeline.toml --dry-run
python -m cellstream.cli run tutorial_03_pipeline.toml
```

Outputs in `./outputs/toml_pipeline/`:
- `d10_s2_starved_EGF_spim.zarr` — Unified Zarr store (`raw_timeseries`, `processed`, `registration/shifts_zyx`, `vocoder/*`, `masks_3d`, `coupled_cwt/*`, `structural`)
- `d10_s2_starved_EGF_spim_shifts_3d.csv`, `d10_s2_starved_EGF_spim_cells.csv`, `d10_s2_starved_EGF_spim_burst_events.csv`, `d10_s2_starved_EGF_spim_burst_summary.csv`, `spheroid_3d_summary.csv` (`44` 3D `MinD` domains, **`4/44` empirical-null-verified coupled `ERK-KTR` bursting domains**: `#32`, `#23`, `#14`, `#6`, median `40.77 mHz`, `max_shift_3d = 11.09 um`, `max MinD Z = 37.16`)
- `d10_s2_starved_EGF_spim_showcase.png`, `d10_s2_starved_EGF_spim_fm_wave_cutaway.png`, `d10_s2_starved_EGF_spim_responder_wave_cutaway.png` — Automated `viz3d` 2x2 showcase & 3D cutaway wave strips
- `toml_3d_spheroid_cohort_report.png` — Custom hook 2x2 report (3D drift trajectory, equatorial `MinD` optical slice `Z=28`, depth vs. `MinD` carrier frequency colored by `ERK-KTR` burst Z, and top 12 coupled responder burst scores)
