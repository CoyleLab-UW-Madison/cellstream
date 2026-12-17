# Base Case 06: 3D Volumetric Spheroid Registration, Lag-Align, 3D Vocoder and FM Domains

## Biological Overview

This tutorial processes a live 3D Day-10 MCF10A spheroid imaged by Flamingo light-sheet (SPIM) microscopy (`d10_s2_starved_EGF_spim/`, `802 x 34 x 2 x 192 x 208`, `dt = 8.98 s`, `dz = 2.5 um`, `dxy = 0.8125 um`):

- **Channel 0 (`C01`):** ERK-KTR signaling responder.
- **Channel 1 (`C02`):** MinD oscillatory carrier acquired with a `3.87 s` sequential Z-sweep inter-channel delay relative to `C01`.

Unlike flat monolayers, 3D tissue waves are out of phase along `Z` and cancel under maximum-intensity projection. This workflow preserves full 5D `(T, Z, C, Y, X)` geometry (`z_policy = "keep"`):

1. **Volumetric ingest and hydrogel crop:** Subtracts camera dark offset (`dark_offset_percentile = 1.0`) and trims empty hydrogel padding around the spheroid (`auto_crop_tissue = true`, `margin_xy_px = 12`).
2. **Wave-safe 3D registration (`register_wave_safe_3d`):** Tracks slow `(dZ, dY, dX)` stage drift across temporal blocks (`temporal_block_s = 30.0`) on Channel 0 without locking onto cortical traveling waves.
3. **Fourier inter-channel lag alignment (`shift_channel_lag_fourier`):** Removes the `3.87 s` sequential Z-sweep delay so cross-channel phase measurements reflect true biological coupling.
4. **3D Phase Vocoder and anisotropic 3D FM domains:** Computes voxel-level frequency and Z-score across all 34 Z-planes (`33.0 to 46.5 mHz`) and segments 3D cellular domains (`z_thresh = 4.5`, `freq_cliff_mhz = 2.0`, `min_voxels = 18`) respecting `dz = 2.5 um` vs. `dxy = 0.8125 um` anisotropy.

## Declarative CLI Pipeline

Validate or execute the full 802-frame canonical pipeline (`pipeline.toml`, corresponding to built-in preset `volumetric_3d_waves`):

```bash
cellstream run pipeline.toml --dry-run
cellstream run pipeline.toml
# or
python -m cellstream.cli run pipeline.toml --dry-run
```

## Interactive `napari-cellstream` GUI Assembly

### Option A: One-Click Built-In Preset
1. Open napari (`napari` or `python run_tutorial_06.py --gui`) and launch `Plugins -> napari-cellstream: cellstream spectral analyzer`.
2. In **Open Movie**, select **`3D / SPIM`** mode (`z_policy = keep`) and select the `d10_s2_starved_EGF_spim/` folder (`dt = 8.98 s`, `dz = 2.5 um`, `dxy = 0.8125 um`).
3. Click **`Load / Apply .toml`** -> **`Starter Presets (.toml)`** -> **`06 - 3D Volumetric Spheroid Waves`** (`volumetric_3d_waves`), refine the passband to `33.0 to 46.5 mHz`, and apply (or load `./pipeline.toml` directly via **Load `.toml` file...**).

### Option B: Step-by-Step Manual Assembly
1. Open the **`3D Tools`** tab -> **`3D Z-Stack Registration`** (`reg_channel = 0`, `temporal_block_s = 30.0`, `upsample_factor = 6`, with Fourier inter-channel lag alignment to Channel 0).
2. Run **`3D Volumetric FM Barcode`** (`carrier_channel = 1`, `33.0 to 46.5 mHz`, `z_thresh = 4.5`, `freq_cliff_mhz = 2.0`, `min_voxels = 18`) and scrub Z-planes to inspect depth-resolved cellular frequency domains.
3. Optionally render cutaway views in **`3D Raycast & Turntable`** and click **`Export .toml`** to generate a reproducible batch configuration.

## Files in This Folder

- [pipeline.toml](./pipeline.toml) — Canonical minimal 5-stage 3D declarative pipeline (`volumetric_3d_waves`).
- [run_tutorial_06.py](./run_tutorial_06.py) — Linear typed Python script processing a representative 120-frame window (`--gui` opens the 5D volume in napari).
- [tutorial_06.ipynb](./tutorial_06.ipynb) — Executed interactive Jupyter notebook with inline drift and orthogonal `(XY, XZ, YZ)` plots.
- [tutorial_06.mp4](./tutorial_06.mp4) — Recorded `napari-cellstream` 3D GUI walkthrough video.
- [prepare_data.py](./prepare_data.py) — SPIM dataset builder and synthetic 3D fallback generator.
