# Case Study 05: 3D Volumetric Beer-Lambert Raycasting & Wave-Playback Showcase

## Biological Question

In 3D multicellular spheroids imaged by lightsheet (SPIM) microscopy, individual cells oscillate at distinct frequencies across depth (`Z`), and out-of-phase waves at different focal planes destructively cancel under naive maximum-intensity projection (MIP). Visualizing 3D frequency barcodes and propagating wave fronts requires:

1. **Sequential Z-sweep lag compensation & 3D Phase Vocoder** (`shift_channel_lag_fourier` + `generate_vocoder_features(..., z_policy="keep")`): preserves full `(Z, Y, X)` spectral fields and corrects the `3.87 s` inter-channel SPIM acquisition delay.
2. **Anisotropic 3D iso-frequency domain segmentation** (`segment_isofreq_objects_3d`): segments individual 3D oscillatory cells using physical `(dz, dy, dx)` voxel spacing.
3. **Offscreen 3D rendering (`cellstream.viz3d`)**:
   - Single optical-section FM barcode rendering (`render_optical_slice_fm`) without Z-projection mixing.
   - Pure-PyTorch Beer-Lambert volumetric raycasting (`render_volumetric_raycast`) in `full`, `cutaway` (90-degree front wedge exposing interior cells), and `smoked_glass` modes.
   - Multi-panel showcase cards (`save_volumetric_showcase_card`) and 3D cutaway wave-playback keyframe montages (`render_volumetric_wave_movie` + `save_volumetric_wave_montage`).

## Base Case Built On

- **Base Case `06` (`volumetric_3d_waves`)**: `../../base_cases/06_volumetric_3d_spheroid/d10_s2_starved_EGF_spim/` (5D lightsheet SPIM sequence, `dt = 8.98 s`, `voxel_um = (2.5, 0.8125, 0.8125)`, `channel_delays_s = [0.0, 3.87]`).
- For fast execution (under 15 seconds), the script streams a 72-frame time slice cropped tightly to the tissue bounding box, and includes an automatic synthetic 3D oscillating spheroid fallback if the local SPIM directory is absent.

## How to Run

### 1. Standalone Headless Python Script

```bash
MPLCONFIGDIR=/tmp/mpl python run_case_study_05.py
```

Outputs written to `./outputs/`:
- `case_study_05_showcase_card.png`: 2x2 dark-background 3D showcase card (Optical Slice, Full 3D Raycast, 90-degree Cutaway Wedge, and Smoked-Glass Responder Shell).
- `case_study_05_wave_montage.png`: 3D cutaway wave-playback keyframe strip showing propagating carrier and responder wave fronts.
- `case_study_05_3d_domains.csv`: Per-domain 3D volume (`um^3`), physical centroid, carrier frequency (`mHz`), and spectral Z-score table.

### 2. Interactive Executed Notebook

Open [case_study_05.ipynb](./case_study_05.ipynb) to inspect each 3D rendering mode interactively with embedded plots.
