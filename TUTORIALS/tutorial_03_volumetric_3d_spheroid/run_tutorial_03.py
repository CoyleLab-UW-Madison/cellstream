#!/usr/bin/env python3
"""
Tutorial 03 Companion Script — 3D Volumetric SPIM Spheroid Analysis (Outside the GUI or --gui)

Usage:
  # Launch interactive napari + cellstream GUI pre-loaded with the d10 spheroid:
  python run_tutorial_03.py --gui

  # Run full headless 3D registration, memory-safe 3D Vocoder, domain segmentation & 3D showcase:
  python run_tutorial_03.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import torch

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO_CS = TUTORIAL_DIR.parent.parent
REPO_NAP = REPO_CS.parent / "napari-cellstream"
for p in (REPO_CS, REPO_NAP):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

SPIM_DIR = TUTORIAL_DIR / "d10_s2_starved_EGF_spim"
OUT_DIR = TUTORIAL_DIR / "outputs"


def _ensure_data() -> Path:
    if not SPIM_DIR.exists() or not any(SPIM_DIR.glob("*.tif")):
        print("[tutorial_03] Preparing local SPIM sequence folder first...", flush=True)
        from prepare_tutorial_03_data import main as prep_main

        sys.argv = ["prepare_tutorial_03_data.py"]
        prep_main()
    return SPIM_DIR


def launch_gui() -> None:
    import napari
    from napari_cellstream.spectral_analyzer import SpectralWidget

    spim_dir = _ensure_data()
    viewer = napari.Viewer(title="napari — cellstream 3D Volumetric Spheroid Analyzer")
    sw = SpectralWidget(viewer, use_gpu=torch.cuda.is_available())
    viewer.window.add_dock_widget(sw, name="cellstream spectral analyzer", area="right")
    lyr = sw.load_volumetric_stream(str(spim_dir), auto_crop_tissue=True, pool_xy=1)
    if lyr is not None:
        lyr.colormap = "gray"
        lyr.contrast_limits = (35.0, 420.0)
        viewer.dims.set_current_step(0, 0)
        viewer.dims.set_current_step(1, max(0, lyr.data.shape[1] // 2))
        viewer.dims.set_current_step(2, 1)  # Channel 1 = MinD carrier
    sw.toolbox_tabs.setCurrentIndex(1)  # Open 3D Tools tab
    napari.run()


def run_headless() -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cellstream.compartments import segment_isofreq_objects_3d
    from cellstream.io import open_stream
    from cellstream.registration import (
        apply_shifts_to_volume_3d,
        build_shifts_3d_dataframe,
        compute_wave_safe_shifts_3d,
    )
    from cellstream.spectral import generate_vocoder_features, shift_channel_lag_fourier
    from cellstream.viz3d import (
        render_optical_slice_fm,
        render_volumetric_wave_movie,
        save_volumetric_showcase_card,
        save_volumetric_wave_montage,
    )
    from cellstream.zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy

    warnings.filterwarnings("ignore")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spim_dir = _ensure_data()

    print(f"[tutorial_03] Streaming 5D SPIM folder with smart tissue crop: {spim_dir}", flush=True)
    with open_stream(spim_dir) as stream:
        meta_raw = stream.metadata
        T_raw = max(1, int(meta_raw.sizes.get("T", 1)))
        Y_raw = max(1, int(meta_raw.sizes.get("Y", 1)))
        X_raw = max(1, int(meta_raw.sizes.get("X", 1)))
        samp = stream.read_frames(
            np.unique(np.linspace(0, T_raw - 1, num=min(3, T_raw)).round().astype(int)).tolist(),
            z_policy="keep",
        )
        dark_off = estimate_dark_offset(samp, percentile=1.0)
        pool_xy = 4 if min(Y_raw, X_raw) >= 512 else 1
        crop_box = find_tissue_bbox_3d(samp, dark_offset=dark_off, margin_xy_px=16, multiple_of=max(1, pool_xy))
        plan = stream.plan(downsample_by=1.0 / float(pool_xy), z_policy="keep")
        step = max(8, int(plan.chunk_frames))
        chunks = []
        for s in range(0, T_raw, step):
            raw_c = stream.read_frames(list(range(s, min(s + step, T_raw))), z_policy="keep")
            pooled_c = pool_volume_xy(raw_c, pool_factor=pool_xy, dark_offset=dark_off, crop_box_yx=crop_box)
            chunks.append(np.clip(np.rint(pooled_c.numpy()), 0, 65535).astype(np.uint16))
        vol_raw = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]

    dt_s = float(meta_raw.dt_s or 8.98)
    vox_raw = meta_raw.voxel_um or {}
    voxel_um = (
        float(vox_raw.get("z") or 2.5),
        float(vox_raw.get("y") or 0.8125) * pool_xy,
        float(vox_raw.get("x") or 0.8125) * pool_xy,
    )
    delays = meta_raw.channel_delays_s or [0.0, 0.0]
    T, Z, C, H, W = vol_raw.shape
    print(f"[tutorial_03] Loaded cropped 5D stack: shape={(T, Z, C, H, W)}, dt={dt_s:.2f}s, voxel_um={voxel_um}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        ch0 = torch.from_numpy(np.ascontiguousarray(vol_raw[:, :, 0:1], dtype=np.float32)).to(dev)
        shifts_zyx, raw_shifts = compute_wave_safe_shifts_3d(
            ch0, reg_channel=0, dt_s=dt_s, temporal_block_s=30.0, upsample_factor=6, return_raw=True
        )
        shifts_cpu = shifts_zyx.detach().cpu()
        raw_cpu = raw_shifts.detach().cpu()
        del ch0

        vol_reg = np.empty_like(vol_raw)
        for t0 in range(0, T, 32):
            t1 = min(t0 + 32, T)
            sub_t = torch.from_numpy(np.ascontiguousarray(vol_raw[t0:t1], dtype=np.float32)).to(dev)
            w_t, _ = apply_shifts_to_volume_3d(sub_t, shifts_cpu[t0:t1].to(dev), mode="bilinear", padding_mode="border")
            vol_reg[t0:t1] = np.clip(np.rint(w_t.cpu().numpy()), 0, 65535).astype(np.uint16)
            del sub_t, w_t

        for z in range(Z):
            zt = torch.from_numpy(np.ascontiguousarray(vol_reg[:, z], dtype=np.float32))
            az = shift_channel_lag_fourier(zt, dt_s=dt_s, channel_delays_s=delays, align_to_channel=0).numpy()
            vol_reg[:, z] = np.clip(np.rint(az), 0, 65535).astype(np.uint16)

    shifts_df = build_shifts_3d_dataframe(shifts_cpu, raw_shifts_zyx=raw_cpu, dt_s=dt_s, voxel_um={"z": voxel_um[0], "y": voxel_um[1], "x": voxel_um[2]})
    shifts_df.to_csv(OUT_DIR / "tutorial_03_shifts_3d.csv", index=False)

    # Z-slabbed memory-safe 3D Vocoder (Ch 1 MinD carrier; Ch 0 ERK-KTR structural/responder mask)
    struct_sum = np.zeros((Z, H, W), dtype=np.float64)
    for t0 in range(0, T, 64):
        struct_sum += vol_reg[t0 : min(t0 + 64, T), :, 0].sum(axis=0, dtype=np.float64)
    structural = (struct_sum / float(T)).astype(np.float32)

    slabs = []
    for z0 in range(0, Z, 6):
        z1 = min(z0 + 6, Z)
        slab_t = torch.from_numpy(np.ascontiguousarray(vol_reg[:, z0:z1], dtype=np.float32))
        slabs.append(
            generate_vocoder_features(
                slab_t,
                dt_s=dt_s,
                min_freq_mhz=33.0,
                max_freq_mhz=46.5,
                carrier_channel=1,
                z_policy="keep",
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        )
    freq_car = torch.cat([s["freq_mhz"] for s in slabs], dim=1)[1].numpy()
    zscore_car = torch.cat([s["z_score"] for s in slabs], dim=1)[1].numpy()
    p20, p95 = np.percentile(structural, [20.0, 95.0])
    if p95 > 4.0 * max(p20, 1.0):
        tmask = structural > max(p20 * 2.0 + 1.5, p20 + 0.03 * (p95 - p20))
        zscore_car = np.where(tmask, zscore_car, 0.0)
    masks_3d = segment_isofreq_objects_3d(freq_car, zscore_car, voxel_um=voxel_um, z_thresh=4.5, freq_cliff_mhz=2.0, min_voxels=18)

    dom_rows = []
    for cid in sorted(int(c) for c in np.unique(masks_3d) if int(c) > 0):
        m = masks_3d == cid
        zs, ys, xs = np.where(m)
        dom_rows.append(
            {
                "domain_id": cid,
                "n_voxels": int(len(zs)),
                "centroid_z_um": float(zs.mean()) * voxel_um[0],
                "centroid_y_um": float(ys.mean()) * voxel_um[1],
                "centroid_x_um": float(xs.mean()) * voxel_um[2],
                "freq_mhz_med": float(np.nanmedian(freq_car[m])),
                "z_score_max": float(np.nanmax(zscore_car[m])),
            }
        )
    pd.DataFrame(dom_rows).to_csv(OUT_DIR / "tutorial_03_3d_domains.csv", index=False)

    # Diagnostic Figure 1: Drift + Optical Slices across Z
    fig = plt.figure(figsize=(13.5, 7.2), dpi=160, facecolor="#0b0f17")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.1])

    mid_z = Z // 2
    mid_y = H // 2
    ax_k0 = fig.add_subplot(gs[0, 0:2])
    kym_raw = vol_raw[:, mid_z, 1, mid_y, :].T
    p_hi = np.percentile(kym_raw, 99.6)
    ax_k0.imshow(kym_raw, aspect="auto", cmap="gray", vmin=30, vmax=p_hi, origin="upper")
    ax_k0.set_title(f"Unregistered MinD Kymograph (Z={mid_z}, Y={mid_y}) — X & Z Drift", color="#f87171", fontsize=10, fontweight="bold")
    ax_k0.set_xlabel("Frame (8.98 s/vol)", color="#cbd5e1")
    ax_k0.set_ylabel("X (px)", color="#cbd5e1")

    ax_k1 = fig.add_subplot(gs[0, 2:4])
    kym_reg = vol_reg[:, mid_z, 1, mid_y, :].T
    ax_k1.imshow(kym_reg, aspect="auto", cmap="gray", vmin=30, vmax=p_hi, origin="upper")
    ax_k1.set_title("After Wave-Safe 3D Registration — Stabilized MinD Wave Stripes", color="#34d399", fontsize=10, fontweight="bold")
    ax_k1.set_xlabel("Frame (8.98 s/vol)", color="#cbd5e1")
    ax_k1.set_ylabel("X (px)", color="#cbd5e1")

    z_picks = [int(round(f * (Z - 1))) for f in (0.18, 0.38, 0.58, 0.78)]
    for i, zi in enumerate(z_picks):
        ax_s = fig.add_subplot(gs[1, i])
        rgb_s = render_optical_slice_fm(freq_car, zscore_car, z_index=zi, structural_zyx=structural, z_min=4.5, vmin=33.0, vmax=46.5)
        ax_s.imshow(rgb_s, origin="upper")
        ax_s.set_title(f"Optical Slice Z={zi} ({zi * voxel_um[0]:.0f} um)", color="#f8fafc", fontsize=9.5, fontweight="bold")
        ax_s.set_xticks([])
        ax_s.set_yticks([])

    fig.suptitle("Tutorial 03 — 3D Registration Stabilization & Depth-Resolved MinD Carrier FM Barcodes", color="#ffffff", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(OUT_DIR / "tutorial_03_drift_and_slices.png", facecolor="#0b0f17", dpi=160)
    plt.close(fig)

    save_volumetric_showcase_card(
        OUT_DIR / "tutorial_03_3d_showcase.png",
        freq_zyx=freq_car,
        z_score_zyx=zscore_car,
        structural_zyx=structural,
        domain_labels_zyx=masks_3d,
        voxel_um=voxel_um,
        title="Tutorial 03 — d10 Spheroid 3D Raycast, Cutaway & Smoked-Glass Coupling",
        z_min=4.5,
        max_grid_size=160,
    )

    fm_wave_mov = render_volumetric_wave_movie(
        vol=vol_reg,
        freq_zyx=freq_car,
        z_score_zyx=zscore_car,
        structural_zyx=structural,
        domain_labels_zyx=masks_3d,
        mode="fm_wave_cutaway",
        wave_channel=1,
        dt_s=dt_s,
        min_freq_mhz=33.0,
        max_freq_mhz=46.5,
        voxel_um=voxel_um,
        start_frame=600 if T > 624 else -1,
        num_frames=4,
        frame_stride=1,
        subframe_interp=1,
        azimuth_deg=35.0,
        elevation_deg=20.0,
        rock_angle_deg=18.0,
        cutaway_deg=90.0,
        cutaway_azimuth_deg=35.0,
        z_min=4.5,
        max_grid_size=144,
    )
    erk_wave_mov = render_volumetric_wave_movie(
        vol=vol_reg,
        structural_zyx=structural,
        mode="responder_wave_cutaway",
        wave_channel=0,
        dt_s=dt_s,
        voxel_um=voxel_um,
        start_frame=590 if T > 650 else -1,
        num_frames=4,
        frame_stride=14 if T > 100 else 2,
        subframe_interp=1,
        wave_cmap="coolwarm_heated",
        azimuth_deg=35.0,
        elevation_deg=20.0,
        rock_angle_deg=18.0,
        cutaway_deg=90.0,
        cutaway_azimuth_deg=35.0,
        max_grid_size=144,
    )
    save_volumetric_wave_montage(
        OUT_DIR / "tutorial_03_3d_cutaway_waves.png",
        fm_wave_movie=fm_wave_mov,
        responder_wave_movie=erk_wave_mov,
        title="Tutorial 03 — 3D Cutaway Wave Playback: MinD Translucent Overlay & ERK Cool-Warm Heated Waves",
        fm_label="FM Barcode Cutaway + Translucent MinD Waves (Ch 1)",
        responder_label="90° Cutaway + Cool-Warm Heated ERK Waves (Ch 0)",
    )
    print(f"[tutorial_03] Headless analysis complete ({len(dom_rows)} 3D domains). Outputs in {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Tutorial 03 3D Volumetric Spheroid Analysis")
    parser.add_argument("--gui", action="store_true", help="Launch interactive napari + 3D Tools GUI.")
    args = parser.parse_args()
    if args.gui:
        launch_gui()
    else:
        run_headless()


if __name__ == "__main__":
    main()
