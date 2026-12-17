#!/usr/bin/env python3
"""Base Case 06: 3D Volumetric Spheroid Registration, Lag-Align, Vocoder, and FM Domains.

Demonstrates true 5D `(T, Z, C, Y, X)` volumetric signal processing on a Day-10
MCF10A spheroid acquired on a Flamingo light-sheet (SPIM) microscope
(`d10_s2_starved_EGF_spim/`, `802 x 34 x 2 x 192 x 208`, `dt = 8.98 s`,
`dz = 2.5 um`, `dxy = 0.8125 um`):
  - Channel 0 (`C01`): ERK-KTR signaling responder
  - Channel 1 (`C02`): MinD oscillatory carrier (`3.87 s` sequential Z-sweep lag)

To keep interactive execution fast (<30 s), this script processes a representative
120-frame (~18 min) volumetric window through the exact same stages as `pipeline.toml`:
  1. Inspect SPIM folder metadata (`cs.inspect_file_metadata`).
  2. Load 5D tensor with `z_policy="keep"`, subtract camera dark offset, and crop hydrogel border.
  3. Run wave-safe 3D `(dZ, dY, dX)` registration (`cs.register_wave_safe_3d`).
  4. Compensate the `3.87 s` sequential Z-sweep lag in Fourier space (`cs.shift_channel_lag_fourier`).
  5. Compute 3D Phase Vocoder maps across Z (`cs.generate_vocoder_features(..., z_policy="keep")`).
  6. Segment anisotropic 3D FM cellular domains (`cs.segment_fm_barcodes`) and plot orthogonal slices.

Usage:
    python run_tutorial_06.py
    python run_tutorial_06.py --gui
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.zstack import estimate_dark_offset, find_tissue_bbox_3d

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
SPIM_DIR: Path = TUTORIAL_DIR / "d10_s2_starved_EGF_spim"
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"

N_FRAMES: int = 120
CARRIER_CHANNEL: int = 1
REG_CHANNEL: int = 0
MIN_FREQ_MHZ: float = 33.0
MAX_FREQ_MHZ: float = 46.5
Z_THRESH: float = 4.5
FREQ_CLIFF_MHZ: float = 2.0
MIN_VOXELS: int = 18


def summarize_3d_domains(
    masks_3d: np.ndarray,
    freq_zyx: np.ndarray,
    z_score_zyx: np.ndarray,
    dz_um: float,
    dxy_um: float,
) -> pd.DataFrame:
    """Summarize each 3D FM cellular domain's volume, centroid (um), and frequency."""
    voxel_vol_um3 = float(dz_um * dxy_um * dxy_um)
    rows: list[dict[str, float | int]] = []
    for dom_id in np.unique(masks_3d):
        did = int(dom_id)
        if did <= 0:
            continue
        sel = masks_3d == did
        zz, yy, xx = np.nonzero(sel)
        f_vals = freq_zyx[sel]
        z_vals = z_score_zyx[sel]
        rows.append(
            {
                "domain_id": did,
                "n_voxels": int(sel.sum()),
                "volume_um3": float(sel.sum()) * voxel_vol_um3,
                "centroid_z_um": float(np.mean(zz)) * dz_um,
                "centroid_y_um": float(np.mean(yy)) * dxy_um,
                "centroid_x_um": float(np.mean(xx)) * dxy_um,
                "freq_median_mhz": float(np.nanmedian(f_vals)),
                "z_score_mean": float(np.nanmean(z_vals)),
            }
        )
    return pd.DataFrame(rows)


def _colorize_labels(label_slice: np.ndarray, max_label: int) -> np.ndarray:
    """Map integer domain labels to bright RGBA overlays with transparent background."""
    import matplotlib.pyplot as plt

    rgba = np.zeros((*label_slice.shape, 4), dtype=np.float32)
    if max_label <= 0:
        return rgba
    rng = np.random.default_rng(7)
    palette = plt.get_cmap("turbo")(rng.permutation(np.linspace(0.06, 0.96, max_label)))
    fg = label_slice > 0
    if np.any(fg):
        rgba[fg] = palette[label_slice[fg] - 1]
        rgba[fg, 3] = 0.88
    return rgba


def plot_orthogonal_3d_slices(
    structural_zyx: np.ndarray,
    freq_zyx: np.ndarray,
    z_score_zyx: np.ndarray,
    masks_3d: np.ndarray,
    dz_um: float,
    dxy_um: float,
    output_path: Path,
) -> Path:
    """Render orthogonal (XY, XZ, YZ) 3D FM frequency and segmented domain slices."""
    import matplotlib.pyplot as plt

    nz, ny, nx = structural_zyx.shape
    # Center orthogonal planes on the densest active FM domain region
    active_fg = masks_3d > 0
    if np.any(active_fg):
        cz, cy, cx = [int(round(float(np.median(c)))) for c in np.nonzero(active_fg)]
    else:
        cz, cy, cx = nz // 2, ny // 2, nx // 2

    z_um_max = float(nz) * dz_um
    y_um_max = float(ny) * dxy_um
    x_um_max = float(nx) * dxy_um

    # Normalize structural backdrop (Channel 0 mean projection) for contrast
    lo_s, hi_s = np.percentile(structural_zyx, [5.0, 99.5])
    struct_norm = np.clip((structural_zyx - lo_s) / max(hi_s - lo_s, 1e-6), 0.0, 1.0)
    freq_masked = np.where(z_score_zyx >= Z_THRESH, freq_zyx, np.nan)
    max_label = int(masks_3d.max())

    views: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[float], tuple[float, float], str, str]] = [
        (
            f"XY Plane (z = {cz * dz_um:.1f} um)",
            struct_norm[cz],
            freq_masked[cz],
            masks_3d[cz],
            [0.0, x_um_max, y_um_max, 0.0],
            (cx * dxy_um, cy * dxy_um),
            "X (um)",
            "Y (um)",
        ),
        (
            f"XZ Plane (y = {cy * dxy_um:.1f} um)",
            struct_norm[:, cy, :],
            freq_masked[:, cy, :],
            masks_3d[:, cy, :],
            [0.0, x_um_max, z_um_max, 0.0],
            (cx * dxy_um, cz * dz_um),
            "X (um)",
            "Z (um)",
        ),
        (
            f"YZ Plane (x = {cx * dxy_um:.1f} um)",
            struct_norm[:, :, cx],
            freq_masked[:, :, cx],
            masks_3d[:, :, cx],
            [0.0, y_um_max, z_um_max, 0.0],
            (cy * dxy_um, cz * dz_um),
            "Y (um)",
            "Z (um)",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), constrained_layout=True)

    im_freq = None
    for col_idx, (title, st_sl, f_sl, m_sl, extent, cross, xlabel, ylabel) in enumerate(views):
        # Row 0: 3D Carrier FM Frequency overlay on structural anatomy
        ax_top = axes[0, col_idx]
        ax_top.imshow(st_sl, cmap="gray", vmin=0.0, vmax=1.0, extent=extent, aspect="equal")
        im_freq = ax_top.imshow(
            f_sl,
            cmap="turbo",
            vmin=MIN_FREQ_MHZ,
            vmax=MAX_FREQ_MHZ,
            extent=extent,
            aspect="equal",
            alpha=0.90,
            interpolation="nearest",
        )
        ax_top.axvline(cross[0], color="white", linestyle=":", linewidth=0.9, alpha=0.65)
        ax_top.axhline(cross[1], color="white", linestyle=":", linewidth=0.9, alpha=0.65)
        ax_top.set_title(f"FM Frequency: {title}")
        ax_top.set_xlabel(xlabel)
        ax_top.set_ylabel(ylabel)

        # Row 1: 3D Anisotropic Segmented FM Domains
        ax_bot = axes[1, col_idx]
        ax_bot.imshow(st_sl, cmap="gray", vmin=0.0, vmax=1.0, extent=extent, aspect="equal")
        ax_bot.imshow(_colorize_labels(m_sl, max_label), extent=extent, aspect="equal", interpolation="nearest")
        ax_bot.axvline(cross[0], color="white", linestyle=":", linewidth=0.9, alpha=0.65)
        ax_bot.axhline(cross[1], color="white", linestyle=":", linewidth=0.9, alpha=0.65)
        ax_bot.set_title(f"3D FM Domains (n={max_label}): {title}")
        ax_bot.set_xlabel(xlabel)
        ax_bot.set_ylabel(ylabel)

    if im_freq is not None:
        cbar = fig.colorbar(im_freq, ax=axes[0, :], shrink=0.92, pad=0.02)
        cbar.set_label("MinD Carrier Frequency (mHz)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(
    output_dir: Path = OUTPUT_DIR,
    n_frames: int = N_FRAMES,
) -> tuple[pd.DataFrame, Path]:
    """Execute 5D SPIM loading, 3D registration, lag alignment, 3D vocoder, and domain segmentation."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inspect Flamingo SPIM folder metadata before loading voxels
    meta = cs.inspect_file_metadata(SPIM_DIR)
    dt_s = float(meta.dt_s or 8.98)
    vox = meta.voxel_um or {"z": 2.5, "y": 0.8125, "x": 0.8125}
    dz_um = float(vox.get("z") or 2.5)
    dxy_um = float(vox.get("y") or 0.8125)
    delays_s = list(meta.channel_delays_s or [0.0, 3.87])
    print(
        f"[Step 1] Inspected {SPIM_DIR.name}: shape={meta.raw_shape} (T,Z,C,Y,X), "
        f"dt={dt_s:.2f} s, voxel=({dz_um:.2f}, {dxy_um:.4f}, {dxy_um:.4f}) um, "
        f"channel_delays_s={delays_s}"
    )

    # Step 2: Load representative 5D time window with z_policy="keep", subtract dark offset, and crop hydrogel
    vol, _ = cs.load_image(SPIM_DIR, z_policy="keep", t_slice=slice(0, int(n_frames)), return_metadata=True)
    dark_offset = float(estimate_dark_offset(vol, percentile=1.0))
    vol_clean = torch.clamp(vol.float() - dark_offset, min=0.0)
    y0, y1, x0, x1 = find_tissue_bbox_3d(vol_clean, margin_xy_px=12)
    vol_crop = vol_clean[:, :, :, y0:y1, x0:x1].contiguous()
    print(
        f"[Step 2] Loaded {n_frames} frames {tuple(vol.shape)}, dark_offset={dark_offset:.1f} AU, "
        f"cropped tissue -> {tuple(vol_crop.shape)}"
    )

    # Step 3: Wave-safe 3D (dZ, dY, dX) registration on Channel 0 (ERK-KTR anatomy)
    vol_reg, shifts = cs.register_wave_safe_3d(
        vol_crop,
        reg_channel=REG_CHANNEL,
        dt_s=dt_s,
        temporal_block_s=30.0,
        upsample_factor=6,
        return_shifts=True,
    )
    max_shifts = shifts.abs().max(dim=0).values.detach().cpu().numpy()
    print(
        f"[Step 3] 3D registration complete: max |shift| = "
        f"(dZ={max_shifts[0]:.2f}, dY={max_shifts[1]:.2f}, dX={max_shifts[2]:.2f}) voxels"
    )

    # Step 4: Compensate 3.87 s sequential Z-sweep inter-channel lag in Fourier space
    vol_aligned = cs.shift_channel_lag_fourier(
        vol_reg,
        dt_s=dt_s,
        channel_delays_s=delays_s,
        align_to_channel=0,
    )
    print(f"[Step 4] Fourier lag alignment applied (aligned C02 by {delays_s[1]:.2f} s to C01)")

    # Step 5: Compute true 3D Phase Vocoder features across all 34 Z-planes
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    voc = cs.generate_vocoder_features(
        vol_aligned,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        carrier_channel=CARRIER_CHANNEL,
        z_policy="keep",
        device=device_str,
    )
    freq_zyx = voc["freq_mhz"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_score_zyx = voc["z_score"][CARRIER_CHANNEL].detach().cpu().numpy()
    print(
        f"[Step 5] 3D Vocoder complete on {device_str.upper()}: "
        f"carrier shape={freq_zyx.shape}, max z_score={float(z_score_zyx.max()):.1f}"
    )

    # Step 6: Segment anisotropic 3D FM cellular domains
    masks_3d = cs.segment_fm_barcodes(
        vol_aligned,
        carrier_channel=CARRIER_CHANNEL,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        z_policy="keep",
        voxel_um=meta.voxel_um,
        z_thresh=Z_THRESH,
        freq_cliff_mhz=FREQ_CLIFF_MHZ,
        min_voxels=MIN_VOXELS,
        device=device_str,
    )
    masks_3d_np = np.asarray(masks_3d, dtype=np.int32)
    domains_df = summarize_3d_domains(masks_3d_np, freq_zyx, z_score_zyx, dz_um=dz_um, dxy_um=dxy_um)
    table_path = cs.save_dataframe_safely(domains_df, output_dir / "tutorial_06_3d_domains.parquet")
    print(
        f"[Step 6] Segmented {int(masks_3d_np.max())} 3D FM domains "
        f"(median volume {float(domains_df['volume_um3'].median()):.0f} um^3) -> {table_path}"
    )

    # Step 7: Plot orthogonal (XY, XZ, YZ) 3D FM frequency and segmented domain slices
    structural_zyx = vol_aligned[:, :, REG_CHANNEL].mean(dim=0).detach().cpu().numpy()
    fig_path = plot_orthogonal_3d_slices(
        structural_zyx=structural_zyx,
        freq_zyx=freq_zyx,
        z_score_zyx=z_score_zyx,
        masks_3d=masks_3d_np,
        dz_um=dz_um,
        dxy_um=dxy_um,
        output_path=output_dir / "tutorial_06_volumetric_3d_slices.png",
    )
    print(f"[Step 7] Saved orthogonal 3D slice summary -> {fig_path}")
    return domains_df, fig_path


def launch_gui(n_frames: int = N_FRAMES) -> None:
    """Open the 5D SPIM spheroid volume in napari with physical voxel scaling."""
    import napari

    cs.patch_napari_for_torch()
    meta = cs.inspect_file_metadata(SPIM_DIR)
    vox = meta.voxel_um or {"z": 2.5, "y": 0.8125, "x": 0.8125}
    vol, meta_dict = cs.load_image(SPIM_DIR, z_policy="keep", t_slice=slice(0, int(n_frames)), return_metadata=True)

    viewer = napari.Viewer(title="CellStream Base Case 06: 3D Volumetric Spheroid")
    scale_tzyx = (1.0, float(vox.get("z") or 2.5), float(vox.get("y") or 0.8125), float(vox.get("x") or 0.8125))
    viewer.add_image(
        vol.numpy(),
        name="d10_s2_starved_EGF_spim",
        channel_axis=2,
        scale=scale_tzyx,
        metadata={"acquisition": meta_dict},
    )

    try:
        from napari_cellstream._plugin import make_spectral_widget

        widget = make_spectral_widget(viewer)
        viewer.window.add_dock_widget(widget, name="cellstream spectral analyzer", area="right")
    except ImportError:
        print("napari-cellstream is not installed; opened 5D SPIM volume in napari.")

    napari.run()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags for headless execution or GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 06: 3D Volumetric Spheroid Registration, Lag-Align, Vocoder, and FM Domains."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the 5D SPIM dataset in napari with the napari-cellstream dock widget.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=N_FRAMES,
        help="Number of initial SPIM timepoints to process (default: 120).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for output tables and figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case 06."""
    args = parse_args(argv)
    if args.gui:
        launch_gui(n_frames=args.frames)
        return
    matplotlib.use("Agg")
    run_tutorial(output_dir=args.output, n_frames=args.frames)


if __name__ == "__main__":
    main()
