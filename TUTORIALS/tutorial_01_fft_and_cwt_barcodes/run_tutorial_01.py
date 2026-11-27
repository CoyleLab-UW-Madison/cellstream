"""
Tutorial 01 — Interactive FFT Frequency Barcodes & Time-Resolved CWT Overlay
==========================================================================

Reproduces the Tutorial Video 01 workflow directly from this folder using
`example_timeseries_mini_0.tif` & `example_timeseries_mini_0_masks.tif`, and
extends past where the GUI video stops with single-cell extraction & plots:

  1. Load the 361-frame, 2-channel MinE / MinD movie (Channel 0 = MinE, Channel 1 = MinD).
  2. Compute pixelwise FFT features (`max_bin=40`) and False-Color Spectra
     across bins 6–30 (18–85 mHz) to resolve overlapping cells by frequency.
  3. Compute carrier-locked CWT features (`scales 90–145`, `carrier_channel=1`)
     for time-resolved `amp`, `freq`, and `z_score` maps and export `./outputs/tutorial_01_cwt.zarr`.
  4. Quantify single-cell dominant frequencies, FFT Z-scores, MinE/MinD stoichiometry
     vs. frequency, and CWT frequency trajectories -> `./outputs/tutorial_01_single_cell_summary.csv`
     + `./outputs/tutorial_01_single_cell_barcodes.png`.

Run headless (default):
    python run_tutorial_01.py

Launch the interactive napari GUI preloaded with the dataset:
    python run_tutorial_01.py --gui
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cellstream.cwt import extract_cwt_cellstreams, generate_cwt_image_cellstreams
from cellstream.fft import generate_fft_features, query_fft_features
from cellstream.io import load_image, load_masks, save_dataframe_safely, write_to_zarr
from cellstream.viz import color_by_axis, map_data_onto_mask

TUTORIAL_DIR = Path(__file__).resolve().parent
DATA_PATH = TUTORIAL_DIR / "example_timeseries_mini_0.tif"
MASK_PATH = TUTORIAL_DIR / "example_timeseries_mini_0_masks.tif"
OUT_DIR = TUTORIAL_DIR / "outputs"

# Clean spike-free reference pixel highlighted in the video walkthrough
TARGET_ROW, TARGET_COL = 139, 117


def launch_interactive_gui():
    """Open napari + cellstream SpectralWidget with the Tutorial 01 dataset loaded."""
    import napari
    from napari_cellstream.spectral_analyzer import SpectralWidget

    viewer = napari.Viewer(title="Tutorial 01 — FFT Barcodes & CWT Overlay")
    sw = SpectralWidget(viewer, use_gpu=torch.cuda.is_available())
    viewer.window.add_dock_widget(sw, name="Spectral Analyzer", area="right")
    sw.load_image(str(DATA_PATH))
    if len(viewer.layers) > 0:
        img_layer = viewer.layers[0]
        img_layer.colormap = "gray"
        img_layer.contrast_limits = (132.0, 860.0)
        viewer.dims.set_current_step(1, 1)  # Channel 1 (MinD)
    napari.run()


def _build_single_cell_barcodes(
    raw_img: torch.Tensor,
    fft_res: dict,
    cwt_res: dict,
    masks: torch.Tensor,
    fs_hz: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Aggregate pixelwise FFT & CWT maps onto segmented cell masks and plot post-GUI summary."""
    T, C, H, W = raw_img.shape
    mask_2d = masks[0].long() if masks.dim() > 2 else masks.long()
    mask_np = mask_2d.cpu().numpy()

    # Query dominant MinD carrier frequency, SNR (z-score), and MinE–MinD phase offset
    queried = query_fft_features(
        fft_res,
        cutoff_frequency_bin=6,
        carrier_index=1,
        sampling={"fs": float(fs_hz), "N": int(T)},
        peak_method="normalized_amplitude",
        fft_features_to_process=["full_amplitude", "normalized_amplitude", "z_score", "phase"],
    )
    freq_mhz_map = (queried["frequencies"][1].cpu().numpy() * 1000.0).astype(np.float32)
    z_map = queried["queried_z_score"][1].cpu().numpy()
    amp_d_map = queried["queried_amplitude"][1].cpu().numpy()
    dphi_rad_map = queried["queried_phase_difference"][0].cpu().numpy()
    # Wrap MinE - MinD phase difference into [-180, 180) deg cleanly
    dphi_deg_map = ((np.rad2deg(dphi_rad_map) + 180.0) % 360.0) - 180.0

    # Time-averaged fluorescence intensity per channel (expression / stoichiometry proxy)
    mean_raw = raw_img.float().mean(dim=0).cpu().numpy()  # (C, H, W)

    # Single-cell CWT trajectories (mean & temporal stability) via extract_cwt_cellstreams
    cwt_d_amp_m, _ = extract_cwt_cellstreams(cwt_res[1]["amp"], mask_2d, nan_for_missing=True)
    cwt_d_freq_m, _ = extract_cwt_cellstreams(cwt_res[1]["freq"], mask_2d, nan_for_missing=True)
    cwt_d_amp_np = cwt_d_amp_m[:, 0, :].cpu().numpy()   # (max_id+1, T)
    cwt_d_freq_np = cwt_d_freq_m[:, 0, :].cpu().numpy()

    rows = []
    for cid in sorted(int(x) for x in np.unique(mask_np) if int(x) > 0):
        m = mask_np == cid
        area = int(m.sum())
        if area < 25:
            continue
        ys, xs = np.where(m)
        e_mean = float(np.nanmean(mean_raw[0][m]))
        d_mean = float(np.nanmean(mean_raw[1][m]))
        log2_ed = float(np.log2(max(e_mean, 1e-6) / max(d_mean, 1e-6)))
        # Circular median approximation via complex unit average for phase offset
        dp_vals = dphi_rad_map[m]
        dphi_circ = float(np.rad2deg(np.angle(np.nanmean(np.exp(1j * dp_vals)))))
        rows.append(
            {
                "cell_id": cid,
                "area_px": area,
                "centroid_y": float(ys.mean()),
                "centroid_x": float(xs.mean()),
                "minE_mean": e_mean,
                "minD_mean": d_mean,
                "log2_MinE_MinD": log2_ed,
                "dom_freq_mhz": float(np.nanmedian(freq_mhz_map[m])),
                "fft_z_score": float(np.nanmedian(z_map[m])),
                "fft_amp": float(np.nanmedian(amp_d_map[m])),
                "dphi_deg": dphi_circ,
                "cwt_minD_amp_mean": float(np.nanmean(cwt_d_amp_np[cid])),
                "cwt_minD_scale_mean": float(np.nanmean(cwt_d_freq_np[cid])),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = save_dataframe_safely(df, OUT_DIR / "tutorial_01_single_cell_summary.csv")
    print(f"  Extracted {len(df)} single-cell barcodes -> {csv_path}")

    # Plot 4-panel downstream post-GUI figure
    freq_cell_img = map_data_onto_mask(mask_2d, df, "dom_freq_mhz").cpu().numpy()
    freq_masked = np.ma.masked_where((mask_np == 0) | (freq_cell_img <= 0), freq_cell_img)

    osc = df[df["fft_z_score"] >= 3.0].copy()
    if osc.empty:
        osc = df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), facecolor="#0b0e14")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel A: Cell-level frequency barcode map via map_data_onto_mask
    ax_map = axes[0, 0]
    cmap_t = plt.get_cmap("turbo").copy()
    cmap_t.set_bad("#0b0e14")
    im = ax_map.imshow(freq_masked, cmap=cmap_t, vmin=18.0, vmax=85.0)
    cb = plt.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
    cb.set_label("Dominant Freq (mHz)", color="#cbd5e1", fontsize=9)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_map.set_title("Single-Cell MinD Frequency Map (mHz)", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_map.set_xticks([])
    ax_map.set_yticks([])

    # Panel B: Population frequency distribution
    ax_hist = axes[0, 1]
    ax_hist.hist(osc["dom_freq_mhz"].dropna(), bins=18, range=(15.0, 90.0), color="#38bdf8", edgecolor="#0f172a", alpha=0.88)
    med_f = float(osc["dom_freq_mhz"].median()) if not osc.empty else 0.0
    ax_hist.axvline(med_f, color="#fbbf24", ls="--", lw=1.6, label=f"Median = {med_f:.1f} mHz (n={len(osc)})")
    ax_hist.set_title("Oscillatory Cell Frequency Distribution (Z >= 3.0)", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_hist.set_xlabel("Dominant Frequency (mHz)", color="#cbd5e1", fontsize=10)
    ax_hist.set_ylabel("Cell Count", color="#cbd5e1", fontsize=10)
    ax_hist.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    ax_hist.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel C: MinE/MinD stoichiometry vs frequency
    ax_sc = axes[1, 0]
    sc = ax_sc.scatter(
        osc["log2_MinE_MinD"],
        osc["dom_freq_mhz"],
        c=osc["fft_z_score"],
        cmap="viridis",
        s=42,
        edgecolors="#0f172a",
        linewidths=0.6,
        alpha=0.92,
    )
    cb_sc = plt.colorbar(sc, ax=ax_sc, fraction=0.046, pad=0.04)
    cb_sc.set_label("FFT Z-Score", color="#cbd5e1", fontsize=9)
    cb_sc.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_sc.set_title("MinE/MinD Stoichiometry vs. Oscillation Frequency", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_sc.set_xlabel("log2(MinE / MinD Intensity Ratio)", color="#cbd5e1", fontsize=10)
    ax_sc.set_ylabel("Dominant Frequency (mHz)", color="#cbd5e1", fontsize=10)
    ax_sc.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel D: Representative CWT carrier scale trajectories spanning quantiles
    ax_tr = axes[1, 1]
    osc_sorted = osc.sort_values("dom_freq_mhz").reset_index(drop=True)
    if len(osc_sorted) >= 4:
        picks = [osc_sorted.iloc[int(round(q * (len(osc_sorted) - 1)))] for q in (0.12, 0.38, 0.65, 0.90)]
    else:
        picks = [osc_sorted.iloc[i] for i in range(len(osc_sorted))]
    cols = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6"]
    t_s = np.arange(T, dtype=np.float64) / max(1e-6, float(fs_hz))
    for i, row in enumerate(picks):
        cid = int(row["cell_id"])
        ax_tr.plot(
            t_s,
            cwt_d_freq_np[cid],
            lw=2.0,
            color=cols[i % len(cols)],
            label=f"Cell {cid} ({row['dom_freq_mhz']:.1f} mHz)",
        )
    ax_tr.set_title("Single-Cell CWT Wavelet Scale Ridge Over Time", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_tr.set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
    ax_tr.set_ylabel("Mean MinD CWT Scale Ridge", color="#cbd5e1", fontsize=10)
    ax_tr.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    ax_tr.grid(color="#1f2937", ls=":", lw=0.8)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.07, wspace=0.25, hspace=0.30)
    out_png = OUT_DIR / "tutorial_01_single_cell_barcodes.png"
    plt.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved post-GUI single-cell barcode figure to {out_png}")
    return df, dphi_deg_map


def run_headless_pipeline():
    """Execute the Tutorial 01 FFT + False-Color + CWT + single-cell pipeline from this folder."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available()
    os.environ["SSQ_GPU"] = "1" if use_gpu else "0"
    device = torch.device("cuda" if use_gpu else "cpu")

    print(f"[Tutorial 01] Loading {DATA_PATH.name} and {MASK_PATH.name}...")
    img, meta = load_image(str(DATA_PATH), return_metadata=True)
    masks = load_masks(str(MASK_PATH))
    fs_hz = float((meta.get("fs_hz") if isinstance(meta, dict) else getattr(meta, "fs_hz", None)) or 1.0)
    print(f"  Loaded image={tuple(img.shape)} (T, C, Y, X), masks={tuple(masks.shape)}, fs={fs_hz:.4f} Hz")

    # 1. Whole-field FFT (bins 0..40 -> 0..111 mHz)
    print("[Tutorial 01] Computing whole-field FFT features (max_bin=40)...")
    fft_res = generate_fft_features(
        img.float(),
        normalize_histogram=True,
        max_bin=40,
        batch_size=512,
        device=device,
        fft_features_to_process=["full_amplitude", "normalized_amplitude", "z_score", "phase"],
    )
    fft_z = fft_res["z_score"].cpu()  # (40, C, Y, X)
    print(f"  FFT z_score shape: {tuple(fft_z.shape)}")

    # 2. False-Color Spectra over bins 6..30 (18..85 mHz)
    print("[Tutorial 01] Generating False-Color Spectra (bins 6–30, cmap='turbo')...")
    false_color = color_by_axis(fft_z[6:30], axis=0, cmap="turbo").numpy()  # (C, Y, X, 3)

    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()

    # 3. Carrier-locked CWT (scales 90..145, carrier_channel=1 MinD)
    print("[Tutorial 01] Computing CWT features (scales 90–145, carrier_channel=1)...")
    cwt_res = generate_cwt_image_cellstreams(
        img.float(),
        min_scale=90,
        max_scale=145,
        num_filter_banks=1,
        blocks=128,
        use_gpu=use_gpu,
        bank_method="max_pool",
        normalize_amplitudes=False,
        normalize_histogram=True,
        mean_center=False,
        carrier_channel=1,
        channel_outputs={
            0: ["amp", "freq", "z_score"],
            1: ["amp", "freq", "z_score"],
        },
        wavelet=("gmw", {"gamma": 3, "beta": 60}),
        nv=32,
    )

    zarr_path = OUT_DIR / "tutorial_01_cwt.zarr"
    write_to_zarr(cwt_res, str(zarr_path))
    print(f"  Exported CWT results to {zarr_path}")

    # 4. Save 4-panel GUI-matching summary figure
    raw_np = img.numpy()
    t_show = 120
    cwt_amp = cwt_res[1]["amp"][t_show, 0].numpy()
    cwt_freq = cwt_res[1]["freq"][t_show, 0].numpy()

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.1), facecolor="#0b0e14")
    titles = [
        f"Raw MinD (Ch 1, t={t_show})",
        "FFT Z-Score Slice (Bin 21, 58 mHz)",
        "False-Color FFT Barcode (Bins 6–30)",
        f"CWT Transparent freq/amp (t={t_show})",
    ]
    axes[0].imshow(raw_np[t_show, 1], cmap="gray", vmin=132, vmax=860)
    axes[0].plot(TARGET_COL, TARGET_ROW, "co", ms=7, mfc="none", mew=1.8)
    axes[1].imshow(fft_z[21, 1].numpy(), cmap="gray", vmin=0.8, vmax=6.2)
    axes[2].imshow(np.clip(false_color[1], 0.0, 1.0))

    axes[3].imshow(cwt_amp, cmap="gray", vmin=0.03, vmax=0.48)
    axes[3].imshow(cwt_freq, cmap="turbo", vmin=92.0, vmax=136.0, alpha=0.42)

    for ax, title in zip(axes, titles):
        ax.set_title(title, color="#e2e8f0", fontsize=12, pad=10)
        ax.axis("off")

    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.03, wspace=0.04)
    fig_path = OUT_DIR / "tutorial_01_summary.png"
    plt.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved summary figure to {fig_path}")

    # 5. Post-GUI single-cell extraction & barcode figure
    print("[Tutorial 01] Running post-GUI single-cell extraction...")
    _build_single_cell_barcodes(img, fft_res, cwt_res, masks, fs_hz=fs_hz)


def main():
    parser = argparse.ArgumentParser(description="Run Tutorial 01 (FFT Barcodes & CWT Overlay)")
    parser.add_argument("--gui", action="store_true", help="Launch interactive napari-cellstream GUI")
    args = parser.parse_args()
    if args.gui:
        launch_interactive_gui()
    else:
        run_headless_pipeline()


if __name__ == "__main__":
    main()
