"""
Tutorial 02 — Downstream Single-Cell Stimulus Response & Deep-Dive Analysis
===========================================================================

Runs either **after** Tutorial Video 02 (consuming `./outputs/cwt_stimulus_result.zarr`
created by GUI `Write to Zarr`) OR **100% standalone** (computes the `beta=6`,
`carrier_channel=0` GPU CWT automatically if the Zarr store is not present).

Beyond where the GUI video stops, this script extracts single-cell trajectories
against `timeseries_masks_for_cwt.tif` for all segmented cells (`minD`, `PKC`, `PKA`)
and produces:
  - `./outputs/single_cell_stimulus_trajectories.csv` (time-resolved CWT table)
  - `./outputs/single_cell_fold_change_summary.csv` (pre/post agonist fold changes)
  - `./outputs/single_cell_stimulus_response.png` (3-channel population time courses)
  - `./outputs/single_cell_coupling_deep_dive.png` (4-panel spatial & dynamic summary)

Usage:
    python downstream_single_cell_analysis.py          # headless post-GUI / standalone
    python downstream_single_cell_analysis.py --gui    # open interactive napari GUI
"""

from __future__ import annotations

import argparse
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
import zarr

from cellstream.cwt import extract_cwt_cellstreams, generate_cwt_image_cellstreams
from cellstream.io import load_image, load_masks, save_dataframe_safely, write_to_zarr
from cellstream.viz import map_data_onto_mask

TUTORIAL_DIR = Path(__file__).resolve().parent
IMG_PATH = TUTORIAL_DIR / "timeseries_for_cwt.tif"
MASK_PATH = TUTORIAL_DIR / "timeseries_masks_for_cwt.tif"
OUT_DIR = TUTORIAL_DIR / "outputs"
ZARR_PATH = OUT_DIR / "cwt_stimulus_result.zarr"

CHANNEL_NAMES = {
    "0": "minD (carrier)",
    "1": "pkc_activity",
    "2": "pka_activity",
}
DT_S = 2.997
AGONIST_FRAME = 61


def launch_interactive_gui():
    """Open napari + cellstream SpectralWidget preloaded with Tutorial 02 dataset."""
    import napari
    from napari_cellstream.spectral_analyzer import SpectralWidget

    viewer = napari.Viewer(title="Tutorial 02 — Stimulus-Coupled CWT")
    sw = SpectralWidget(viewer, use_gpu=torch.cuda.is_available())
    viewer.window.add_dock_widget(sw, name="Spectral Analyzer", area="right")
    sw.load_image(str(IMG_PATH))
    if len(viewer.layers) > 0:
        img_layer = viewer.layers[0]
        img_layer.colormap = "gray"
        img_layer.contrast_limits = (150.0, 1550.0)
        viewer.dims.set_current_step(1, 0)  # Channel 0 (minD carrier)
    napari.run()


def ensure_cwt_zarr(zarr_path: Path) -> None:
    """Use the GUI-exported Zarr store if available; otherwise compute and save it."""
    if zarr_path.exists():
        print(f"[Tutorial 02] Using existing exported Zarr store: {zarr_path}")
        return

    print(f"[Tutorial 02] {zarr_path} not found; running CWT (beta=6, carrier_channel=0)...")
    use_gpu = torch.cuda.is_available()
    os.environ["SSQ_GPU"] = "1" if use_gpu else "0"
    img = load_image(str(IMG_PATH)).float()
    cwt_res = generate_cwt_image_cellstreams(
        img,
        min_scale=30,
        max_scale=90,
        num_filter_banks=1,
        blocks=64,
        use_gpu=use_gpu,
        bank_method="max_pool",
        normalize_amplitudes=False,
        normalize_histogram=True,
        mean_center=False,
        carrier_channel=0,
        channel_outputs={
            0: ["amp", "freq", "z_score"],
            1: ["amp", "freq", "z_score"],
            2: ["amp", "freq", "z_score"],
        },
        wavelet=("gmw", {"gamma": 3, "beta": 6}),
        nv=32,
    )
    write_to_zarr(cwt_res, str(zarr_path))
    print(f"  Saved CWT results to {zarr_path}")


def run_downstream_analysis():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_cwt_zarr(ZARR_PATH)

    print(f"[Tutorial 02] Loading masks from {MASK_PATH.name}...")
    masks = load_masks(str(MASK_PATH))  # (T, Y, X)
    T, H, W = masks.shape
    max_lbl = int(masks.max().item())

    pixel_counts = np.stack([((masks == cid).sum(dim=(1, 2)).cpu().numpy()) for cid in range(max_lbl + 1)], axis=0)
    active_cids = [cid for cid in range(1, max_lbl + 1) if (pixel_counts[cid] > 50).sum() >= 50]
    print(f"  Trackable cells: {active_cids} (T={T}, dt={DT_S:.3f}s)")

    root = zarr.open_group(str(ZARR_PATH), mode="r")
    rows = []
    time_s = np.arange(T, dtype=np.float64) * DT_S

    summary_curves: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    for ch_key in ("0", "1", "2"):
        if ch_key not in root:
            continue
        ch_grp = root[ch_key]
        ch_label = CHANNEL_NAMES[ch_key]
        summary_curves[ch_key] = {}
        for feat in ("amp", "freq", "z_score"):
            if feat not in ch_grp:
                continue
            arr = torch.from_numpy(np.asarray(ch_grp[feat], dtype=np.float32))  # (T, 1, Y, X)
            means, stds = extract_cwt_cellstreams(arr, masks, nan_for_missing=True)
            m_np = means.cpu().numpy()  # (num_masks, 1, T)
            s_np = stds.cpu().numpy()

            summary_curves[ch_key][feat] = {}
            for cid in active_cids:
                mu_trace = m_np[cid, 0]
                sd_trace = s_np[cid, 0]
                summary_curves[ch_key][feat][cid] = mu_trace
                if feat in ("amp", "z_score"):
                    for t_idx in range(T):
                        rows.append(
                            {
                                "cell_id": int(cid),
                                "frame": int(t_idx),
                                "time_s": float(time_s[t_idx]),
                                "channel": ch_label,
                                "feature": feat,
                                "mean": float(mu_trace[t_idx]),
                                "std": float(sd_trace[t_idx]),
                            }
                        )

    df = pd.DataFrame(rows)
    csv_path = save_dataframe_safely(df, OUT_DIR / "single_cell_stimulus_trajectories.csv")
    print(f"[Tutorial 02] Wrote {len(df)} single-cell trajectory rows to {csv_path}")

    # Pre/Post Agonist Fold-Change Summary Table
    fold_rows = []
    print("\nPre-stimulus (frames 10–55) vs. Post-stimulus (frames 75–245) mean CWT amplitude:")
    for cid in active_cids:
        a0 = summary_curves["0"]["amp"][cid]
        a1 = summary_curves["1"]["amp"][cid]
        a2 = summary_curves["2"]["amp"][cid]
        z2 = summary_curves["2"]["z_score"][cid]

        pre0, post0 = float(np.nanmean(a0[10:55])), float(np.nanmean(a0[75:245]))
        pre1, post1 = float(np.nanmean(a1[10:55])), float(np.nanmean(a1[75:245]))
        pre2, post2 = float(np.nanmean(a2[10:55])), float(np.nanmean(a2[75:245]))

        fc0 = post0 / max(1e-6, pre0)
        fc1 = post1 / max(1e-6, pre1)
        fc2 = post2 / max(1e-6, pre2)
        fold_rows.append(
            {
                "cell_id": cid,
                "pre_minD_amp": pre0,
                "post_minD_amp": post0,
                "minD_fold_change": fc0,
                "pre_pkc_amp": pre1,
                "post_pkc_amp": post1,
                "pkc_fold_change": fc1,
                "pre_pka_amp": pre2,
                "post_pka_amp": post2,
                "pka_fold_change": fc2,
                "peak_pka_z_score": float(np.nanmax(z2[75:245])),
            }
        )
        print(f"  Cell {cid} | minD: {pre0:.4f}->{post0:.4f} ({fc0:.2f}x) | PKA: {pre2:.4f}->{post2:.4f} ({fc2:.2f}x)")

    fold_df = pd.DataFrame(fold_rows)
    fold_csv = save_dataframe_safely(fold_df, OUT_DIR / "single_cell_fold_change_summary.csv")
    print(f"[Tutorial 02] Wrote fold-change summary table to {fold_csv}")

    # Figure 1: 3-channel single-cell CWT amplitude trajectories
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True, facecolor="#0b0e14")
    palette = ["#94a3b8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#38bdf8"]
    stim_t = AGONIST_FRAME * DT_S

    plot_specs = [
        ("0", "Channel 0 — minD Carrier Amplitude (Constitutive)", "CWT Amp"),
        ("1", "Channel 1 — PKC Coupled Amplitude", "CWT Amp"),
        ("2", "Channel 2 — PKA Coupled Amplitude (Agonist Turn-On)", "CWT Amp"),
    ]
    for ax, (ch_k, title, ylabel) in zip(axes, plot_specs):
        ax.set_facecolor("#111827")
        for idx, cid in enumerate(active_cids):
            tr = summary_curves[ch_k]["amp"][cid]
            ax.plot(time_s, tr, lw=2.0, color=palette[idx % len(palette)], label=f"Cell {cid}")
        ax.axvline(stim_t, color="#fbbf24", ls="--", lw=1.6, alpha=0.9, label="Agonist added (~frame 61)" if ch_k == "0" else None)
        ax.set_title(title, color="#f1f5f9", fontsize=11, pad=6)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=10)
        ax.tick_params(colors="#94a3b8")
        ax.grid(color="#1f2937", linestyle=":", linewidth=0.8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        if ch_k == "0":
            ax.legend(loc="upper right", ncol=3, fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    axes[-1].set_xlabel("Time (s)", color="#cbd5e1", fontsize=10.5)
    plt.tight_layout()
    plot_path = OUT_DIR / "single_cell_stimulus_response.png"
    plt.savefig(plot_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Tutorial 02] Saved trajectory plot to {plot_path}")

    # Figure 2: Post-GUI 4-panel deep dive (spatial fold-change map, bar comparison, Z kymograph, carrier stability)
    fig2, ax2 = plt.subplots(2, 2, figsize=(13.5, 10.2), facecolor="#0b0e14")
    for ax in ax2.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel A: Spatial PKA fold-change mapped onto masks at frame 115
    mask_ref = masks[115].long()
    mask_ref_np = mask_ref.cpu().numpy()
    fc_map = map_data_onto_mask(mask_ref, fold_df, "pka_fold_change").cpu().numpy()
    fc_masked = np.ma.masked_where((mask_ref_np == 0) | (fc_map <= 0), fc_map)
    cmap_inf = plt.get_cmap("inferno").copy()
    cmap_inf.set_bad("#0b0e14")
    im_fc = ax2[0, 0].imshow(fc_masked, cmap=cmap_inf, vmin=0.8, vmax=max(5.0, float(fold_df["pka_fold_change"].max())))
    cb_fc = plt.colorbar(im_fc, ax=ax2[0, 0], fraction=0.046, pad=0.04)
    cb_fc.set_label("PKA Post/Pre CWT Fold-Change", color="#cbd5e1", fontsize=9)
    cb_fc.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax2[0, 0].set_title("Single-Cell PKA Stimulus Fold-Change Map", color="#f1f5f9", fontsize=11.5, pad=8)
    ax2[0, 0].set_xticks([])
    ax2[0, 0].set_yticks([])

    # Panel B: Carrier vs PKC vs PKA fold-change per cell
    x_pos = np.arange(len(active_cids))
    bw = 0.25
    ax2[0, 1].bar(x_pos - bw, fold_df["minD_fold_change"], width=bw, color="#38bdf8", label="minD (Carrier)")
    ax2[0, 1].bar(x_pos, fold_df["pkc_fold_change"], width=bw, color="#fbbf24", label="PKC")
    ax2[0, 1].bar(x_pos + bw, fold_df["pka_fold_change"], width=bw, color="#f472b6", label="PKA")
    ax2[0, 1].axhline(1.0, color="#94a3b8", ls="--", lw=1.2)
    ax2[0, 1].set_xticks(x_pos)
    ax2[0, 1].set_xticklabels([f"Cell {c}" for c in active_cids])
    ax2[0, 1].set_ylabel("Post / Pre CWT Amplitude Ratio", color="#cbd5e1", fontsize=10)
    ax2[0, 1].set_title("Constitutive Carrier (~1x) vs. Coupled Responders", color="#f1f5f9", fontsize=11.5, pad=8)
    ax2[0, 1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    ax2[0, 1].grid(color="#1f2937", ls=":", lw=0.8, axis="y")

    # Panel C: Single-cell PKA CWT Z-score kymograph
    z_mat = np.stack([summary_curves["2"]["z_score"][cid] for cid in active_cids], axis=0)
    z_masked = np.ma.masked_invalid(z_mat)
    cmap_v = plt.get_cmap("viridis").copy()
    cmap_v.set_bad("#0b0e14")
    im_k = ax2[1, 0].imshow(
        z_masked,
        aspect="auto",
        cmap=cmap_v,
        extent=[time_s[0], time_s[-1], len(active_cids) - 0.5, -0.5],
        vmin=float(np.nanpercentile(z_mat, 10)),
        vmax=float(np.nanpercentile(z_mat, 98)),
    )
    ax2[1, 0].axvline(stim_t, color="#fbbf24", ls="--", lw=1.8, label="Agonist (~frame 61)")
    ax2[1, 0].set_yticks(range(len(active_cids)))
    ax2[1, 0].set_yticklabels([f"Cell {c}" for c in active_cids])
    ax2[1, 0].set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
    ax2[1, 0].set_title("PKA Carrier-Locked CWT Z-Score Kymograph", color="#f1f5f9", fontsize=11.5, pad=8)
    cb_k = plt.colorbar(im_k, ax=ax2[1, 0], fraction=0.046, pad=0.04)
    cb_k.set_label("CWT Z-Score", color="#cbd5e1", fontsize=9)
    cb_k.ax.tick_params(colors="#cbd5e1", labelsize=8)

    # Panel D: Carrier minD scale ridge stability across time
    if "freq" in summary_curves.get("0", {}):
        for idx, cid in enumerate(active_cids):
            f_tr = summary_curves["0"]["freq"][cid]
            ax2[1, 1].plot(time_s, f_tr, lw=1.9, color=palette[idx % len(palette)], label=f"Cell {cid}")
        ax2[1, 1].axvline(stim_t, color="#fbbf24", ls="--", lw=1.6)
        ax2[1, 1].set_title("Carrier (minD) CWT Scale Ridge Stability", color="#f1f5f9", fontsize=11.5, pad=8)
        ax2[1, 1].set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
        ax2[1, 1].set_ylabel("Mean minD Scale Ridge", color="#cbd5e1", fontsize=10)
        ax2[1, 1].legend(loc="upper right", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
        ax2[1, 1].grid(color="#1f2937", ls=":", lw=0.8)

    fig2.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.07, wspace=0.25, hspace=0.30)
    deep_png = OUT_DIR / "single_cell_coupling_deep_dive.png"
    plt.savefig(deep_png, dpi=150, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print(f"[Tutorial 02] Saved deep-dive 4-panel figure to {deep_png}")


def main():
    parser = argparse.ArgumentParser(description="Tutorial 02 Downstream Stimulus Analysis & GUI Launcher")
    parser.add_argument("--gui", action="store_true", help="Launch interactive napari-cellstream GUI")
    args = parser.parse_args()
    if args.gui:
        launch_interactive_gui()
    else:
        run_downstream_analysis()


if __name__ == "__main__":
    main()
