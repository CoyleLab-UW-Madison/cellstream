"""
Tutorial 02 — Downstream Single-Cell Stimulus Response Quantification
======================================================================

Consumes the Zarr store exported from the napari-cellstream GUI in Tutorial 02
(`./outputs/cwt_stimulus_result.zarr`) together with the dynamic single-cell
track masks (`./timeseries_masks_for_cwt.tif`) to extract per-cell CWT amplitude
trajectories for:
  - Channel 0: minD (constitutive oscillatory carrier)
  - Channel 1: pkc_activity (agonist-responsive PKC data line)
  - Channel 2: pka_activity (agonist-responsive PKA data line)

If `./outputs/cwt_stimulus_result.zarr` does not exist yet (for example, when
running this script standalone prior to opening the GUI), it automatically
generates it using the exact GUI parameters (`min_scale=30, max_scale=90,
carrier_channel=0, wavelet=('gmw', {'gamma': 3, 'beta': 6})`).

Usage:
    python downstream_single_cell_analysis.py
"""

from __future__ import annotations

import os
from pathlib import Path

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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_cwt_zarr(ZARR_PATH)

    print(f"[Tutorial 02] Loading masks from {MASK_PATH.name}...")
    masks = load_masks(str(MASK_PATH))  # (T, Y, X)
    T, H, W = masks.shape
    max_lbl = int(masks.max().item())

    # Identify cell IDs that stay present in at least 50 frames
    pixel_counts = np.stack([((masks == cid).sum(dim=(1, 2)).cpu().numpy()) for cid in range(max_lbl + 1)], axis=0)
    active_cids = [cid for cid in range(1, max_lbl + 1) if (pixel_counts[cid] > 50).sum() >= 50]
    print(f"  Trackable cells: {active_cids} (T={T}, dt={DT_S:.3f}s)")

    root = zarr.open_group(str(ZARR_PATH), mode="r")
    rows = []
    time_s = np.arange(T, dtype=np.float64) * DT_S

    summary_curves = {}
    for ch_key in ("0", "1", "2"):
        if ch_key not in root:
            continue
        ch_grp = root[ch_key]
        ch_label = CHANNEL_NAMES[ch_key]
        summary_curves[ch_key] = {}
        for feat in ("amp", "z_score"):
            if feat not in ch_grp:
                continue
            arr = torch.from_numpy(np.asarray(ch_grp[feat], dtype=np.float32))  # (T, 1, Y, X)
            means, stds = extract_cwt_cellstreams(arr, masks, nan_for_missing=True)
            m_np = means.cpu().numpy()  # (num_masks, 1, T)
            s_np = stds.cpu().numpy()

            for cid in active_cids:
                mu_trace = m_np[cid, 0]
                sd_trace = s_np[cid, 0]
                if feat == "amp":
                    summary_curves[ch_key][cid] = mu_trace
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

    print("\nPre-stimulus (frames 10–55) vs. Post-stimulus (frames 75–245) mean CWT amplitude:")
    for ch_key in ("0", "2"):
        ch_label = CHANNEL_NAMES[ch_key]
        for cid in active_cids:
            tr = summary_curves[ch_key][cid]
            pre = float(np.nanmean(tr[10:55]))
            post = float(np.nanmean(tr[75:245]))
            ratio = post / max(1e-6, pre)
            print(f"  Cell {cid} | {ch_label:16s}: pre={pre:.4f}  post={post:.4f}  ({ratio:.2f}x)")

    # Plot single-cell constitutive carrier vs agonist-induced PKA & PKC trajectories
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
            tr = summary_curves[ch_k][cid]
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
    print(f"[Tutorial 02] Saved summary plot to {plot_path}")


if __name__ == "__main__":
    main()
