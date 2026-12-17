"""
Custom `.toml` pipeline hook for Tutorial 02 (`tutorial_02_pipeline.toml`).

Combines outputs from the `coupled_cwt` Morlet lock-in stage (`<stem>_coupling_cells`,
`coupled_cwt/carrier_amp`) and the pixelwise `cwt` (`gmw` `beta=6`) stage
(`cwt/*/ch_0/amp`, `cwt/*/ch_2/amp`), renders a 4-panel coupled responder diagnostic
sheet, and returns the merged summary DataFrame (`agonist_responder_summary`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import zarr

from cellstream.cwt import extract_cwt_cellstreams
from cellstream.io import load_dataframe_safely


def _clean_stem(p: Path) -> str:
    return p.name[:-5] if p.name.lower().endswith(".zarr") else p.stem


def plot_coupled_responder_report(
    stores: Sequence[Path],
    output: Optional[str] = None,
    stim_frame: int = 61,
) -> pd.DataFrame:
    """Merge Morlet responder calls with beta=6 CWT fold changes and plot diagnostics."""
    store_path = Path(stores[0])
    out_dir = Path(output) if output else store_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _clean_stem(store_path)

    root = zarr.open_group(str(store_path), mode="r")
    meta_acq = dict(root.attrs.get("acquisition", {}))
    dt_s = float(meta_acq.get("dt_s") or 2.997)

    # Load Morlet coupled_cwt summary table
    tbl_p = out_dir / f"{stem}_coupling_cells.parquet"
    if not tbl_p.exists() and not tbl_p.with_suffix(".csv").exists():
        tbl_p = store_path.parent / f"{stem}_coupling_cells.parquet"
    cdf = load_dataframe_safely(tbl_p).copy()

    # Load Morlet carrier amplitude trajectories (N, T)
    morlet_car_amp = np.asarray(root["coupled_cwt"]["carrier_amp"][:])
    T = morlet_car_amp.shape[1]
    time_s = np.arange(T, dtype=np.float64) * dt_s
    stim_t = int(stim_frame) * dt_s

    # Locate pixelwise beta=6 CWT group inside Zarr (`processed` or `raw_timeseries`)
    cwt_parent = "processed" if ("cwt" in root and "processed" in root["cwt"]) else "raw_timeseries"
    cwt_grp = root["cwt"][cwt_parent]
    amp0_4d = np.asarray(cwt_grp["ch_0"]["amp"][:], dtype=np.float32)  # (T, 1, Y, X)
    amp2_4d = np.asarray(cwt_grp["ch_2"]["amp"][:], dtype=np.float32)  # (T, 1, Y, X)

    masks_np = np.asarray(root["masks"][:], dtype=np.int64)
    masks_t = torch.from_numpy(masks_np)

    m0, _ = extract_cwt_cellstreams(torch.from_numpy(amp0_4d), masks_t, nan_for_missing=True)
    m2, _ = extract_cwt_cellstreams(torch.from_numpy(amp2_4d), masks_t, nan_for_missing=True)
    m0_np = m0[:, 0, :].cpu().numpy()
    m2_np = m2[:, 0, :].cpu().numpy()

    min_d_fold = []
    pka_fold = []
    for cid in cdf["cell_id"].astype(int).tolist():
        if cid < m0_np.shape[0]:
            f0 = float(np.nanmean(m0_np[cid, 75:245])) / max(1e-6, float(np.nanmean(m0_np[cid, 10:55])))
            f2 = float(np.nanmean(m2_np[cid, 75:245])) / max(1e-6, float(np.nanmean(m2_np[cid, 10:55])))
        else:
            f0 = f2 = float("nan")
        min_d_fold.append(f0)
        pka_fold.append(f2)
    cdf["cwt_beta6_minD_fold"] = min_d_fold
    cdf["cwt_beta6_pka_fold"] = pka_fold

    # Render 4-panel coupled responder report
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), facecolor="#0b0e14")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    palette = ["#94a3b8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#38bdf8"]
    cids = cdf["cell_id"].astype(int).tolist()

    # Panel A: Morlet carrier amplitude over time
    ax_a = axes[0, 0]
    for i, cid in enumerate(cids):
        if i < morlet_car_amp.shape[0]:
            ax_a.plot(time_s, morlet_car_amp[i], lw=2.0, color=palette[i % len(palette)], label=f"Cell {cid}")
    ax_a.axvline(stim_t, color="#fbbf24", ls="--", lw=1.6, label=f"Stimulus (f{stim_frame})")
    ax_a.set_title("Morlet Carrier (minD) Lock-In Amplitude", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_a.set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
    ax_a.set_ylabel("Carrier Amplitude", color="#cbd5e1", fontsize=10)
    ax_a.legend(loc="upper right", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax_a.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel B: Coupled PKA modulation (ch2_peak_dk) & coherence per cell
    ax_b = axes[0, 1]
    x = np.arange(len(cids))
    pk_vals = cdf["ch2_peak_dk"].to_numpy() if "ch2_peak_dk" in cdf.columns else cdf["cwt_beta6_pka_fold"].to_numpy()
    coh_vals = cdf["ch2_coherence_r"].to_numpy() if "ch2_coherence_r" in cdf.columns else np.zeros(len(cids))
    bar_cols = ["#f472b6" if bool(r) else "#64748b" for r in cdf.get("ch2_responder", [True] * len(cids))]
    bars = ax_b.bar(x, pk_vals, width=0.52, color=bar_cols, edgecolor="#0f172a")
    for b_rect, r_c, resp_cls in zip(bars, coh_vals, cdf["responder_class"].astype(str)):
        ax_b.text(
            b_rect.get_x() + b_rect.get_width() * 0.5,
            float(b_rect.get_height()) + 0.015 * max(1.0, float(np.nanmax(pk_vals))),
            f"r={r_c:.2f}\n{resp_cls.replace('_RESPONDER', '')}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#e2e8f0",
        )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"Cell {c}" for c in cids])
    ax_b.set_ylim(0.0, max(1.2, float(np.nanmax(pk_vals)) * 1.28))
    ax_b.set_title("Agonist-Coupled PKA Response (ch2_peak_dk & Coherence r)", color="#f1f5f9", fontsize=11.5, pad=8)
    ax_b.set_ylabel("Peak Net Coupling (dk)", color="#cbd5e1", fontsize=10)
    ax_b.grid(color="#1f2937", ls=":", lw=0.8, axis="y")

    # Panels C & D: Additive Cyan (minD) + Magenta (PKA) CWT beta=6 Spatial Maps Pre vs Post
    for ax_img, t_idx, title_txt in (
        (axes[1, 0], 35, "Pre-Agonist Composite (t=35): Cyan minD + Magenta PKA"),
        (axes[1, 1], 115, "Post-Agonist Composite (t=115): Coupled Ignition"),
    ):
        a0_slc = amp0_4d[t_idx, 0]
        a2_slc = amp2_4d[t_idx, 0]
        n0 = np.clip((a0_slc - 0.08) / (1.45 - 0.08), 0.0, 1.0)
        n2 = np.clip((a2_slc - 0.025) / (0.19 - 0.025), 0.0, 1.0)
        rgb = np.stack(
            [
                np.clip(n2, 0.0, 1.0),
                np.clip(n0, 0.0, 1.0),
                np.clip(n0 + n2, 0.0, 1.0),
            ],
            axis=-1,
        )
        ax_img.imshow(rgb)
        ax_img.set_title(title_txt, color="#f1f5f9", fontsize=11.0, pad=8)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    fig.subplots_adjust(left=0.06, right=0.97, top=0.94, bottom=0.06, wspace=0.20, hspace=0.26)
    report_png = out_dir / "toml_coupled_responder_report.png"
    plt.savefig(report_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[tutorial_02_hooks] Saved coupled responder report to {report_png}")
    return cdf
