"""
Custom `.toml` pipeline hook for Tutorial 01 (`tutorial_01_pipeline.toml`).

Generates a 4-panel Phase Vocoder diagnostic figure from the shared `.zarr`
workspace and returns the filtered high-SNR single-cell barcode DataFrame, which
`cellstream` saves automatically as `high_snr_barcode_cells.parquet` (or `.csv`).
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
import zarr

from cellstream.io import load_dataframe_safely


def _clean_stem(p: Path) -> str:
    return p.name[:-5] if p.name.lower().endswith(".zarr") else p.stem


def summarize_and_plot_barcodes(
    stores: Sequence[Path],
    output: Optional[str] = None,
    z_min: float = 4.0,
) -> pd.DataFrame:
    """Filter high-SNR oscillatory cells and render a Phase Vocoder diagnostic sheet."""
    store_path = Path(stores[0])
    out_dir = Path(output) if output else store_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _clean_stem(store_path)

    root = zarr.open_group(str(store_path), mode="r")
    freq_mhz = np.asarray(root["freq_mhz"][:])
    z_score = np.asarray(root["z_score"][:])
    dphi_e = np.asarray(root["vocoder"]["dphi_deg"][0]) if ("vocoder" in root and "dphi_deg" in root["vocoder"]) else None

    tbl_hint = root.attrs.get("cells_table")
    df_path = Path(str(tbl_hint)) if tbl_hint else (out_dir / f"{stem}_cells.parquet")
    df = load_dataframe_safely(df_path)

    df = df.copy()
    df["log2_MinE_MinD"] = np.log2(np.maximum(df["E_mean"].to_numpy(), 1e-6) / np.maximum(df["D_mean"].to_numpy(), 1e-6))
    osc = df[df["z_score_mean"] >= float(z_min)].copy()
    if osc.empty:
        osc = df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0), facecolor="#0b0e14")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel A: Phase Vocoder MinD FM barcode map masked to Z >= z_min
    f_masked = np.ma.masked_where(z_score < float(z_min), freq_mhz)
    cmap_t = plt.get_cmap("turbo").copy()
    cmap_t.set_bad("#0b0e14")
    im_f = axes[0, 0].imshow(f_masked, cmap=cmap_t, vmin=16.0, vmax=85.0)
    cb_f = plt.colorbar(im_f, ax=axes[0, 0], fraction=0.046, pad=0.04)
    cb_f.set_label("MinD Vocoder Freq (mHz)", color="#cbd5e1", fontsize=9)
    cb_f.ax.tick_params(colors="#cbd5e1", labelsize=8)
    axes[0, 0].set_title(f"Vocoder FM Barcode Map (Z >= {z_min:.1f})", color="#f1f5f9", fontsize=11.5, pad=8)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    # Panel B: Pixelwise Vocoder Z-score SNR
    im_z = axes[0, 1].imshow(np.nan_to_num(z_score, nan=0.0), cmap="magma", vmin=0.0, vmax=max(8.0, float(np.nanpercentile(z_score, 99.0))))
    cb_z = plt.colorbar(im_z, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cb_z.set_label("Spectral Z-Score", color="#cbd5e1", fontsize=9)
    cb_z.ax.tick_params(colors="#cbd5e1", labelsize=8)
    axes[0, 1].set_title("MinD Carrier Spectral SNR (Z-Score)", color="#f1f5f9", fontsize=11.5, pad=8)
    axes[0, 1].set_xticks([])
    axes[0, 1].set_yticks([])

    # Panel C: MinE vs MinD cross-channel phase offset
    if "dphi_deg_mean" in osc.columns and osc["dphi_deg_mean"].notna().any():
        vals = osc["dphi_deg_mean"].dropna().to_numpy()
    elif dphi_e is not None:
        vals = dphi_e[z_score >= float(z_min)]
    else:
        vals = np.array([0.0])
    axes[1, 0].hist(vals, bins=24, range=(-180.0, 180.0), color="#34d399", edgecolor="#0f172a", alpha=0.88)
    axes[1, 0].axvline(float(np.nanmedian(vals)), color="#fbbf24", ls="--", lw=1.6, label=f"Median = {np.nanmedian(vals):.1f} deg")
    axes[1, 0].set_title("MinE vs. MinD Phase Offset Across Oscillators", color="#f1f5f9", fontsize=11.5, pad=8)
    axes[1, 0].set_xlabel("Phase Difference (deg)", color="#cbd5e1", fontsize=10)
    axes[1, 0].set_ylabel("Count", color="#cbd5e1", fontsize=10)
    axes[1, 0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    axes[1, 0].grid(color="#1f2937", ls=":", lw=0.8)

    # Panel D: Stoichiometry vs Frequency
    sc = axes[1, 1].scatter(
        osc["log2_MinE_MinD"],
        osc["freq_mhz_mean"],
        c=osc["z_score_mean"],
        cmap="viridis",
        s=45,
        edgecolors="#0f172a",
        linewidths=0.6,
        alpha=0.92,
    )
    cb_s = plt.colorbar(sc, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cb_s.set_label("Mean Z-Score", color="#cbd5e1", fontsize=9)
    cb_s.ax.tick_params(colors="#cbd5e1", labelsize=8)
    axes[1, 1].set_title("Single-Cell Stoichiometry vs. Vocoder Frequency", color="#f1f5f9", fontsize=11.5, pad=8)
    axes[1, 1].set_xlabel("log2(MinE / MinD)", color="#cbd5e1", fontsize=10)
    axes[1, 1].set_ylabel("Vocoder Frequency (mHz)", color="#cbd5e1", fontsize=10)
    axes[1, 1].grid(color="#1f2937", ls=":", lw=0.8)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.07, wspace=0.25, hspace=0.30)
    diag_png = out_dir / "toml_vocoder_diagnostics.png"
    plt.savefig(diag_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[tutorial_01_hooks] Filtered {len(osc)}/{len(df)} oscillatory cells (Z >= {z_min:.1f}); saved {diag_png}")
    return osc
