"""Case Study 01: 2D (D, E) Stoichiometry Manifold & Aclonal Spatial Coherence.

Builds on Base Case 01 (`example_timeseries_mini_0.tif`) paired with single-cell
masks (`example_timeseries_mini_0_masks.tif`) to separate intrinsic stoichiometry
tuning from extrinsic spatial coupling across an oscillating MinDE monolayer.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.manifolds import apply_manifold_demodulation, fit_reference_manifold
from cellstream.workflows.stemcell_manifold import compute_spatial_coherence_and_geometry

CASE_DIR = Path(__file__).resolve().parent
IMG_PATH = CASE_DIR / "../../base_cases/01_fm_barcodes_and_vocoder/example_timeseries_mini_0.tif"
MASK_PATH = CASE_DIR / "../../base_cases/02_biosensor_lock_in_with_masks/example_timeseries_mini_0_masks.tif"
OUT_DIR = CASE_DIR / "outputs"

# Channel layout of example_timeseries_mini_0.tif: Ch0 = MinE, Ch1 = MinD (carrier)
E_CHANNEL = 0
D_CHANNEL = 1
MIN_FREQ_MHZ = 10.0
MAX_FREQ_MHZ = 85.0
Z_MIN = 4.0
MIN_AREA_PX = 25
PIXEL_UM = 0.65
COHERENCE_RADIUS_UM = 35.0
MIN_STOICH_DIFF = 0.35


def extract_stoichiometry_cell_table(
    img: torch.Tensor,
    masks_2d: np.ndarray,
    vocoder: Dict[str, Any],
    d_channel: int = D_CHANNEL,
    e_channel: int = E_CHANNEL,
    z_min: float = Z_MIN,
    min_area_px: int = MIN_AREA_PX,
) -> pd.DataFrame:
    """Aggregate per-cell MinD/MinE fluorescence intensity and Phase Vocoder features."""
    mean_raw = img.float().mean(dim=0).detach().cpu().numpy()  # (C, H, W)
    freq_map = vocoder["freq_mhz"][d_channel].detach().cpu().numpy()
    z_map = vocoder["z_score"][d_channel].detach().cpu().numpy()
    amp_map = vocoder["amp_phys"][d_channel].detach().cpu().numpy()
    dphi_map = vocoder["dphi_deg"][e_channel].detach().cpu().numpy()

    rows: list[Dict[str, Any]] = []
    for cid in sorted(int(c) for c in np.unique(masks_2d) if int(c) > 0):
        cell_mask = masks_2d == cid
        area = int(cell_mask.sum())
        if area < min_area_px:
            continue

        z_vals = z_map[cell_mask]
        hi_snr = cell_mask & (z_map >= z_min) & np.isfinite(freq_map)
        if int(hi_snr.sum()) < 5:
            continue

        ys, xs = np.where(cell_mask)
        d_mean = float(np.nanmean(mean_raw[d_channel][cell_mask]))
        e_mean = float(np.nanmean(mean_raw[e_channel][cell_mask]))
        freq_med = float(np.nanmedian(freq_map[hi_snr]))
        z_mean = float(np.nanmean(z_vals))
        amp_mean = float(np.nanmean(amp_map[hi_snr]))
        dphi_rad = np.deg2rad(dphi_map[hi_snr])
        dphi_deg = float(np.rad2deg(np.arctan2(np.nanmean(np.sin(dphi_rad)), np.nanmean(np.cos(dphi_rad)))))

        rows.append(
            {
                "cell_id": cid,
                "area_px": area,
                "centroid_y": float(ys.mean()),
                "centroid_x": float(xs.mean()),
                "D_mean": d_mean,
                "E_mean": e_mean,
                "freq_mhz_mean": freq_med,
                "z_score_mean": z_mean,
                "amp_phys_mean": amp_mean,
                "dphi_deg_mean": dphi_deg,
            }
        )

    return pd.DataFrame(rows)


def run_analysis(
    img_path: Path = IMG_PATH,
    mask_path: Path = MASK_PATH,
    out_dir: Path = OUT_DIR,
) -> Tuple[pd.DataFrame, Dict[str, Any], np.ndarray]:
    """Run Vocoder extraction, 2D manifold fitting, and aclonal spatial coherence analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 4D (T, C, Y, X) movie and 2D segmentation mask
    img = cs.load_image(str(img_path.resolve()))
    masks_raw = cs.load_masks(str(mask_path.resolve()))
    masks_2d = (masks_raw[0] if masks_raw.ndim == 3 else masks_raw).detach().cpu().numpy().astype(np.int32)

    # 2. Compute sub-bin Phase Vocoder frequency, spectral Z-score, and cross-channel phase
    vocoder = cs.generate_vocoder_features(
        img,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        carrier_channel=D_CHANNEL,
    )

    # 3. Build single-cell stoichiometry and frequency table
    cell_df = extract_stoichiometry_cell_table(img, masks_2d, vocoder)

    # 4. Fit empirical 2D (MinD, MinE) -> frequency reference manifold and demodulate residuals
    manifold = fit_reference_manifold(
        cell_df,
        x_col="D_mean",
        y_col="E_mean",
        target_col="freq_mhz_mean",
        bins=18,
        min_count=1,
        smooth_sigma=1.2,
    )
    demod_df = apply_manifold_demodulation(cell_df, manifold, out_prefix="dF")

    # 5. Compute Crofton boundary morphology and aclonal spatial neighborhood coherence
    enriched_df = compute_spatial_coherence_and_geometry(
        demod_df,
        masks=masks_2d,
        pixel_um=PIXEL_UM,
        radius_um=COHERENCE_RADIUS_UM,
        freq_col="freq_mhz_mean",
        stoich_col="log2_ED",
        min_stoich_diff=MIN_STOICH_DIFF,
        shell_edges_um=(0.0, 15.0, 25.0, 38.0, 55.0),
    )

    # Save summary table
    csv_path = out_dir / "case_study_01_summary.csv"
    enriched_df.to_csv(csv_path, index=False)

    # Save 4-panel diagnostic figure
    fig = build_diagnostic_figure(enriched_df, manifold, masks_2d)
    fig_path = out_dir / "case_study_01_manifold_and_coherence.png"
    fig.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(
        f"[Case Study 01] Analyzed {len(enriched_df)} oscillatory cells | "
        f"F_eq={manifold['f_eq']:.2f} mHz | "
        f"median c_all={enriched_df['c_all'].median():.3f} | "
        f"median c_aclonal={enriched_df['c_aclonal'].median():.3f}"
    )
    print(f"[Case Study 01] Saved table:  {csv_path}")
    print(f"[Case Study 01] Saved figure: {fig_path}")
    return enriched_df, manifold, masks_2d


def build_diagnostic_figure(
    df: pd.DataFrame,
    manifold: Dict[str, Any],
    masks_2d: np.ndarray,
) -> plt.Figure:
    """Create a 4-panel diagnostic figure of the 2D manifold and spatial coherence maps."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2), facecolor="#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    grid = np.asarray(manifold["grid"], dtype=np.float64)
    x_min, x_max = manifold["x_bounds"]
    y_min, y_max = manifold["y_bounds"]
    f_lo = float(np.nanpercentile(df["freq_mhz_mean"], 5.0))
    f_hi = float(np.nanpercentile(df["freq_mhz_mean"], 95.0))

    # Panel A: 2D (D, E) reference manifold surface with single-cell overlay
    ax_a = axes[0, 0]
    im_a = ax_a.imshow(
        grid.T,
        origin="lower",
        aspect="auto",
        extent=[x_min, x_max, y_min, y_max],
        cmap="turbo",
        vmin=f_lo,
        vmax=f_hi,
    )
    ax_a.scatter(
        df["D_mean"],
        df["E_mean"],
        c=df["freq_mhz_mean"],
        cmap="turbo",
        vmin=f_lo,
        vmax=f_hi,
        s=34,
        edgecolors="#ffffff",
        linewidths=0.45,
        alpha=0.92,
    )
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.04)
    cb_a.set_label("Frequency (mHz)", color="#cbd5e1", fontsize=9)
    cb_a.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_a.set_title("A. 2D (MinD, MinE) Reference Manifold", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_a.set_xlabel("Mean MinD Intensity (a.u.)", color="#cbd5e1", fontsize=9.5)
    ax_a.set_ylabel("Mean MinE Intensity (a.u.)", color="#cbd5e1", fontsize=9.5)

    # Panel B: Stoichiometry vs. observed frequency colored by manifold residual dF_manifold
    ax_b = axes[0, 1]
    vmax_res = max(4.0, float(np.nanpercentile(np.abs(df["dF_manifold"]), 95.0)))
    sc_b = ax_b.scatter(
        df["log2_ED"],
        df["freq_mhz_mean"],
        c=df["dF_manifold"],
        cmap="coolwarm",
        vmin=-vmax_res,
        vmax=vmax_res,
        s=42,
        edgecolors="#0f172a",
        linewidths=0.5,
    )
    ax_b.axhline(float(manifold["f_eq"]), color="#fbbf24", ls="--", lw=1.3, label=f"F_eq = {manifold['f_eq']:.1f} mHz")
    cb_b = fig.colorbar(sc_b, ax=ax_b, fraction=0.046, pad=0.04)
    cb_b.set_label("Residual dF_manifold (mHz)", color="#cbd5e1", fontsize=9)
    cb_b.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_b.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper left")
    ax_b.grid(color="#1f2937", ls=":", lw=0.8)
    ax_b.set_title("B. Stoichiometry Scaling & Demodulated Residuals", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_b.set_xlabel("Stoichiometry log2(MinE / MinD)", color="#cbd5e1", fontsize=9.5)
    ax_b.set_ylabel("Vocoder Frequency (mHz)", color="#cbd5e1", fontsize=9.5)

    # Panel C: Spatial map of extrinsic residual shift dF_manifold painted onto masks
    ax_c = axes[1, 0]
    active_ids = df["cell_id"].to_numpy(dtype=np.int32)
    res_raw = cs.map_data_onto_mask(masks_2d, df, column="dF_manifold").numpy()
    res_img = np.where(np.isin(masks_2d, active_ids), res_raw, np.nan)
    cmap_res = plt.get_cmap("coolwarm").copy()
    cmap_res.set_bad("#0b0f17")
    im_c = ax_c.imshow(res_img, cmap=cmap_res, vmin=-vmax_res, vmax=vmax_res)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)
    cb_c.set_label("dF_manifold (mHz)", color="#cbd5e1", fontsize=9)
    cb_c.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_c.set_title("C. Spatial Extrinsic Frequency Residual Map", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    # Panel D: Spatial aclonal neighborhood coherence map (c_aclonal)
    ax_d = axes[1, 1]
    coh_raw = cs.map_data_onto_mask(masks_2d, df, column="c_aclonal").numpy()
    coh_img = np.where(np.isin(masks_2d, active_ids), coh_raw, np.nan)
    cmap_coh = plt.get_cmap("viridis").copy()
    cmap_coh.set_bad("#0b0f17")
    im_d = ax_d.imshow(coh_img, cmap=cmap_coh, vmin=0.0, vmax=1.0)
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    cb_d.set_label("Aclonal Coherence c_aclonal", color="#cbd5e1", fontsize=9)
    cb_d.ax.tick_params(colors="#cbd5e1", labelsize=8)
    med_all = float(df["c_all"].median())
    med_acl = float(df["c_aclonal"].median())
    ax_d.set_title(
        f"D. Aclonal Spatial Coherence (med c_all={med_all:.2f}, c_acl={med_acl:.2f})",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_d.set_xticks([])
    ax_d.set_yticks([])

    fig.suptitle(
        "Case Study 01: Stoichiometry Manifold Demodulation & Aclonal Spatial Coherence",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def main() -> None:
    """Entry point for standalone headless execution."""
    run_analysis()


if __name__ == "__main__":
    main()
