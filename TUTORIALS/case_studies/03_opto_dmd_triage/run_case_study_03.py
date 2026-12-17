"""Case Study 03: Optogenetic DMD Stimulation Zone Partitioning & PRE/ON/POST Triage.

Demonstrates `rasterize_dmd_rois` and `partition_dmd_zones` from
`cellstream.workflows.opto_triage` with scatter guard-band dilation and piecewise
PRE/ON/POST Phase Vocoder frequency-shift triage using `example_timeseries_mini_0.tif`
paired with synthetic Nikon-format DMD polygons.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.workflows.opto_triage import partition_dmd_zones, rasterize_dmd_rois

CASE_DIR = Path(__file__).resolve().parent
IMG_PATH = CASE_DIR / "../../base_cases/01_fm_barcodes_and_vocoder/example_timeseries_mini_0.tif"
MASK_PATH = CASE_DIR / "../../base_cases/02_biosensor_lock_in_with_masks/example_timeseries_mini_0_masks.tif"
OUT_DIR = CASE_DIR / "outputs"

CARRIER_CHANNEL = 1
MIN_FREQ_MHZ = 10.0
MAX_FREQ_MHZ = 95.0
Z_THRESH = 3.5
GUARD_DILATION_PX = 8

# Synthetic Nikon-format StimulationROI specifications in normalized [-1, 1] Y-down coordinates
SYNTHETIC_DMD_ROIS: List[Dict[str, Any]] = [
    {
        "shapeType": "Polygon",
        "basePoints": [
            [-0.72, -0.58],
            [-0.12, -0.62],
            [-0.06, 0.08],
            [-0.66, 0.14],
        ],
    },
    {
        "shapeType": "Ellipse",
        "centerX": 0.42,
        "centerY": 0.34,
        "sizeX": 0.46,
        "sizeY": 0.40,
        "rotationZ": 0.25,
    },
]

EPOCH_BOUNDS: List[Tuple[str, int, int]] = [
    ("PRE", 0, 120),
    ("ON", 120, 240),
    ("POST", 240, 361),
]


def synthesize_dmd_optogenetic_perturbation(
    img: torch.Tensor,
    zones: Dict[str, Any],
    carrier_channel: int = CARRIER_CHANNEL,
    on_slice: Tuple[int, int] = (120, 240),
    speedup_factor: float = 1.28,
    amp_scale_on: float = 0.78,
) -> torch.Tensor:
    """Apply a realistic reversible ON-epoch optogenetic frequency speedup inside IN_ROI.

    The underlying live-cell monolayer (`example_timeseries_mini_0.tif`) supplies real
    polyclonal MinDE dynamics during PRE and POST, as well as untouched DARK_CONTROL cells.
    During the ON epoch, oscillatory dynamics strictly inside `zones["in_roi"]` are time-warped
    by `speedup_factor` and modestly attenuated in amplitude, while a faint optical-scatter
    halo is added inside the guard band (`dilated_roi & ~in_roi`) to illustrate why
    guard-band exclusion protects `OUT_ROI` and `DARK_CONTROL` baselines.
    """
    out = img.clone().float()
    i0, i1 = on_slice
    n_on = i1 - i0
    t_local = np.arange(n_on, dtype=np.float64)

    def _warp_region(mask_2d: np.ndarray, freq_mult: float, amp_mult: float) -> None:
        ys, xs = np.where(mask_2d)
        if len(ys) == 0:
            return
        # Sample oscillatory trajectories from the full movie to avoid edge wrap artifacts
        full_pix = img[:, carrier_channel, ys, xs].float().cpu().numpy()  # (T, N_px)
        baseline = full_pix[i0:i1].mean(axis=0, keepdims=True)
        osc_full = full_pix - full_pix.mean(axis=0, keepdims=True)
        t_src = (i0 + t_local * freq_mult) % (full_pix.shape[0] - 1)
        idx_lo = np.floor(t_src).astype(np.int64)
        idx_hi = np.minimum(idx_lo + 1, full_pix.shape[0] - 1)
        frac = (t_src - idx_lo)[:, None]
        warped = (1.0 - frac) * osc_full[idx_lo] + frac * osc_full[idx_hi]
        out[i0:i1, carrier_channel, ys, xs] = torch.from_numpy((baseline + amp_mult * warped).astype(np.float32))

    in_roi = np.asarray(zones["in_roi"], dtype=bool)
    halo = np.asarray(zones["dilated_roi"], dtype=bool) & (~in_roi)
    _warp_region(in_roi, freq_mult=speedup_factor, amp_mult=amp_scale_on)
    _warp_region(halo, freq_mult=1.08, amp_mult=0.94)
    return out


def classify_cell_phenotype(amp_ratio: float, freq_ratio: float, pre_osc_frac: float, on_osc_frac: float) -> str:
    """Assign an optogenetic triage phenotype matching `cellstream.workflows.opto_triage` thresholds."""
    if pre_osc_frac < 0.05 and on_osc_frac < 0.05:
        return "NO_PRE_OR_ON_WAVES"
    if on_osc_frac < 0.05 or (np.isfinite(amp_ratio) and amp_ratio < 0.30):
        return "WAVE_SILENCE"
    if np.isfinite(amp_ratio) and amp_ratio < 0.70 and np.isfinite(freq_ratio) and freq_ratio >= 1.15:
        return "AM_DROP_FM_SPEEDUP"
    if np.isfinite(amp_ratio) and amp_ratio < 0.70:
        return "AM_ATTENUATION"
    if np.isfinite(freq_ratio) and freq_ratio <= 0.85:
        return "FM_SLOWDOWN"
    if np.isfinite(freq_ratio) and freq_ratio >= 1.15:
        return "FM_SPEEDUP"
    return "NO_CLEAR_EFFECT"


def summarize_epochs_and_cells(
    epoch_vocoders: Dict[str, Dict[str, Any]],
    masks_2d: np.ndarray,
    zones: Dict[str, Any],
    carrier_channel: int = CARRIER_CHANNEL,
    z_thresh: float = Z_THRESH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute zone-level and per-cell PRE/ON/POST Vocoder frequency and amplitude summaries."""
    zone_rows: List[Dict[str, Any]] = []
    for zname in ("in_roi", "out_roi", "dark_control"):
        zmask = np.asarray(zones[zname], dtype=bool)
        for ep_name, _, _ in EPOCH_BOUNDS:
            voc = epoch_vocoders[ep_name]
            f_map = voc["freq_mhz"][carrier_channel].detach().cpu().numpy()
            a_map = voc["amp_phys"][carrier_channel].detach().cpu().numpy()
            z_map = voc["z_score"][carrier_channel].detach().cpu().numpy()
            osc = zmask & (z_map >= z_thresh) & np.isfinite(f_map)
            zone_rows.append(
                {
                    "zone": zname.upper(),
                    "epoch": ep_name,
                    "n_px": int(zmask.sum()),
                    "osc_frac": float(osc.sum() / max(int(zmask.sum()), 1)),
                    "med_freq_mhz": float(np.nanmedian(f_map[osc])) if np.any(osc) else np.nan,
                    "q25_freq_mhz": float(np.nanpercentile(f_map[osc], 25.0)) if np.any(osc) else np.nan,
                    "q75_freq_mhz": float(np.nanpercentile(f_map[osc], 75.0)) if np.any(osc) else np.nan,
                    "med_amp": float(np.nanmedian(a_map[osc])) if np.any(osc) else np.nan,
                }
            )
    zone_df = pd.DataFrame(zone_rows)

    stim_set = set(int(c) for c in zones["stim_cell_ids"])
    dark_set = set(int(c) for c in zones["dark_cell_ids"])
    in_roi_mask = np.asarray(zones["in_roi"], dtype=bool)

    cell_rows: List[Dict[str, Any]] = []
    for cid in sorted(int(c) for c in np.unique(masks_2d) if int(c) > 0):
        cmask = masks_2d == cid
        if int(cmask.sum()) < 25:
            continue
        if cid in stim_set:
            in_frac = float((cmask & in_roi_mask).sum() / cmask.sum())
            zone_lbl = "IN_ROI" if in_frac >= 0.40 else "PARTIAL_ROI"
            eval_mask = (cmask & in_roi_mask) if in_frac >= 0.40 else (cmask & np.asarray(zones["out_roi"], dtype=bool))
            if int(eval_mask.sum()) < 10:
                eval_mask = cmask
        elif cid in dark_set:
            zone_lbl = "DARK_CONTROL"
            eval_mask = cmask
        else:
            zone_lbl = "GUARD_BAND"
            eval_mask = cmask

        ep_stats: Dict[str, Tuple[float, float, float]] = {}
        for ep_name, _, _ in EPOCH_BOUNDS:
            voc = epoch_vocoders[ep_name]
            f_map = voc["freq_mhz"][carrier_channel].detach().cpu().numpy()
            a_map = voc["amp_phys"][carrier_channel].detach().cpu().numpy()
            z_map = voc["z_score"][carrier_channel].detach().cpu().numpy()
            osc = eval_mask & (z_map >= z_thresh) & np.isfinite(f_map)
            osc_frac = float(osc.sum() / max(int(eval_mask.sum()), 1))
            f_med = float(np.nanmedian(f_map[osc])) if int(osc.sum()) >= 4 else np.nan
            a_med = float(np.nanmedian(a_map[osc])) if int(osc.sum()) >= 4 else float(np.nanmedian(a_map[eval_mask]))
            ep_stats[ep_name] = (f_med, a_med, osc_frac)

        f_pre, a_pre, o_pre = ep_stats["PRE"]
        f_on, a_on, o_on = ep_stats["ON"]
        f_post, a_post, _ = ep_stats["POST"]
        if not (np.isfinite(f_pre) and np.isfinite(f_on)):
            continue
        freq_ratio = f_on / max(f_pre, 1e-6)
        amp_ratio = a_on / max(a_pre, 1e-6)
        phenotype = classify_cell_phenotype(amp_ratio, freq_ratio, o_pre, o_on)

        cell_rows.append(
            {
                "cell_id": cid,
                "zone": zone_lbl,
                "area_px": int(cmask.sum()),
                "pre_freq_mhz": f_pre,
                "on_freq_mhz": f_on,
                "post_freq_mhz": f_post,
                "delta_freq_on_pre_mhz": f_on - f_pre,
                "freq_ratio_on_pre": freq_ratio,
                "amp_ratio_on_pre": amp_ratio,
                "phenotype": phenotype,
            }
        )

    return zone_df, pd.DataFrame(cell_rows)


def run_analysis(
    img_path: Path = IMG_PATH,
    mask_path: Path = MASK_PATH,
    out_dir: Path = OUT_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Dict[str, Any]], np.ndarray]:
    """Execute DMD ROI rasterization, zone partitioning, and PRE/ON/POST Vocoder triage."""
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cs.load_image(str(img_path.resolve()))
    masks_raw = cs.load_masks(str(mask_path.resolve()))
    masks_2d = (masks_raw[0] if masks_raw.ndim == 3 else masks_raw).detach().cpu().numpy().astype(np.int32)
    dt_s = float(img.dt_s or 1.0)
    _, _, H, W = img.shape

    # 1. Rasterize Nikon-format DMD polygons and partition cells with 8-px scatter guard band
    roi_mask = rasterize_dmd_rois(SYNTHETIC_DMD_ROIS, height=H, width=W)
    zones = partition_dmd_zones(masks_2d, roi_mask, guard_dilation_px=GUARD_DILATION_PX)

    # 2. Apply reversible ON-epoch optogenetic perturbation strictly inside IN_ROI
    movie_opto = synthesize_dmd_optogenetic_perturbation(img, zones)

    # 3. Run piecewise PRE / ON / POST Phase Vocoder independently per epoch
    epoch_vocoders: Dict[str, Dict[str, Any]] = {}
    for ep_name, i0, i1 in EPOCH_BOUNDS:
        epoch_vocoders[ep_name] = cs.generate_vocoder_features(
            movie_opto[i0:i1],
            dt_s=dt_s,
            min_freq_mhz=MIN_FREQ_MHZ,
            max_freq_mhz=MAX_FREQ_MHZ,
            detrend_degree=2,
            carrier_channel=CARRIER_CHANNEL,
        )

    # 4. Aggregate zone-level and per-cell triage metrics
    zone_df, cell_df = summarize_epochs_and_cells(epoch_vocoders, masks_2d, zones)

    csv_path = out_dir / "case_study_03_triage_summary.csv"
    cell_df.to_csv(csv_path, index=False)

    bg_img = movie_opto[:, CARRIER_CHANNEL].mean(dim=0).detach().cpu().numpy()
    fig = build_diagnostic_figure(bg_img, roi_mask, zones, epoch_vocoders, zone_df, cell_df)
    fig_path = out_dir / "case_study_03_opto_dmd_triage.png"
    fig.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    in_cells = cell_df[cell_df["zone"] == "IN_ROI"]
    dk_cells = cell_df[cell_df["zone"] == "DARK_CONTROL"]
    print(
        f"[Case Study 03] Partitioned {len(zones['stim_cell_ids'])} stimulated vs. "
        f"{len(zones['dark_cell_ids'])} dark-control cells (guard={GUARD_DILATION_PX} px)"
    )
    print(
        f"[Case Study 03] Median ON/PRE freq ratio: IN_ROI={in_cells['freq_ratio_on_pre'].median():.3f} | "
        f"DARK_CONTROL={dk_cells['freq_ratio_on_pre'].median():.3f}"
    )
    print(f"[Case Study 03] Saved table:  {csv_path}")
    print(f"[Case Study 03] Saved figure: {fig_path}")
    return zone_df, cell_df, zones, epoch_vocoders, bg_img


def build_diagnostic_figure(
    bg_img: np.ndarray,
    roi_mask: np.ndarray,
    zones: Dict[str, Any],
    epoch_vocoders: Dict[str, Dict[str, Any]],
    zone_df: pd.DataFrame,
    cell_df: pd.DataFrame,
) -> plt.Figure:
    """Render a 4-panel optogenetic DMD zone partition and PRE/ON/POST triage figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.2), facecolor="#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel A: Spatial DMD Zone Partition with scatter guard band
    ax_a = axes[0, 0]
    p_lo, p_hi = np.percentile(bg_img, [2.0, 99.0])
    bg_norm = np.clip((bg_img - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0)
    rgb = np.stack([bg_norm * 0.45] * 3, axis=-1)
    rgb[zones["dark_control"]] = rgb[zones["dark_control"]] * 0.35 + np.array([0.30, 0.42, 0.58]) * 0.65
    rgb[zones["out_roi"]] = rgb[zones["out_roi"]] * 0.25 + np.array([0.85, 0.35, 0.85]) * 0.75
    rgb[zones["in_roi"]] = rgb[zones["in_roi"]] * 0.20 + np.array([0.10, 0.82, 0.96]) * 0.80
    ax_a.imshow(np.clip(rgb, 0.0, 1.0))
    ax_a.contour(roi_mask.astype(float), levels=[0.5], colors=["#22d3ee"], linewidths=1.5)
    ax_a.contour(zones["dilated_roi"].astype(float), levels=[0.5], colors=["#fbbf24"], linewidths=1.2, linestyles="--")
    ax_a.set_title("A. DMD Zones (Cyan=IN_ROI, Magenta=OUT_ROI, Gold=Guard)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # Panel B: Spatial ON - PRE frequency shift map (Delta f in mHz)
    ax_b = axes[0, 1]
    f_pre = epoch_vocoders["PRE"]["freq_mhz"][CARRIER_CHANNEL].detach().cpu().numpy()
    f_on = epoch_vocoders["ON"]["freq_mhz"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_pre = epoch_vocoders["PRE"]["z_score"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_on = epoch_vocoders["ON"]["z_score"][CARRIER_CHANNEL].detach().cpu().numpy()
    valid = (z_pre >= Z_THRESH) & (z_on >= Z_THRESH)
    df_map = np.where(valid, f_on - f_pre, np.nan)
    cmap_df = plt.get_cmap("coolwarm").copy()
    cmap_df.set_bad("#0b0f17")
    im_b = ax_b.imshow(df_map, cmap=cmap_df, vmin=-20.0, vmax=20.0)
    ax_b.contour(roi_mask.astype(float), levels=[0.5], colors=["#f8fafc"], linewidths=1.3)
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
    cb_b.set_label("Delta Freq ON - PRE (mHz)", color="#cbd5e1", fontsize=9)
    cb_b.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_b.set_title("B. Spatial Frequency Shift Map (ON - PRE)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    # Panel C: Zone-level PRE -> ON -> POST frequency trajectories with IQR bars
    ax_c = axes[1, 0]
    zone_colors = {"IN_ROI": "#22d3ee", "OUT_ROI": "#e879f9", "DARK_CONTROL": "#94a3b8"}
    ep_order = ["PRE", "ON", "POST"]
    x_ep = np.arange(len(ep_order))
    for z_lbl, color in zone_colors.items():
        sub = zone_df[zone_df["zone"] == z_lbl].set_index("epoch").loc[ep_order]
        meds = sub["med_freq_mhz"].to_numpy(float)
        err_lo = meds - sub["q25_freq_mhz"].to_numpy(float)
        err_hi = sub["q75_freq_mhz"].to_numpy(float) - meds
        ax_c.errorbar(
            x_ep,
            meds,
            yerr=[np.maximum(err_lo, 0.0), np.maximum(err_hi, 0.0)],
            marker="o",
            lw=2.2,
            capsize=4,
            color=color,
            label=z_lbl,
        )
    ax_c.axvspan(0.65, 1.35, color="#38bdf8", alpha=0.12, label="DMD Light ON")
    ax_c.set_xticks(x_ep)
    ax_c.set_xticklabels(ep_order, fontsize=9.5, color="#e2e8f0")
    ax_c.set_ylabel("Median Carrier Frequency (mHz)", color="#cbd5e1", fontsize=9.5)
    ax_c.set_title("C. Reversible PRE / ON / POST Frequency Trajectories", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_c.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper right")
    ax_c.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel D: Per-cell triage scatter (amp_ratio vs. freq_ratio)
    ax_d = axes[1, 1]
    for z_lbl, color, mk in [
        ("DARK_CONTROL", "#94a3b8", "o"),
        ("PARTIAL_ROI", "#e879f9", "s"),
        ("IN_ROI", "#22d3ee", "^"),
    ]:
        sub = cell_df[cell_df["zone"] == z_lbl]
        if sub.empty:
            continue
        ax_d.scatter(
            sub["amp_ratio_on_pre"],
            sub["freq_ratio_on_pre"],
            c=color,
            marker=mk,
            s=42,
            alpha=0.88,
            edgecolors="#0f172a",
            linewidths=0.5,
            label=f"{z_lbl} (n={len(sub)})",
        )
    ax_d.axhline(1.15, color="#fbbf24", ls="--", lw=1.2, label="FM_SPEEDUP threshold (1.15x)")
    ax_d.axvline(0.70, color="#f87171", ls=":", lw=1.2, label="AM_ATTENUATION threshold (0.70x)")
    ax_d.scatter([1.0], [1.0], color="#ffffff", marker="+", s=90, linewidths=1.5, zorder=5)
    ax_d.set_xlabel("ON / PRE Amplitude Ratio", color="#cbd5e1", fontsize=9.5)
    ax_d.set_ylabel("ON / PRE Frequency Ratio", color="#cbd5e1", fontsize=9.5)
    ax_d.set_title("D. Single-Cell Optogenetic Triage Space", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_d.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="upper right")
    ax_d.grid(color="#1f2937", ls=":", lw=0.8)

    fig.suptitle(
        "Case Study 03: Optogenetic DMD Zone Partitioning & PRE/ON/POST Triage",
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
