"""Case Study 04: Nuclear/Cytoplasmic Compartment Masks & Limit-Cycle Isochrons.

Builds on Base Case 05 (`u2os_nls_minde_22h.ome.tif`, with automatic synthetic
fallback if the 22 h file is absent) to demonstrate nuclear vs. cytoplasmic mask
construction (`cellstream.compartments`), Otsu frequency cleaning (`cellstream.manifolds`),
and coupled limit-cycle isochrons + 5-state FM Markov classification
(`cellstream.workflows.wave_navigator`).
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.compartments import partition_nuclear_cytoplasmic_masks, segment_oscillatory_foreground
from cellstream.io import LazyMovieStream
from cellstream.manifolds import clean_frequency_series_otsu
from cellstream.workflows.wave_navigator import (
    classify_fm_states_and_slow_mod,
    compute_coupled_limit_cycle_isochrons,
)

CASE_DIR = Path(__file__).resolve().parent
MOVIE_PATH = CASE_DIR / "../../base_cases/05_long_movie_stft_and_fm_tracking/u2os_nls_minde_22h.ome.tif"
OUT_DIR = CASE_DIR / "outputs"

STREAM_T_START = 6000
STREAM_T_END = 9600
WINDOW_FRAMES = 90
STEP_FRAMES = 45
MIN_FREQ_MHZ = 8.0
MAX_FREQ_MHZ = 60.0
Z_MIN = 3.0


def generate_synthetic_nls_movie(
    n_frames: int = 1800,
    height: int = 128,
    width: int = 128,
    dt_s: float = 8.0,
) -> Tuple[torch.Tensor, float, str]:
    """Generate a synthetic multi-cell nuclear/cytoplasmic oscillating movie fallback."""
    rng = np.random.default_rng(7)
    t_s = np.arange(n_frames, dtype=np.float64) * dt_s
    t_min = t_s / 60.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    movie = rng.normal(180.0, 4.0, size=(n_frames, 1, height, width)).astype(np.float32)
    centers = [(36, 38), (38, 92), (92, 42), (90, 90)]

    for idx, (cy, cx) in enumerate(centers):
        dist = np.hypot(yy - cy, xx - cx)
        nuc_mask = dist <= 11.0
        cyto_mask = (dist >= 13.0) & (dist <= 20.0)

        # Slow ~75-min limit cycle modulating frequency and nuclear/cytoplasmic amplitude partitioning
        slow_phase = 2.0 * np.pi * (t_min / (68.0 + 10.0 * idx)) + 0.8 * idx
        f_inst_hz = (28.0 + 5.5 * np.sin(slow_phase)) / 1000.0
        fast_phase = np.cumsum(2.0 * np.pi * f_inst_hz * dt_s)

        nuc_env = 26.0 + 10.0 * np.cos(slow_phase)
        cyto_env = 12.0 + 8.0 * np.sin(slow_phase - 0.6)
        # Add two brief cytoplasmic flash bursts per cell
        for flash_t in (t_min[-1] * 0.35 + 6.0 * idx, t_min[-1] * 0.72 + 4.0 * idx):
            cyto_env += 28.0 * np.exp(-0.5 * ((t_min - flash_t) / 5.5) ** 2)

        nuc_wave = (65.0 + nuc_env * np.cos(fast_phase)).astype(np.float32)
        cyto_wave = (25.0 + cyto_env * np.cos(fast_phase - 0.45)).astype(np.float32)

        movie[:, 0, nuc_mask] += nuc_wave[:, None]
        movie[:, 0, cyto_mask] += cyto_wave[:, None]

    return torch.from_numpy(np.clip(movie, 0.0, 65535.0)), dt_s, "Synthetic nls-MinDE Fallback"


def load_long_movie_roi(
    movie_path: Path = MOVIE_PATH,
    t_start: int = STREAM_T_START,
    t_end: int = STREAM_T_END,
) -> Tuple[torch.Tensor, float, str]:
    """Stream an active multi-hour block from the 22 h OME-TIFF, or use synthetic fallback."""
    resolved = movie_path.resolve()
    if resolved.exists():
        lazy = LazyMovieStream(resolved, z_policy="max", cache_max_frames=128)
        try:
            dt_s = float(lazy.metadata.dt_s or 8.0)
            t_tot = int(lazy.shape[0])
            i0 = min(max(0, t_start), max(0, t_tot - WINDOW_FRAMES))
            i1 = min(t_tot, max(i0 + WINDOW_FRAMES, t_end))
            roi = lazy.extract_roi(t_start=i0, t_end=i1, t_stride=1)
        finally:
            lazy.close()
        return roi.float(), dt_s, f"u2os_nls_minde_22h (frames {i0}..{i1})"

    return generate_synthetic_nls_movie()


def extract_rolling_nc_windows(
    movie: torch.Tensor,
    nuc_mask: np.ndarray,
    cyto_mask: np.ndarray,
    cell_ids: List[int],
    dt_s: float,
    window_frames: int = WINDOW_FRAMES,
    step_frames: int = STEP_FRAMES,
) -> pd.DataFrame:
    """Compute sliding-window Phase Vocoder features separately over nuclear and cytoplasmic masks."""
    T = int(movie.shape[0])
    starts = list(range(0, T - window_frames + 1, step_frames))
    rows: List[Dict[str, Any]] = []

    for w_idx, i0 in enumerate(starts):
        i1 = i0 + window_frames
        t_mid_min = (0.5 * (i0 + i1) * dt_s) / 60.0
        voc = cs.generate_vocoder_features(
            movie[i0:i1],
            dt_s=dt_s,
            min_freq_mhz=MIN_FREQ_MHZ,
            max_freq_mhz=MAX_FREQ_MHZ,
            carrier_channel=0,
        )
        f_map = voc["freq_mhz"][0].detach().cpu().numpy()
        a_map = voc["amp_phys"][0].detach().cpu().numpy()
        z_map = voc["z_score"][0].detach().cpu().numpy()

        for cid in cell_ids:
            nm = nuc_mask == cid
            cm = cyto_mask == cid
            n_ok = nm & (z_map >= Z_MIN) & np.isfinite(f_map)
            c_ok = cm & (z_map >= Z_MIN) & np.isfinite(f_map)

            rows.append(
                {
                    "cell_id": cid,
                    "window_idx": w_idx,
                    "t_mid_min": t_mid_min,
                    "nuc_amp": float(np.nanmedian(a_map[nm])) if np.any(nm) else np.nan,
                    "nuc_z": float(np.nanpercentile(z_map[nm], 85.0)) if np.any(nm) else 0.0,
                    "nuc_freq_raw_mhz": float(np.nanmedian(f_map[n_ok])) if np.any(n_ok) else np.nan,
                    "cyto_amp": float(np.nanmedian(a_map[cm])) if np.any(cm) else np.nan,
                    "cyto_z": float(np.nanpercentile(z_map[cm], 85.0)) if np.any(cm) else 0.0,
                    "cyto_freq_raw_mhz": float(np.nanmedian(f_map[c_ok])) if np.any(c_ok) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def run_analysis(
    movie_path: Path = MOVIE_PATH,
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    """Run N/C compartment partitioning, Otsu despiking, FM state modeling, and limit-cycle isochrons."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stream multi-hour ROI (or synthetic fallback if file is not on disk)
    movie, dt_s, source_label = load_long_movie_roi(movie_path=movie_path)

    # 2. Construct paired nuclear and neighbor-safe cytoplasmic annulus masks
    nuc_base = segment_oscillatory_foreground(
        movie[: min(300, int(movie.shape[0]))],
        dt_s=dt_s,
        min_area_px=35,
        min_peak_distance_px=8,
    )
    nuc_mask, cyto_mask = partition_nuclear_cytoplasmic_masks(
        nuc_base,
        guard_dilation_px=2,
        annulus_width_px=6,
    )
    cell_ids = sorted(int(c) for c in np.unique(nuc_mask) if int(c) > 0)

    # 3. Sliding-window nuclear and cytoplasmic Phase Vocoder extraction
    win_df = extract_rolling_nc_windows(movie, nuc_mask, cyto_mask, cell_ids, dt_s=dt_s)
    dt_min = (STEP_FRAMES * dt_s) / 60.0

    # 4. Otsu/MAD trace cleaning + 5-state FM regime & slow-modulation classification per cell
    summary_rows: List[Dict[str, Any]] = []
    trans_mats: List[np.ndarray] = []
    cleaned_chunks: List[pd.DataFrame] = []

    for cid, grp in win_df.groupby("cell_id", sort=True):
        grp_s = grp.sort_values("window_idx").copy()
        nf_clean = clean_frequency_series_otsu(
            grp_s["nuc_freq_raw_mhz"].to_numpy(),
            grp_s["nuc_z"].to_numpy(),
            z_min=Z_MIN,
        )
        cf_clean = clean_frequency_series_otsu(
            grp_s["cyto_freq_raw_mhz"].to_numpy(),
            grp_s["cyto_z"].to_numpy(),
            z_min=Z_MIN,
        )
        fm_res = classify_fm_states_and_slow_mod(
            nf_clean,
            grp_s["nuc_amp"].to_numpy(),
            cyto_amp=grp_s["cyto_amp"].to_numpy(),
            dt_min=dt_min,
        )
        grp_s["nuc_freq_clean_mhz"] = nf_clean
        grp_s["cyto_freq_clean_mhz"] = cf_clean
        grp_s["fm_state"] = fm_res["states"]
        grp_s["fm_state_label"] = [fm_res["state_labels"][int(s)] for s in fm_res["states"]]
        cleaned_chunks.append(grp_s)
        trans_mats.append(fm_res["transition_matrix"])

        counts = {lbl: int(np.sum(fm_res["states"] == idx)) for idx, lbl in enumerate(fm_res["state_labels"])}
        summary_rows.append(
            {
                "cell_id": int(cid),
                "nuc_area_px": int((nuc_mask == cid).sum()),
                "cyto_area_px": int((cyto_mask == cid).sum()),
                "valid_nuc_windows": int(np.isfinite(nf_clean).sum()),
                "valid_paired_windows": int((np.isfinite(nf_clean) & np.isfinite(cf_clean)).sum()),
                "nuc_freq_med_mhz": float(np.nanmedian(nf_clean)) if np.any(np.isfinite(nf_clean)) else np.nan,
                "cyto_freq_med_mhz": float(np.nanmedian(cf_clean)) if np.any(np.isfinite(cf_clean)) else np.nan,
                "slow_period_min": float(fm_res["slow_period_min"]),
                "slow_power_frac": float(fm_res["slow_power_frac"]),
                "n_quiet": counts["Quiet"],
                "n_flat": counts["Phase1_Flat"],
                "n_throb": counts["Phase2_Throb"],
                "n_flash": counts["Phase3_Flash"],
            }
        )

    win_clean_df = pd.concat(cleaned_chunks, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    # 5. Pool paired nuclear and cytoplasmic windows to compute coupled limit-cycle isochrons
    isochrons = compute_coupled_limit_cycle_isochrons(
        nuc_amp=win_clean_df["nuc_amp"].to_numpy(),
        nuc_freq=win_clean_df["nuc_freq_clean_mhz"].to_numpy(),
        cyto_amp=win_clean_df["cyto_amp"].to_numpy(),
        cyto_freq=win_clean_df["cyto_freq_clean_mhz"].to_numpy(),
        n_phase_bins=16,
    )
    mean_trans = np.mean(trans_mats, axis=0) if trans_mats else np.zeros((5, 5), dtype=np.float64)

    csv_path = out_dir / "case_study_04_isochrons_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    bg_img = movie[: min(300, int(movie.shape[0])), 0].median(dim=0).values.detach().cpu().numpy()
    fig = build_diagnostic_figure(bg_img, nuc_mask, cyto_mask, win_clean_df, summary_df, isochrons, mean_trans, source_label)
    fig_path = out_dir / "case_study_04_nc_isochrons.png"
    fig.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    mean_strut = float(np.nanmean(isochrons["strut_length"]))
    print(
        f"[Case Study 04] Source: {source_label} | nuclei={len(cell_ids)} | "
        f"paired windows={int(summary_df['valid_paired_windows'].sum())} | "
        f"mean isochron strut={mean_strut:.2f} | elapsed={elapsed:.2f} s"
    )
    print(f"[Case Study 04] Saved table:  {csv_path}")
    print(f"[Case Study 04] Saved figure: {fig_path}")

    return {
        "source_label": source_label,
        "nuc_mask": nuc_mask,
        "cyto_mask": cyto_mask,
        "win_df": win_clean_df,
        "summary_df": summary_df,
        "isochrons": isochrons,
        "mean_trans": mean_trans,
        "bg_img": bg_img,
    }


def build_diagnostic_figure(
    bg_img: np.ndarray,
    nuc_mask: np.ndarray,
    cyto_mask: np.ndarray,
    win_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    isochrons: Dict[str, Any],
    mean_trans: np.ndarray,
    source_label: str,
) -> plt.Figure:
    """Build a 4-panel figure of N/C masks, FM states, limit-cycle isochrons, and Markov transitions."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), facecolor="#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel A: Nuclear vs. Cytoplasmic compartment masks overlaid on median intensity
    ax_a = axes[0, 0]
    p_lo, p_hi = np.percentile(bg_img, [2.0, 99.0])
    bg_norm = np.clip((bg_img - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0)
    rgb = np.stack([bg_norm * 0.55] * 3, axis=-1)
    rgb[nuc_mask > 0] = rgb[nuc_mask > 0] * 0.25 + np.array([0.14, 0.78, 0.96]) * 0.75
    rgb[cyto_mask > 0] = rgb[cyto_mask > 0] * 0.25 + np.array([0.96, 0.56, 0.16]) * 0.75
    ax_a.imshow(np.clip(rgb, 0.0, 1.0))
    for cid in sorted(int(c) for c in np.unique(nuc_mask) if int(c) > 0):
        ys, xs = np.where(nuc_mask == cid)
        ax_a.text(float(xs.mean()), float(ys.mean()), f"C{cid}", color="#ffffff", fontsize=8.5, fontweight="bold", ha="center", va="center")
    ax_a.set_title("A. Compartment Masks (Cyan=Nucleus, Amber=Cytoplasm)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # Panel B: Exemplar cell Otsu-cleaned frequency timeline shaded by FM state
    ax_b = axes[0, 1]
    ex_cid = int(summary_df.sort_values(["n_throb", "valid_paired_windows"], ascending=False).iloc[0]["cell_id"])
    ex_df = win_df[win_df["cell_id"] == ex_cid].sort_values("window_idx")
    t_h = ex_df["t_mid_min"].to_numpy() / 60.0
    state_colors = {0: "#334155", 1: "#1d4ed8", 2: "#059669", 3: "#d97706", 4: "#dc2626"}
    state_names = {0: "Quiet", 1: "Phase1_Flat", 2: "Phase2_Throb", 3: "Phase3_Flash", 4: "Phase4_Div"}
    seen_states = set()
    dt_h = float(np.median(np.diff(t_h))) if len(t_h) > 1 else 0.1
    for ti, st in zip(t_h, ex_df["fm_state"].to_numpy()):
        st_i = int(st)
        lbl = state_names[st_i] if st_i not in seen_states else None
        seen_states.add(st_i)
        ax_b.axvspan(ti - 0.5 * dt_h, ti + 0.5 * dt_h, color=state_colors[st_i], alpha=0.22, label=lbl)

    ax_b.plot(t_h, ex_df["nuc_freq_clean_mhz"], color="#38bdf8", lw=2.0, marker="o", ms=3.0, label="Nucleus freq (Otsu)")
    ax_b.plot(t_h, ex_df["cyto_freq_clean_mhz"], color="#fb923c", lw=1.6, ls="--", label="Cytoplasm freq (Otsu)")
    ax_b.set_title(f"B. Cell {ex_cid} Frequency Trajectory & FM States", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_b.set_xlabel("Elapsed Window Time (h)", color="#cbd5e1", fontsize=9.5)
    ax_b.set_ylabel("Vocoder Frequency (mHz)", color="#cbd5e1", fontsize=9.5)
    ax_b.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, ncol=2, loc="upper right")
    ax_b.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel C: Coupled Nuclear-Cytoplasmic Limit-Cycle Isochrons with coupling struts
    ax_c = axes[1, 0]
    nuc_cyc = isochrons["nuc_cycle"]
    cyto_cyc = isochrons["cyto_cycle"]
    nuc_closed = np.vstack([nuc_cyc, nuc_cyc[:1]])
    cyto_closed = np.vstack([cyto_cyc, cyto_cyc[:1]])
    for b in range(len(nuc_cyc)):
        if np.all(np.isfinite(nuc_cyc[b])) and np.all(np.isfinite(cyto_cyc[b])):
            ax_c.plot(
                [nuc_cyc[b, 0], cyto_cyc[b, 0]],
                [nuc_cyc[b, 1], cyto_cyc[b, 1]],
                color="#94a3b8",
                lw=1.0,
                alpha=0.65,
            )
    ax_c.plot(nuc_closed[:, 0], nuc_closed[:, 1], color="#38bdf8", lw=2.3, marker="o", ms=4.5, label="Nuclear limit cycle")
    ax_c.plot(cyto_closed[:, 0], cyto_closed[:, 1], color="#fb923c", lw=2.3, marker="s", ms=4.5, label="Cytoplasmic limit cycle")
    ax_c.set_title("C. Coupled N/C Limit-Cycle Isochrons & Struts", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Oscillation Amplitude (a.u.)", color="#cbd5e1", fontsize=9.5)
    ax_c.set_ylabel("Oscillation Frequency (mHz)", color="#cbd5e1", fontsize=9.5)
    ax_c.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="best")
    ax_c.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel D: Pooled 5-State FM Markov Transition Matrix
    ax_d = axes[1, 1]
    labels_short = ["Quiet", "Flat", "Throb", "Flash", "Div"]
    im_d = ax_d.imshow(mean_trans, cmap="magma", vmin=0.0, vmax=1.0)
    for r in range(5):
        for c in range(5):
            val = float(mean_trans[r, c])
            txt_col = "#0f172a" if val > 0.55 else "#f8fafc"
            ax_d.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    cb_d.set_label("Transition Probability", color="#cbd5e1", fontsize=9)
    cb_d.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_d.set_xticks(range(5))
    ax_d.set_xticklabels(labels_short, fontsize=8.5, color="#e2e8f0")
    ax_d.set_yticks(range(5))
    ax_d.set_yticklabels(labels_short, fontsize=8.5, color="#e2e8f0")
    ax_d.set_xlabel("Next FM State (t + 1)", color="#cbd5e1", fontsize=9.5)
    ax_d.set_ylabel("Current FM State (t)", color="#cbd5e1", fontsize=9.5)
    ax_d.set_title("D. 5-State FM Markov Transition Matrix", color="#f8fafc", fontsize=11, fontweight="bold")

    fig.suptitle(
        f"Case Study 04: Nuclear/Cytoplasmic Limit-Cycle Isochrons ({source_label})",
        color="#ffffff",
        fontsize=12,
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
