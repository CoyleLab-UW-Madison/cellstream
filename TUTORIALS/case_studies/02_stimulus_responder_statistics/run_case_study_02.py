"""Case Study 02: Spatial Lock-In vs. Whole-Cell 1D Soma Averaging & Responder Statistics.

Builds on Base Case 04 (`timeseries_for_cwt.tif` + `timeseries_masks_for_cwt.tif`) to
demonstrate why averaging raw fluorescence before spectral decomposition cancels
intracellular traveling waves, and compares agonist responder calls across both engines.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cellstream as cs
from cellstream.analysis import extract_cell_traces_from_stack
from cellstream.workflows.coupling import (
    compute_piecewise_coupled_cwt,
    compute_spatial_lock_in_coupling,
    quantify_net_coupling_and_responders,
)

CASE_DIR = Path(__file__).resolve().parent
IMG_PATH = CASE_DIR / "../../base_cases/04_dynamic_stimulus_cwt_lock_in/timeseries_for_cwt.tif"
MASK_PATH = CASE_DIR / "../../base_cases/04_dynamic_stimulus_cwt_lock_in/timeseries_masks_for_cwt.tif"
OUT_DIR = CASE_DIR / "outputs"

CARRIER_CHANNEL = 0
SIGNAL_CHANNELS = [1, 2]
CHANNEL_LABELS = {0: "MinD (carrier)", 1: "PKC biosensor", 2: "PKA biosensor"}
AGONIST_FRAME = 61
MIN_FREQ_MHZ = 10.0
MAX_FREQ_MHZ = 65.0


def build_comparison_table(
    cell_ids: List[int],
    areas: np.ndarray,
    df_lock_in: pd.DataFrame,
    df_soma: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Spatial Lock-In and 1D Soma responder statistics into a single comparison table."""
    rows: List[Dict[str, Any]] = []
    for idx, cid in enumerate(cell_ids):
        r_li = df_lock_in.iloc[idx]
        r_so = df_soma.iloc[idx]
        amp_li = float(r_li["pre_carrier_amp_med"])
        amp_so = float(r_so["pre_carrier_amp_med"])
        if np.isfinite(amp_li) and np.isfinite(amp_so) and amp_so > 1e-6:
            atten_ratio = amp_li / amp_so
        else:
            atten_ratio = np.nan

        rows.append(
            {
                "cell_id": int(cid),
                "area_px": float(areas[idx]),
                "lock_in_carrier_amp": amp_li,
                "soma_carrier_amp": amp_so,
                "carrier_preservation_ratio": atten_ratio,
                "lock_in_class": str(r_li["responder_class"]),
                "soma_class": str(r_so["responder_class"]),
                "lock_in_ch1_peak_dk": float(r_li["ch1_peak_dk"]),
                "lock_in_ch2_peak_dk": float(r_li["ch2_peak_dk"]),
                "lock_in_ch1_onset_s": float(r_li["ch1_onset_s"]),
                "lock_in_ch2_onset_s": float(r_li["ch2_onset_s"]),
                "lock_in_ch1_coherence": float(r_li["ch1_coherence_r"]),
                "lock_in_ch2_coherence": float(r_li["ch2_coherence_r"]),
                "soma_ch1_peak_dk": float(r_so["ch1_peak_dk"]),
                "soma_ch2_peak_dk": float(r_so["ch2_peak_dk"]),
                "soma_ch1_coherence": float(r_so["ch1_coherence_r"]),
                "soma_ch2_coherence": float(r_so["ch2_coherence_r"]),
            }
        )
    return pd.DataFrame(rows)


def run_analysis(
    img_path: Path = IMG_PATH,
    mask_path: Path = MASK_PATH,
    out_dir: Path = OUT_DIR,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Compare Spatial Lock-In vs. 1D Soma CWT and call agonist responders."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 3-channel dynamic stimulus movie and tracked masks
    img = cs.load_image(str(img_path.resolve()))
    masks = cs.load_masks(str(mask_path.resolve()))
    T = int(img.shape[0])
    dt_s = float(img.dt_s or 2.997)
    segments = [(0, AGONIST_FRAME), (AGONIST_FRAME, T)]
    pre_slice = slice(0, AGONIST_FRAME)
    post_slice = slice(AGONIST_FRAME, T)

    # 2. Extract 1D whole-cell fluorescence traces for the soma-averaging baseline
    cell_ids, traces_nct, areas, _ = extract_cell_traces_from_stack(img, masks)

    # 3. High-level seam-safe CWT table via process_cwt_image_cellstreams
    cwt_df = cs.cwt.process_cwt_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=CARRIER_CHANNEL,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        channel_outputs={
            0: ["amp", "freq"],
            1: ["lock_in", "lock_in_phase"],
            2: ["lock_in", "lock_in_phase"],
        },
        split_at=AGONIST_FRAME,
        use_gpu=True,
    )

    # 4. Pixel-level Carrier-Weighted Spatial Lock-In coupling bundle
    cwt_lock_in = compute_spatial_lock_in_coupling(
        img,
        masks,
        cell_ids=cell_ids,
        dt_s=dt_s,
        segments=segments,
        carrier_channel=CARRIER_CHANNEL,
        signal_channels=SIGNAL_CHANNELS,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
    )
    df_li, traces_li = quantify_net_coupling_and_responders(
        cwt_lock_in,
        pre_slice=pre_slice,
        post_slice=post_slice,
        dt_s=dt_s,
        fp_alpha=0.02,
        min_run_frames=4,
    )

    # 5. Whole-cell 1D soma-averaged piecewise Morlet CWT coupling bundle
    cwt_soma = compute_piecewise_coupled_cwt(
        traces_nct,
        dt_s=dt_s,
        segments=segments,
        carrier_channel=CARRIER_CHANNEL,
        signal_channels=SIGNAL_CHANNELS,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
    )
    df_so, traces_so = quantify_net_coupling_and_responders(
        cwt_soma,
        pre_slice=pre_slice,
        post_slice=post_slice,
        dt_s=dt_s,
        fp_alpha=0.02,
        min_run_frames=4,
    )

    comp_df = build_comparison_table(cell_ids, areas, df_li, df_so)
    csv_path = out_dir / "case_study_02_responders.csv"
    comp_df.to_csv(csv_path, index=False)

    fig = build_diagnostic_figure(comp_df, traces_li, traces_so, dt_s=dt_s, agonist_frame=AGONIST_FRAME)
    fig_path = out_dir / "case_study_02_lock_in_vs_soma.png"
    fig.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    n_dual_li = int((comp_df["lock_in_class"] == "DUAL_RESPONDER").sum())
    n_dual_so = int((comp_df["soma_class"] == "DUAL_RESPONDER").sum())
    max_ratio = float(comp_df["carrier_preservation_ratio"].max())
    print(
        f"[Case Study 02] DUAL_RESPONDER calls: Spatial Lock-In={n_dual_li}/{len(comp_df)} vs. "
        f"1D Soma Average={n_dual_so}/{len(comp_df)} | max carrier preservation ratio={max_ratio:.1f}x"
    )
    print(f"[Case Study 02] process_cwt_image_cellstreams rows={len(cwt_df)}")
    print(f"[Case Study 02] Saved table:  {csv_path}")
    print(f"[Case Study 02] Saved figure: {fig_path}")
    return comp_df, traces_li, traces_so, cwt_df


def build_diagnostic_figure(
    comp_df: pd.DataFrame,
    traces_li: Dict[str, Any],
    traces_so: Dict[str, Any],
    dt_s: float,
    agonist_frame: int,
) -> plt.Figure:
    """Build a 4-panel figure contrasting Spatial Lock-In with 1D whole-cell soma averaging."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0), facecolor="#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    T = traces_li["carrier_amp"].shape[1]
    t_min = (np.arange(T, dtype=np.float64) * dt_s) / 60.0
    stim_min = (agonist_frame * dt_s) / 60.0

    # Panel A: Pre-stimulus carrier amplitude preservation vs. cell area (traveling-wave cancellation)
    ax_a = axes[0, 0]
    active = comp_df[comp_df["lock_in_carrier_amp"] > 0].copy()
    x_pos = np.arange(len(active))
    width = 0.36
    ax_a.bar(
        x_pos - width / 2,
        active["lock_in_carrier_amp"],
        width=width,
        color="#38bdf8",
        label="Spatial Lock-In (pixel-level)",
    )
    ax_a.bar(
        x_pos + width / 2,
        active["soma_carrier_amp"].fillna(0.0),
        width=width,
        color="#f97316",
        label="1D Soma Average (whole-cell)",
    )
    for i, row in enumerate(active.itertuples()):
        if np.isfinite(row.carrier_preservation_ratio):
            ax_a.text(
                i,
                row.lock_in_carrier_amp * 1.06,
                f"{row.carrier_preservation_ratio:.0f}x",
                ha="center",
                va="bottom",
                color="#fef08a",
                fontsize=8.5,
                fontweight="bold",
            )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f"Cell {int(c)}\n({int(a)} px)" for c, a in zip(active["cell_id"], active["area_px"])], fontsize=8)
    if not active.empty:
        ax_a.set_ylim(0.0, float(active["lock_in_carrier_amp"].max()) * 1.20)
    ax_a.set_ylabel("Pre-Stimulus Carrier Amplitude (a.u.)", color="#cbd5e1", fontsize=9.5)
    ax_a.set_title("A. Wave Cancellation in 1D Soma Averaging", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_a.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper left")
    ax_a.grid(axis="y", color="#1f2937", ls=":", lw=0.8)

    # Panel B: Largest oscillating cell (Cell 6) carrier amplitude time course (Lock-In vs. 1D Soma)
    ax_b = axes[0, 1]
    exemplar_idx = int(active["area_px"].idxmax()) if not active.empty else 0
    ex_cid = int(comp_df.loc[exemplar_idx, "cell_id"])
    ax_b.plot(t_min, traces_li["carrier_amp"][exemplar_idx], color="#38bdf8", lw=2.0, label="Spatial Lock-In carrier amp")
    ax_b.plot(t_min, traces_so["carrier_amp"][exemplar_idx], color="#f97316", lw=1.8, ls="--", label="1D Soma Average carrier amp")
    ax_b.axvline(stim_min, color="#facc15", ls=":", lw=1.5, label=f"Agonist (frame {agonist_frame})")
    ax_b.set_title(f"B. Carrier Amplitude in Large Cell {ex_cid} ({int(comp_df.loc[exemplar_idx, 'area_px'])} px)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_b.set_xlabel("Time (min)", color="#cbd5e1", fontsize=9.5)
    ax_b.set_ylabel("Carrier Amplitude (a.u.)", color="#cbd5e1", fontsize=9.5)
    ax_b.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    ax_b.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel C: Spatial Lock-In net coupling trajectories (dk_net) for Ch1 PKC and Ch2 PKA in exemplar cell
    ax_c = axes[1, 0]
    dk_pkc = traces_li["dk_net"][1][exemplar_idx]
    dk_pka = traces_li["dk_net"][2][exemplar_idx]
    thr_pkc = float(traces_li["thresholds"][1])
    thr_pka = float(traces_li["thresholds"][2])
    ax_c.plot(t_min, dk_pkc, color="#34d399", lw=2.0, label=f"Ch1 PKC dk_net (thresh={thr_pkc:.2f})")
    ax_c.plot(t_min, dk_pka, color="#c084fc", lw=2.0, label=f"Ch2 PKA dk_net (thresh={thr_pka:.2f})")
    ax_c.axhline(thr_pkc, color="#34d399", ls="--", lw=1.0, alpha=0.7)
    ax_c.axhline(thr_pka, color="#c084fc", ls="--", lw=1.0, alpha=0.7)
    ax_c.axvline(stim_min, color="#facc15", ls=":", lw=1.5, label="Agonist split seam")
    ax_c.set_title(f"C. Spatial Lock-In Net Coupling in Cell {ex_cid}", color="#f8fafc", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Time (min)", color="#cbd5e1", fontsize=9.5)
    ax_c.set_ylabel("Baseline-Subtracted Net Coupling (dk_net)", color="#cbd5e1", fontsize=9.5)
    ax_c.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper left")
    ax_c.grid(color="#1f2937", ls=":", lw=0.8)

    # Panel D: Responder classification summary matrix comparing Spatial Lock-In vs. 1D Soma Average
    ax_d = axes[1, 1]
    class_palette = {
        "DUAL_RESPONDER": "#22c55e",
        "CH1_RESPONDER": "#38bdf8",
        "CH2_RESPONDER": "#a855f7",
        "CARRIER_STOP": "#ef4444",
        "NONRESP": "#64748b",
        "NONOSC": "#334155",
    }
    ax_d.set_xlim(-0.5, 2.5)
    ax_d.set_ylim(-0.5, len(comp_df) - 0.5)
    for row_i, row in enumerate(comp_df.itertuples()):
        y_val = len(comp_df) - 1 - row_i
        for col_i, cls_name in enumerate([row.lock_in_class, row.soma_class]):
            color = class_palette.get(cls_name, "#475569")
            ax_d.barh(y_val, 0.86, left=col_i + 0.07, height=0.68, color=color, edgecolor="#0f172a", lw=1.0)
            ax_d.text(
                col_i + 0.5,
                y_val,
                cls_name.replace("_", "\n"),
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=7.8,
                fontweight="bold",
            )
    ax_d.set_xticks([0.5, 1.5])
    ax_d.set_xticklabels(["Spatial Lock-In\n(Wave-Preserving)", "1D Soma Average\n(Raw Mean Trace)"], fontsize=9.5, color="#e2e8f0")
    ax_d.set_yticks(list(range(len(comp_df))))
    ax_d.set_yticklabels([f"Cell {int(c)}" for c in reversed(comp_df["cell_id"].tolist())], fontsize=9, color="#cbd5e1")
    ax_d.set_xlim(0.0, 2.0)
    ax_d.set_title("D. Agonist Responder Calling Comparison", color="#f8fafc", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Case Study 02: Spatial Lock-In vs. 1D Soma Averaging for Agonist Responder Calling",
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
