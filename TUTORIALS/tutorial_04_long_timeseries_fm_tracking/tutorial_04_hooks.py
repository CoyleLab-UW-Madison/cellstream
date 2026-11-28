"""Custom pipeline hook for Tutorial 04 (.toml Stage 4).

Summarizes Zarr-persisted GPU STFT and Wave Navigator outputs across the 22-hour
interphase -> mitosis -> twin-daughter sawtooth flash lifecycle and generates a
publication report PNG and summary CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

from cellstream.manifolds import classify_fm_states_and_slow_mod, clean_frequency_series_otsu


def summarize_22h_fm_modulation_and_flashes(
    zarr_path: Optional[str] = None,
    stores: Optional[List[Path]] = None,
    output: Optional[str] = None,
    report_png: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    store_list = [Path(p) for p in (stores or [])]
    if not store_list and zarr_path:
        zp = Path(zarr_path)
        store_list = [zp] if zp.suffix == ".zarr" else sorted(zp.glob("*.zarr"))
    if not store_list:
        raise FileNotFoundError("No Zarr store found for Tutorial 04 summary hook.")

    sp = store_list[0]
    root = zarr.open(str(sp), mode="r")

    st_grp = root["stft"]
    amp = np.asarray(st_grp["amp"], dtype=np.float32)[:, 0]
    freq = np.asarray(st_grp["freq_mhz"], dtype=np.float32)[:, 0]
    zsc = np.asarray(st_grp["z_score"], dtype=np.float32)[:, 0]

    st_dt_s = float(root.attrs.get("stft_dt_s", 32.0))
    T_out, H, W = amp.shape
    t_h = (np.arange(T_out, dtype=np.float64) * st_dt_s) / 3600.0

    act_area_pct = np.zeros(T_out, dtype=np.float64)
    med_freq = np.full(T_out, np.nan, dtype=np.float64)
    p90_freq = np.full(T_out, np.nan, dtype=np.float64)
    p10_freq = np.full(T_out, np.nan, dtype=np.float64)
    mean_amp = np.zeros(T_out, dtype=np.float64)
    mean_z = np.zeros(T_out, dtype=np.float64)

    for t in range(T_out):
        m = (zsc[t] >= 3.2) & (freq[t] >= 12.0) & (freq[t] <= 60.0)
        act_area_pct[t] = float(m.mean() * 100.0)
        mean_z[t] = float(np.nanmax(zsc[t])) if np.any(np.isfinite(zsc[t])) else 0.0
        mean_amp[t] = float(np.nanmean(amp[t][m])) if np.any(m) else float(np.nanmean(amp[t]))
        if np.any(m):
            vals = freq[t][m]
            med_freq[t] = float(np.nanmedian(vals))
            p10_freq[t] = float(np.nanpercentile(vals, 15.0))
            p90_freq[t] = float(np.nanpercentile(vals, 85.0))

    # Compute localized Twin-Sisters lineage sub-patch so Markov classifier captures real FM transitions & flashes
    hm_z = np.nanmax(zsc, axis=0)
    post_mask_t = t_h >= 14.2
    post_sc = np.nanmean(amp[post_mask_t] * (zsc[post_mask_t] >= 3.2), axis=0)
    pk_r, pk_c = [int(v) for v in np.unravel_index(np.argmax(post_sc), post_sc.shape)]
    r0, r1 = max(0, pk_r - 3), min(H, pk_r + 4)
    c0, c1 = max(0, pk_c - 3), min(W, pk_c + 4)
    loc_f = np.full(T_out, np.nan, dtype=np.float64)
    loc_a = np.zeros(T_out, dtype=np.float64)
    loc_z = np.zeros(T_out, dtype=np.float64)
    for t in range(T_out):
        ml = (zsc[t, r0:r1, c0:c1] >= 2.8) & (freq[t, r0:r1, c0:c1] >= 12.0) & (freq[t, r0:r1, c0:c1] <= 60.0)
        loc_z[t] = float(np.nanmax(zsc[t, r0:r1, c0:c1]))
        loc_a[t] = float(np.nanmean(amp[t, r0:r1, c0:c1][ml])) if np.any(ml) else float(np.nanmean(amp[t, r0:r1, c0:c1]))
        if np.any(ml):
            loc_f[t] = float(np.nanmedian(freq[t, r0:r1, c0:c1][ml]))
    loc_clean = clean_frequency_series_otsu(loc_f, z_score=loc_z, z_min=2.8, mad_thresh=3.5)
    cyto_proxy = np.nanmax(amp[:, max(0, pk_r - 8) : min(H, pk_r + 9), max(0, pk_c - 8) : min(W, pk_c + 9)], axis=(1, 2))
    cls_res = classify_fm_states_and_slow_mod(loc_clean, loc_a, cyto_amp=cyto_proxy, dt_min=max(st_dt_s / 60.0, 0.1))

    clean_f = clean_frequency_series_otsu(med_freq, z_score=mean_z, z_min=3.0, mad_thresh=3.5)

    df = pd.DataFrame(
        {
            "stft_frame": np.arange(T_out),
            "time_h": t_h,
            "epoch": np.where(t_h < 13.7, "interphase", np.where(t_h <= 14.1, "mitosis", "post_mitotic")),
            "active_area_pct": act_area_pct,
            "mean_amp": mean_amp,
            "peak_z_score": mean_z,
            "median_freq_mhz": clean_f,
            "freq_p15_mhz": p10_freq,
            "freq_p85_mhz": p90_freq,
            "fm_state_id": cls_res["states"],
            "fm_state": [cls_res["state_labels"][int(s)] for s in cls_res["states"]],
            "slow_period_min": float(cls_res["slow_period_min"]),
            "slow_peak_snr": float(cls_res["slow_peak_snr"]),
        }
    )

    # Spatial activity & frequency dispersion across the 22h field
    hm_z = np.nanmax(zsc, axis=0)
    pre_m = t_h < 13.7
    post_m = t_h >= 14.2
    post_std_f = np.nanstd(np.where(zsc[post_m] >= 3.2, freq[post_m], np.nan), axis=0)

    out_png = Path(report_png) if report_png else (Path(output) / "toml_22h_fm_modulation_report.png" if output else sp.parent / "toml_22h_fm_modulation_report.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Nimbus Sans", "DejaVu Sans"]

    fig, axs = plt.subplots(2, 2, figsize=(15.0, 9.2), constrained_layout=True)

    ax = axs[0, 0]
    im = ax.imshow(hm_z, cmap="inferno", vmin=2.0, vmax=float(np.nanpercentile(hm_z, 99.5)))
    fig.colorbar(im, ax=ax, label="Max STFT Z-Score")
    ax.set_title("TOML Stage Report: Field-Wide Oscillatory Heatmap (Zarr STFT)")
    ax.set_xlabel("X (downsampled px)")
    ax.set_ylabel("Y (downsampled px)")

    ax = axs[0, 1]
    ax.fill_between(t_h, df["freq_p15_mhz"], df["freq_p85_mhz"], color="#38bdf8", alpha=0.25, label="IQR (15-85%)")
    ax.plot(t_h, df["median_freq_mhz"], color="#38bdf8", lw=1.4, label="Otsu Median FM (mHz)")
    ax.axvline(13.8, color="#f472b6", ls="--", lw=1.4, label="Mitotic cleavage (~13.8 h)")
    ax.set_ylim(18.0, 58.0)
    ax.set_title("22-Hour Field Carrier FM Trajectory (Interphase vs. Twin Flash Regime)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Frequency (mHz)")
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axs[1, 0]
    ax.plot(t_h, act_area_pct, color="#34d399", lw=1.5, label="Active Oscillatory Area (%)")
    ax.axvline(13.8, color="#f472b6", ls="--", lw=1.3)
    ax_a = ax.twinx()
    ax_a.plot(t_h, mean_amp, color="#fbbf24", lw=1.1, alpha=0.85, label="Mean STFT Amplitude")
    ax.set_title("Active Oscillatory Fraction & STFT Wave Power Across 22 Hours")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Active Area (%)", color="#34d399")
    ax_a.set_ylabel("Mean STFT Amplitude", color="#fbbf24")

    ax = axs[1, 1]
    trans = cls_res["transition_matrix"]
    labels = ["Quiet", "Flat", "Throb", "Flash", "Div"]
    im_tr = ax.imshow(trans[:4, :4], cmap="magma", vmin=0.0, vmax=1.0)
    fig.colorbar(im_tr, ax=ax, label="Transition Prob.")
    ax.set_xticks(range(4), labels[:4])
    ax.set_yticks(range(4), labels[:4])
    for r_i in range(4):
        for c_i in range(4):
            val = trans[r_i, c_i]
            ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.6 else "black", fontsize=9)
    pre_mean = float(np.nanmean(df.loc[pre_m, "median_freq_mhz"])) if np.any(pre_m) else np.nan
    post_std = float(np.nanmean(post_std_f[np.isfinite(post_std_f)])) if np.any(np.isfinite(post_std_f)) else np.nan
    ax.set_title(f"Markov State Transitions (Interphase mean={pre_mean:.1f} mHz, Post SD={post_std:.1f} mHz)")
    ax.set_xlabel("Next State")
    ax.set_ylabel("Current State")

    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    out_csv = out_png.parent / "toml_22h_fm_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"[tutorial_04_hooks] Wrote TOML report -> {out_png} and {out_csv}")
    return df
