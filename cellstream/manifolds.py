"""
cellstream.manifolds

Stoichiometry-to-frequency 2D reference manifold calibration, bimodal Otsu
frequency cleaning, coupled nuclear-cytoplasmic limit-cycle isochrons, and
5-state FM phase-portrait / Markov transition modeling.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

logger = logging.getLogger(__name__)


def fit_reference_manifold(
    df: pd.DataFrame,
    x_col: str = "D_mean",
    y_col: str = "E_mean",
    target_col: str = "freq_mhz_mean",
    bins: int = 20,
    min_count: int = 1,
    smooth_sigma: float = 1.0,
) -> Dict[str, Any]:
    """
    Fit an empirical 2D `(x_col, y_col) -> target_col` reference surface with
    normalized Gaussian gap-filling and global equilibrium `F_eq`.
    """
    sub = df[[x_col, y_col, target_col]].dropna()
    if sub.empty:
        raise ValueError("Cannot fit reference manifold from empty or all-NaN dataframe.")

    xv = sub[x_col].to_numpy(np.float64)
    yv = sub[y_col].to_numpy(np.float64)
    zv = sub[target_col].to_numpy(np.float64)
    f_eq = float(np.nanmedian(zv))

    if len(sub) < 4 or float(np.ptp(xv)) <= 1e-12 or float(np.ptp(yv)) <= 1e-12:
        grid = np.full((int(bins), int(bins)), f_eq, dtype=np.float64)
        x_min, x_max = float(np.min(xv)) - 1.0, float(np.max(xv)) + 1.0
        y_min, y_max = float(np.min(yv)) - 1.0, float(np.max(yv)) + 1.0
        return {
            "x_col": x_col,
            "y_col": y_col,
            "target_col": target_col,
            "x_bounds": (x_min, x_max),
            "y_bounds": (y_min, y_max),
            "bins": int(bins),
            "grid": grid,
            "f_eq": f_eq,
        }

    x_min, x_max = float(np.percentile(xv, 1.0)), float(np.percentile(xv, 99.0))
    y_min, y_max = float(np.percentile(yv, 1.0)), float(np.percentile(yv, 99.0))
    if x_max <= x_min:
        x_min, x_max = float(xv.min()), float(xv.max()) + 1e-6
    if y_max <= y_min:
        y_min, y_max = float(yv.min()), float(yv.max()) + 1e-6

    nb = max(4, int(bins))
    ix = np.clip(((xv - x_min) / (x_max - x_min) * (nb - 1)).astype(np.int64), 0, nb - 1)
    iy = np.clip(((yv - y_min) / (y_max - y_min) * (nb - 1)).astype(np.int64), 0, nb - 1)

    sum_g = np.zeros((nb, nb), dtype=np.float64)
    cnt_g = np.zeros((nb, nb), dtype=np.float64)
    np.add.at(sum_g, (ix, iy), zv)
    np.add.at(cnt_g, (ix, iy), 1.0)

    valid = cnt_g >= float(max(1, int(min_count)))
    if not np.any(valid):
        valid = cnt_g >= 1.0

    mean_g = np.where(valid, sum_g / np.maximum(cnt_g, 1.0), 0.0)
    mask_f = valid.astype(np.float64)
    sig = max(0.5, float(smooth_sigma))
    num = ndi.gaussian_filter(mean_g, sigma=sig, mode="nearest")
    den = ndi.gaussian_filter(mask_f, sigma=sig, mode="nearest")
    grid = np.where(den > 1e-6, num / np.maximum(den, 1e-6), f_eq)

    return {
        "x_col": x_col,
        "y_col": y_col,
        "target_col": target_col,
        "x_bounds": (x_min, x_max),
        "y_bounds": (y_min, y_max),
        "bins": nb,
        "grid": grid,
        "f_eq": f_eq,
    }


def apply_manifold_demodulation(
    df: pd.DataFrame,
    manifold: Dict[str, Any],
    out_prefix: str = "dF",
) -> pd.DataFrame:
    """
    Evaluate a fitted 2D stoichiometry-to-frequency reference manifold on `df`
    to decompose each cell/domain's frequency shift `(F - F_eq)` into:
      - `dF_stoich = F_ref(D, E) - F_eq` (intrinsic shift explained by protein
        expression levels / stoichiometry `log2(E / D)`), and
      - `dF_manifold = F - F_ref(D, E)` (extrinsic residual shift from spatial
        coupling, geometry, or perturbation).
    """
    out = df.copy()
    if out.empty:
        return out

    x_col = manifold["x_col"]
    y_col = manifold["y_col"]
    t_col = manifold["target_col"]
    x_min, x_max = manifold["x_bounds"]
    y_min, y_max = manifold["y_bounds"]
    nb = int(manifold["bins"])
    grid = np.asarray(manifold["grid"], dtype=np.float64)
    f_eq = float(manifold["f_eq"])

    xv = out[x_col].to_numpy(np.float64)
    yv = out[y_col].to_numpy(np.float64)
    fx = out[t_col].to_numpy(np.float64)

    gx = np.clip((xv - x_min) / max(x_max - x_min, 1e-12) * (nb - 1), 0.0, nb - 1.0)
    gy = np.clip((yv - y_min) / max(y_max - y_min, 1e-12) * (nb - 1), 0.0, nb - 1.0)

    valid_xy = np.isfinite(gx) & np.isfinite(gy)
    f_ref = np.full(len(out), f_eq, dtype=np.float64)
    if np.any(valid_xy):
        coords = np.vstack([gx[valid_xy], gy[valid_xy]])
        f_ref[valid_xy] = ndi.map_coordinates(grid, coords, order=1, mode="nearest")

    d_manifold = fx - f_ref
    d_stoich = f_ref - f_eq

    out[f"{t_col}_ref"] = f_ref
    out["F_eq"] = f_eq
    out[f"{out_prefix}_manifold"] = d_manifold
    out[f"{out_prefix}_stoich"] = d_stoich
    out["clock_offset"] = fx - f_eq
    out["stoich_tilt"] = d_stoich

    eps = 1e-6
    pos_de = np.isfinite(xv) & np.isfinite(yv) & (xv > eps) & (yv > eps)
    log2_ed = np.full(len(out), np.nan, dtype=np.float64)
    log2_ed[pos_de] = np.log2(yv[pos_de] / xv[pos_de])
    out["log2_ED"] = log2_ed
    return out


def clean_frequency_series_otsu(
    freq_mhz: np.ndarray,
    z_score: Optional[np.ndarray] = None,
    z_min: float = 4.0,
    mad_thresh: float = 3.5,
) -> np.ndarray:
    """
    Reject sub-threshold windows, bimodal neighbor-bleed clusters (via 1D Otsu),
    and local MAD spikes while preserving NaNs cleanly (no synthetic flatline fill).
    """
    arr = np.asarray(freq_mhz, dtype=np.float64).copy()
    if z_score is not None:
        z_arr = np.asarray(z_score, dtype=np.float64)
        arr[z_arr < float(z_min)] = np.nan

    valid_idx = np.where(np.isfinite(arr))[0]
    if len(valid_idx) < 4:
        return arr

    vals = arr[valid_idx]
    tot_var = float(np.var(vals))
    if tot_var > 1e-6 and len(vals) >= 6:
        qs = np.unique(np.quantile(vals, np.linspace(0.15, 0.85, 15)))
        best_ratio = 0.0
        best_thr = None
        for thr in qs:
            lo = vals[vals <= thr]
            hi = vals[vals > thr]
            if len(lo) < 2 or len(hi) < 2:
                continue
            gap = float(np.median(hi) - np.median(lo))
            w_var = (len(lo) / len(vals)) * ((lo.mean() - vals.mean()) ** 2) + (len(hi) / len(vals)) * (
                (hi.mean() - vals.mean()) ** 2
            )
            ratio = w_var / tot_var
            if ratio > best_ratio and gap >= 3.0:
                best_ratio = ratio
                best_thr = thr
        if best_thr is not None and best_ratio >= 0.65:
            lo = vals[vals <= best_thr]
            hi = vals[vals > best_thr]
            keep_hi = len(hi) >= len(lo)
            drop = valid_idx[vals <= best_thr] if keep_hi else valid_idx[vals > best_thr]
            arr[drop] = np.nan

    # Local MAD despike against 5-point rolling median over valid neighbors
    valid2 = np.where(np.isfinite(arr))[0]
    if len(valid2) >= 5:
        v2 = arr[valid2]
        loc_med = ndi.median_filter(v2, size=5, mode="nearest")
        resid = np.abs(v2 - loc_med)
        mad = float(np.median(resid)) * 1.4826
        scale = max(mad, 0.75)
        bad = valid2[resid > float(mad_thresh) * scale]
        arr[bad] = np.nan
    return arr


def compute_coupled_limit_cycle_isochrons(
    nuc_amp: np.ndarray,
    nuc_freq: np.ndarray,
    cyto_amp: np.ndarray,
    cyto_freq: np.ndarray,
    n_phase_bins: int = 16,
) -> Dict[str, Any]:
    """
    Phase-bin paired nuclear and cytoplasmic `(amplitude, frequency)` limit cycles and
    compute isochronal coupling struts `nuc_cycle - cyto_cycle`, amplitude tilt, and
    see-saw fulcrum amplitude.
    """
    na = np.asarray(nuc_amp, dtype=np.float64)
    nf = np.asarray(nuc_freq, dtype=np.float64)
    ca = np.asarray(cyto_amp, dtype=np.float64)
    cf = np.asarray(cyto_freq, dtype=np.float64)

    valid = np.isfinite(na) & np.isfinite(nf) & np.isfinite(ca) & np.isfinite(cf)
    nb = max(4, int(n_phase_bins))
    edges = np.linspace(0.0, 2.0 * math.pi, nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    if int(valid.sum()) < 3:
        empty = np.full((nb, 2), np.nan, dtype=np.float64)
        return {
            "phi_centers": centers,
            "nuc_cycle": empty,
            "cyto_cycle": empty,
            "struts": empty,
            "strut_length": np.full(nb, np.nan),
            "amp_tilt": np.full(nb, np.nan),
            "freq_split_mhz": np.full(nb, np.nan),
            "fulcrum_amp": np.full(nb, np.nan),
        }

    da = (na[valid] - np.mean(na[valid])) / max(float(np.std(na[valid])), 1e-6)
    df_z = (nf[valid] - np.mean(nf[valid])) / max(float(np.std(nf[valid])), 1e-6)
    phi = np.mod(np.arctan2(df_z, da), 2.0 * math.pi)

    def _bin_series(val_1d: np.ndarray) -> np.ndarray:
        out = np.full(nb, np.nan, dtype=np.float64)
        for b in range(nb):
            if b == nb - 1:
                m = (phi >= edges[b]) & (phi <= edges[b + 1])
            else:
                m = (phi >= edges[b]) & (phi < edges[b + 1])
            if np.any(m):
                out[b] = float(np.mean(val_1d[m]))
        good = np.isfinite(out)
        if np.any(good) and not np.all(good):
            g_x = centers[good]
            g_y = out[good]
            ext_x = np.concatenate([g_x - 2.0 * math.pi, g_x, g_x + 2.0 * math.pi])
            ext_y = np.concatenate([g_y, g_y, g_y])
            out = np.interp(centers, ext_x, ext_y)
        return out

    na_b = _bin_series(na[valid])
    nf_b = _bin_series(nf[valid])
    ca_b = _bin_series(ca[valid])
    cf_b = _bin_series(cf[valid])

    nuc_cycle = np.column_stack([na_b, nf_b])
    cyto_cycle = np.column_stack([ca_b, cf_b])
    struts = nuc_cycle - cyto_cycle
    strut_len = np.hypot(struts[:, 0], struts[:, 1])

    return {
        "phi_centers": centers,
        "nuc_cycle": nuc_cycle,
        "cyto_cycle": cyto_cycle,
        "struts": struts,
        "strut_length": strut_len,
        "amp_tilt": struts[:, 0],
        "freq_split_mhz": struts[:, 1],
        "fulcrum_amp": 0.5 * (na_b + ca_b),
    }


def classify_fm_states_and_slow_mod(
    freq_mhz: np.ndarray,
    nuc_amp: np.ndarray,
    cyto_amp: Optional[np.ndarray] = None,
    div_mask: Optional[np.ndarray] = None,
    dt_min: float = 6.0,
    slow_band_period_min: Tuple[float, float] = (25.0, 130.0),
) -> Dict[str, Any]:
    """
    Measure slow frequency-modulation metrics and classify temporal windows into
    five dynamical regimes:
      - `0: Quiet`       — sub-threshold oscillatory amplitude
      - `1: Phase1_Flat` — steady oscillation with low frequency drift
      - `2: Phase2_Throb`— active frequency modulation / period variability
      - `3: Phase3_Flash`— high-amplitude cytoplasmic translocation pulse
      - `4: Phase4_Div`  — mitotic / cell-division window (`div_mask`)
    """
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    na = np.asarray(nuc_amp, dtype=np.float64)
    T = len(f_arr)

    states = np.zeros(T, dtype=np.int32)
    amp_pos = na[np.isfinite(na) & (na > 0)]
    amp_thr = 0.20 * float(np.median(amp_pos)) if len(amp_pos) > 0 else 0.0
    osc_mask = np.isfinite(f_arr) & np.isfinite(na) & (na >= amp_thr)

    states[osc_mask] = 1  # Phase1_Flat

    # Phase2_Throb via rolling frequency variability
    if np.any(osc_mask):
        f_interp = np.interp(np.arange(T), np.where(osc_mask)[0], f_arr[osc_mask])
        loc_med = ndi.median_filter(f_interp, size=min(5, max(3, T // 3 | 1)), mode="nearest")
        loc_dev = ndi.uniform_filter1d(np.abs(f_interp - loc_med), size=max(3, min(5, T // 3)), mode="nearest")
        throb_thr = max(0.6, float(np.percentile(loc_dev[osc_mask], 65.0)) * 0.9)
        states[osc_mask & (loc_dev >= throb_thr)] = 2

    if cyto_amp is not None:
        ca = np.asarray(cyto_amp, dtype=np.float64)
        ca_v = ca[np.isfinite(ca)]
        if len(ca_v) >= 4:
            flash_thr = float(np.median(ca_v) + 1.5 * max(np.std(ca_v), 1e-6))
            states[np.isfinite(ca) & (ca >= flash_thr)] = 3

    if div_mask is not None:
        dm = np.asarray(div_mask, dtype=bool)
        states[dm] = 4

    # 5x5 Markov state transition matrix
    trans = np.zeros((5, 5), dtype=np.float64)
    for t in range(T - 1):
        trans[states[t], states[t + 1]] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    trans_probs = np.where(row_sums > 0, trans / np.maximum(row_sums, 1.0), 0.0)

    # Intranuclear slow modulation FFT on detrended active frequencies
    slow_period_min = np.nan
    slow_power_frac = 0.0
    slow_peak_snr = 0.0
    if int(osc_mask.sum()) >= 8 and float(dt_min) > 0:
        idx_o = np.where(osc_mask)[0]
        f_sub = np.interp(np.arange(int(idx_o[0]), int(idx_o[-1]) + 1), idx_o, f_arr[idx_o])
        f_det = f_sub - np.polyval(np.polyfit(np.arange(len(f_sub)), f_sub, 1), np.arange(len(f_sub)))
        L_s = len(f_det)
        win = np.hanning(L_s)
        spec = np.abs(np.fft.rfft(f_det * win, n=max(64, 4 * L_s))) ** 2
        freqs_cpm = np.fft.rfftfreq(max(64, 4 * L_s), d=float(dt_min))
        with np.errstate(divide="ignore", invalid="ignore"):
            periods = np.where(freqs_cpm > 0, 1.0 / freqs_cpm, np.inf)
        p_lo, p_hi = float(slow_band_period_min[0]), float(slow_band_period_min[1])
        band = (periods >= p_lo) & (periods <= p_hi)
        tot_p = float(np.sum(spec[1:]))
        if np.any(band) and tot_p > 1e-12:
            b_idx = np.where(band)[0]
            pk_i = b_idx[int(np.argmax(spec[b_idx]))]
            slow_period_min = float(periods[pk_i])
            slow_power_frac = float(np.sum(spec[b_idx]) / tot_p)
            bg = spec[1:]
            slow_peak_snr = float(spec[pk_i] / max(float(np.median(bg)), 1e-12))

    state_labels = ["Quiet", "Phase1_Flat", "Phase2_Throb", "Phase3_Flash", "Phase4_Div"]
    return {
        "states": states,
        "state_labels": state_labels,
        "transition_matrix": trans_probs,
        "transition_counts": trans,
        "slow_period_min": slow_period_min,
        "slow_power_frac": slow_power_frac,
        "slow_peak_snr": slow_peak_snr,
    }


def phase_warp_event_trajectories(
    trace: Union[np.ndarray, Sequence[np.ndarray]],
    event_indices: Sequence[int],
    pre_steps: int = 8,
    post_steps: int = 16,
) -> Dict[str, Any]:
    """
    Extract and average event-aligned trajectory windows `[-pre_steps, +post_steps)`
    around `event_indices` (padding out-of-bounds edges with NaN).
    """
    rel_steps = np.arange(-int(pre_steps), int(post_steps), dtype=np.int32)
    win_len = len(rel_steps)

    if isinstance(trace, (list, tuple)):
        traces = [np.asarray(t, dtype=np.float64) for t in trace]
    else:
        arr = np.asarray(trace, dtype=np.float64)
        traces = [arr] * len(event_indices) if arr.ndim == 1 else [arr[i] for i in range(arr.shape[0])]

    aligned = []
    for tr, ev_idx in zip(traces, event_indices):
        row = np.full(win_len, np.nan, dtype=np.float64)
        T = len(tr)
        for j, d in enumerate(rel_steps):
            k = int(ev_idx) + int(d)
            if 0 <= k < T:
                row[j] = tr[k]
        aligned.append(row)

    mat = np.vstack(aligned) if aligned else np.empty((0, win_len), dtype=np.float64)
    if mat.shape[0] == 0:
        mean_c = np.full(win_len, np.nan, dtype=np.float64)
        sem_c = np.full(win_len, np.nan, dtype=np.float64)
    else:
        with np.errstate(all="ignore"):
            mean_c = np.nanmean(mat, axis=0)
            n_eff = np.sum(np.isfinite(mat), axis=0)
            sem_c = np.where(n_eff > 1, np.nanstd(mat, axis=0) / np.sqrt(np.maximum(n_eff, 1)), np.nan)

    return {
        "rel_steps": rel_steps,
        "aligned_matrix": mat,
        "mean_curve": mean_c,
        "sem_curve": sem_c,
    }
