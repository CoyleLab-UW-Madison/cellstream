"""
cellstream.workflows.wave_navigator

Sliding-window streaming wave navigator and coupled nuclear-cytoplasmic
oscillation workflow for multi-hour recordings:
- Single-pass ring-buffered streaming via `MovieStream.iter_temporal_windows`
- Nuclear vs. cytoplasmic compartment separation (area-split or annulus)
- Otsu-cleaned frequency traces, coupled limit-cycle isochrons, and 5-state FM Markov modeling
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..compartments import partition_nuclear_cytoplasmic_masks, segment_oscillatory_foreground
from ..io import discover_image_and_mask_pairs, load_masks_optional, open_stream, save_dataframe_safely
from ..manifolds import clean_frequency_series_otsu
from ..spectral import generate_vocoder_features

logger = logging.getLogger(__name__)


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

    # Parameterize slow limit-cycle progression angle `phi in [0, 2*pi)` in standardized
    # nuclear (amplitude, frequency) state space so paired cytoplasmic trajectories can be
    # averaged at matched isochronal phases.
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
    five nuclear/cytoplasmic dynamical regimes:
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

    trans = np.zeros((5, 5), dtype=np.float64)
    for t in range(T - 1):
        trans[states[t], states[t + 1]] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    trans_probs = np.where(row_sums > 0, trans / np.maximum(row_sums, 1.0), 0.0)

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


def _agg_region_scalar(arr_2d: np.ndarray, lbl_2d: np.ndarray, cid: int, z_mask: Optional[np.ndarray] = None) -> float:
    m = lbl_2d == cid
    if z_mask is not None and np.any(m & z_mask):
        m = m & z_mask
    if not np.any(m):
        return np.nan
    return float(np.nanmedian(arr_2d[m]))


def run_wave_navigator_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    whole_cell_masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    secondary_channel: Optional[int] = None,
    window_s: float = 720.0,
    step_s: float = 360.0,
    min_freq_mhz: float = 5.0,
    max_freq_mhz: float = 60.0,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    z_thresh: float = 4.0,
    min_area_px: int = 12,
    z_policy: str = "max",
    downsample_by: Optional[float] = None,
    prefetch: bool = True,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Stream long 4D/5D movies in temporal windows, track nuclear/cytoplasmic compartments,
    clean frequency traces via Otsu+MAD, and compute coupled limit-cycle isochrons &
    5-state FM phase-transition Markov models.
    """
    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    wc_pairs = (
        dict(
            zip(
                [p[0] for p in pairs],
                [p[1] for p in discover_image_and_mask_pairs(images_directory, masks_directory=whole_cell_masks_directory)],
            )
        )
        if whole_cell_masks_directory
        else {}
    )
    out_dir = Path(output) if output else (Path(images_directory).parent / "navigator_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    win_rows: List[Dict[str, Any]] = []
    cell_summary_rows: List[Dict[str, Any]] = []
    trans_mats: List[np.ndarray] = []

    is_spectral_3d = str(z_policy).lower() == "spectral_3d"
    for img_fp, mask_fp in pairs:
        wc_fp = wc_pairs.get(img_fp)
        raw_nuc_m = load_masks_optional(mask_fp, downsample_by=downsample_by)
        raw_wc_m = load_masks_optional(wc_fp, downsample_by=downsample_by)

        nuc_comp: Optional[np.ndarray] = None
        cyto_comp: Optional[np.ndarray] = None
        if raw_nuc_m is not None:
            nuc_comp, cyto_comp = partition_nuclear_cytoplasmic_masks(raw_nuc_m, whole_cell_masks=raw_wc_m)

        with open_stream(str(img_fp)) as stream:
            meta = stream.metadata
            dt_s = float(meta.dt_s or 1.0)
            T_tot = int(meta.sizes.get("T", 1))
            w_frames = min(T_tot, max(8, int(round(float(window_s) / dt_s))))
            s_frames = max(2, min(w_frames, int(round(float(step_s) / dt_s))))
            stream_z = "keep" if is_spectral_3d else z_policy

            for w_idx, (i0, i1, w_tensor) in enumerate(
                stream.iter_temporal_windows(
                    window_size=w_frames,
                    step_size=s_frames,
                    prefetch=2 if prefetch else 0,
                    downsample_by=downsample_by,
                    z_policy=stream_z,
                )
            ):
                if w_tensor.dim() == 5:
                    w_mean = w_tensor.max(dim=1).values.float().mean(dim=0).cpu().numpy()  # (C, H, W)
                    w_seg = w_tensor.max(dim=1).values
                else:
                    w_mean = w_tensor.float().mean(dim=0).cpu().numpy()
                    w_seg = w_tensor

                C = w_mean.shape[0]
                car_ch = min(int(carrier_channel), C - 1)
                has_sec = secondary_channel is not None and 0 <= int(secondary_channel) < C and int(secondary_channel) != car_ch

                if nuc_comp is None:
                    base_seg = segment_oscillatory_foreground(w_seg, dt_s=dt_s, min_area_px=min_area_px)
                    nuc_comp, cyto_comp = partition_nuclear_cytoplasmic_masks(base_seg, whole_cell_masks=raw_wc_m)

                nuc_2d = nuc_comp[i0] if nuc_comp.ndim == 3 else nuc_comp
                cyto_2d = cyto_comp[i0] if cyto_comp.ndim == 3 else cyto_comp

                cids = sorted(int(x) for x in np.unique(nuc_2d) if int(x) > 0)
                if not cids:
                    continue

                voc = generate_vocoder_features(
                    w_tensor,
                    dt_s=dt_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    demodulate_envelope=demodulate_envelope,
                    window_mode=window_mode,
                    channel_delays_s=meta.channel_delays_s,
                    carrier_channel=car_ch,
                    z_policy=z_policy,
                    device=device,
                )
                f_map = voc["freq_mhz"][car_ch].numpy()
                a_map = voc["amp_phys"][car_ch].numpy()
                z_map = voc["z_score"][car_ch].numpy()
                z_ok = z_map >= float(z_thresh)
                t_mid_min = (0.5 * (i0 + i1) * dt_s) / 60.0

                for cid in cids:
                    n_int = _agg_region_scalar(w_mean[car_ch], nuc_2d, cid)
                    c_int = _agg_region_scalar(w_mean[car_ch], cyto_2d, cid)
                    nc_ratio = (n_int / max(c_int, 1e-6)) if np.isfinite(c_int) else np.nan
                    ed_asym = np.nan
                    if has_sec:
                        sn = _agg_region_scalar(w_mean[int(secondary_channel)], nuc_2d, cid)
                        sc = _agg_region_scalar(w_mean[int(secondary_channel)], cyto_2d, cid)
                        if np.isfinite(sc) and np.isfinite(nc_ratio) and nc_ratio > 1e-6:
                            ed_asym = (sn / max(sc, 1e-6)) / nc_ratio

                    win_rows.append(
                        {
                            "filename": img_fp.name,
                            "cell_id": cid,
                            "cell_uid": f"{img_fp.stem}__cell_{cid}",
                            "window_idx": w_idx,
                            "i0": i0,
                            "i1": i1,
                            "t_mid_min": t_mid_min,
                            "nuc_amp": _agg_region_scalar(a_map, nuc_2d, cid),
                            "nuc_freq_mhz": _agg_region_scalar(f_map, nuc_2d, cid, z_mask=z_ok),
                            "nuc_z": _agg_region_scalar(z_map, nuc_2d, cid),
                            "cyto_amp": _agg_region_scalar(a_map, cyto_2d, cid),
                            "cyto_freq_mhz": _agg_region_scalar(f_map, cyto_2d, cid, z_mask=z_ok),
                            "cyto_z": _agg_region_scalar(z_map, cyto_2d, cid),
                            "nuc_intensity": n_int,
                            "cyto_intensity": c_int,
                            "nc_ratio": nc_ratio,
                            "ed_nc_asymmetry": ed_asym,
                        }
                    )

        # Clean frequencies and compute Markov state model per tracked cell in movie
        dt_min = max(1e-3, (s_frames * float(dt_s)) / 60.0) if win_rows else 1.0
        mov_df = pd.DataFrame([r for r in win_rows if r["filename"] == img_fp.name])
        for uid, grp in mov_df.groupby("cell_uid", sort=False):
            grp = grp.sort_values("window_idx")
            clean_nf = clean_frequency_series_otsu(grp["nuc_freq_mhz"].to_numpy(), grp["nuc_z"].to_numpy(), z_min=z_thresh)
            clean_cf = clean_frequency_series_otsu(grp["cyto_freq_mhz"].to_numpy(), grp["cyto_z"].to_numpy(), z_min=z_thresh)
            fm_res = classify_fm_states_and_slow_mod(
                clean_nf,
                grp["nuc_amp"].to_numpy(),
                cyto_amp=grp["cyto_amp"].to_numpy(),
                dt_min=dt_min,
            )
            trans_mats.append(fm_res["transition_matrix"])

            # Store cleaned freq & FM state back into win_rows matching index order
            k_pos = 0
            for r in win_rows:
                if r["filename"] == img_fp.name and r["cell_uid"] == uid:
                    r["nuc_freq_clean_mhz"] = float(clean_nf[k_pos])
                    r["cyto_freq_clean_mhz"] = float(clean_cf[k_pos])
                    r["fm_state"] = int(fm_res["states"][k_pos])
                    r["fm_state_label"] = fm_res["state_labels"][int(fm_res["states"][k_pos])]
                    k_pos += 1

            cell_summary_rows.append(
                {
                    "filename": img_fp.name,
                    "cell_uid": uid,
                    "n_windows": len(grp),
                    "nuc_freq_med_mhz": float(np.nanmedian(clean_nf)) if np.any(np.isfinite(clean_nf)) else np.nan,
                    "cyto_freq_med_mhz": float(np.nanmedian(clean_cf)) if np.any(np.isfinite(clean_cf)) else np.nan,
                    "nc_ratio_med": float(np.nanmedian(grp["nc_ratio"])) if grp["nc_ratio"].notna().any() else np.nan,
                    "ed_nc_asym_med": float(np.nanmedian(grp["ed_nc_asymmetry"])) if grp["ed_nc_asymmetry"].notna().any() else np.nan,
                    "slow_period_min": fm_res["slow_period_min"],
                    "slow_power_frac": fm_res["slow_power_frac"],
                    "slow_peak_snr": fm_res["slow_peak_snr"],
                }
            )

    windows_df = pd.DataFrame(win_rows)
    cells_df = pd.DataFrame(cell_summary_rows)

    isochrons = {}
    if not windows_df.empty:
        isochrons = compute_coupled_limit_cycle_isochrons(
            windows_df["nuc_amp"].to_numpy(),
            windows_df["nuc_freq_clean_mhz"].to_numpy(),
            windows_df["cyto_amp"].to_numpy(),
            windows_df["cyto_freq_clean_mhz"].to_numpy(),
        )

    mean_trans = np.mean(trans_mats, axis=0) if trans_mats else np.zeros((5, 5), dtype=np.float64)
    state_labels = ["Quiet", "Phase1_Flat", "Phase2_Throb", "Phase3_Flash", "Phase4_Div"]
    trans_df = pd.DataFrame(mean_trans, index=state_labels, columns=state_labels)

    win_path = save_dataframe_safely(windows_df, dataframe_output_path or (out_dir / "navigator_windows.parquet"))
    cells_path = save_dataframe_safely(cells_df, out_dir / "navigator_cells.parquet")
    trans_path = out_dir / "navigator_transitions.csv"
    trans_df.to_csv(trans_path, index=True)
    iso_path = out_dir / "navigator_isochrons.npz"
    if isochrons:
        np.savez_compressed(str(iso_path), **isochrons)

    return {
        "windows_df": windows_df,
        "cells_df": cells_df,
        "transition_matrix": mean_trans,
        "isochrons": isochrons,
        "windows_path": str(win_path),
        "cells_path": str(cells_path),
        "transitions_path": str(trans_path),
        "isochrons_path": str(iso_path) if isochrons else None,
    }
