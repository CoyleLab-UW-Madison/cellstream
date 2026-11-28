"""
cellstream.workflows.wave_navigator

Turnkey streaming wave navigator & coupled compartment dynamics workflow
(mammalian NLS wave / yeast nuclear oscillation / 5D Z-stack spectral 3D archetypes):
- Single-pass ring-buffered streaming via MovieStream.iter_temporal_windows
- Nuclear vs. cytoplasmic compartment separation (area-split or annulus)
- Otsu-cleaned frequency traces, coupled limit-cycle isochrons & 5-state FM Markov model
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..compartments import partition_nuclear_cytoplasmic_masks, segment_oscillatory_foreground
from ..io import open_stream, save_dataframe_safely
from ..manifolds import (
    classify_fm_states_and_slow_mod,
    clean_frequency_series_otsu,
    compute_coupled_limit_cycle_isochrons,
)
from ..spectral import generate_vocoder_features
from ._common import discover_image_and_mask_pairs, load_masks_optional

logger = logging.getLogger(__name__)


def _agg_region_scalar(arr_2d: np.ndarray, lbl_2d: np.ndarray, cid: int, z_mask: Optional[np.ndarray] = None) -> float:
    m = lbl_2d == cid
    if z_mask is not None and np.any(m & z_mask):
        m = m & z_mask
    if not np.any(m):
        return np.nan
    return float(np.nanmedian(arr_2d[m]))


def run_wave_navigator_workflow(
    images_directory,
    masks_directory=None,
    whole_cell_masks_directory=None,
    output=None,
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

            idxs = grp.index.tolist()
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
