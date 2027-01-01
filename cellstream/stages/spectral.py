"""
cellstream.stages.spectral

Phase Vocoder, rolling windowed vocoder, coupled CWT / 3D burst verification,
reference manifold demodulation, GPU STFT, and 2x2 dual-phase unmixing stages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..compartments import segment_isofreq_objects_3d, segment_oscillatory_foreground
from ..io import (
    load_dataframe_safely,
    read_dataframe_from_zarr_group,
    save_dataframe_safely,
    should_persist_sidecars,
    write_dataframe_to_zarr_group,
)
from ..manifolds import (
    apply_manifold_demodulation,
    classify_fm_states_and_slow_mod,
    clean_frequency_series_otsu,
    compute_coupled_limit_cycle_isochrons,
    fit_reference_manifold,
)
from ..spectral import (
    compute_piecewise_coupled_cwt,
    compute_wave_enhanced_channels_3d,
    detect_perturbation_gap,
    generate_vocoder_features,
    quantify_net_coupling_and_responders,
    verify_coupled_bursts_with_null,
)
from ..workflows._common import (
    extract_cell_traces_from_stack,
    extract_cell_traces_from_volume,
)
from .registry import (
    _AUTO_SEGMENT_KWARGS,
    _build_and_save_domain_table,
    _clean_stem,
    _get_active_timeseries,
    _is_zarr_store_dir,
    _open_group_rw,
    _read_acq_meta,
    _read_zarr_np,
    _resolve_output_dir,
    _resolve_table_path,
    _write_zarr_array,
    iter_zarr_stores,
    register_stage,
)

logger = logging.getLogger(__name__)


@register_stage(
    "vocoder",
    category="Spectral & Coupling",
    modes=("folder", "zarr"),
    folder_target=("cellstream.workflows", "run_vocoder_atlas_workflow"),
    reads=["processed or raw_timeseries (or folder in standalone mode)"],
    writes=["vocoder/*", "freq_mhz", "z_score", "amp_phys", "phase", "structural", "<stem>_cells.parquet"],
    key_params=["carrier_channel", "d_channel", "e_channel", "min_freq_mhz", "max_freq_mhz", "z_policy"],
    description="Compute high-resolution Phase Vocoder FM barcode, amplitude, SNR, and cross-channel phase maps.",
    extra_params={
        "images_directory", "masks_directory", "register", "z_thresh", "e_z_thresh",
        "segment_isofreq", "freq_cliff_mhz", "min_area_px", "reference_pattern",
        "manifold_bins", "coherence_radius_um", "downsample_by", "save_pixel_table",
        "dataframe_output_path",
    },
    optional_masks=True,
)
def run_vocoder_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    d_channel: Optional[int] = None,
    e_channel: Optional[int] = 1,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    z_policy: Optional[str] = None,
    device: Optional[str] = None,
    lock_in: bool = False,
    carrier_lock_outputs: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_sec: float = 0.0,
    phase_offset_rad: float = 0.0,
    lock_in_smooth_px: float = 0.0,
    compact: bool = False,
    include_diagnostics: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute Phase Vocoder spectral maps into shared Zarr store(s) and update cell tables if masks exist."""
    tables: List[str] = []
    want_lock = bool(lock_in or carrier_lock_outputs or str(phase_mode).strip().lower() != "dual_phase")
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)

        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(d_channel if d_channel is not None else carrier_channel)), C - 1)
        if z_policy is not None:
            eff_z = str(z_policy)
        elif str(root.attrs.get("requested_z_policy", "")).lower() == "spectral_3d":
            eff_z = "spectral_3d"
        else:
            eff_z = "keep" if ts.dim() == 5 else "max"

        voc = generate_vocoder_features(
            ts,
            dt_s=float(meta.dt_s or 1.0),
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            demodulate_envelope=demodulate_envelope,
            window_mode=window_mode,
            channel_delays_s=meta.channel_delays_s,
            carrier_channel=car_ch,
            z_policy=eff_z,
            device=device,
            carrier_lock_outputs=want_lock,
            phase_mode=phase_mode,
            phase_offset_sec=phase_offset_sec,
            phase_offset_rad=phase_offset_rad,
            lock_in_smooth_px=float(lock_in_smooth_px or 0.0),
            compact=compact,
            include_diagnostics=include_diagnostics,
        )

        if ts.dim() == 5:
            if str(eff_z).lower() == "keep":
                struct = ts[:, :, 0].float().mean(dim=0)
            else:
                struct = ts[:, :, 0].float().mean(dim=0).max(dim=0).values
        else:
            struct = ts[:, car_ch].float().mean(dim=0)

        if ts.dim() == 5 and str(eff_z).lower() == "keep" and "z_score" in voc:
            st_np = struct.detach().cpu().numpy() if isinstance(struct, torch.Tensor) else np.asarray(struct, dtype=np.float32)
            p20, p95 = np.percentile(st_np, [20.0, 95.0])
            if p95 > 4.0 * max(p20, 1.0):
                tmask = st_np > max(p20 * 2.0 + 1.5, p20 + 0.03 * (p95 - p20))
                voc["z_score"][:, ~tmask] = 0.0

        voc_grp = root.require_group("vocoder")
        if isinstance(voc.get("_attrs"), dict):
            from ..io import _sanitize_metadata
            for ak, av in voc["_attrs"].items():
                try:
                    voc_grp.attrs[str(ak)] = _sanitize_metadata(av)
                except Exception:
                    pass
            if not voc["_attrs"].get("include_diagnostics", True):
                from ..spectral import VOCODER_DIAGNOSTIC_KEYS
                for dk in VOCODER_DIAGNOSTIC_KEYS:
                    if dk in voc_grp:
                        del voc_grp[dk]

        for k, v in voc.items():
            if k == "_attrs":
                continue
            _write_zarr_array(root, f"vocoder/{k}", v)

        _write_zarr_array(root, "freq_mhz", voc["freq_mhz"][car_ch])
        _write_zarr_array(root, "z_score", voc["z_score"][car_ch])
        _write_zarr_array(root, "amp_phys", voc["amp_phys"][car_ch])
        _write_zarr_array(root, "phase", voc["phase"][car_ch])
        _write_zarr_array(root, "structural", struct)
        root.attrs["carrier_channel"] = int(car_ch)
        if e_channel is not None:
            root.attrs["responder_channel"] = int(e_channel)
        root.attrs["min_freq_mhz"] = float(min_freq_mhz)
        root.attrs["max_freq_mhz"] = float(max_freq_mhz)

        if "masks" in root:
            masks_np = _read_zarr_np(root["masks"])
            _build_and_save_domain_table(
                sp,
                root,
                ts,
                masks_np,
                meta,
                output=output,
                d_channel=car_ch,
                e_channel=e_channel,
            )
            tables.append(str(root.attrs.get("cells_table", "")))

    return {"cells_tables": tables}


def _agg_2d_scalar(arr_2d: np.ndarray, lbl_2d: np.ndarray, cid: int, z_mask: Optional[np.ndarray] = None) -> float:
    m = lbl_2d == cid
    if z_mask is not None and np.any(m & z_mask):
        m = m & z_mask
    if not np.any(m):
        return np.nan
    return float(np.nanmedian(arr_2d[m]))


@register_stage(
    "windowed_vocoder",
    category="Spectral & Coupling",
    modes=("zarr",),
    reads=["processed or raw_timeseries", "optional nuclear_masks/cyto_masks/masks"],
    writes=["window_masks_3d", "window_freqs_3d", "<stem>_windows.parquet", "<stem>_navigator_cells.parquet"],
    key_params=["window_s", "step_s", "min_freq_mhz", "max_freq_mhz", "demodulate_envelope", "z_thresh"],
    description="Run sliding-window spectral analysis, N/C trace cleaning, Markov FM states, and limit-cycle isochrons.",
)
def run_windowed_vocoder_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    secondary_channel: Optional[int] = None,
    window_s: float = 180.0,
    step_s: float = 90.0,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    z_thresh: float = 4.0,
    min_voxels: int = 20,
    freq_cliff_mhz: float = 2.25,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run rolling-window spectral decomposition, 3D domain snapshots, and optional N/C FM navigation."""
    out_tables: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)

        dt_s = float(meta.dt_s or 1.0)
        T = int(ts.shape[0])
        w_frames = min(T, max(8, int(round(float(window_s) / dt_s))))
        s_frames = max(2, min(w_frames, int(round(float(step_s) / dt_s))))
        starts = list(range(0, max(1, T - w_frames + 1), s_frames))
        if not starts:
            starts = [0]

        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        has_sec = secondary_channel is not None and 0 <= int(secondary_channel) < C and int(secondary_channel) != car_ch

        if ts.dim() == 5:
            vx = meta.voxel_um or {}
            voxel_zyx = (float(vx.get("z") or 2.5), float(vx.get("y") or 0.8), float(vx.get("x") or 0.8))
            win_masks: List[np.ndarray] = []
            win_freqs: List[np.ndarray] = []
            win_times: List[float] = []
            for s0 in starts:
                s1 = min(T, s0 + w_frames)
                w_vol = ts[s0:s1]
                voc_w = generate_vocoder_features(
                    w_vol,
                    dt_s=dt_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    demodulate_envelope=demodulate_envelope,
                    window_mode=window_mode,
                    channel_delays_s=meta.channel_delays_s,
                    carrier_channel=car_ch,
                    z_policy="keep",
                    device=device,
                    compact=True,
                )
                fw = voc_w["freq_mhz"][car_ch].numpy()
                zw = voc_w["z_score"][car_ch].numpy()
                mw = segment_isofreq_objects_3d(
                    fw,
                    zw,
                    voxel_um=voxel_zyx,
                    z_thresh=z_thresh,
                    freq_cliff_mhz=freq_cliff_mhz,
                    min_voxels=min_voxels,
                )
                win_masks.append(mw)
                win_freqs.append(fw)
                win_times.append(0.5 * (s0 + s1) * dt_s)

            _write_zarr_array(root, "window_masks_3d", np.stack(win_masks, axis=0))
            _write_zarr_array(root, "window_freqs_3d", np.stack(win_freqs, axis=0))
            _write_zarr_array(root, "window_times_s", np.asarray(win_times, dtype=np.float32))

        has_nc = "nuclear_masks" in root and "cyto_masks" in root
        has_2d_masks = "masks" in root
        if has_nc or has_2d_masks:
            ts4 = ts.max(dim=1).values if ts.dim() == 5 else ts
            nuc_comp = _read_zarr_np(root["nuclear_masks"]) if has_nc else _read_zarr_np(root["masks"])
            cyto_comp = _read_zarr_np(root["cyto_masks"]) if has_nc else None
            if nuc_comp.ndim == 3 and ts.dim() == 5 and nuc_comp.shape[0] != T:
                nuc_comp = nuc_comp.max(axis=0)
            if cyto_comp is not None and cyto_comp.ndim == 3 and ts.dim() == 5 and cyto_comp.shape[0] != T:
                cyto_comp = cyto_comp.max(axis=0)

            win_rows: List[Dict[str, Any]] = []
            for w_idx, s0 in enumerate(starts):
                s1 = min(T, s0 + w_frames)
                w_seg = ts4[s0:s1]
                w_mean = w_seg.float().mean(dim=0).numpy()
                voc_w = generate_vocoder_features(
                    w_seg,
                    dt_s=dt_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    demodulate_envelope=demodulate_envelope,
                    window_mode=window_mode,
                    channel_delays_s=meta.channel_delays_s,
                    carrier_channel=car_ch,
                    z_policy="max",
                    device=device,
                    compact=True,
                )
                f_map = voc_w["freq_mhz"][car_ch].numpy()
                a_map = voc_w["amp_phys"][car_ch].numpy()
                z_map = voc_w["z_score"][car_ch].numpy()
                z_ok = z_map >= float(z_thresh)
                t_mid_min = (0.5 * (s0 + s1) * dt_s) / 60.0

                n_2d = nuc_comp[s0] if nuc_comp.ndim == 3 else nuc_comp
                c_2d = (cyto_comp[s0] if cyto_comp.ndim == 3 else cyto_comp) if cyto_comp is not None else None
                for cid in sorted(int(x) for x in np.unique(n_2d) if int(x) > 0):
                    row: Dict[str, Any] = {
                        "store_stem": stem,
                        "cell_id": cid,
                        "cell_uid": f"{stem}__cell_{cid}",
                        "window_idx": w_idx,
                        "i0": s0,
                        "i1": s1,
                        "t_mid_min": t_mid_min,
                        "freq_mhz": _agg_2d_scalar(f_map, n_2d, cid, z_mask=z_ok),
                        "amp_phys": _agg_2d_scalar(a_map, n_2d, cid),
                        "z_score": _agg_2d_scalar(z_map, n_2d, cid),
                    }
                    if c_2d is not None:
                        n_int = _agg_2d_scalar(w_mean[car_ch], n_2d, cid)
                        c_int = _agg_2d_scalar(w_mean[car_ch], c_2d, cid)
                        nc_ratio = (n_int / max(c_int, 1e-6)) if np.isfinite(c_int) else np.nan
                        ed_asym = np.nan
                        if has_sec:
                            sn = _agg_2d_scalar(w_mean[int(secondary_channel)], n_2d, cid)
                            sc = _agg_2d_scalar(w_mean[int(secondary_channel)], c_2d, cid)
                            if np.isfinite(sc) and np.isfinite(nc_ratio) and nc_ratio > 1e-6:
                                ed_asym = (sn / max(sc, 1e-6)) / nc_ratio
                        row.update(
                            {
                                "nuc_amp": row["amp_phys"],
                                "nuc_freq_mhz": row["freq_mhz"],
                                "nuc_z": row["z_score"],
                                "cyto_amp": _agg_2d_scalar(a_map, c_2d, cid),
                                "cyto_freq_mhz": _agg_2d_scalar(f_map, c_2d, cid, z_mask=z_ok),
                                "cyto_z": _agg_2d_scalar(z_map, c_2d, cid),
                                "nuc_intensity": n_int,
                                "cyto_intensity": c_int,
                                "nc_ratio": nc_ratio,
                                "ed_nc_asymmetry": ed_asym,
                            }
                        )
                    win_rows.append(row)

            win_df = pd.DataFrame(win_rows)
            if has_nc and not win_df.empty:
                dt_min = max(1e-3, (s_frames * dt_s) / 60.0)
                cell_rows: List[Dict[str, Any]] = []
                trans_mats: List[np.ndarray] = []
                for uid, grp in win_df.groupby("cell_uid", sort=False):
                    grp_s = grp.sort_values("window_idx")
                    c_nf = clean_frequency_series_otsu(grp_s["nuc_freq_mhz"].to_numpy(), grp_s["nuc_z"].to_numpy(), z_min=z_thresh)
                    c_cf = clean_frequency_series_otsu(grp_s["cyto_freq_mhz"].to_numpy(), grp_s["cyto_z"].to_numpy(), z_min=z_thresh)
                    fm_res = classify_fm_states_and_slow_mod(
                        c_nf,
                        grp_s["nuc_amp"].to_numpy(),
                        cyto_amp=grp_s["cyto_amp"].to_numpy(),
                        dt_min=dt_min,
                    )
                    trans_mats.append(fm_res["transition_matrix"])
                    win_df.loc[grp_s.index, "nuc_freq_clean_mhz"] = c_nf
                    win_df.loc[grp_s.index, "cyto_freq_clean_mhz"] = c_cf
                    win_df.loc[grp_s.index, "fm_state"] = fm_res["states"]
                    cell_rows.append(
                        {
                            "store_stem": stem,
                            "cell_uid": uid,
                            "n_windows": int(len(grp_s)),
                            "nuc_freq_med_mhz": float(np.nanmedian(c_nf)) if np.any(np.isfinite(c_nf)) else np.nan,
                            "cyto_freq_med_mhz": float(np.nanmedian(c_cf)) if np.any(np.isfinite(c_cf)) else np.nan,
                            "nc_ratio_med": float(np.nanmedian(grp_s["nc_ratio"])) if grp_s["nc_ratio"].notna().any() else np.nan,
                            "slow_period_min": fm_res["slow_period_min"],
                            "slow_power_frac": fm_res["slow_power_frac"],
                            "slow_peak_snr": fm_res["slow_peak_snr"],
                        }
                    )
                iso = compute_coupled_limit_cycle_isochrons(
                    win_df["nuc_amp"].to_numpy(),
                    win_df["nuc_freq_clean_mhz"].to_numpy(),
                    win_df["cyto_amp"].to_numpy(),
                    win_df["cyto_freq_clean_mhz"].to_numpy(),
                )
                mean_trans = np.mean(trans_mats, axis=0) if trans_mats else np.zeros((5, 5), dtype=np.float64)
                _write_zarr_array(root, "navigator/transition_matrix", mean_trans)
                if iso:
                    _write_zarr_array(root, "navigator/isochrons_struts", iso["struts"])
                    _write_zarr_array(root, "navigator/isochrons_fulcrum_amp", iso["fulcrum_amp"])
                nav_df = pd.DataFrame(cell_rows)
                write_dataframe_to_zarr_group(root, "navigator_cells", nav_df)
                if should_persist_sidecars(root):
                    nav_saved = save_dataframe_safely(nav_df, out_dir / f"{stem}_navigator_cells.parquet")
                    out_tables.append(str(nav_saved))

            write_dataframe_to_zarr_group(root, "windows", win_df)
            if should_persist_sidecars(root):
                w_saved = save_dataframe_safely(win_df, out_dir / f"{stem}_windows.parquet")
                out_tables.append(str(w_saved))

    return {"window_tables": out_tables}


@register_stage(
    "coupled_cwt",
    category="Spectral & Coupling",
    modes=("zarr",),
    reads=["processed or raw_timeseries", "masks"],
    writes=["coupled_cwt/*", "<stem>_coupling_cells.parquet or <stem>_burst_*.parquet", "wave_enhanced_4ch"],
    key_params=["coupling_mode", "carrier_channel", "responder_channel", "min_freq_mhz", "max_freq_mhz", "save_wave_channels"],
    description="Quantify carrier-coupled responder dynamics (split Morlet CWT or empirical-null 3D burst verification).",
)
def run_coupled_cwt_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    coupling_mode: str = "auto",
    mask_key: str = "masks",
    carrier_channel: int = 0,
    responder_channel: int = 1,
    signal_channels: Optional[Sequence[int]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    num_scales: int = 24,
    morlet_w: float = 6.0,
    auto_detect_perturbation: bool = True,
    stim_frame: Optional[int] = None,
    fp_alpha: float = 0.02,
    fdr_alpha: float = 0.05,
    min_run_frames: int = 4,
    min_burst_cycles: float = 4.0,
    min_z_floor: float = 3.5,
    min_r_floor: float = 0.35,
    save_wave_channels: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Quantify carrier-coupled responder bursts or Morlet lock-in traces in Zarr store(s)."""
    out_tables: List[str] = []
    cmode_req = str(coupling_mode).lower()
    if cmode_req not in ("auto", "morlet", "burst_null", "both"):
        raise ValueError(f"Unsupported coupling_mode '{coupling_mode}'. Use 'auto', 'morlet', 'burst_null', or 'both'.")

    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)
        dt_s = float(meta.dt_s or 1.0)
        T = int(ts.shape[0])
        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        resp_ch = min(max(0, int(responder_channel)), C - 1)
        delays = list(meta.channel_delays_s) if meta.channel_delays_s else [0.0] * C

        if mask_key in root:
            masks_np = _read_zarr_np(root[mask_key])
        elif "masks" in root:
            masks_np = _read_zarr_np(root["masks"])
        else:
            ts_seg = ts.max(dim=1).values if ts.dim() == 5 else ts
            masks_np = segment_oscillatory_foreground(ts_seg, dt_s=dt_s)
            _write_zarr_array(root, "masks", masks_np)

        if ts.dim() == 5:
            if masks_np.ndim in (3, 4):
                cids, traces, _, _ = extract_cell_traces_from_volume(ts, masks_np)
            else:
                cids, traces, _, _ = extract_cell_traces_from_stack(ts.max(dim=1).values, masks_np)
        else:
            cids, traces, _, _ = extract_cell_traces_from_stack(ts, masks_np)

        cmode = ("burst_null" if ts.dim() == 5 else "morlet") if cmode_req == "auto" else cmode_req

        if cmode in ("morlet", "both") and len(cids) > 0:
            segments: Optional[List[Tuple[int, int]]] = None
            pre_slc: Optional[slice] = None
            post_slc: Optional[slice] = None
            if stim_frame is not None and 4 <= int(stim_frame) <= T - 4:
                sf = int(stim_frame)
                segments = [(0, sf), (sf, T)]
                pre_slc, post_slc = slice(0, sf), slice(sf, T)
            elif auto_detect_perturbation:
                gap = detect_perturbation_gap(ts.max(dim=1).values if ts.dim() == 5 else ts)
                if gap is not None:
                    g0, g1 = gap
                    segments = [(0, g0), (g1, T)]
                    pre_slc, post_slc = slice(0, g0), slice(g1, T)
            if pre_slc is None:
                mid = max(4, T // 2)
                segments = [(0, T)]
                pre_slc, post_slc = slice(0, mid), slice(mid, T)

            sigs = list(signal_channels) if signal_channels is not None else ([c for c in range(C) if c != car_ch] or [car_ch])
            cwt_out = compute_piecewise_coupled_cwt(
                traces,
                dt_s=dt_s,
                segments=segments,
                carrier_channel=car_ch,
                signal_channels=sigs,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                num_scales=num_scales,
                morlet_w=morlet_w,
                device=device,
            )
            cdf, _ = quantify_net_coupling_and_responders(
                cwt_out,
                pre_slice=pre_slc,
                post_slice=post_slc,
                dt_s=dt_s,
                fp_alpha=fp_alpha,
                min_run_frames=min_run_frames,
            )
            cdf.insert(0, "cell_id", [int(c) for c in cids])
            cdf.insert(0, "store_stem", stem)
            write_dataframe_to_zarr_group(root, "coupling_cells", cdf)
            if should_persist_sidecars(root):
                saved = save_dataframe_safely(cdf, out_dir / f"{stem}_coupling_cells.parquet")
                out_tables.append(str(saved))
            _write_zarr_array(root, "coupled_cwt/carrier_amp", cwt_out["carrier_amp"])
            _write_zarr_array(root, "coupled_cwt/carrier_freq_mhz", cwt_out["carrier_freq_mhz"])

        if cmode in ("burst_null", "both") and len(cids) > 0:
            ev_df, sum_df, _ = verify_coupled_bursts_with_null(
                cell_ids=cids,
                traces=traces,
                dt_s=dt_s,
                carrier_channel=car_ch,
                responder_channel=resp_ch,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                min_burst_cycles=min_burst_cycles,
                fdr_alpha=fdr_alpha,
                min_z_floor=min_z_floor,
                min_r_floor=min_r_floor,
            )
            write_dataframe_to_zarr_group(root, "burst_events", ev_df)
            write_dataframe_to_zarr_group(root, "burst_summary", sum_df)
            if should_persist_sidecars(root):
                s_ev = save_dataframe_safely(ev_df, out_dir / f"{stem}_burst_events.parquet")
                s_sm = save_dataframe_safely(sum_df, out_dir / f"{stem}_burst_summary.parquet")
                out_tables.extend([str(s_ev), str(s_sm)])
            if not sum_df.empty:
                _write_zarr_array(root, "coupled_cwt/cell_ids", sum_df["cell_id"].to_numpy(np.int64))
                _write_zarr_array(root, "coupled_cwt/peak_score", sum_df["peak_score"].to_numpy(np.float32))

        if save_wave_channels:
            enh = compute_wave_enhanced_channels_3d(
                ts,
                dt_s=dt_s,
                carrier_channel=car_ch,
                responder_channel=resp_ch,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                align_lag=True,
                device=device,
            )
            _write_zarr_array(root, "wave_enhanced_4ch", enh["hyperstack_4ch"])
            _write_zarr_array(root, "wave_channels/in_phase_score", enh["in_phase_score"])

    return {"coupling_tables": out_tables}


@register_stage(
    "manifold",
    category="Post-Analysis & Tracking",
    modes=("zarr",),
    reads=["<stem>_cells.parquet across store(s)"],
    writes=["updated <stem>_cells.parquet", "cells_manifold.parquet", "manifold/grid"],
    key_params=["x_col", "y_col", "target_col", "reference_pattern", "manifold_bins"],
    description="Fit an empirical 2D reference manifold (e.g., stoichiometry -> frequency) and demodulate deviations.",
    dataset_zarr=True,
)
def run_manifold_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    x_col: str = "D_mean",
    y_col: str = "E_mean",
    target_col: str = "freq_mhz_mean",
    reference_pattern: Optional[str] = None,
    manifold_bins: int = 20,
    smooth_sigma: float = 1.0,
) -> Dict[str, Any]:
    """Fit an empirical 2D stoichiometry-to-frequency reference manifold across store(s) and demodulate."""
    stores = iter_zarr_stores(zarr_path)
    out_hint = Path(output) if output else None
    per_store_dfs: List[Tuple[Path, Any, pd.DataFrame]] = []

    for sp in stores:
        root = _open_group_rw(sp)
        df = None
        tbl_p = _resolve_table_path(sp, root, "cells_table", f"{_clean_stem(sp)}_cells.parquet", out_hint)
        if tbl_p is not None:
            df = load_dataframe_safely(tbl_p)
        elif "tables" in root and "cells" in root["tables"]:
            df = read_dataframe_from_zarr_group(root["tables"]["cells"])
        if df is not None and not df.empty:
            per_store_dfs.append((sp, root, df))

    if not per_store_dfs:
        return {"manifold_table": None}

    combined = pd.concat([df for _, _, df in per_store_dfs], ignore_index=True)
    if reference_pattern and "filename" in combined.columns:
        ref_mask = combined["filename"].astype(str).str.contains(str(reference_pattern), regex=True, na=False)
        ref_df = combined[ref_mask] if bool(ref_mask.any()) else combined
    else:
        ref_df = combined

    manifold = fit_reference_manifold(
        ref_df,
        x_col=x_col,
        y_col=y_col,
        target_col=target_col,
        bins=manifold_bins,
        smooth_sigma=smooth_sigma,
    )

    updated_dfs: List[pd.DataFrame] = []
    any_persist = False
    for sp, root, df in per_store_dfs:
        demod = apply_manifold_demodulation(df, manifold)
        write_dataframe_to_zarr_group(root, "cells", demod)
        if should_persist_sidecars(root):
            any_persist = True
            out_dir = _resolve_output_dir(sp, output, root=root)
            saved = save_dataframe_safely(demod, out_dir / f"{_clean_stem(sp)}_cells.parquet")
            root.attrs["cells_table"] = str(saved)
        _write_zarr_array(root, "manifold/grid", np.asarray(manifold["grid"], dtype=np.float32))
        root.attrs["manifold_f_eq"] = float(manifold["f_eq"])
        updated_dfs.append(demod)

    combined_demod = pd.concat(updated_dfs, ignore_index=True)
    if any_persist and should_persist_sidecars(zarr_path):
        top_out_dir = Path(output) if output else (Path(zarr_path) if Path(zarr_path).is_dir() and not _is_zarr_store_dir(Path(zarr_path)) else Path(zarr_path).parent)
        saved_all = save_dataframe_safely(combined_demod, top_out_dir / "cells_manifold.parquet")
        return {"manifold_table": str(saved_all), "f_eq": float(manifold["f_eq"])}
    return {"manifold_table": None, "f_eq": float(manifold["f_eq"])}


@register_stage(
    "stft",
    category="Spectral & Coupling",
    modes=("folder", "zarr"),
    folder_target=("cellstream.stft", "process_folder_stft_cellstreams"),
    reads=["raw files or processed/raw_timeseries"],
    writes=["stft/{amp,freq_mhz,phase,z_score} or stft summary tables"],
    key_params=["carrier_channel", "n_fft", "hop_length", "detrend_window", "min_freq_mhz", "max_freq_mhz", "lock_in", "phase_mode"],
    description="Compute GPU-accelerated Short-Time Fourier Transform spectrograms and peak ridges across movies or Zarr stores.",
    extra_params={
        "images_directory", "masks_directory", "dataframe_output_path", "min_bin", "max_bin",
        "window", "normalize_amplitudes", "bank_method", "downsample_by", "channel_names",
        "channel_outputs", "channel_delays_s", "sampling", "dt_s", "freq_unit",
        "phase_offset_rad", "phase_offset_sec", "spatial_weight", "min_area",
        "crop_zarrs", "crop_output_path", "crop_output_dir", "crop_kwargs",
        "save_full_field", "save_processed_timeseries", "save_raw_timeseries",
        "return_masks", "show_progress", "z_policy",
    } | _AUTO_SEGMENT_KWARGS,
    optional_masks=True,
)
def run_stft_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    n_fft: int = 256,
    win_length: Optional[int] = None,
    hop_length: int = 4,
    detrend_window: Optional[int] = 15,
    num_filter_banks: int = 1,
    blocks: Union[int, str] = "auto",
    use_gpu: bool = True,
    mean_center: bool = True,
    normalize_histogram: bool = False,
    lock_in: bool = False,
    return_lock_in: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    lock_in_smooth_frames: int = 3,
    lock_in_smooth_px: float = 0.0,
    compensate_channel_delays: bool = True,
) -> Dict[str, Any]:
    """Compute GPU STFT ridges, amplitude maps, and optional carrier lock-in into shared Zarr store(s)."""
    from ..metadata import freq_mhz_to_fft_bins
    from ..stft.utils import generate_stft_image_cellstreams

    want_li = bool(lock_in or return_lock_in)
    stft_stores: List[str] = []
    last_dt = None
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)

        if ts.dim() == 5:
            ts_4d = ts.max(dim=1).values
        else:
            ts_4d = ts
        T = int(ts_4d.shape[0])
        C = int(ts_4d.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        dt_s = float(meta.dt_s or (1.0 / float(meta.fs_hz) if meta.fs_hz else 1.0))
        fs_hz = 1.0 / max(dt_s, 1e-12)

        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=fs_hz,
            n_frames=int(n_fft),
        )
        max_nyq = int(n_fft) // 2 + 1
        hi_bin_eff = max_nyq if hi_bin is None else min(max_nyq, max(lo_bin + 1, int(hi_bin)))

        base_feats = ["amp", "freq", "phase", "z_score"]
        if want_li:
            base_feats.extend(["lock_in", "lock_in_x", "lock_in_y", "lock_in_phase"])
        ch_outputs = {c: list(base_feats) for c in range(C)}
        res = generate_stft_image_cellstreams(
            ts_4d,
            n_fft=int(n_fft),
            win_length=int(win_length) if win_length is not None else None,
            hop_length=int(hop_length),
            detrend_window=detrend_window,
            freq_unit="mhz",
            min_bin=int(lo_bin),
            max_bin=int(hi_bin_eff),
            num_filter_banks=int(num_filter_banks),
            blocks=blocks,
            use_gpu=bool(use_gpu),
            normalize_histogram=bool(normalize_histogram),
            mean_center=bool(mean_center),
            carrier_channel=car_ch,
            channel_outputs=ch_outputs,
            sampling={"fs": fs_hz, "N": T},
            metadata=meta,
            compensate_channel_delays=bool(compensate_channel_delays),
            phase_mode=str(phase_mode),
            phase_offset_deg=float(phase_offset_deg),
            lock_in_smooth_frames=int(lock_in_smooth_frames),
            lock_in_smooth_px=float(lock_in_smooth_px or 0.0),
        )

        for c in range(C):
            ch_dict = res[c]
            for k, v in ch_dict.items():
                out_k = "freq_mhz" if k == "freq" else k
                _write_zarr_array(root, f"stft/ch{c}/{out_k}", v)
        car_dict = res[car_ch]
        _write_zarr_array(root, "stft/amp", car_dict["amp"])
        _write_zarr_array(root, "stft/freq_mhz", car_dict["freq"])
        _write_zarr_array(root, "stft/phase", car_dict["phase"])
        _write_zarr_array(root, "stft/z_score", car_dict["z_score"])

        eff_dt = float(res.get("_attrs", {}).get("effective_dt_s", dt_s * max(1, int(hop_length))))
        last_dt = eff_dt
        root.attrs["stft_dt_s"] = eff_dt
        root.attrs["stft_hop_length"] = int(hop_length)
        root.attrs["stft_n_fft"] = int(n_fft)
        root.attrs["stft_detrend_window"] = int(detrend_window) if detrend_window is not None else 0
        root.attrs["stft_min_freq_mhz"] = float(min_freq_mhz)
        root.attrs["stft_max_freq_mhz"] = float(max_freq_mhz)
        root.attrs["stft_carrier_channel"] = int(car_ch)
        stft_stores.append(str(sp))

    return {"stft_stores": stft_stores, "stft_dt_s": last_dt}


@register_stage(
    "dual_phase_unmix",
    category="Spectral & Coupling",
    modes=("zarr",),
    reads=["fft/* or cwt/* or stft/* lock_in_x, lock_in_y maps and /tables/*_cells"],
    writes=["dual_phase/{seat_1,seat_2,vif}", "updated /tables/*_cells and *_cells.parquet"],
    key_params=["source", "readout_channel", "seat_1_angle_deg", "seat_2_source", "seat_2_angle_deg", "seat_2_channel", "seat_2_offset_deg", "min_sep_deg"],
    description="Closed-form 2x2 oblique phase-division unmixing separating front-seat (MinD) and back-seat (MinE) payloads in one readout fluorophore.",
)
def run_dual_phase_unmix_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    source: str = "auto",
    readout_channel: int = 1,
    seat_1_angle_deg: float = 0.0,
    seat_2_source: str = "fixed",
    seat_2_angle_deg: float = -34.0,
    seat_2_channel: int = 2,
    seat_2_offset_deg: float = 0.0,
    min_sep_deg: float = 10.0,
    save_pixel_maps: bool = True,
    save_cell_traces: bool = True,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """
    Apply closed-form 2x2 oblique phase-division unmixing (`cellstream.unmix_dual_phase`)
    to pixel lock-in maps and single-cell tables inside Zarr store(s).
    """
    from ..io import read_dataframe_from_zarr_group, write_dataframe_to_zarr_group
    from ..spectral import unmix_dual_phase

    src_pref = str(source or "auto").strip().lower()
    s2_mode = str(seat_2_source or "fixed").strip().lower()
    use_live_s2 = s2_mode in ("carrier_channel", "live", "live 2nd carrier channel", "live_channel")
    out_tables: List[str] = []

    def _squeeze_3d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 4 and a.shape[0] == 1:
            return a[0]
        return a

    def _find_ch_prefix(df: pd.DataFrame, ch_idx: int, ch_names: Sequence[str], suffix: str) -> Optional[str]:
        cands = []
        if 0 <= ch_idx < len(ch_names):
            cands.append(f"{ch_names[ch_idx]}_{suffix}")
        cands.extend(
            [
                f"ch{ch_idx}_{suffix}",
                f"channel_{ch_idx}_{suffix}",
                f"Channel {ch_idx}_{suffix}",
            ]
        )
        for c in cands:
            if c in df.columns:
                return c
        # Fallback: scan ordered columns ending with _{suffix}
        matches = [c for c in df.columns if c.endswith(f"_{suffix}")]
        if 0 <= ch_idx < len(matches):
            return matches[ch_idx]
        return None

    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)
        ch_names = list(meta.channel_names or [])

        # 1. Pixel-level 2x2 unmixing from FFT (or CWT / STFT) lock_in_x / lock_in_y maps
        lx_px = ly_px = ph_px = None
        used_src = None
        if src_pref in ("auto", "fft") and "fft" in root:
            for fk in ("processed", "raw_timeseries"):
                if fk in root["fft"]:
                    fg = root["fft"][fk]
                    if "lock_in_x" in fg and "lock_in_y" in fg:
                        # Prefer spatially smoothed (X, Y) for pixel-level unmixed maps when available
                        kx = "lock_in_x_smooth" if "lock_in_x_smooth" in fg else "lock_in_x"
                        ky = "lock_in_y_smooth" if "lock_in_y_smooth" in fg else "lock_in_y"
                        lx_px = _squeeze_3d(_read_zarr_np(fg[kx]))
                        ly_px = _squeeze_3d(_read_zarr_np(fg[ky]))
                        if "lock_in_phase" in fg:
                            ph_px = _squeeze_3d(_read_zarr_np(fg["lock_in_phase"]))
                        used_src = "fft"
                        break
        if lx_px is None and src_pref in ("auto", "cwt") and "cwt" in root:
            for fk in ("processed", "raw_timeseries"):
                if fk in root["cwt"]:
                    cg = root["cwt"][fk]
                    rk = f"ch_{int(readout_channel)}"
                    if rk in cg and "lock_in_x" in cg[rk] and "lock_in_y" in cg[rk]:
                        lx_px = np.asarray(_read_zarr_np(cg[rk]["lock_in_x"]), dtype=np.float32)
                        ly_px = np.asarray(_read_zarr_np(cg[rk]["lock_in_y"]), dtype=np.float32)
                        s2k = f"ch_{int(seat_2_channel)}"
                        if s2k in cg and "lock_in_phase" in cg[s2k]:
                            ph_px = np.asarray(_read_zarr_np(cg[s2k]["lock_in_phase"]), dtype=np.float32)
                        used_src = "cwt"
                        break
        if lx_px is None and src_pref in ("auto", "stft") and "stft" in root:
            rk = f"ch{int(readout_channel)}"
            if rk in root["stft"] and "lock_in_x" in root["stft"][rk] and "lock_in_y" in root["stft"][rk]:
                lx_px = np.asarray(_read_zarr_np(root["stft"][rk]["lock_in_x"]), dtype=np.float32)
                ly_px = np.asarray(_read_zarr_np(root["stft"][rk]["lock_in_y"]), dtype=np.float32)
                s2k = f"ch{int(seat_2_channel)}"
                if s2k in root["stft"] and "lock_in_phase" in root["stft"][s2k]:
                    ph_px = np.asarray(_read_zarr_np(root["stft"][s2k]["lock_in_phase"]), dtype=np.float32)
                used_src = "stft"

        if save_pixel_maps and lx_px is not None and ly_px is not None:
            if used_src == "fft" and lx_px.ndim == 3:
                rc = min(max(0, int(readout_channel)), lx_px.shape[0] - 1)
                lx_r, ly_r = lx_px[rc], ly_px[rc]
                if use_live_s2 and int(seat_2_channel) < lx_px.shape[0]:
                    s2c = int(seat_2_channel)
                    if ph_px is not None and ph_px.shape[0] > s2c:
                        t2_px = np.rad2deg(ph_px[s2c]) + float(seat_2_offset_deg)
                    else:
                        t2_px = np.rad2deg(np.arctan2(ly_px[s2c], lx_px[s2c])) + float(seat_2_offset_deg)
                else:
                    t2_px = float(seat_2_angle_deg)
            else:
                lx_r, ly_r = lx_px, ly_px
                t2_px = (np.rad2deg(ph_px) + float(seat_2_offset_deg)) if (use_live_s2 and ph_px is not None) else float(seat_2_angle_deg)

            um_px = unmix_dual_phase(
                lx_r,
                ly_r,
                theta_1_deg=float(seat_1_angle_deg),
                theta_2_deg=t2_px,
                min_sep_deg=float(min_sep_deg),
            )
            _write_zarr_array(root, "dual_phase/seat_1", um_px["seat_1"])
            _write_zarr_array(root, "dual_phase/seat_2", um_px["seat_2"])
            _write_zarr_array(root, "dual_phase/vif", um_px["vif"])
            root["dual_phase"].attrs.update(
                {
                    "source": str(used_src or src_pref),
                    "readout_channel": int(readout_channel),
                    "seat_1_angle_deg": float(seat_1_angle_deg),
                    "seat_2_source": "carrier_channel" if use_live_s2 else "fixed",
                    "seat_2_angle_deg": float(seat_2_angle_deg),
                    "seat_2_channel": int(seat_2_channel),
                    "seat_2_offset_deg": float(seat_2_offset_deg),
                }
            )

        # 2. Enrich single-cell table(s) inside `/tables/*` + companion Parquet with exact cell-level 2x2 unmixing.
        # If `fft` ran before `masks` existed and `fft_cells` was not extracted yet, build it on the fly.
        if "fft" in root and "masks" in root and ("tables" not in root or "fft_cells" not in root["tables"]):
            try:
                from ..fft.process import extract_fft_cell_table_from_store
                from ..utils import get_compute_device

                extract_fft_cell_table_from_store(
                    root,
                    sp,
                    output=output,
                    acq_meta=meta.to_dict(),
                    device=str(get_compute_device(use_gpu=bool(use_gpu))),
                    save_cell_traces=bool(save_cell_traces),
                )
            except Exception as exc:
                logger.warning(f"Could not build fft_cells table before dual_phase_unmix for {sp}: {exc}")

        table_candidates = []
        if "tables" in root:
            for tk in ("fft_cells", "cwt_cells", "cells"):
                if tk in root["tables"]:
                    df_t = read_dataframe_from_zarr_group(root["tables"][tk])
                    if df_t is not None and len(df_t) > 0:
                        table_candidates.append((tk, df_t))
        if not table_candidates:
            for attr_k, tk in (("fft_cells_table", "fft_cells"), ("cwt_cells_table", "cwt_cells"), ("cells_table", "cells")):
                p_attr = root.attrs.get(attr_k)
                if p_attr and Path(str(p_attr)).exists():
                    df_t = load_dataframe_safely(str(p_attr))
                    if df_t is not None and len(df_t) > 0:
                        table_candidates.append((tk, df_t))

        for tk, df_t in table_candidates:
            rc = int(readout_channel)
            lx_col = _find_ch_prefix(df_t, rc, ch_names, "lock_in_x_mean") or _find_ch_prefix(df_t, rc, ch_names, "lock_in_x")
            ly_col = _find_ch_prefix(df_t, rc, ch_names, "lock_in_y_mean") or _find_ch_prefix(df_t, rc, ch_names, "lock_in_y")
            if lx_col is None or ly_col is None:
                continue

            lx_vec = df_t[lx_col].to_numpy(dtype=np.float32)
            ly_vec = df_t[ly_col].to_numpy(dtype=np.float32)

            t2_vec: Union[float, np.ndarray] = float(seat_2_angle_deg)
            if use_live_s2:
                s2c = int(seat_2_channel)
                ph_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_phase_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_phase")
                lx2_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_x_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_x")
                ly2_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_y_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_y")
                if ph_col is not None:
                    t2_vec = np.rad2deg(df_t[ph_col].to_numpy(dtype=np.float32)) + float(seat_2_offset_deg)
                elif lx2_col is not None and ly2_col is not None:
                    t2_vec = np.rad2deg(
                        np.arctan2(
                            df_t[ly2_col].to_numpy(dtype=np.float32),
                            df_t[lx2_col].to_numpy(dtype=np.float32),
                        )
                    ) + float(seat_2_offset_deg)

            um_c = unmix_dual_phase(
                lx_vec,
                ly_vec,
                theta_1_deg=float(seat_1_angle_deg),
                theta_2_deg=t2_vec,
                min_sep_deg=float(min_sep_deg),
            )
            df_out = df_t.copy()
            df_out["seat_1_amp"] = np.asarray(um_c["seat_1"], dtype=np.float32)
            df_out["seat_2_amp"] = np.asarray(um_c["seat_2"], dtype=np.float32)
            lvl_col = _find_ch_prefix(df_out, rc, ch_names, "levels_mean") or _find_ch_prefix(df_out, rc, ch_names, "mean_adu")
            if lvl_col is not None:
                denom_lvl = np.maximum(np.abs(df_out[lvl_col].to_numpy(dtype=np.float32)), 1e-6)
                df_out["seat_1_dff_pct"] = (100.0 * df_out["seat_1_amp"].to_numpy(dtype=np.float32) / denom_lvl).astype(np.float32)
                df_out["seat_2_dff_pct"] = (100.0 * df_out["seat_2_amp"].to_numpy(dtype=np.float32) / denom_lvl).astype(np.float32)
            t2_arr = np.broadcast_to(np.asarray(um_c["theta_2_deg"], dtype=np.float32), (len(df_out),))
            vif_arr = np.broadcast_to(np.asarray(um_c["vif"], dtype=np.float32), (len(df_out),))
            df_out["seat_2_theta_deg"] = t2_arr.astype(np.float32, copy=False)
            df_out["vif"] = vif_arr.astype(np.float32, copy=False)

            write_dataframe_to_zarr_group(root, tk, df_out)
            if should_persist_sidecars(root):
                tbl_p = out_dir / f"{stem}_{tk}.parquet"
                saved_p = save_dataframe_safely(df_out, tbl_p)
                root.attrs[f"{tk}_table"] = str(saved_p)
                out_tables.append(str(saved_p))

    return {"unmixed_tables": out_tables}
