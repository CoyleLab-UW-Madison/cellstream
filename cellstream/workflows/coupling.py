"""
cellstream.workflows.coupling

Carrier-coupled CWT responder workflow for multi-channel signaling assays
(e.g., DRG GPCR calcium/PKA/ERK signaling, GLP1R assays):
- Wave-safe registration and label-mask warping
- Auto-detected or epoch-defined pre/post perturbation split CWT
- Two coupling engines:
  * `coupling_mode="spatial_lock_in"` (default): pixel-level GPU `cs.cwt`
    Carrier-Weighted Spatial Lock-In (`dual_phase` / `in_phase` / `anti_phase`),
    preserving intracellular traveling waves in large cells (DRG, U2OS, H9).
  * `coupling_mode="soma_trace"`: fast 1D whole-cell average piecewise Morlet CWT
    (`compute_piecewise_coupled_cwt`), ideal for compact cells (HEK293),
    pre-extracted 1D traces, or method-comparison rungs.
- Hardware filter-turret phase compensation, `NONOSC` noise-floor subtraction,
  and sham/control-calibrated responder tiers (`DUAL_RESPONDER`, `CH*_RESPONDER`,
  `CARRIER_STOP`, `NONRESP`, `NONOSC`).
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..analysis import extract_cell_traces_from_stack
from ..compartments import segment_oscillatory_foreground
from ..io import discover_image_and_mask_pairs, load_image, load_masks_optional, save_dataframe_safely
from ..metadata import AcquisitionMetadata
from ..registration import register_wave_safe
from ..spectral import detect_perturbation_gap, orthonormal_poly_detrend

logger = logging.getLogger(__name__)


def compute_piecewise_coupled_cwt(
    cell_traces: Union[torch.Tensor, np.ndarray],
    dt_s: float = 1.0,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
    carrier_channel: int = 0,
    signal_channels: Optional[Sequence[int]] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    num_scales: int = 24,
    morlet_w: float = 6.0,
    detrend: str = "linear",
    detrend_window_s: Optional[Union[float, str]] = None,
    savgol_polyorder: int = 2,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute 1D trace-level split-segment analytic Morlet CWT across clean temporal
    segments (never blurring across stimulation/pipetting gaps), extract the carrier
    instantaneous frequency ridge, and compute delay-compensated cross-channel
    complex coupling including signed in-phase lock-in `|W_ch| * cos(dphi_corr)`.

    Note: Because this operates on 1D cell-averaged traces `(N_cells, C, T)`, it is
    fast for compact cells (wavelength >= soma diameter) or pre-extracted trace
    tables, and serves as the whole-cell comparison rung alongside pixel-level
    Spatial Lock-In (`compute_spatial_lock_in_coupling`).
    """
    tr = torch.as_tensor(np.asarray(cell_traces) if not isinstance(cell_traces, torch.Tensor) else cell_traces).float()
    if tr.dim() == 2:
        tr = tr.unsqueeze(1)
    elif tr.dim() != 3:
        raise ValueError(f"Expected cell_traces of shape (N_cells, C, T) or (N_cells, T), got {tuple(tr.shape)}")

    N, C, T = tr.shape
    dt_val = float(dt_s)
    car_idx = min(max(0, int(carrier_channel)), C - 1)
    if signal_channels is None:
        sig_chs = [c for c in range(C) if c != car_idx]
        if not sig_chs:
            sig_chs = [car_idx]
    else:
        sig_chs = [int(c) for c in signal_channels]

    dev = torch.device(device) if device is not None else tr.device
    freqs_mhz = np.geomspace(float(min_freq_mhz), float(max_freq_mhz), int(num_scales), dtype=np.float64)
    freqs_hz = freqs_mhz / 1000.0
    omegas_0 = 2.0 * math.pi * freqs_hz * dt_val
    scales = float(morlet_w) / np.maximum(omegas_0, 1e-8)

    if segments is None:
        seg_list = [(0, T)]
    else:
        seg_list = [(max(0, int(a)), min(T, int(b))) for a, b in segments if int(b) > int(a)]
        if not seg_list:
            seg_list = [(0, T)]

    artifact_mask = np.ones(T, dtype=bool)
    car_amp = np.full((N, T), np.nan, dtype=np.float32)
    car_freq_mhz = np.full((N, T), np.nan, dtype=np.float32)
    car_phase = np.full((N, T), np.nan, dtype=np.float32)

    amp_mag = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    amp_in_phase = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    amp_quad = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    dphi_rad = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}

    delays = list(channel_delays_s) if channel_delays_s is not None else [0.0] * C
    car_delay = float(delays[car_idx]) if car_idx < len(delays) else 0.0

    for s0, s1 in seg_list:
        L_seg = s1 - s0
        if L_seg < 4:
            continue
        artifact_mask[s0:s1] = False

        seg_t = tr[:, :, s0:s1].to(dev)  # (N, C, L_seg)
        det_mode = str(detrend).strip().lower() if detrend is not None else "linear"
        if det_mode == "savgol":
            from ..utils import resolve_savgol_window_frames, savgol_detrend_1d

            w_sg = resolve_savgol_window_frames(
                L_seg,
                detrend_window_s=detrend_window_s,
                dt_s=dt_val,
                min_freq_mhz=min_freq_mhz,
                polyorder=savgol_polyorder,
            )
            seg_det = savgol_detrend_1d(seg_t, window_frames=w_sg, polyorder=savgol_polyorder, dim=-1)
        elif det_mode == "mean":
            seg_det = seg_t - seg_t.mean(dim=-1, keepdim=True)
        elif det_mode in ("none", "", "false"):
            seg_det = seg_t
        else:
            seg_det = orthonormal_poly_detrend(seg_t.permute(2, 0, 1), degree=1).permute(1, 2, 0)

        pad = min(L_seg - 1, max(4, L_seg // 2))
        seg_pad = F.pad(seg_det, (pad, pad), mode="reflect")
        L_pad = seg_pad.shape[-1]

        fft_x = torch.fft.fft(seg_pad, dim=-1)
        omega = torch.fft.fftfreq(L_pad, d=1.0, device=dev) * (2.0 * math.pi)
        pos_mask = (omega > 0).float()

        # Analytic Morlet filter bank in Fourier space (positive frequencies only) so inverse FFT
        # yields instantaneous amplitude |W| and cycle phase angle(W) across all scales simultaneously.
        s_t = torch.as_tensor(scales, dtype=torch.float32, device=dev).view(-1, 1)
        psi = 2.0 * pos_mask.view(1, -1) * torch.exp(-0.5 * (s_t * omega.view(1, -1) - float(morlet_w)) ** 2)
        w_full = torch.fft.ifft(fft_x.unsqueeze(2) * psi.view(1, 1, len(scales), L_pad), dim=-1) * 0.5
        w_seg = w_full[..., pad : pad + L_seg]

        w_car = w_seg[:, car_idx, :, :]
        mag_car = w_car.abs()
        k_star = torch.argmax(mag_car, dim=1)

        k_g = k_star.unsqueeze(1)
        u_car = torch.gather(w_car, 1, k_g).squeeze(1)

        f_pk_mhz_t = torch.as_tensor(freqs_mhz, dtype=torch.float32, device=dev)[k_star]
        car_amp[:, s0:s1] = u_car.abs().cpu().numpy()
        car_freq_mhz[:, s0:s1] = f_pk_mhz_t.cpu().numpy()
        car_phase[:, s0:s1] = torch.angle(u_car).cpu().numpy()

        f_pk_hz_t = f_pk_mhz_t / 1000.0
        for ch in sig_chs:
            w_ch = torch.gather(w_seg[:, ch, :, :], 1, k_g).squeeze(1)
            mag = w_ch.abs()
            dphi = torch.angle(w_ch * torch.conj(u_car))
            ch_delay = float(delays[ch]) if ch < len(delays) else 0.0
            rel_delay = ch_delay - car_delay
            if abs(rel_delay) > 1e-9:
                dphi = dphi - 2.0 * math.pi * f_pk_hz_t * rel_delay
            dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))

            amp_mag[ch][:, s0:s1] = mag.cpu().numpy()
            amp_in_phase[ch][:, s0:s1] = (mag * torch.cos(dphi)).cpu().numpy()
            amp_quad[ch][:, s0:s1] = (mag * torch.sin(dphi)).cpu().numpy()
            dphi_rad[ch][:, s0:s1] = dphi.cpu().numpy()

    return {
        "dt_s": dt_val,
        "freqs_mhz": freqs_mhz,
        "segments": seg_list,
        "artifact_mask": artifact_mask,
        "carrier_channel": car_idx,
        "signal_channels": sig_chs,
        "carrier_amp": car_amp,
        "carrier_freq_mhz": car_freq_mhz,
        "carrier_phase": car_phase,
        "amp_mag": amp_mag,
        "amp_in_phase": amp_in_phase,
        "amp_quad": amp_quad,
        "dphi_rad": dphi_rad,
    }


def compute_spatial_lock_in_coupling(
    img_4d: torch.Tensor,
    masks: Union[torch.Tensor, np.ndarray],
    cell_ids: Sequence[int],
    dt_s: float = 1.0,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
    carrier_channel: int = 0,
    signal_channels: Optional[Sequence[int]] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    morlet_w: float = 6.0,
    phase_mode: str = "dual_phase",
    spatial_weight: str = "carrier",
    lock_in_smooth_frames: int = 5,
    detrend: Optional[str] = None,
    detrend_window_s: Optional[Union[float, str]] = None,
    savgol_polyorder: int = 2,
    fg_stride: int = 1,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute wave-preserving pixel-level CWT Carrier-Weighted Spatial Lock-In
    coupling trajectories across clean temporal `segments` and return the exact
    same bundle contract as `compute_piecewise_coupled_cwt` so downstream
    `NONOSC`/sham responder calibration works identically on intracellular
    traveling waves.
    """
    from ..cwt.utils import (
        extract_cwt_cellstreams,
        extract_lock_in_cellstreams,
        generate_cwt_image_cellstreams,
    )

    T, C, H, W = img_4d.shape
    N = len(cell_ids)
    dt_val = float(dt_s)
    car_idx = min(max(0, int(carrier_channel)), C - 1)
    if signal_channels is None:
        sig_chs = [c for c in range(C) if c != car_idx]
        if not sig_chs:
            sig_chs = [car_idx]
    else:
        sig_chs = [int(c) for c in signal_channels]

    if segments is None:
        seg_list = [(0, T)]
    else:
        seg_list = [(max(0, int(a)), min(T, int(b))) for a, b in segments if int(b) > int(a)]
        if not seg_list:
            seg_list = [(0, T)]

    use_gpu = bool(device is not None and str(device).lower().startswith(("cuda", "mps"))) or (
        device is None and torch.cuda.is_available()
    )

    ch_outputs: Dict[int, List[str]] = {car_idx: ["amp", "freq", "phase"]}
    for ch in sig_chs:
        outs = ch_outputs.setdefault(ch, [])
        for tok in ("amp", "lock_in_x", "lock_in_y"):
            if tok not in outs:
                outs.append(tok)

    m_t = masks if isinstance(masks, torch.Tensor) else torch.as_tensor(np.asarray(masks))
    if m_t.dim() == 4:
        m_t = m_t.squeeze(1)

    # Gather only foreground segmented pixels (optionally strided) so large 30-min FOVs
    # never allocate full-frame `(T, B, Y, X)` CWT feature buffers.
    fg_2d = (m_t > 0).any(dim=0).cpu() if m_t.dim() == 3 else (m_t > 0).cpu()
    stride_eff = max(1, int(fg_stride))
    if stride_eff > 1:
        subgrid = torch.zeros_like(fg_2d, dtype=torch.bool)
        subgrid[::stride_eff, ::stride_eff] = True
        fg_2d = fg_2d & subgrid
    fg_ys, fg_xs = torch.where(fg_2d)
    m_fg_count = int(fg_ys.numel())

    if 0 < m_fg_count < int(H * W):
        cwt_img = torch.empty((T, C, m_fg_count, 1), dtype=img_4d.dtype)
        ys_dev = fg_ys.to(img_4d.device)
        xs_dev = fg_xs.to(img_4d.device)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            cwt_img[t0:t1, :, :, 0] = img_4d[t0:t1][:, :, ys_dev, xs_dev].cpu()
        m_cpu = m_t.cpu()
        m_eval = m_cpu[:, fg_ys, fg_xs].unsqueeze(-1) if m_cpu.dim() == 3 else m_cpu[fg_ys, fg_xs].unsqueeze(-1)
    else:
        cwt_img = img_4d
        m_eval = m_t

    cwt_res = generate_cwt_image_cellstreams(
        cwt_img,
        carrier_channel=car_idx,
        channel_outputs=ch_outputs,
        sampling={"fs": 1.0 / dt_val, "N": T},
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        wavelet=("morlet", {"mu": float(morlet_w)}),
        channel_delays_s=channel_delays_s,
        normalize_histogram=False,
        mean_center=(detrend is None or str(detrend).strip().lower() in ("none", "", "mean")),
        detrend=detrend,
        detrend_window_s=detrend_window_s,
        savgol_polyorder=savgol_polyorder,
        freq_unit="mhz",
        blocks="auto",
        use_gpu=use_gpu,
        segments=seg_list,
    )

    artifact_mask = np.ones(T, dtype=bool)
    car_amp = np.full((N, T), np.nan, dtype=np.float32)
    car_freq_mhz = np.full((N, T), np.nan, dtype=np.float32)
    car_phase = np.full((N, T), np.nan, dtype=np.float32)
    amp_mag = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    amp_in_phase = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    amp_quad = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}
    dphi_rad = {ch: np.full((N, T), np.nan, dtype=np.float32) for ch in sig_chs}

    cid_idx = [int(cid) for cid in cell_ids]
    car_amp_full = cwt_res[car_idx]["amp"]
    car_freq_full = cwt_res[car_idx]["freq"]
    car_phase_full = cwt_res[car_idx]["phase"]

    for s0, s1 in seg_list:
        if s1 - s0 < 4:
            continue
        artifact_mask[s0:s1] = False
        m_seg = m_eval[s0:s1] if m_eval.dim() == 3 else m_eval
        ca_seg = car_amp_full[s0:s1]
        cf_seg = car_freq_full[s0:s1]
        cp_seg = car_phase_full[s0:s1]

        w_opt = ca_seg if str(spatial_weight).strip().lower() == "carrier" else None
        # Exact OLS carrier-weighted denominator sum(A^2)/sum(A) when spatial_weight == "carrier"
        ca_m, _ = extract_cwt_cellstreams(ca_seg, m_seg, weights=w_opt)
        cf_m, _ = extract_cwt_cellstreams(cf_seg, m_seg, weights=w_opt)
        cp_m, _ = extract_cwt_cellstreams(cp_seg, m_seg, circular=True, circular_wrap="signed")

        max_m = int(ca_m.shape[0])
        for row_i, cid in enumerate(cid_idx):
            if 0 <= cid < max_m:
                car_amp[row_i, s0:s1] = ca_m[cid, 0].cpu().numpy()
                car_freq_mhz[row_i, s0:s1] = cf_m[cid, 0].cpu().numpy()
                car_phase[row_i, s0:s1] = cp_m[cid, 0].cpu().numpy()

        for ch in sig_chs:
            lx_seg = cwt_res[ch]["lock_in_x"][s0:s1]
            ly_seg = cwt_res[ch]["lock_in_y"][s0:s1]
            am_seg = cwt_res[ch]["amp"][s0:s1]

            li = extract_lock_in_cellstreams(
                lx_seg,
                ly_seg,
                m_seg,
                carrier_amp=ca_seg,
                phase_mode=phase_mode,
                spatial_weight=spatial_weight,
                lock_in_smooth_frames=lock_in_smooth_frames,
            )
            li_amp_m = li["lock_in"][0]
            li_ph_m = li["lock_in_phase"][0]
            am_m, _ = extract_cwt_cellstreams(am_seg, m_seg, weights=w_opt)
            ly_m, _ = extract_cwt_cellstreams(ly_seg, m_seg, weights=w_opt)

            for row_i, cid in enumerate(cid_idx):
                if 0 <= cid < int(li_amp_m.shape[0]):
                    amp_in_phase[ch][row_i, s0:s1] = li_amp_m[cid, 0].cpu().numpy()
                    dphi_rad[ch][row_i, s0:s1] = li_ph_m[cid, 0].cpu().numpy()
                    amp_mag[ch][row_i, s0:s1] = am_m[cid, 0].cpu().numpy()
                    amp_quad[ch][row_i, s0:s1] = ly_m[cid, 0].cpu().numpy()

    return {
        "dt_s": dt_val,
        "freqs_mhz": np.geomspace(float(min_freq_mhz), float(max_freq_mhz), 24, dtype=np.float64),
        "segments": seg_list,
        "artifact_mask": artifact_mask,
        "carrier_channel": car_idx,
        "signal_channels": sig_chs,
        "carrier_amp": car_amp,
        "carrier_freq_mhz": car_freq_mhz,
        "carrier_phase": car_phase,
        "amp_mag": amp_mag,
        "amp_in_phase": amp_in_phase,
        "amp_quad": amp_quad,
        "dphi_rad": dphi_rad,
    }


def _first_run_ge(mask_1d: np.ndarray, min_run: int) -> Optional[int]:
    cur = 0
    start = 0
    for i, val in enumerate(mask_1d):
        if val:
            if cur == 0:
                start = i
            cur += 1
            if cur >= min_run:
                return start
        else:
            cur = 0
    return None


def quantify_net_coupling_and_responders(
    cwt_out: Dict[str, Any],
    pre_slice: slice,
    post_slice: slice,
    dt_s: Optional[float] = None,
    is_control_cell: Optional[np.ndarray] = None,
    carrier_min_amp: Optional[float] = None,
    fp_alpha: float = 0.02,
    min_run_frames: int = 4,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Perform additive `NONOSC` noise-floor subtraction, baseline-subtracted net
    coupling (`dk_net`), and sham/control-calibrated multi-tier responder classification.
    """
    car_amp = cwt_out["carrier_amp"]  # (N, T)
    sig_chs = list(cwt_out["signal_channels"])
    dt_val = float(dt_s if dt_s is not None else cwt_out.get("dt_s", 1.0))
    N, T = car_amp.shape

    pre_car_med = np.nanmedian(car_amp[:, pre_slice], axis=1)
    post_car_med = np.nanmedian(car_amp[:, post_slice], axis=1)
    all_car_med = np.nanmedian(car_amp, axis=1)

    if carrier_min_amp is None:
        med_pop = float(np.nanmedian(all_car_med))
        c_gate = max(1e-6, 0.15 * med_pop)
    else:
        c_gate = float(carrier_min_amp)

    is_nonosc = (~np.isfinite(all_car_med)) | (pre_car_med < c_gate)
    is_car_stop = (~is_nonosc) & (post_car_med < 0.25 * np.maximum(pre_car_med, 1e-6))

    c_floor = max(
        1e-6,
        float(np.nanpercentile(car_amp[np.isfinite(car_amp)], 10.0)) if np.any(np.isfinite(car_amp)) else 1e-6,
    )
    c_floor = max(c_floor, 0.20 * float(np.nanmedian(pre_car_med[~is_nonosc])) if np.any(~is_nonosc) else c_floor)

    k_net_all: Dict[int, np.ndarray] = {}
    dk_net_all: Dict[int, np.ndarray] = {}
    noise_floors: Dict[int, np.ndarray] = {}
    thresholds: Dict[int, float] = {}
    resp_calls: Dict[int, np.ndarray] = {}
    peak_dk: Dict[int, np.ndarray] = {}
    sust_dk: Dict[int, np.ndarray] = {}
    onset_s_map: Dict[int, np.ndarray] = {}
    coherence_map: Dict[int, np.ndarray] = {}

    ctrl_mask = np.asarray(is_control_cell, dtype=bool) if is_control_cell is not None else np.zeros(N, dtype=bool)

    for ch in sig_chs:
        a_par = cwt_out["amp_in_phase"][ch]  # (N, T)
        nf = np.zeros(T, dtype=np.float32)
        if np.any(is_nonosc):
            sub_nf = a_par[is_nonosc]
            valid_cols = np.any(np.isfinite(sub_nf), axis=0)
            if np.any(valid_cols):
                nf[valid_cols] = np.nanmedian(sub_nf[:, valid_cols], axis=0)
        noise_floors[ch] = nf

        k_net = (a_par - nf.reshape(1, T)) / np.maximum(car_amp, c_floor)
        pre_base = np.nanmedian(k_net[:, pre_slice], axis=1, keepdims=True)
        dk_net = k_net - pre_base
        k_net_all[ch] = k_net
        dk_net_all[ch] = dk_net

        post_dk = dk_net[:, post_slice]
        pre_dk = dk_net[:, pre_slice]

        pk_vals = np.nanmax(post_dk, axis=1)
        su_vals = np.nanmedian(post_dk, axis=1)
        peak_dk[ch] = pk_vals
        sust_dk[ch] = su_vals

        dphi_ch = cwt_out["dphi_rad"][ch]
        post_dphi = dphi_ch[:, post_slice]
        coh = np.sqrt(np.nanmean(np.cos(post_dphi), axis=1) ** 2 + np.nanmean(np.sin(post_dphi), axis=1) ** 2)
        coherence_map[ch] = np.nan_to_num(coh, nan=0.0)

        ctrl_active = ctrl_mask & (~is_nonosc) & np.isfinite(pk_vals)
        if int(ctrl_active.sum()) >= 3:
            thresh = float(np.nanquantile(pk_vals[ctrl_active], max(0.5, 1.0 - float(fp_alpha))))
        else:
            active_pre = pre_dk[~is_nonosc] if np.any(~is_nonosc) else pre_dk
            med_pre = float(np.nanmedian(active_pre)) if np.any(np.isfinite(active_pre)) else 0.0
            mad_pre = float(np.nanmedian(np.abs(active_pre - med_pre))) * 1.4826 if np.any(np.isfinite(active_pre)) else 0.05
            thresh = max(0.08, med_pre + 4.5 * max(mad_pre, 0.02))
        thresholds[ch] = thresh

        post_start = 0 if post_slice.start is None else int(post_slice.start)
        resp = np.zeros(N, dtype=bool)
        ons = np.full(N, np.nan, dtype=np.float32)
        for i in range(N):
            if is_nonosc[i] or is_car_stop[i]:
                continue
            hit = np.nan_to_num(post_dk[i] > thresh, nan=False)
            idx0 = _first_run_ge(hit, min_run=min(int(min_run_frames), max(1, post_dk.shape[1] // 2)))
            if idx0 is not None:
                resp[i] = True
                ons[i] = float(post_start + idx0) * dt_val
        resp_calls[ch] = resp
        onset_s_map[ch] = ons

    rows: List[Dict[str, Any]] = []
    for i in range(N):
        if is_nonosc[i]:
            rclass = "NONOSC"
        elif is_car_stop[i]:
            rclass = "CARRIER_STOP"
        else:
            active_chs = [ch for ch in sig_chs if resp_calls[ch][i]]
            if len(active_chs) >= 2:
                rclass = "DUAL_RESPONDER"
            elif len(active_chs) == 1:
                rclass = f"CH{active_chs[0]}_RESPONDER"
            else:
                rclass = "NONRESP"

        row: Dict[str, Any] = {
            "cell_idx": int(i),
            "is_control": bool(ctrl_mask[i]),
            "pre_carrier_amp_med": float(pre_car_med[i]),
            "post_carrier_amp_med": float(post_car_med[i]),
            "responder_class": rclass,
        }
        for ch in sig_chs:
            row[f"ch{ch}_peak_dk"] = float(peak_dk[ch][i])
            row[f"ch{ch}_sustained_dk"] = float(sust_dk[ch][i])
            row[f"ch{ch}_onset_s"] = float(onset_s_map[ch][i]) if np.isfinite(onset_s_map[ch][i]) else np.nan
            row[f"ch{ch}_coherence_r"] = float(coherence_map[ch][i])
            row[f"ch{ch}_responder"] = bool(resp_calls[ch][i])
            row[f"ch{ch}_thresh"] = float(thresholds[ch])
        rows.append(row)

    traces_bundle = {
        "carrier_amp": car_amp,
        "carrier_freq_mhz": cwt_out["carrier_freq_mhz"],
        "artifact_mask": cwt_out["artifact_mask"],
        "k_net": k_net_all,
        "dk_net": dk_net_all,
        "noise_floors": noise_floors,
        "thresholds": thresholds,
    }
    return pd.DataFrame(rows), traces_bundle


def _segments_from_epochs(epochs: Sequence[Dict[str, Any]], T: int) -> Optional[Tuple[List[Tuple[int, int]], slice, slice]]:
    if not epochs:
        return None
    pre_eps = [e for e in epochs if str(e.get("state", "")).upper() == "PRE"]
    post_eps = [e for e in epochs if str(e.get("state", "")).upper() in ("ON", "POST")]
    if pre_eps and post_eps:
        p0, p1 = int(pre_eps[0]["i0"]), int(pre_eps[0]["i1"])
        q0, q1 = int(post_eps[0]["i0"]), int(epochs[-1]["i1"])
        if p1 - p0 >= 6 and q1 - q0 >= 6:
            return [(p0, p1), (q0, q1)], slice(p0, p1), slice(q0, q1)
    return None


def run_carrier_coupling_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    signal_channels: Optional[Sequence[int]] = None,
    channel_names: Optional[Sequence[str]] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    num_scales: int = 24,
    morlet_w: float = 6.0,
    coupling_mode: str = "spatial_lock_in",
    phase_mode: str = "dual_phase",
    spatial_weight: str = "carrier",
    lock_in_smooth_frames: int = 5,
    register: bool = True,
    temporal_block_s: Optional[float] = None,
    auto_detect_perturbation: bool = True,
    split_window_s: Optional[Sequence[float]] = None,
    pre_end_frame: Optional[int] = None,
    post_start_frame: Optional[int] = None,
    control_pattern: Optional[str] = None,
    fp_alpha: float = 0.02,
    min_run_frames: int = 4,
    min_area_px: int = 16,
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
    save_traces: bool = True,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the end-to-end carrier-coupled CWT responder analysis across a file or folder.

    Parameters
    ----------
    coupling_mode : {"spatial_lock_in", "soma_trace"}, default "spatial_lock_in"
        - `"spatial_lock_in"`: Pixel-level GPU CWT + Carrier-Weighted Spatial Lock-In
          (preserves intracellular traveling waves in large cells like DRG/U2OS/H9).
        - `"soma_trace"`: Fast 1D whole-cell average piecewise Morlet CWT (useful for
          compact cells or method-comparison benchmarks).
    """
    mode_norm = str(coupling_mode).strip().lower()
    if mode_norm not in ("spatial_lock_in", "soma_trace"):
        raise ValueError(f"Unsupported coupling_mode '{coupling_mode}'. Expected 'spatial_lock_in' or 'soma_trace'.")

    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    out_dir = Path(output) if output else (Path(images_directory).parent / "coupling_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_bundles: List[Dict[str, Any]] = []
    for img_fp, mask_fp in pairs:
        load_z = "max" if str(z_policy).lower() in ("keep", "spectral_3d") else z_policy
        img_t, meta_raw = load_image(
            str(img_fp),
            downsample_by=downsample_by,
            z_policy=load_z,
            return_metadata=True,
        )
        meta = meta_raw if isinstance(meta_raw, AcquisitionMetadata) else AcquisitionMetadata.from_dict(meta_raw)
        T, C, H, W = img_t.shape
        dt_s = float(meta.dt_s or 1.0)
        delays = list(channel_delays_s) if channel_delays_s is not None else list(meta.channel_delays_s or [0.0] * C)

        raw_mask = load_masks_optional(mask_fp, downsample_by=downsample_by)
        if register and T >= 3:
            if raw_mask is not None:
                img_t, raw_mask = register_wave_safe(
                    img_t,
                    masks=raw_mask,
                    reg_channel=carrier_channel,
                    dt_s=dt_s,
                    temporal_block_s=temporal_block_s,
                )
            else:
                img_t = register_wave_safe(
                    img_t,
                    reg_channel=carrier_channel,
                    dt_s=dt_s,
                    temporal_block_s=temporal_block_s,
                )

        if raw_mask is None:
            raw_mask = torch.from_numpy(segment_oscillatory_foreground(img_t, dt_s=dt_s, min_area_px=min_area_px))

        cell_ids, traces_nct, areas, centroids = extract_cell_traces_from_stack(img_t, raw_mask)
        if len(cell_ids) == 0:
            logger.warning(f"No segmented cells found in {img_fp.name}; skipping.")
            continue

        # Determine clean split segments (never blur across pipetting/stim jumps)
        segments: List[Tuple[int, int]]
        pre_slice: slice
        post_slice: slice
        if split_window_s is not None and len(split_window_s) == 2:
            s0 = max(4, int(round(float(split_window_s[0]) / dt_s)))
            s1 = min(T - 4, max(s0 + 1, int(round(float(split_window_s[1]) / dt_s))))
            segments, pre_slice, post_slice = [(0, s0), (s1, T)], slice(0, s0), slice(s1, T)
        else:
            ep_seg = _segments_from_epochs(meta.epochs, T)
            if ep_seg is not None:
                segments, pre_slice, post_slice = ep_seg
            elif auto_detect_perturbation:
                gap = detect_perturbation_gap(img_t)
                if gap is not None:
                    s0, s1 = gap
                    segments, pre_slice, post_slice = [(0, s0), (s1, T)], slice(0, s0), slice(s1, T)
                else:
                    mid = int(pre_end_frame) if pre_end_frame is not None else max(4, T // 3)
                    p0 = int(post_start_frame) if post_start_frame is not None else mid
                    if (pre_end_frame is not None or post_start_frame is not None) and mid >= 6 and (T - p0) >= 6:
                        segments = [(0, mid), (p0, T)]
                    else:
                        segments = [(0, T)]
                    pre_slice, post_slice = slice(0, mid), slice(p0, T)
            else:
                mid = int(pre_end_frame) if pre_end_frame is not None else max(4, T // 3)
                p0 = int(post_start_frame) if post_start_frame is not None else mid
                if (pre_end_frame is not None or post_start_frame is not None) and mid >= 6 and (T - p0) >= 6:
                    segments = [(0, mid), (p0, T)]
                else:
                    segments = [(0, T)]
                pre_slice, post_slice = slice(0, mid), slice(p0, T)

        if mode_norm == "spatial_lock_in":
            cwt_res = compute_spatial_lock_in_coupling(
                img_t,
                raw_mask,
                cell_ids=cell_ids,
                dt_s=dt_s,
                segments=segments,
                carrier_channel=carrier_channel,
                signal_channels=signal_channels,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                morlet_w=morlet_w,
                phase_mode=phase_mode,
                spatial_weight=spatial_weight,
                lock_in_smooth_frames=lock_in_smooth_frames,
                device=device,
            )
        else:
            cwt_res = compute_piecewise_coupled_cwt(
                traces_nct,
                dt_s=dt_s,
                segments=segments,
                carrier_channel=carrier_channel,
                signal_channels=signal_channels,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                num_scales=num_scales,
                morlet_w=morlet_w,
                device=device,
            )

        is_ctrl = bool(control_pattern and re.search(str(control_pattern), img_fp.name))
        meta_rows = pd.DataFrame(
            {
                "filename": img_fp.name,
                "cell_id": cell_ids,
                "cell_uid": [f"{img_fp.stem}__cell_{cid}" for cid in cell_ids],
                "area_px": areas,
                "centroid_y": centroids[:, 0],
                "centroid_x": centroids[:, 1],
                "dt_s": dt_s,
                "coupling_mode": mode_norm,
                "is_control_movie": is_ctrl,
            }
        )
        run_bundles.append(
            {
                "meta_df": meta_rows,
                "cwt": cwt_res,
                "pre_slice": pre_slice,
                "post_slice": post_slice,
                "T": T,
                "is_ctrl": np.full(len(cell_ids), is_ctrl, dtype=bool),
            }
        )

    if not run_bundles:
        empty_df = pd.DataFrame()
        target = dataframe_output_path or (out_dir / "coupling_metrics.parquet")
        save_dataframe_safely(empty_df, target)
        return {"metrics_df": empty_df, "traces_bundle": {}}

    t_vals = {b["T"] for b in run_bundles}
    all_metrics: List[pd.DataFrame] = []
    final_traces: Dict[str, Any] = {}

    if len(t_vals) == 1:
        sig_chs = run_bundles[0]["cwt"]["signal_channels"]
        pooled_cwt = {
            "dt_s": run_bundles[0]["cwt"]["dt_s"],
            "freqs_mhz": run_bundles[0]["cwt"]["freqs_mhz"],
            "segments": run_bundles[0]["cwt"]["segments"],
            "artifact_mask": np.logical_or.reduce([b["cwt"]["artifact_mask"] for b in run_bundles]),
            "carrier_channel": carrier_channel,
            "signal_channels": sig_chs,
            "carrier_amp": np.concatenate([b["cwt"]["carrier_amp"] for b in run_bundles], axis=0),
            "carrier_freq_mhz": np.concatenate([b["cwt"]["carrier_freq_mhz"] for b in run_bundles], axis=0),
            "carrier_phase": np.concatenate([b["cwt"]["carrier_phase"] for b in run_bundles], axis=0),
            "amp_mag": {c: np.concatenate([b["cwt"]["amp_mag"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "amp_in_phase": {c: np.concatenate([b["cwt"]["amp_in_phase"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "amp_quad": {c: np.concatenate([b["cwt"]["amp_quad"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "dphi_rad": {c: np.concatenate([b["cwt"]["dphi_rad"][c] for b in run_bundles], axis=0) for c in sig_chs},
        }
        ctrl_vec = np.concatenate([b["is_ctrl"] for b in run_bundles], axis=0)
        q_df, tr_bundle = quantify_net_coupling_and_responders(
            pooled_cwt,
            pre_slice=run_bundles[0]["pre_slice"],
            post_slice=run_bundles[0]["post_slice"],
            is_control_cell=ctrl_vec if np.any(ctrl_vec) else None,
            fp_alpha=fp_alpha,
            min_run_frames=min_run_frames,
        )
        meta_cat = pd.concat([b["meta_df"] for b in run_bundles], ignore_index=True)
        merged_df = pd.concat([meta_cat.reset_index(drop=True), q_df.reset_index(drop=True)], axis=1)
        all_metrics.append(merged_df)
        final_traces = tr_bundle
    else:
        for b in run_bundles:
            q_df, tr_b = quantify_net_coupling_and_responders(
                b["cwt"],
                pre_slice=b["pre_slice"],
                post_slice=b["post_slice"],
                is_control_cell=b["is_ctrl"] if np.any(b["is_ctrl"]) else None,
                fp_alpha=fp_alpha,
                min_run_frames=min_run_frames,
            )
            all_metrics.append(pd.concat([b["meta_df"].reset_index(drop=True), q_df.reset_index(drop=True)], axis=1))
            final_traces = tr_b

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    if channel_names:
        for idx_c, cname in enumerate(channel_names):
            old = f"ch{idx_c}_"
            ren = {col: col.replace(old, f"{cname}_", 1) for col in metrics_df.columns if col.startswith(old)}
            if ren:
                metrics_df = metrics_df.rename(columns=ren)

    out_table = Path(dataframe_output_path) if dataframe_output_path else (out_dir / "coupling_metrics.parquet")
    saved_table = save_dataframe_safely(metrics_df, out_table, fallback_csv=True)

    npz_path = out_dir / "coupling_traces.npz"
    if save_traces and final_traces:
        save_payload: Dict[str, Any] = {
            "cell_uid": np.asarray(metrics_df["cell_uid"].tolist()),
            "carrier_amp": final_traces["carrier_amp"],
            "carrier_freq_mhz": final_traces["carrier_freq_mhz"],
            "artifact_mask": final_traces["artifact_mask"],
        }
        for ch, arr in final_traces["dk_net"].items():
            save_payload[f"ch{ch}_dk_net"] = arr
            save_payload[f"ch{ch}_k_net"] = final_traces["k_net"][ch]
            save_payload[f"ch{ch}_noise_floor"] = final_traces["noise_floors"][ch]
        np.savez_compressed(str(npz_path), **save_payload)

    return {
        "metrics_df": metrics_df,
        "metrics_path": str(saved_table),
        "traces_path": str(npz_path) if save_traces else None,
        "traces_bundle": final_traces,
    }


__all__ = [
    "compute_piecewise_coupled_cwt",
    "compute_spatial_lock_in_coupling",
    "quantify_net_coupling_and_responders",
    "run_carrier_coupling_workflow",
]
