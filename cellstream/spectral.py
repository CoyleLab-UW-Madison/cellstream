"""
cellstream.spectral

High-resolution spectral estimators, 2-subwindow Hann phase vocoder,
perturbation gap detection, and piecewise coupled Morlet CWT with
hardware channel-delay phase compensation.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .metadata import freq_mhz_to_fft_bins
from .utils import get_auto_batch_size, normalize_dims
from .zstack import project_spectral_across_z

logger = logging.getLogger(__name__)


def orthonormal_poly_detrend(tensor: torch.Tensor, degree: int = 1) -> torch.Tensor:
    """
    Remove a polynomial trend along `dim=0` (`T`) using QR-orthonormalized basis functions.
    """
    y = tensor.float()
    T = int(y.shape[0])
    if T <= 1:
        return y - y.mean(dim=0, keepdim=True)

    eff_deg = max(0, min(int(degree), T - 2)) if T >= 2 else 0
    x = torch.linspace(-1.0, 1.0, T, dtype=torch.float32, device=y.device)
    vander = torch.stack([x**p for p in range(eff_deg + 1)], dim=1)  # (T, deg + 1)
    q_basis, _ = torch.linalg.qr(vander)

    orig_shape = y.shape
    y_flat = y.reshape(T, -1)
    coeffs = q_basis.T @ y_flat
    detrended = y_flat - q_basis @ coeffs
    return detrended.reshape(orig_shape)


def _smooth_rms_envelope(y_det: torch.Tensor, window: int) -> torch.Tensor:
    """Compute local RMS envelope along `dim=0` for `(T, ...)` tensor."""
    T = y_det.shape[0]
    k = max(3, int(window) | 1)
    k = min(k, T if T % 2 == 1 else max(3, T - 1))
    if k < 3 or T < 3:
        return torch.ones_like(y_det)

    pad = k // 2
    sq = y_det.reshape(T, -1).T.unsqueeze(1)  # (N, 1, T)
    sq_pad = F.pad(sq.square(), (pad, pad), mode="reflect")
    mean_sq = F.avg_pool1d(sq_pad, kernel_size=k, stride=1)
    rms = torch.sqrt(mean_sq[:, 0, :T].clamp(min=1e-12)).T.reshape(y_det.shape)
    return rms


def generate_vocoder_features(
    image: torch.Tensor,
    dt_s: float = 1.0,
    min_freq_mhz: float = 5.0,
    max_freq_mhz: float = 100.0,
    detrend_degree: int = 1,
    main_lobe_exclusion_bins: int = 2,
    subwindow_frac: float = 0.75,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    channel_delays_s: Optional[Sequence[float]] = None,
    carrier_channel: int = 0,
    harmonic_lock_max_bin_diff: int = 1,
    batch_size: Union[int, str] = "auto",
    z_policy: str = "max",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute main-lobe-excluded spectral SNR, 3-point parabolic + 2-subwindow Hann
    Phase Vocoder frequency estimates (`freq_mhz`), physical oscillation amplitude,
    cycle validation, and cross-channel delay-compensated phase coupling (`dphi_deg`).
    """
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)

    if image.dim() == 5 and str(z_policy).lower() == "spectral_3d":
        Z = image.shape[1]
        per_z = [
            generate_vocoder_features(
                image[:, z],
                dt_s=dt_s,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                detrend_degree=detrend_degree,
                main_lobe_exclusion_bins=main_lobe_exclusion_bins,
                subwindow_frac=subwindow_frac,
                demodulate_envelope=demodulate_envelope,
                window_mode=window_mode,
                channel_delays_s=channel_delays_s,
                carrier_channel=carrier_channel,
                harmonic_lock_max_bin_diff=harmonic_lock_max_bin_diff,
                batch_size=batch_size,
                z_policy="max",
                device=device,
            )
            for z in range(Z)
        ]
        proj = project_spectral_across_z(per_z, weight_key="z_score")
        proj["_attrs"] = per_z[0].get("_attrs", {})
        return proj

    img4 = normalize_dims(image, 1, z_policy=z_policy)
    T, C, H, W = img4.shape
    dt_val = float(dt_s)
    if dt_val <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    fs_hz = 1.0 / dt_val

    k_min, k_max = freq_mhz_to_fft_bins(
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        fs_hz=fs_hz,
        n_frames=T,
    )
    k_min = max(1, int(k_min))
    k_max = max(k_min + 1, min(T // 2 + 1, int(k_max or (T // 2 + 1))))
    df_mhz = (fs_hz * 1000.0) / float(T)

    if device is None:
        dev = img4.device
    else:
        dev = torch.device(device)

    n_pix = H * W
    if batch_size == "auto":
        bs = min(
            n_pix,
            max(
                256,
                get_auto_batch_size(
                    img4.shape,
                    dtype=torch.float32,
                    device=dev,
                    bytes_per_element_multiplier=16 * max(1, C),
                ),
            ),
        )
    elif batch_size is None:
        bs = n_pix
    else:
        bs = max(1, int(batch_size))

    w_base = torch.hann_window(T, periodic=False, dtype=torch.float32, device=dev)
    win = (w_base * w_base) if str(window_mode).lower() in ("hann2", "hann_sq") else w_base
    win_mean = max(float(win.mean().item()), 1e-12)

    W_sub = max(6, int(round(float(subwindow_frac) * T)))
    hop = T - W_sub
    use_vocoder = (T >= 12) and (hop >= 2) and (W_sub >= 6)
    if use_vocoder:
        w_sub_base = torch.hann_window(W_sub, periodic=False, dtype=torch.float32, device=dev)
        win_sub = (w_sub_base * w_sub_base) if str(window_mode).lower() in ("hann2", "hann_sq") else w_sub_base

    flat = img4.reshape(T, C, n_pix)
    n_f = T // 2 + 1
    bins_pos = torch.arange(1, n_f, device=dev).view(-1, 1, 1)  # (n_f - 1, 1, 1)

    freq_mhz = torch.zeros((C, n_pix), dtype=torch.float32)
    z_score = torch.zeros((C, n_pix), dtype=torch.float32)
    r_pow = torch.zeros((C, n_pix), dtype=torch.float32)
    amp_phys = torch.zeros((C, n_pix), dtype=torch.float32)
    phase_rad = torch.zeros((C, n_pix), dtype=torch.float32)
    z_sub_min = torch.zeros((C, n_pix), dtype=torch.float32)
    sub_bin_diff = torch.zeros((C, n_pix), dtype=torch.float32)
    n_cycles = torch.zeros((C, n_pix), dtype=torch.float32)
    osc_to_trend = torch.zeros((C, n_pix), dtype=torch.float32)
    floater_valid = torch.zeros((C, n_pix), dtype=torch.bool)
    peak_bin_out = torch.zeros((C, n_pix), dtype=torch.int64)

    for s in tqdm(range(0, n_pix, bs), desc="Vocoder batches", leave=False, disable=(n_pix <= bs)):
        e = min(s + bs, n_pix)
        blk = flat[:, :, s:e].to(dev).float()  # (T, C, B)

        y_det = orthonormal_poly_detrend(blk, degree=detrend_degree)
        trend_std = (blk - y_det).std(dim=0, unbiased=False)
        osc_std = y_det.std(dim=0, unbiased=False)
        o2t = osc_std / (trend_std + 1e-6)

        signs = y_det >= 0.0
        ncyc = 0.5 * (signs[1:] != signs[:-1]).float().sum(dim=0)

        y_proc = y_det
        if demodulate_envelope:
            rms = _smooth_rms_envelope(y_det, window=max(3, T // 5))
            y_proc = y_det / rms.clamp(min=1e-6)

        y_win = y_proc * win.view(T, 1, 1)
        fft_full = torch.fft.rfft(y_win, dim=0)  # (n_f, C, B)
        mag_full = fft_full.abs()

        band_mag = mag_full[k_min:k_max]
        rel_k = torch.argmax(band_mag, dim=0)  # (C, B)
        pk_bin = k_min + rel_k

        gather_idx = pk_bin.unsqueeze(0)  # (1, C, B)
        pk_cpx = torch.gather(fft_full, 0, gather_idx).squeeze(0)
        pk_mag = pk_cpx.abs()
        pk_ph = torch.angle(pk_cpx)
        a_phys = (2.0 * pk_mag) / (float(T) * win_mean)

        # Main-lobe-excluded background stats over bins 1..(n_f - 1)
        pos_mag = mag_full[1:]  # (n_f - 1, C, B)
        bg_mask = (bins_pos - pk_bin.unsqueeze(0)).abs() > int(main_lobe_exclusion_bins)
        if int(bg_mask.sum().item()) == 0:
            bg_mask = bins_pos != pk_bin.unsqueeze(0)
        # Fallback row-wise guard
        bg_cnt = bg_mask.float().sum(dim=0)
        fallback_mask = bins_pos != pk_bin.unsqueeze(0)
        bg_mask = torch.where(bg_cnt.unsqueeze(0) >= 2.0, bg_mask, fallback_mask)
        bg_cnt = bg_mask.float().sum(dim=0).clamp(min=1.0)

        bg_m_f = bg_mask.float()
        bg_mean = (pos_mag * bg_m_f).sum(dim=0) / bg_cnt
        bg_var = (((pos_mag - bg_mean.unsqueeze(0)) ** 2) * bg_m_f).sum(dim=0) / bg_cnt.clamp(min=2.0)
        bg_std = torch.sqrt(bg_var.clamp(min=0.0))
        bg_pow_mean = ((pos_mag**2) * bg_m_f).sum(dim=0) / bg_cnt

        blk_scale = blk.abs().mean(dim=0).clamp(min=1e-3)
        flat_px = osc_std < (1e-5 * blk_scale)

        z_val = (pk_mag - bg_mean) / (bg_std + 1e-8)
        rp_val = (pk_mag**2) / (bg_pow_mean + 1e-12)
        z_val = torch.where(flat_px, torch.zeros_like(z_val), z_val)
        rp_val = torch.where(flat_px, torch.ones_like(rp_val), rp_val)

        # 3-point log-parabolic interpolation
        k_prev = (pk_bin - 1).clamp(min=1, max=n_f - 1).unsqueeze(0)
        k_next = (pk_bin + 1).clamp(min=1, max=n_f - 1).unsqueeze(0)
        alpha = torch.log(torch.gather(mag_full, 0, k_prev).squeeze(0).clamp(min=1e-12))
        beta = torch.log(pk_mag.clamp(min=1e-12))
        gamma = torch.log(torch.gather(mag_full, 0, k_next).squeeze(0).clamp(min=1e-12))
        denom = alpha - 2.0 * beta + gamma
        can_interp = (pk_bin > 1) & (pk_bin < (n_f - 1)) & (denom.abs() > 1e-12)
        delta_p = torch.where(can_interp, 0.5 * (alpha - gamma) / denom, torch.zeros_like(denom))
        delta_p = delta_p.clamp(-0.5, 0.5)
        f_parab = (pk_bin.float() + delta_p) * df_mhz

        if use_vocoder:
            y_s1 = y_proc[:W_sub] * win_sub.view(W_sub, 1, 1)
            y_s2 = y_proc[hop : hop + W_sub] * win_sub.view(W_sub, 1, 1)
            fft_s1 = torch.fft.rfft(y_s1, n=T, dim=0)
            fft_s2 = torch.fft.rfft(y_s2, n=T, dim=0)

            mag_s1 = fft_s1.abs()
            mag_s2 = fft_s2.abs()
            pk_1 = k_min + torch.argmax(mag_s1[k_min:k_max], dim=0)
            pk_2 = k_min + torch.argmax(mag_s2[k_min:k_max], dim=0)
            sub_diff = (pk_1 - pk_2).abs().float()

            # Subwindow SNR min at pk_bin
            cpx1 = torch.gather(fft_s1, 0, gather_idx).squeeze(0)
            cpx2 = torch.gather(fft_s2, 0, gather_idx).squeeze(0)
            ph1 = torch.angle(cpx1)
            ph2 = torch.angle(cpx2)

            def _sub_z(mag_sub: torch.Tensor) -> torch.Tensor:
                pm = mag_sub[1:]
                pk_m = torch.gather(mag_sub, 0, gather_idx).squeeze(0)
                bm = (bins_pos - pk_bin.unsqueeze(0)).abs() > int(main_lobe_exclusion_bins)
                bc = bm.float().sum(dim=0).clamp(min=1.0)
                bmean = (pm * bm.float()).sum(dim=0) / bc
                bvar = (((pm - bmean.unsqueeze(0)) ** 2) * bm.float()).sum(dim=0) / bc.clamp(min=2.0)
                return (pk_m - bmean) / (torch.sqrt(bvar.clamp(min=0.0)) + 1e-8)

            zs_min = torch.minimum(_sub_z(mag_s1), _sub_z(mag_s2))

            dphi_exp = (2.0 * math.pi * pk_bin.float() * float(hop)) / float(T)
            dphi_res = ph2 - ph1 - dphi_exp
            dphi_wrapped = torch.atan2(torch.sin(dphi_res), torch.cos(dphi_res))
            delta_voc = (dphi_wrapped * float(T)) / (2.0 * math.pi * float(hop))
            # Trust vocoder when subwindow signal is reliable and close to parabolic peak
            valid_voc = (cpx1.abs() > 1e-9) & (cpx2.abs() > 1e-9) & ((delta_voc - delta_p).abs() <= 0.75)
            delta_final = torch.where(valid_voc, delta_voc, delta_p)
            f_out = (pk_bin.float() + delta_final) * df_mhz
        else:
            f_out = f_parab
            zs_min = z_val
            sub_diff = torch.zeros_like(z_val)

        zs_min = torch.where(flat_px, torch.zeros_like(zs_min), zs_min)
        f_valid = (ncyc >= 1.5) & (o2t >= 0.5) & (~flat_px)

        freq_mhz[:, s:e] = f_out.cpu()
        z_score[:, s:e] = z_val.cpu()
        r_pow[:, s:e] = rp_val.cpu()
        amp_phys[:, s:e] = a_phys.cpu()
        phase_rad[:, s:e] = pk_ph.cpu()
        z_sub_min[:, s:e] = zs_min.cpu()
        sub_bin_diff[:, s:e] = sub_diff.cpu()
        n_cycles[:, s:e] = ncyc.cpu()
        osc_to_trend[:, s:e] = o2t.cpu()
        floater_valid[:, s:e] = f_valid.cpu()
        peak_bin_out[:, s:e] = pk_bin.cpu()

    # Reshape back to (C, H, W)
    freq_3d = freq_mhz.reshape(C, H, W)
    phase_3d = phase_rad.reshape(C, H, W)
    pk_3d = peak_bin_out.reshape(C, H, W)

    car_idx = min(max(0, int(carrier_channel)), C - 1)
    dphi = phase_3d - phase_3d[car_idx : car_idx + 1]
    if channel_delays_s is not None and len(channel_delays_s) >= C:
        delays = torch.as_tensor(list(channel_delays_s[:C]), dtype=torch.float32).view(C, 1, 1)
        rel_delay = delays - delays[car_idx : car_idx + 1]
        car_freq_hz = freq_3d[car_idx : car_idx + 1] / 1000.0
        dphi = dphi - 2.0 * math.pi * car_freq_hz * rel_delay
    dphi_deg = torch.atan2(torch.sin(dphi), torch.cos(dphi)) * (180.0 / math.pi)
    harmonic_lock = (pk_3d - pk_3d[car_idx : car_idx + 1]).abs() <= int(harmonic_lock_max_bin_diff)

    return {
        "freq_mhz": freq_3d,
        "z_score": z_score.reshape(C, H, W),
        "r_pow": r_pow.reshape(C, H, W),
        "amp_phys": amp_phys.reshape(C, H, W),
        "phase": phase_3d,
        "dphi_deg": dphi_deg,
        "z_sub_min": z_sub_min.reshape(C, H, W),
        "sub_bin_diff": sub_bin_diff.reshape(C, H, W),
        "n_cycles": n_cycles.reshape(C, H, W),
        "osc_to_trend": osc_to_trend.reshape(C, H, W),
        "floater_valid": floater_valid.reshape(C, H, W),
        "harmonic_lock": harmonic_lock,
        "peak_bin": pk_3d,
        "_attrs": {
            "dt_s": dt_val,
            "fs_hz": fs_hz,
            "df_mhz": df_mhz,
            "min_freq_mhz": float(min_freq_mhz),
            "max_freq_mhz": float(max_freq_mhz),
            "carrier_channel": car_idx,
        },
    }


def detect_perturbation_gap(
    image_or_traces: Union[torch.Tensor, np.ndarray],
    pad_frames: int = 2,
    z_thresh: float = 4.5,
) -> Optional[Tuple[int, int]]:
    """
    Detect an abrupt global intensity/pipetting perturbation jump in `(T, ...)` image
    or trace arrays and return `(split_pre, split_post)` frame bounds around the artifact.
    """
    arr = image_or_traces.detach().cpu().numpy() if isinstance(image_or_traces, torch.Tensor) else np.asarray(image_or_traces)
    T = int(arr.shape[0])
    if T < 12:
        return None

    mean_t = arr.reshape(T, -1).astype(np.float64).mean(axis=1)
    diffs = np.abs(np.diff(mean_t))  # length T - 1, diffs[i] corresponds to transition i -> i+1
    edge_guard = min(3, max(1, T // 10))
    interior = diffs[edge_guard : max(edge_guard + 1, len(diffs) - edge_guard)]
    if len(interior) < 4:
        return None

    med = float(np.median(interior))
    mad = float(np.median(np.abs(interior - med))) * 1.4826
    scale = max(mad, 1e-6 * max(1.0, abs(med) + float(np.std(mean_t))))
    rz = (diffs - med) / scale
    rz[:edge_guard] = 0.0
    rz[len(diffs) - edge_guard :] = 0.0

    bad = np.where(rz >= float(z_thresh))[0]
    if len(bad) == 0:
        return None

    pk = int(bad[np.argmax(rz[bad])])
    near = bad[np.abs(bad - pk) <= 3]
    i0 = max(2, int(near.min()) - int(pad_frames))
    i1 = min(T - 2, int(near.max()) + 2 + int(pad_frames))
    if i0 < 6 or (T - i1) < 6 or i1 <= i0:
        return None
    return i0, i1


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
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute split-segment analytic Morlet CWT across clean temporal segments (never
    blurring across stimulation/pipetting gaps), extract the carrier instantaneous
    frequency ridge, and compute delay-compensated cross-channel complex coupling,
    including signed in-phase lock-in amplitude `|W_ch| * cos(dphi_corr)`.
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
        # Detrend along time axis (dim=-1 via permute)
        seg_det = orthonormal_poly_detrend(seg_t.permute(2, 0, 1), degree=1).permute(1, 2, 0)

        pad = min(L_seg - 1, max(4, L_seg // 2))
        seg_pad = F.pad(seg_det, (pad, pad), mode="reflect")
        L_pad = seg_pad.shape[-1]

        fft_x = torch.fft.fft(seg_pad, dim=-1)  # (N, C, L_pad)
        omega = torch.fft.fftfreq(L_pad, d=1.0, device=dev) * (2.0 * math.pi)
        pos_mask = (omega > 0).float()

        s_t = torch.as_tensor(scales, dtype=torch.float32, device=dev).view(-1, 1)  # (K, 1)
        psi = 2.0 * pos_mask.view(1, -1) * torch.exp(-0.5 * (s_t * omega.view(1, -1) - float(morlet_w)) ** 2)
        # W: (N, C, K, L_pad)
        w_full = torch.fft.ifft(fft_x.unsqueeze(2) * psi.view(1, 1, len(scales), L_pad), dim=-1) * 0.5
        w_seg = w_full[..., pad : pad + L_seg]  # (N, C, K, L_seg)

        w_car = w_seg[:, car_idx, :, :]  # (N, K, L_seg)
        mag_car = w_car.abs()
        k_star = torch.argmax(mag_car, dim=1)  # (N, L_seg)

        k_g = k_star.unsqueeze(1)  # (N, 1, L_seg)
        u_car = torch.gather(w_car, 1, k_g).squeeze(1)  # (N, L_seg)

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


def _max_true_run(mask_1d: np.ndarray) -> Tuple[int, Optional[int]]:
    """Return `(longest_true_run_len, first_start_index_of_longest_or_qualifying)`."""
    if len(mask_1d) == 0:
        return 0, None
    best = 0
    cur = 0
    best_start = None
    cur_start = 0
    for i, val in enumerate(mask_1d):
        if val:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best = cur
                best_start = cur_start
        else:
            cur = 0
    return best, best_start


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
    coupling (`dk_net`), and control-calibrated multi-tier responder classification.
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

    c_floor = max(1e-6, float(np.nanpercentile(car_amp[np.isfinite(car_amp)], 10.0)) if np.any(np.isfinite(car_amp)) else 1e-6)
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
