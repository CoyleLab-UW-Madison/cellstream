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


def shift_channel_lag_fourier(
    tensor: Union[torch.Tensor, np.ndarray],
    dt_s: Optional[float] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
    align_to_channel: int = 0,
    metadata: Optional[Any] = None,
) -> torch.Tensor:
    """
    Compensate sub-frame inter-channel acquisition delays (e.g. sequential SPIM
    Z-sweeps or filter-turret switches) in Fourier space along the temporal axis.

    Supports 3D `(N, C, T)`, 4D `(T, C, Y, X)`, and 5D `(T, Z, C, Y, X)` inputs
    (including `CellStreamTensor`, `MovieStream`, and `LazyMovieStream`).
    When `dt_s` or `channel_delays_s` is omitted, reads them automatically from
    attached `AcquisitionMetadata`, and zeroes `channel_delays_s` on the returned
    `CellStreamTensor` so downstream transforms do not double-compensate lag.
    """
    from .tensor import attach_metadata, resolve_image_and_metadata

    raw_vol, resolved_meta, _ = resolve_image_and_metadata(
        tensor, metadata=metadata, z_policy="keep", float_for_dsp=True
    )
    t_vol = torch.as_tensor(np.asarray(raw_vol) if not isinstance(raw_vol, torch.Tensor) else raw_vol).float()

    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else (
        float(resolved_meta.dt_s) if (resolved_meta is not None and resolved_meta.dt_s and float(resolved_meta.dt_s) > 0) else 1.0
    )
    eff_delays = channel_delays_s
    if eff_delays is None and resolved_meta is not None and resolved_meta.channel_delays_s:
        eff_delays = list(resolved_meta.channel_delays_s)

    if eff_delays is None or eff_dt <= 0:
        out_noop = t_vol.clone()
        return attach_metadata(out_noop, resolved_meta, copy_metadata=True) if resolved_meta is not None else out_noop

    ndim = t_vol.dim()
    if ndim == 3:
        # (N, C, T) -> (T, C, N)
        work = t_vol.permute(2, 1, 0).clone()
        T, C, N = work.shape
        spatial_shape: Tuple[int, ...] = (N,)
    elif ndim == 4:
        # (T, C, Y, X)
        work = t_vol.clone()
        T, C, Y, X = work.shape
        spatial_shape = (Y, X)
    elif ndim == 5:
        # (T, Z, C, Y, X) -> (T, C, Z, Y, X)
        work = t_vol.permute(0, 2, 1, 3, 4).clone()
        T, C, Z, Y, X = work.shape
        spatial_shape = (Z, Y, X)
    else:
        raise ValueError(f"Expected 3D (N, C, T), 4D (T, C, Y, X), or 5D (T, Z, C, Y, X), got {tuple(t_vol.shape)}")

    if T < 4:
        out_short = t_vol.clone()
        return attach_metadata(out_short, resolved_meta, copy_metadata=True) if resolved_meta is not None else out_short

    delays = [float(d) for d in eff_delays]
    ref_idx = min(max(0, int(align_to_channel)), C - 1)
    ref_delay = delays[ref_idx] if ref_idx < len(delays) else 0.0

    pad = min(T - 1, max(4, T // 4))
    T_pad = T + 2 * pad
    freqs_hz = torch.fft.rfftfreq(T_pad, d=float(eff_dt), device=work.device)
    t_grid = torch.arange(T, dtype=torch.float32, device=work.device)

    for c in range(min(C, len(delays))):
        rel_s = delays[c] - ref_delay
        if abs(rel_s) <= 1e-6:
            continue

        x_c = work[:, c].reshape(T, -1)  # (T, M)
        # Preserve linear trend endpoints across reflect padding and evaluate baseline at (t - rel_s)
        x0 = x_c[0:1]
        x1 = x_c[-1:]
        slope = (x1 - x0) / float(max(1, T - 1))
        base_t = x0 + slope * t_grid.view(T, 1)
        resid = x_c - base_t

        r_pad = F.pad(resid.T.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)  # (M, T_pad)
        phase_shift = torch.exp((-2j * math.pi * float(rel_s)) * freqs_hz).unsqueeze(0)
        shifted_pad = torch.fft.irfft(torch.fft.rfft(r_pad, dim=-1) * phase_shift, n=T_pad, dim=-1)
        shifted_resid = shifted_pad[:, pad : pad + T].T

        lag_frames = float(rel_s) / float(eff_dt)
        t_shifted = (t_grid - lag_frames).clamp(0.0, float(T - 1))
        base_shifted = x0 + slope * t_shifted.view(T, 1)
        work[:, c] = (shifted_resid + base_shifted).reshape(T, *spatial_shape)

    if ndim == 3:
        out_res = work.permute(2, 1, 0)
    elif ndim == 5:
        out_res = work.permute(0, 2, 1, 3, 4)
    else:
        out_res = work

    if resolved_meta is not None:
        meta_aligned = resolved_meta.transformed(z_reduced=(ndim < 5))
        meta_aligned.channel_delays_s = [0.0] * int(C)
        return attach_metadata(out_res, meta_aligned, copy_metadata=False)
    return out_res


VOCODER_DIAGNOSTIC_KEYS: Tuple[str, ...] = (
    "r_pow",
    "z_sub_min",
    "sub_bin_diff",
    "n_cycles",
    "osc_to_trend",
    "peak_bin",
)


def generate_vocoder_features(
    image: torch.Tensor,
    dt_s: Optional[float] = None,
    min_freq_mhz: float = 5.0,
    max_freq_mhz: float = 100.0,
    detrend_degree: int = 1,
    main_lobe_exclusion_bins: int = 2,
    exclude_subband_from_bg: bool = True,
    subwindow_frac: float = 0.75,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    channel_delays_s: Optional[Sequence[float]] = None,
    carrier_channel: int = 0,
    harmonic_lock_max_bin_diff: int = 1,
    batch_size: Union[int, str] = "auto",
    z_policy: str = "max",
    device: Optional[str] = None,
    metadata: Optional[Any] = None,
    compensate_channel_delays: bool = True,
    carrier_lock_outputs: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_sec: float = 0.0,
    phase_offset_rad: float = 0.0,
    phase_offset_deg: float = 0.0,
    lock_in_smooth_px: float = 0.0,
    compact: bool = False,
    include_diagnostics: Optional[bool] = None,
    rich_progress: Any = None,
) -> Dict[str, Any]:
    """
    Compute main-lobe-excluded spectral SNR, 3-point parabolic + 2-subwindow Hann
    Phase Vocoder frequency estimates (`freq_mhz`), physical oscillation amplitude,
    cycle validation, and cross-channel delay-compensated phase coupling (`dphi_deg`).

    Automatically reads `dt_s` and `channel_delays_s` from `CellStreamTensor`,
    `MovieStream`, `LazyMovieStream`, or explicit `metadata` when omitted.
    """
    from .tensor import resolve_image_and_metadata
    from .utils import _coerce_tensor

    pm = str(phase_mode).strip().lower()
    if pm == "seat_angle":
        pm = "custom_angle"
    if pm not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    keep_diag = (not bool(compact)) if include_diagnostics is None else (bool(include_diagnostics) and not bool(compact))

    raw_img, resolved_meta, _ = resolve_image_and_metadata(
        image, metadata=metadata, z_policy=z_policy, float_for_dsp=True
    )
    image = _coerce_tensor(raw_img, float_for_dsp=True)
    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else (
        float(resolved_meta.dt_s) if (resolved_meta is not None and resolved_meta.dt_s and float(resolved_meta.dt_s) > 0) else 1.0
    )
    eff_delays = channel_delays_s
    if eff_delays is None and compensate_channel_delays and resolved_meta is not None and resolved_meta.channel_delays_s:
        if any(abs(float(d)) > 1e-6 for d in resolved_meta.channel_delays_s):
            eff_delays = list(resolved_meta.channel_delays_s)

    if image.dim() == 5 and str(z_policy).lower() == "spectral_3d":
        Z = image.shape[1]
        per_z = [
            generate_vocoder_features(
                image[:, z],
                dt_s=eff_dt,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                detrend_degree=detrend_degree,
                main_lobe_exclusion_bins=main_lobe_exclusion_bins,
                exclude_subband_from_bg=exclude_subband_from_bg,
                subwindow_frac=subwindow_frac,
                demodulate_envelope=demodulate_envelope,
                window_mode=window_mode,
                channel_delays_s=eff_delays,
                carrier_channel=carrier_channel,
                harmonic_lock_max_bin_diff=harmonic_lock_max_bin_diff,
                batch_size=batch_size,
                z_policy="max",
                device=device,
                metadata=resolved_meta,
                compensate_channel_delays=compensate_channel_delays,
                carrier_lock_outputs=carrier_lock_outputs,
                phase_mode=pm,
                phase_offset_sec=phase_offset_sec,
                phase_offset_rad=phase_offset_rad,
                phase_offset_deg=phase_offset_deg,
                compact=not keep_diag,
                include_diagnostics=keep_diag,
            )
            for z in range(Z)
        ]
        proj = project_spectral_across_z(per_z, weight_key="z_score")
        proj["_attrs"] = per_z[0].get("_attrs", {})
        return proj

    keep_3d = image.dim() == 5 and str(z_policy).lower() == "keep"
    if keep_3d:
        T, Z_dim, C, H, W = image.shape
        img4 = image.permute(0, 2, 1, 3, 4).reshape(T, C, Z_dim * H, W)
        spatial_shape: Tuple[int, ...] = (Z_dim, H, W)
        n_pix = Z_dim * H * W
    else:
        img4 = normalize_dims(image, 1, z_policy=z_policy)
        T, C, H, W = img4.shape
        Z_dim = 1
        spatial_shape = (H, W)
        n_pix = H * W
    dt_val = float(eff_dt)
    channel_delays_s = eff_delays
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
    use_subband_excl = bool(exclude_subband_from_bg) and ((n_f - k_min) >= 8) and (k_min > 1)
    bins_pos = torch.arange(1, n_f, device=dev).view(-1, 1, 1)  # (n_f - 1, 1, 1)

    freq_mhz = torch.zeros((C, n_pix), dtype=torch.float32)
    z_score = torch.zeros((C, n_pix), dtype=torch.float32)
    amp_phys = torch.zeros((C, n_pix), dtype=torch.float32)
    phase_rad = torch.zeros((C, n_pix), dtype=torch.float32)
    floater_valid = torch.zeros((C, n_pix), dtype=torch.bool)
    harmonic_lock_buf = torch.zeros((C, n_pix), dtype=torch.bool)
    if keep_diag:
        r_pow = torch.zeros((C, n_pix), dtype=torch.float32)
        z_sub_min = torch.zeros((C, n_pix), dtype=torch.float32)
        sub_bin_diff = torch.zeros((C, n_pix), dtype=torch.float32)
        n_cycles = torch.zeros((C, n_pix), dtype=torch.float32)
        osc_to_trend = torch.zeros((C, n_pix), dtype=torch.float32)
        peak_bin_out = torch.zeros((C, n_pix), dtype=torch.int64)
    car_idx = min(max(0, int(carrier_channel)), C - 1)
    if carrier_lock_outputs:
        amp_phys_locked = torch.zeros((C, n_pix), dtype=torch.float32)
        norm_amp_locked = torch.zeros((C, n_pix), dtype=torch.float32)
        z_score_locked = torch.zeros((C, n_pix), dtype=torch.float32)
        phase_locked = torch.zeros((C, n_pix), dtype=torch.float32)
        lock_in_null_sigma = torch.zeros((C, n_pix), dtype=torch.float32)
        flat_px_locked = torch.zeros((C, n_pix), dtype=torch.bool)

    batch_starts = range(0, n_pix, bs)
    voc_task = None
    if rich_progress is not None:
        voc_task = rich_progress.add_task("[bold cyan]Vocoder batches...", total=len(batch_starts))
        batch_iter = batch_starts
    else:
        batch_iter = tqdm(
            batch_starts,
            desc="Vocoder batches",
            leave=False,
            dynamic_ncols=True,
            disable=(n_pix <= bs),
        )

    for s in batch_iter:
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

        # Main-lobe, 2nd-harmonic, and sub-band drift excluded background stats.
        # For pixels pinned on a monotonic 1/f left shoulder at k_min (mag[pk-1] > mag[pk]),
        # keep sub-band bins (< k_min) in the background so drift tails self-suppress.
        pos_mag = mag_full[1:]  # (n_f - 1, C, B)
        k_prev_chk = (pk_bin - 1).clamp(min=1, max=n_f - 1).unsqueeze(0)
        mag_prev_chk = torch.gather(mag_full, 0, k_prev_chk).squeeze(0)
        is_left_shoulder = (pk_bin <= (k_min + 1)) & (mag_prev_chk > pk_mag)
        if use_subband_excl:
            in_band_or_shoulder = (bins_pos >= k_min) | is_left_shoulder.unsqueeze(0)
        else:
            in_band_or_shoulder = torch.ones_like(bins_pos, dtype=torch.bool)

        not_main_lobe = (
            ((bins_pos - pk_bin.unsqueeze(0)).abs() > int(main_lobe_exclusion_bins))
            | (is_left_shoulder.unsqueeze(0) & (bins_pos < pk_bin.unsqueeze(0)))
        )
        bg_mask = (
            in_band_or_shoulder
            & not_main_lobe
            & ((bins_pos - 2 * pk_bin.unsqueeze(0)).abs() > 1)
        )
        # Fallback row-wise guard
        bg_cnt = bg_mask.float().sum(dim=0)
        fallback_mask = in_band_or_shoulder & not_main_lobe
        bg_mask = torch.where(bg_cnt.unsqueeze(0) >= 2.0, bg_mask, fallback_mask)
        bg_cnt = bg_mask.float().sum(dim=0)
        fallback_mask2 = bins_pos != pk_bin.unsqueeze(0)
        bg_mask = torch.where(bg_cnt.unsqueeze(0) >= 2.0, bg_mask, fallback_mask2)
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
                bm = (
                    in_band_or_shoulder
                    & ((bins_pos - pk_bin.unsqueeze(0)).abs() > int(main_lobe_exclusion_bins))
                    & ((bins_pos - 2 * pk_bin.unsqueeze(0)).abs() > 1)
                )
                bc = bm.float().sum(dim=0)
                bm = torch.where(bc.unsqueeze(0) >= 2.0, bm, bins_pos != pk_bin.unsqueeze(0))
                bc = bm.float().sum(dim=0).clamp(min=1.0)
                bmean = (pm * bm.float()).sum(dim=0) / bc
                bvar = (((pm - bmean.unsqueeze(0)) ** 2) * bm.float()).sum(dim=0) / bc.clamp(min=2.0)
                return (pk_m - bmean) / (torch.sqrt(bvar.clamp(min=0.0)) + 1e-8)

            zs_min = torch.minimum(_sub_z(mag_s1), _sub_z(mag_s2))

            # 2-subwindow phase vocoder refinement: compare phase advance (ph2 - ph1) across `hop`
            # frames against the nominal DFT bin phase advance `dphi_exp` to measure fractional-bin
            # frequency offset `delta_voc` well below the `1 / (T * dt_s)` Fourier resolution limit.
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
        h_lock_blk = (pk_bin - pk_bin[car_idx : car_idx + 1]).abs() <= int(harmonic_lock_max_bin_diff)

        freq_mhz[:, s:e] = f_out.cpu()
        z_score[:, s:e] = z_val.cpu()
        amp_phys[:, s:e] = a_phys.cpu()
        phase_rad[:, s:e] = pk_ph.cpu()
        floater_valid[:, s:e] = f_valid.cpu()
        harmonic_lock_buf[:, s:e] = h_lock_blk.cpu()
        if keep_diag:
            r_pow[:, s:e] = rp_val.cpu()
            z_sub_min[:, s:e] = zs_min.cpu()
            sub_bin_diff[:, s:e] = sub_diff.cpu()
            n_cycles[:, s:e] = ncyc.cpu()
            osc_to_trend[:, s:e] = o2t.cpu()
            peak_bin_out[:, s:e] = pk_bin.cpu()

        if carrier_lock_outputs:
            car_pk_idx = pk_bin[car_idx : car_idx + 1].expand(C, -1).unsqueeze(0)  # (1, C, B)
            lk_cpx = torch.gather(fft_full, 0, car_pk_idx).squeeze(0)
            lk_mag = lk_cpx.abs()
            phys_fac = 2.0 / (float(T) * win_mean)
            lk_amp = lk_mag * phys_fac
            lk_norm = lk_mag / (mag_full.sum(dim=0) + 1e-12)
            lk_ph = torch.angle(lk_cpx)
            # Evaluate locked-bin z-score against each channel's own background floor
            lk_z = (lk_mag - bg_mean) / (bg_std + 1e-8)
            lk_z = torch.where(flat_px, torch.zeros_like(lk_z), lk_z)
            # Carrier-centered off-carrier power mean -> pixelwise 1D lock-in noise std (sigma_1d)
            lk_not_ml = (bins_pos - car_pk_idx).abs() > int(main_lobe_exclusion_bins)
            lk_bg_m = (
                (bins_pos >= k_min if use_subband_excl else torch.ones_like(bins_pos, dtype=torch.bool))
                & lk_not_ml
                & ((bins_pos - 2 * car_pk_idx).abs() > 1)
            )
            lk_cnt = lk_bg_m.float().sum(dim=0)
            lk_bg_m = torch.where(lk_cnt.unsqueeze(0) >= 2.0, lk_bg_m, lk_not_ml)
            lk_cnt = lk_bg_m.float().sum(dim=0)
            lk_bg_m = torch.where(lk_cnt.unsqueeze(0) >= 1.0, lk_bg_m, bins_pos != car_pk_idx)
            lk_cnt = lk_bg_m.float().sum(dim=0).clamp(min=1.0)
            lk_bg_pow = ((pos_mag ** 2) * lk_bg_m.float()).sum(dim=0) / lk_cnt
            lk_sig1d = torch.sqrt((0.5 * lk_bg_pow).clamp(min=0.0)) * phys_fac
            amp_phys_locked[:, s:e] = lk_amp.cpu()
            norm_amp_locked[:, s:e] = lk_norm.cpu()
            z_score_locked[:, s:e] = lk_z.cpu()
            phase_locked[:, s:e] = lk_ph.cpu()
            lock_in_null_sigma[:, s:e] = lk_sig1d.cpu()
            flat_px_locked[:, s:e] = flat_px.cpu()

        if voc_task is not None:
            rich_progress.update(voc_task, advance=1)

    # Reshape back to (C, Z, H, W) when keep_3d else (C, H, W)
    out_shape = (C, *spatial_shape)
    freq_out = freq_mhz.reshape(out_shape)
    phase_out = phase_rad.reshape(out_shape)

    dphi = phase_out - phase_out[car_idx : car_idx + 1]
    if channel_delays_s is not None and len(channel_delays_s) >= C:
        view_shape = (C, *([1] * len(spatial_shape)))
        delays = torch.as_tensor(list(channel_delays_s[:C]), dtype=torch.float32).view(view_shape)
        rel_delay = delays - delays[car_idx : car_idx + 1]
        car_freq_hz = freq_out[car_idx : car_idx + 1] / 1000.0
        dphi = dphi - 2.0 * math.pi * car_freq_hz * rel_delay
    dphi_deg = torch.atan2(torch.sin(dphi), torch.cos(dphi)) * (180.0 / math.pi)
    harmonic_lock = harmonic_lock_buf.reshape(out_shape)

    attrs: Dict[str, Any] = {
        "dt_s": dt_val,
        "fs_hz": fs_hz,
        "df_mhz": df_mhz,
        "min_freq_mhz": float(min_freq_mhz),
        "max_freq_mhz": float(max_freq_mhz),
        "k_min": int(k_min),
        "k_max": int(k_max),
        "n_band_bins": int(k_max - k_min),
        "carrier_channel": car_idx,
        "z_policy": str(z_policy),
        "channel_delays_compensated": bool(channel_delays_s is not None and len(channel_delays_s) >= C),
        "compact": bool(not keep_diag),
        "include_diagnostics": bool(keep_diag),
    }
    if resolved_meta is not None:
        attrs["acquisition"] = resolved_meta.to_dict()
    if keep_3d:
        attrs["spatial_shape"] = [Z_dim, H, W]

    out_dict: Dict[str, Any] = {
        "freq_mhz": freq_out,
        "z_score": z_score.reshape(out_shape),
        "amp_phys": amp_phys.reshape(out_shape),
        "phase": phase_out,
        "dphi_deg": dphi_deg,
        "floater_valid": floater_valid.reshape(out_shape),
        "harmonic_lock": harmonic_lock,
        "_attrs": attrs,
    }
    if keep_diag:
        out_dict["r_pow"] = r_pow.reshape(out_shape)
        out_dict["z_sub_min"] = z_sub_min.reshape(out_shape)
        out_dict["sub_bin_diff"] = sub_bin_diff.reshape(out_shape)
        out_dict["n_cycles"] = n_cycles.reshape(out_shape)
        out_dict["osc_to_trend"] = osc_to_trend.reshape(out_shape)
        out_dict["peak_bin"] = peak_bin_out.reshape(out_shape)
    if carrier_lock_outputs:
        ph_lk = phase_locked.reshape(out_shape)
        amp_lk = amp_phys_locked.reshape(out_shape)
        sig_lk = lock_in_null_sigma.reshape(out_shape)
        flat_lk = flat_px_locked.reshape(out_shape)
        dphi_lk = ph_lk - ph_lk[car_idx : car_idx + 1]
        view_shape = (C, *([1] * len(spatial_shape)))
        non_car = torch.ones(C, dtype=torch.bool)
        non_car[car_idx] = False
        non_car_v = non_car.view(view_shape)
        car_freq_hz = freq_out[car_idx : car_idx + 1] / 1000.0

        rel_delay = torch.zeros(view_shape, dtype=torch.float32)
        if channel_delays_s is not None and len(channel_delays_s) >= C:
            delays = torch.as_tensor(list(channel_delays_s[:C]), dtype=torch.float32).view(view_shape)
            rel_delay = delays - delays[car_idx : car_idx + 1]
        if abs(float(phase_offset_sec)) > 1e-9:
            rel_delay = rel_delay + torch.where(
                non_car_v,
                torch.full_like(rel_delay, float(phase_offset_sec)),
                torch.zeros_like(rel_delay),
            )
        if bool((rel_delay.abs() > 1e-9).any()):
            dphi_lk = dphi_lk - 2.0 * math.pi * car_freq_hz * rel_delay
        if abs(float(phase_offset_rad)) > 1e-12:
            dphi_lk = torch.where(non_car_v, dphi_lk - float(phase_offset_rad), dphi_lk)
        dphi_lk = torch.where(non_car_v, dphi_lk, torch.zeros_like(dphi_lk))

        li_x = amp_lk * torch.cos(dphi_lk)
        li_y = amp_lk * torch.sin(dphi_lk)

        # Optionally apply unweighted 2D Gaussian smoothing to (X, Y) before projecting
        # pixel-level amplitude/phase/Z so incoherent shot noise cancels locally without
        # normalized-convolution dilation halos, while keeping unsmoothed (lock_in_x, lock_in_y,
        # lock_in_null_sigma) intact for carrier-weighted single-cell mask pooling.
        smooth_px = max(0.0, float(lock_in_smooth_px or 0.0))
        if smooth_px > 0.0 and li_x.dim() >= 2:
            li_x_proj, li_y_proj, sig_proj = smooth_spatial_lock_in_xy(
                li_x,
                li_y,
                sigma_px=smooth_px,
                weights=None,
                null_sigma=sig_lk,
            )
            assert sig_proj is not None
        else:
            li_x_proj, li_y_proj, sig_proj = li_x, li_y, sig_lk

        li_val = project_lock_in_phasor(li_x_proj, li_y_proj, phase_mode=pm, phase_offset_deg=phase_offset_deg)
        if pm == "dual_phase":
            li_z = li_val / (math.sqrt(2.0) * sig_proj + 1e-8)
        else:
            li_z = li_val / (sig_proj + 1e-8)
        li_z = torch.where(flat_lk, torch.zeros_like(li_z), li_z)
        li_ph = torch.atan2(li_y_proj, li_x_proj)

        out_dict["amp_phys_locked"] = amp_lk
        out_dict["norm_amp_locked"] = norm_amp_locked.reshape(out_shape)
        out_dict["z_score_locked"] = z_score_locked.reshape(out_shape)
        out_dict["phase_diff_locked"] = (dphi_lk % (2.0 * math.pi)).abs()
        out_dict["lock_in_x"] = li_x
        out_dict["lock_in_y"] = li_y
        if smooth_px > 0.0:
            out_dict["lock_in_x_smooth"] = li_x_proj
            out_dict["lock_in_y_smooth"] = li_y_proj
        out_dict["lock_in"] = li_val
        out_dict["lock_in_phase"] = li_ph
        out_dict["lock_in_null_sigma"] = sig_lk
        out_dict["lock_in_z"] = li_z
        attrs["phase_mode"] = pm
        attrs["phase_offset_sec"] = float(phase_offset_sec)
        attrs["phase_offset_rad"] = float(phase_offset_rad)
        attrs["phase_offset_deg"] = float(phase_offset_deg)
        attrs["lock_in_smooth_px"] = smooth_px
    return out_dict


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


def detect_pfs_zslew_gap(
    z_trace_um: Sequence[float] | np.ndarray,
    dt_s: float = 1.0,
    *,
    search_window_s: Optional[Tuple[float, float]] = None,
    min_step_um: float = 1.1,
    min_total_slew_um: float = 2.0,
    onset_tol_um: float = 0.75,
    settle_tol_um: float = 1.25,
    settle_step_um: float = 0.45,
    pre_pad_s: float = 10.0,
    post_pad_s: float = 8.0,
) -> Optional[Tuple[int, int]]:
    """
    Bracket an acute axial meniscus / Perfect-Focus-System (PFS) Z-drive slew from
    hardware `Z Coord [µm]` telemetry (`z_trace_um`), returning `(pre_end, post_start)`
    frame indices that exclude the entire focus transient from initial departure through
    post-addition optical settling.

    Unlike protocol-hardcoded windowing, locates the dominant axial slew anywhere in
    the recording (or inside an optional `search_window_s=(t_min_s, t_max_s)` interval)
    and returns `None` on undisturbed control recordings.
    """
    zs = np.asarray(z_trace_um, dtype=np.float64).reshape(-1)
    T = int(len(zs))
    eff_dt = max(float(dt_s), 0.05)
    if T < 16 or not np.all(np.isfinite(zs)):
        return None

    edge_guard = min(8, max(3, T // 15))
    if search_window_s is not None and len(search_window_s) == 2:
        f0 = max(edge_guard, int(round(float(search_window_s[0]) / eff_dt)))
        f1 = min(T - edge_guard, int(round(float(search_window_s[1]) / eff_dt)))
    else:
        f0, f1 = edge_guard, T - edge_guard
    if f1 <= f0 + 3:
        return None

    dz_step = np.abs(np.diff(zs, prepend=zs[0]))
    sub_dz = dz_step[f0:f1]
    pk_rel = int(np.argmax(sub_dz))
    pk_idx = f0 + pk_rel
    dz_max = float(sub_dz[pk_rel])

    # Also detect smooth multi-frame meniscus slews where single-frame |dZ| < min_step_um
    k_roll = min(max(2, int(round(12.0 / eff_dt))), max(2, (f1 - f0) // 2))
    r0 = max(0, f0 - k_roll // 2)
    r1 = min(T - k_roll, f1)
    if r1 > r0:
        roll_dz = np.abs(zs[r0 + k_roll : r1 + k_roll] - zs[r0:r1])
        roll_pk_rel = int(np.argmax(roll_dz))
        roll_max = float(roll_dz[roll_pk_rel])
        if dz_max < float(min_step_um) and roll_max >= float(min_total_slew_um):
            pk_idx = r0 + roll_pk_rel + (k_roll // 2)
    else:
        roll_max = 0.0

    if dz_max < float(min_step_um) and roll_max < float(min_total_slew_um):
        return None

    # Local pre-addition Z baseline prior to the slew window
    pre_win_frames = max(6, int(round(150.0 / eff_dt)))
    pre_guard_frames = max(3, int(round(30.0 / eff_dt)))
    b_pre_end = max(4, pk_idx - pre_guard_frames)
    b_pre_start = max(1, b_pre_end - pre_win_frames)
    z_pre_base = float(np.median(zs[b_pre_start:b_pre_end]))

    # Post-addition settled Z baseline after the acute meniscus relaxation
    post_delay_frames = max(4, int(round(45.0 / eff_dt)))
    post_win_frames = max(6, int(round(120.0 / eff_dt)))
    b_post_start = min(T - 4, pk_idx + post_delay_frames)
    b_post_end = min(T, max(b_post_start + 4, b_post_start + post_win_frames))
    z_post_base = float(np.median(zs[b_post_start:b_post_end]))

    if abs(z_post_base - z_pre_base) < float(min_total_slew_um) and dz_max < float(min_step_um):
        return None

    # First departure > onset_tol_um from pre-addition baseline leading into pk_idx
    lookback = max(4, int(round(75.0 / eff_dt)))
    scan_pre_0 = max(2, pk_idx - lookback)
    dep = np.where(np.abs(zs[scan_pre_0 : pk_idx + 1] - z_pre_base) > float(onset_tol_um))[0]
    onset_idx = (scan_pre_0 + int(dep[0])) if len(dep) > 0 else pk_idx
    pre_pad_f = max(2, int(round(float(pre_pad_s) / eff_dt)))
    pre_end = onset_idx - pre_pad_f

    # First calm settling within settle_tol_um of post baseline with small frame-to-frame |dZ|
    lookahead = max(6, int(round(150.0 / eff_dt)))
    scan_post_1 = min(T - 2, pk_idx + lookahead)
    calm = (np.abs(zs - z_post_base) <= float(settle_tol_um)) & (dz_step <= float(settle_step_um))
    # Require 2 consecutive calm frames so transient zero-crossings do not trigger early
    calm_2 = calm[:-1] & calm[1:]
    cand_post = np.where(calm_2[pk_idx:scan_post_1])[0]
    settle_idx = (pk_idx + int(cand_post[0])) if len(cand_post) > 0 else min(T - 4, pk_idx + post_delay_frames)
    post_pad_f = max(2, int(round(float(post_pad_s) / eff_dt)))
    post_start = settle_idx + post_pad_f

    pre_end = max(6, int(pre_end))
    post_start = min(T - 6, max(pre_end + 2, int(post_start)))
    if pre_end < 6 or (T - post_start) < 6 or post_start <= pre_end:
        return None
    return pre_end, post_start


def detect_perturbation_seam(
    image_or_traces: Union[torch.Tensor, np.ndarray],
    *,
    metadata: Optional[Any] = None,
    nd2_path: Optional[Union[str, Any]] = None,
    dt_s: Optional[float] = None,
    search_window_s: Optional[Tuple[float, float]] = None,
    pad_frames: Optional[int] = None,
    z_thresh: float = 4.5,
    nominal_split_s: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[Tuple[int, int]], Dict[str, Any]]:
    """
    Resolve clean `(pre_end, post_start)` perturbation seam bounds by fusing:
      1. Hardware axial PFS/meniscus `Z Coord [µm]` slew telemetry (`detect_pfs_zslew_gap`)
         from attached `AcquisitionMetadata` or an `.nd2` file path, and
      2. Global optical intensity/pipetting transient detection (`detect_perturbation_gap`).

    Returns `(gap_tuple_or_None, info_dict)` where `info_dict` records `method` and
    `dz_total_um`. When neither detector triggers (e.g. an untouched control well),
    returns `nominal_split_s` if supplied, otherwise `(None, {'method': 'none', ...})`.
    """
    from .tensor import extract_metadata

    T = int(image_or_traces.shape[0])
    resolved_meta = extract_metadata(image_or_traces, metadata, copy_obj=False)
    eff_dt = (
        float(dt_s)
        if (dt_s is not None and float(dt_s) > 0.0)
        else (float(resolved_meta.dt_s) if (resolved_meta is not None and resolved_meta.dt_s) else 1.0)
    )

    z_trace: Optional[np.ndarray] = None
    if resolved_meta is not None and isinstance(resolved_meta.stage_telemetry, dict):
        zt_meta = resolved_meta.stage_telemetry.get("z_trace_um")
        if isinstance(zt_meta, (list, tuple, np.ndarray)) and len(zt_meta) == T:
            z_trace = np.asarray(zt_meta, dtype=np.float64)

    if z_trace is None and nd2_path is not None:
        try:
            import nd2

            with nd2.ND2File(str(nd2_path)) as f:
                ev = f.events(orient="records") or []
            if ev:
                z_col = next((k for k in ev[0].keys() if "Z Coord" in k or "ZDrive" in k or k == "Z"), None)
                if z_col is not None:
                    zs_raw = [float(e[z_col]) for e in ev if z_col in e and e[z_col] == e[z_col]]
                    if len(zs_raw) >= T:
                        stride = max(1, len(zs_raw) // T)
                        z_trace = np.asarray(zs_raw[::stride][:T], dtype=np.float64)
        except Exception:
            z_trace = None

    pfs_gap: Optional[Tuple[int, int]] = None
    dz_total_um = 0.0
    if z_trace is not None and len(z_trace) == T:
        pfs_gap = detect_pfs_zslew_gap(z_trace, dt_s=eff_dt, search_window_s=search_window_s)
        if pfs_gap is not None:
            dz_total_um = float(
                abs(np.median(z_trace[pfs_gap[1] : min(T, pfs_gap[1] + 30)]) - np.median(z_trace[max(0, pfs_gap[0] - 30) : pfs_gap[0]]))
            )
        else:
            dz_total_um = float(np.max(z_trace) - np.min(z_trace))

    eff_pad = int(pad_frames) if pad_frames is not None else max(2, int(round(10.0 / max(eff_dt, 0.2))))
    if search_window_s is not None and len(search_window_s) == 2:
        w0 = max(0, int(round(float(search_window_s[0]) / eff_dt)))
        w1 = min(T, int(round(float(search_window_s[1]) / eff_dt)))
        sub_gap = (
            detect_perturbation_gap(image_or_traces[w0:w1], pad_frames=eff_pad, z_thresh=z_thresh)
            if (w1 - w0) >= 16
            else None
        )
        int_gap = (w0 + sub_gap[0], w0 + sub_gap[1]) if sub_gap is not None else None
    else:
        int_gap = detect_perturbation_gap(image_or_traces, pad_frames=eff_pad, z_thresh=z_thresh)

    if int_gap is not None and (int_gap[0] < 6 or (T - int_gap[1]) < 6 or int_gap[1] <= int_gap[0]):
        int_gap = None

    if pfs_gap is not None and int_gap is not None:
        pre_end = min(pfs_gap[0], int_gap[0])
        post_start = max(pfs_gap[1], int_gap[1])
        return (pre_end, post_start), {"method": "pfs_zslew+intensity_gap", "dz_total_um": round(dz_total_um, 3)}
    if pfs_gap is not None:
        return pfs_gap, {"method": "pfs_zslew_bracket", "dz_total_um": round(dz_total_um, 3)}
    if int_gap is not None:
        return int_gap, {"method": "intensity_gap", "dz_total_um": round(dz_total_um, 3)}

    if nominal_split_s is not None and len(nominal_split_s) == 2:
        n0 = max(6, min(T - 8, int(round(float(nominal_split_s[0]) / eff_dt))))
        n1 = max(n0 + 2, min(T - 6, int(round(float(nominal_split_s[1]) / eff_dt))))
        if n1 > n0 and (T - n1) >= 6:
            return (n0, n1), {"method": "nominal_window", "dz_total_um": round(dz_total_um, 3)}

    return None, {"method": "none", "dz_total_um": round(dz_total_um, 3)}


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
    """Compatibility wrapper forwarding to `cellstream.workflows.coupling.compute_piecewise_coupled_cwt`."""
    from .workflows.coupling import compute_piecewise_coupled_cwt as _impl

    return _impl(
        cell_traces=cell_traces,
        dt_s=dt_s,
        segments=segments,
        carrier_channel=carrier_channel,
        signal_channels=signal_channels,
        channel_delays_s=channel_delays_s,
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        num_scales=num_scales,
        morlet_w=morlet_w,
        device=device,
    )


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
    """Compatibility wrapper forwarding to `cellstream.workflows.coupling.quantify_net_coupling_and_responders`."""
    from .workflows.coupling import quantify_net_coupling_and_responders as _impl

    return _impl(
        cwt_out=cwt_out,
        pre_slice=pre_slice,
        post_slice=post_slice,
        dt_s=dt_s,
        is_control_cell=is_control_cell,
        carrier_min_amp=carrier_min_amp,
        fp_alpha=fp_alpha,
        min_run_frames=min_run_frames,
    )


def _analytic_bandpass_and_noise(
    series_t_n: torch.Tensor,
    dt_s: float,
    min_freq_mhz: float,
    max_freq_mhz: float,
    detrend_degree: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute reflect-padded analytic bandpass complex tensor `(T, N)`, real bandpass `(T, N)`,
    and per-trace expected in-band noise RMS `(N,)`.
    """
    T, N = series_t_n.shape
    det = orthonormal_poly_detrend(series_t_n.float(), degree=detrend_degree)
    osc_std = det.std(dim=0, unbiased=False)
    blk_scale = series_t_n.abs().mean(dim=0).clamp(min=1e-3)
    flat_mask = osc_std < (1e-5 * blk_scale)

    pad = min(T - 1, max(4, T // 4)) if T > 1 else 0
    T_pad = T + 2 * pad
    det_pad = F.pad(det.T.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1) if pad > 0 else det.T  # (N, T_pad)

    fft_full = torch.fft.fft(det_pad, dim=-1)  # (N, T_pad)
    freqs_mhz = torch.fft.fftfreq(T_pad, d=float(dt_s), device=det.device) * 1000.0

    band_pos = (freqs_mhz >= float(min_freq_mhz)) & (freqs_mhz <= float(max_freq_mhz))
    if not bool(band_pos.any()):
        f_mid = 0.5 * (float(min_freq_mhz) + float(max_freq_mhz))
        pos_mask = freqs_mhz > 0
        if bool(pos_mask.any()):
            nearest = int(torch.argmin(torch.where(pos_mask, (freqs_mhz - f_mid).abs(), torch.tensor(1e9, device=det.device))).item())
            band_pos[nearest] = True

    n_band = max(1, int(band_pos.sum().item()))
    # Analytic bandpass: double positive-frequency band bins
    mask_analytic = torch.where(band_pos, torch.tensor(2.0, device=det.device), torch.tensor(0.0, device=det.device))
    u_pad = torch.fft.ifft(fft_full * mask_analytic.unsqueeze(0), dim=-1)  # (N, T_pad)
    u = u_pad[:, pad : pad + T].T  # (T, N) complex

    # Estimate in-band noise RMS from out-of-band PSD floor (high frequencies > max_freq_mhz or non-band pos freqs)
    nyq_mhz = 500.0 / float(dt_s)
    oob_pos = (freqs_mhz > float(max_freq_mhz)) & (freqs_mhz <= 0.92 * nyq_mhz)
    if int(oob_pos.sum().item()) < 3:
        oob_pos = (freqs_mhz > 0.0) & (~band_pos)

    if int(oob_pos.sum().item()) >= 2:
        # Power spectrum normalization matching Parseval variance per complex bin in analytic signal
        pow_oob = (fft_full[:, oob_pos].abs() ** 2) * (2.0 / float(T_pad * T_pad))
        med_bin_pow = pow_oob.median(dim=-1).values
        # Convert single-bin analytic white-noise floor across `n_band` bins -> expected P_rr noise power
        expected_noise_pow = (med_bin_pow * float(n_band) * 2.0).clamp(min=1e-12)
        sigma_band = torch.sqrt(expected_noise_pow)
    else:
        sigma_band = (osc_std * math.sqrt(float(n_band) / max(1.0, float(T_pad)))).clamp(min=1e-6)

    sigma_band = torch.where(flat_mask, torch.full_like(sigma_band, 1e6), sigma_band.clamp(min=1e-6))
    return u, u.real, sigma_band


def _smooth_time_avg(x: torch.Tensor, win_frames: int) -> torch.Tensor:
    """Centered reflect-padded moving average along `dim=0` for `(T, N)` float tensor."""
    T, N = x.shape
    w = max(1, int(win_frames))
    if w <= 1 or T < 3:
        return x
    w = min(w, T if T % 2 == 1 else max(3, T - 1))
    pad = w // 2
    inp = x.T.unsqueeze(1)  # (N, 1, T)
    if pad > 0:
        inp = F.pad(inp, (pad, pad), mode="reflect")
    sm = F.avg_pool1d(inp, kernel_size=w, stride=1)
    return sm[:, 0, :T].T


def compute_wave_enhanced_channels_3d(
    vol: Union[torch.Tensor, np.ndarray],
    dt_s: float = 1.0,
    carrier_channel: int = 1,
    responder_channel: int = 0,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 48.0,
    window_cycles: float = 4.0,
    align_lag: bool = True,
    chunk_voxels: int = 32768,
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute lag-corrected bandpass wave restoration and instantaneous sliding-window
    in-phase coupling (`responder_z * cos+`) on a 4D `(T, C, Y, X)` or 5D `(T, Z, C, Y, X)` volume.

    Returns a dict containing `bandpass_wave`, `in_phase_corr`, `responder_z`,
    `in_phase_score`, and a ready-to-export 4-channel `hyperstack_4ch` tensor:
    `[responder_aligned, carrier_aligned, 1000 + 12 * bandpass_wave, 100 * in_phase_score]`.
    """
    t_vol = torch.as_tensor(np.asarray(vol) if not isinstance(vol, torch.Tensor) else vol).float()
    if t_vol.dim() not in (4, 5):
        raise ValueError(f"Expected 4D (T, C, Y, X) or 5D (T, Z, C, Y, X) tensor, got {tuple(t_vol.shape)}")

    if align_lag and channel_delays_s is not None:
        t_aligned = shift_channel_lag_fourier(
            t_vol,
            dt_s=dt_s,
            channel_delays_s=channel_delays_s,
            align_to_channel=responder_channel,
        )
    else:
        t_aligned = t_vol

    is_5d = t_aligned.dim() == 5
    if is_5d:
        T, Z, C, H, W = t_aligned.shape
        spatial_shape: Tuple[int, ...] = (Z, H, W)
        resp_full = t_aligned[:, :, min(int(responder_channel), C - 1), :, :]
        car_full = t_aligned[:, :, min(int(carrier_channel), C - 1), :, :]
    else:
        T, C, H, W = t_aligned.shape
        spatial_shape = (H, W)
        resp_full = t_aligned[:, min(int(responder_channel), C - 1), :, :]
        car_full = t_aligned[:, min(int(carrier_channel), C - 1), :, :]

    dev = torch.device(device) if device is not None else t_aligned.device
    n_vox = int(np.prod(spatial_shape))
    resp_flat = resp_full.reshape(T, n_vox)
    car_flat = car_full.reshape(T, n_vox)

    f_mid_hz = max(0.5 * (float(min_freq_mhz) + float(max_freq_mhz)) / 1000.0, 1e-6)
    win_frames = max(5, int(round(float(window_cycles) / (f_mid_hz * float(dt_s)))) | 1)

    bp_out = torch.empty((T, n_vox), dtype=torch.float32)
    corr_out = torch.empty((T, n_vox), dtype=torch.float32)
    z_out = torch.empty((T, n_vox), dtype=torch.float32)
    score_out = torch.empty((T, n_vox), dtype=torch.float32)

    step = max(256, int(chunk_voxels))
    for s in range(0, n_vox, step):
        e = min(s + step, n_vox)
        r_blk = resp_flat[:, s:e].to(dev)
        c_blk = car_flat[:, s:e].to(dev)

        u_r, bp_r, sig_r = _analytic_bandpass_and_noise(r_blk, dt_s=dt_s, min_freq_mhz=min_freq_mhz, max_freq_mhz=max_freq_mhz)
        u_c, _, _ = _analytic_bandpass_and_noise(c_blk, dt_s=dt_s, min_freq_mhz=min_freq_mhz, max_freq_mhz=max_freq_mhz)

        p_rr = _smooth_time_avg((u_r.real**2 + u_r.imag**2), win_frames)
        p_cc = _smooth_time_avg((u_c.real**2 + u_c.imag**2), win_frames)
        c_cr = _smooth_time_avg((u_r.real * u_c.real + u_r.imag * u_c.imag), win_frames)

        r_pos = (c_cr / torch.sqrt((p_cc * p_rr).clamp(min=1e-12))).clamp(min=0.0, max=1.0)
        resp_z = torch.sqrt(p_rr) / sig_r.unsqueeze(0)
        sc = resp_z * r_pos

        bp_out[:, s:e] = bp_r.cpu()
        corr_out[:, s:e] = r_pos.cpu()
        z_out[:, s:e] = resp_z.cpu()
        score_out[:, s:e] = sc.cpu()

    bp_vol = bp_out.reshape(T, *spatial_shape)
    corr_vol = corr_out.reshape(T, *spatial_shape)
    z_vol = z_out.reshape(T, *spatial_shape)
    score_vol = score_out.reshape(T, *spatial_shape)

    ch3_bp = (1000.0 + 12.0 * bp_vol).clamp(min=0.0, max=65535.0)
    ch4_sc = (100.0 * score_vol).clamp(min=0.0, max=65535.0)
    c_dim = 2 if is_5d else 1
    hyperstack_4ch = torch.stack(
        [resp_full.cpu(), car_full.cpu(), ch3_bp, ch4_sc],
        dim=c_dim,
    )

    return {
        "bandpass_wave": bp_vol,
        "in_phase_corr": corr_vol,
        "responder_z": z_vol,
        "in_phase_score": score_vol,
        "hyperstack_4ch": hyperstack_4ch,
    }


def verify_coupled_bursts_with_null(
    cell_ids: Sequence[int],
    traces: Union[np.ndarray, torch.Tensor],
    dt_s: float = 1.0,
    carrier_channel: int = 0,
    responder_channel: int = 1,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 48.0,
    window_cycles: float = 4.0,
    min_burst_cycles: float = 4.0,
    fdr_alpha: float = 0.05,
    min_z_floor: float = 3.5,
    min_r_floor: float = 0.35,
    n_null_shifts: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Detect statistically significant in-phase coupled bursts in responder traces
    against a carrier oscillation channel, calibrated against anti-phase channel
    projections and synthetic band-limited Gaussian noise surrogates for empirical
    false-discovery-rate (`fdr_alpha`) control.
    """
    tr = torch.as_tensor(np.asarray(traces) if not isinstance(traces, torch.Tensor) else traces).float()
    if tr.dim() != 3:
        raise ValueError(f"Expected traces shape (N, C, T), got {tuple(tr.shape)}")

    N, C, T = tr.shape
    cids = [int(c) for c in cell_ids]
    if N == 0 or T < 8:
        empty_ev = pd.DataFrame(
            columns=["cell_id", "freq_mhz", "start_s", "peak_s", "end_s", "duration_cycles", "peak_z", "mean_r_pos", "peak_score"]
        )
        empty_sm = pd.DataFrame(columns=["cell_id", "n_bursts", "max_z", "mean_r_pos", "peak_score", "carrier_freq_mhz", "bursting"])
        return empty_ev, empty_sm, {"score_thresh": float(min_z_floor * min_r_floor), "empirical_fdr": 0.0, "n_null_false_bursts": 0}

    car_idx = min(max(0, int(carrier_channel)), C - 1)
    resp_idx = min(max(0, int(responder_channel)), C - 1)
    tr_aligned = shift_channel_lag_fourier(
        tr,
        dt_s=dt_s,
        channel_delays_s=channel_delays_s,
        align_to_channel=resp_idx,
    )

    resp_tn = tr_aligned[:, resp_idx, :].T  # (T, N)
    car_tn = tr_aligned[:, car_idx, :].T    # (T, N)

    u_r, _, sig_r = _analytic_bandpass_and_noise(resp_tn, dt_s=dt_s, min_freq_mhz=min_freq_mhz, max_freq_mhz=max_freq_mhz)
    u_c, _, _ = _analytic_bandpass_and_noise(car_tn, dt_s=dt_s, min_freq_mhz=min_freq_mhz, max_freq_mhz=max_freq_mhz)

    # Estimate per-cell carrier dominant frequency in mHz
    car_det = orthonormal_poly_detrend(car_tn, degree=1)
    car_fft = torch.fft.rfft(car_det, dim=0).abs()
    r_freqs_mhz = torch.fft.rfftfreq(T, d=float(dt_s), device=car_tn.device) * 1000.0
    in_band = (r_freqs_mhz >= float(min_freq_mhz)) & (r_freqs_mhz <= float(max_freq_mhz))
    if not bool(in_band.any()):
        in_band = r_freqs_mhz > 0
    band_idx = torch.where(in_band)[0]
    rel_k = torch.argmax(car_fft[band_idx], dim=0)
    f_car_mhz = r_freqs_mhz[band_idx[rel_k]].detach().cpu().numpy()

    f_mid_hz = max(0.5 * (float(min_freq_mhz) + float(max_freq_mhz)) / 1000.0, 1e-6)
    win_frames = max(5, int(round(float(window_cycles) / (f_mid_hz * float(dt_s)))) | 1)

    p_cc = _smooth_time_avg((u_c.real**2 + u_c.imag**2), win_frames)
    p_rr = _smooth_time_avg((u_r.real**2 + u_r.imag**2), win_frames)
    c_cr = _smooth_time_avg((u_r.real * u_c.real + u_r.imag * u_c.imag), win_frames)

    r_pos = (c_cr / torch.sqrt((p_cc * p_rr).clamp(min=1e-12))).clamp(min=0.0, max=1.0)
    r_neg = (-c_cr / torch.sqrt((p_cc * p_rr).clamp(min=1e-12))).clamp(min=0.0, max=1.0)
    resp_z = torch.sqrt(p_rr) / sig_r.unsqueeze(0)
    score = resp_z * r_pos  # (T, N)
    score_anti = resp_z * r_neg

    # Calibrated empirical null: anti-phase channel projection + synthetic in-band noise surrogates
    n_draws = max(2, int(n_null_shifts))
    gen = torch.Generator(device=resp_tn.device)
    gen.manual_seed(0)
    null_scores: List[np.ndarray] = [score_anti.detach().cpu().numpy()]

    for _ in range(n_draws):
        w_noise = torch.randn((T, N), generator=gen, dtype=torch.float32, device=resp_tn.device)
        u_n, _, _ = _analytic_bandpass_and_noise(w_noise, dt_s=dt_s, min_freq_mhz=min_freq_mhz, max_freq_mhz=max_freq_mhz)
        # Normalize noise surrogate amplitude to match each cell's measured background RMS (sig_r)
        cur_rms = torch.sqrt((u_n.real**2 + u_n.imag**2).mean(dim=0, keepdim=True)).clamp(min=1e-6)
        u_n = u_n * (sig_r.unsqueeze(0) / cur_rms)
        p_nn = _smooth_time_avg((u_n.real**2 + u_n.imag**2), win_frames)
        c_cn = _smooth_time_avg((u_n.real * u_c.real + u_n.imag * u_c.imag), win_frames)
        r_cn = (c_cn / torch.sqrt((p_cc * p_nn).clamp(min=1e-12))).clamp(min=0.0, max=1.0)
        z_n = torch.sqrt(p_nn) / sig_r.unsqueeze(0)
        null_scores.append((z_n * r_cn).detach().cpu().numpy())

    null_peaks = np.concatenate([sc_s.max(axis=0) for sc_s in null_scores], axis=0)
    q_thresh = float(np.quantile(null_peaks, max(0.5, 1.0 - float(fdr_alpha)))) if len(null_peaks) > 0 else 0.0
    floor_thresh = float(min_z_floor) * float(min_r_floor)
    score_thresh = max(floor_thresh, q_thresh)

    sc_np = score.detach().cpu().numpy()
    rz_np = resp_z.detach().cpu().numpy()
    rp_np = r_pos.detach().cpu().numpy()

    def _extract_runs(mask_1d: np.ndarray, min_run: int) -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        in_run = False
        s0 = 0
        for t_i, val in enumerate(mask_1d):
            if val and not in_run:
                in_run = True
                s0 = t_i
            elif not val and in_run:
                in_run = False
                if t_i - s0 >= min_run:
                    runs.append((s0, t_i))
        if in_run and (len(mask_1d) - s0) >= min_run:
            runs.append((s0, len(mask_1d)))
        return runs

    events: List[Dict[str, Any]] = []
    cell_rows: List[Dict[str, Any]] = []
    for n in range(N):
        cid = cids[n]
        f_n = float(f_car_mhz[n]) if np.isfinite(f_car_mhz[n]) and f_car_mhz[n] > 0 else float(0.5 * (min_freq_mhz + max_freq_mhz))
        period_s = 1000.0 / f_n
        period_frames = max(2.0, period_s / float(dt_s))
        min_run = max(3, int(round(0.6 * float(min_burst_cycles) * period_frames)))

        hit = (sc_np[:, n] >= score_thresh) & (rz_np[:, n] >= float(min_z_floor)) & (rp_np[:, n] >= float(min_r_floor))
        runs = _extract_runs(hit, min_run=min_run)
        for s0, s1 in runs:
            pk_rel = int(np.argmax(sc_np[s0:s1, n]))
            pk_idx = s0 + pk_rel
            dur_s = float(s1 - s0) * float(dt_s)
            events.append(
                {
                    "cell_id": cid,
                    "freq_mhz": f_n,
                    "start_s": float(s0) * float(dt_s),
                    "peak_s": float(pk_idx) * float(dt_s),
                    "end_s": float(s1 - 1) * float(dt_s),
                    "duration_cycles": dur_s / max(period_s, 1e-6),
                    "peak_z": float(np.max(rz_np[s0:s1, n])),
                    "mean_r_pos": float(np.mean(rp_np[s0:s1, n])),
                    "peak_score": float(np.max(sc_np[s0:s1, n])),
                }
            )

        cell_rows.append(
            {
                "cell_id": cid,
                "n_bursts": int(len(runs)),
                "max_z": float(np.max(rz_np[:, n])),
                "mean_r_pos": float(np.mean(rp_np[:, n])),
                "peak_score": float(np.max(sc_np[:, n])),
                "carrier_freq_mhz": f_n,
                "bursting": bool(len(runs) > 0),
            }
        )

    n_null_false = 0
    for sc_s in null_scores:
        for n in range(N):
            f_n = float(f_car_mhz[n]) if np.isfinite(f_car_mhz[n]) and f_car_mhz[n] > 0 else float(0.5 * (min_freq_mhz + max_freq_mhz))
            min_run = max(3, int(round(0.6 * float(min_burst_cycles) * max(2.0, (1000.0 / f_n) / float(dt_s)))))
            n_null_false += len(_extract_runs(sc_s[:, n] >= score_thresh, min_run=min_run))

    n_real = len(events)
    emp_fdr = min(1.0, (float(n_null_false) / max(1, len(null_scores))) / float(n_real)) if n_real > 0 else 0.0

    events_df = pd.DataFrame(events) if events else pd.DataFrame(
        columns=["cell_id", "freq_mhz", "start_s", "peak_s", "end_s", "duration_cycles", "peak_z", "mean_r_pos", "peak_score"]
    )
    summary_df = pd.DataFrame(cell_rows)
    meta = {
        "score_thresh": score_thresh,
        "null_q_thresh": q_thresh,
        "n_null_shifts": int(len(null_scores)),
        "n_null_false_bursts": int(n_null_false),
        "n_real_bursts": int(n_real),
        "empirical_fdr": float(emp_fdr),
    }
    return events_df, summary_df, meta


def project_lock_in_phasor(
    lock_in_x: Union[torch.Tensor, np.ndarray],
    lock_in_y: Union[torch.Tensor, np.ndarray],
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Project Cartesian lock-in phasors `(X, Y)` onto a scalar coupling amplitude.

    Modes: `"dual_phase"` (`hypot(X, Y)`), `"in_phase"` (`+X`), `"anti_phase"` (`-X`),
    or `"custom_angle"` (`X * cos(theta) + Y * sin(theta)` at `phase_offset_deg`).
    """
    pm = str(phase_mode).strip().lower()
    if pm == "seat_angle":
        pm = "custom_angle"
    if pm not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. "
            "Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )

    is_tensor = isinstance(lock_in_x, torch.Tensor) or isinstance(lock_in_y, torch.Tensor)
    if is_tensor:
        lx = lock_in_x.float() if isinstance(lock_in_x, torch.Tensor) else torch.as_tensor(lock_in_x, dtype=torch.float32)
        ly = lock_in_y.float() if isinstance(lock_in_y, torch.Tensor) else torch.as_tensor(lock_in_y, dtype=torch.float32, device=lx.device)
        if pm == "dual_phase":
            return torch.hypot(lx, ly)
        if pm == "in_phase":
            return lx
        if pm == "anti_phase":
            return -lx
        th = math.radians(float(phase_offset_deg))
        return lx * math.cos(th) + ly * math.sin(th)

    lx_np = np.asarray(lock_in_x, dtype=np.float32)
    ly_np = np.asarray(lock_in_y, dtype=np.float32)
    if pm == "dual_phase":
        return np.hypot(lx_np, ly_np)
    if pm == "in_phase":
        return lx_np
    if pm == "anti_phase":
        return -lx_np
    th = math.radians(float(phase_offset_deg))
    return lx_np * math.cos(th) + ly_np * math.sin(th)


def smooth_spatial_lock_in_xy(
    lock_in_x: torch.Tensor,
    lock_in_y: torch.Tensor,
    sigma_px: float = 0.0,
    weights: Optional[torch.Tensor] = None,
    null_sigma: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Spatially smooth signed Cartesian lock-in maps `(X, Y)` over the trailing `(H, W)`
    axes using separable 2D Gaussian convolution (with optional normalized weighting).

    Averaging signed `(X, Y)` components locally before taking `hypot(X, Y)` cancels
    incoherent pixel-level shot noise while avoiding Rayleigh floor inflation. Leave
    `weights=None` for unmasked 2D images (avoids normalized-convolution dilation and
    Voronoi seam artifacts around bright puncta); supply `weights` only when smoothing
    within an explicit support mask. When `null_sigma` is supplied, its standard
    deviation is propagated analytically using the squared Gaussian kernel weights so
    downstream `lock_in_z` remains calibrated to unit variance under pure noise.
    """
    sig = float(sigma_px or 0.0)
    if sig <= 0.0 or lock_in_x.dim() < 2:
        return lock_in_x, lock_in_y, null_sigma

    lx = lock_in_x.float()
    ly = lock_in_y.float().to(device=lx.device)
    orig_shape = lx.shape
    H, W = int(orig_shape[-2]), int(orig_shape[-1])
    if H < 2 or W < 2:
        return lx, ly, null_sigma

    dev = lx.device
    rad = max(1, int(math.ceil(3.0 * sig)))
    # Clamp kernel radius so reflection padding never exceeds dimension - 1
    rad_h = min(rad, H - 1)
    rad_w = min(rad, W - 1)

    coords_h = torch.arange(-rad_h, rad_h + 1, dtype=torch.float32, device=dev)
    kh = torch.exp(-0.5 * (coords_h / sig) ** 2)
    kh = kh / kh.sum().clamp(min=1e-12)
    kh2 = kh.square()

    coords_w = torch.arange(-rad_w, rad_w + 1, dtype=torch.float32, device=dev)
    kw = torch.exp(-0.5 * (coords_w / sig) ** 2)
    kw = kw / kw.sum().clamp(min=1e-12)
    kw2 = kw.square()

    kh_t = kh.view(1, 1, -1, 1)
    kw_t = kw.view(1, 1, 1, -1)
    kh2_t = kh2.view(1, 1, -1, 1)
    kw2_t = kw2.view(1, 1, 1, -1)

    def _conv_sep(t_4d: torch.Tensor, k_y: torch.Tensor, k_x: torch.Tensor) -> torch.Tensor:
        p = F.pad(t_4d, (rad_w, rad_w, rad_h, rad_h), mode="reflect")
        p = F.conv2d(p, k_y)
        p = F.conv2d(p, k_x)
        return p

    lx_4d = lx.reshape(-1, 1, H, W)
    ly_4d = ly.reshape(-1, 1, H, W)

    if weights is not None:
        w_t = torch.broadcast_to(weights.float().to(device=dev), orig_shape).clamp(min=0.0)
        w_4d = w_t.reshape(-1, 1, H, W)
        w_sum = _conv_sep(w_4d, kh_t, kw_t)
        valid_w = w_sum > 1e-12
        lx_u = _conv_sep(lx_4d, kh_t, kw_t)
        ly_u = _conv_sep(ly_4d, kh_t, kw_t)
        lx_w = _conv_sep(w_4d * lx_4d, kh_t, kw_t) / w_sum.clamp(min=1e-12)
        ly_w = _conv_sep(w_4d * ly_4d, kh_t, kw_t) / w_sum.clamp(min=1e-12)
        lx_out = torch.where(valid_w, lx_w, lx_u).reshape(orig_shape)
        ly_out = torch.where(valid_w, ly_w, ly_u).reshape(orig_shape)

        sig_out: Optional[torch.Tensor] = None
        if null_sigma is not None:
            s_4d = null_sigma.float().to(device=dev).reshape(-1, 1, H, W)
            var_u = _conv_sep(s_4d.square(), kh2_t, kw2_t)
            var_w = _conv_sep((w_4d * s_4d).square(), kh2_t, kw2_t) / w_sum.clamp(min=1e-12).square()
            sig_out = torch.sqrt(torch.where(valid_w, var_w, var_u).clamp(min=0.0)).reshape(orig_shape)
        return lx_out, ly_out, sig_out

    lx_out = _conv_sep(lx_4d, kh_t, kw_t).reshape(orig_shape)
    ly_out = _conv_sep(ly_4d, kh_t, kw_t).reshape(orig_shape)
    sig_out = None
    if null_sigma is not None:
        s_4d = null_sigma.float().to(device=dev).reshape(-1, 1, H, W)
        sig_out = torch.sqrt(_conv_sep(s_4d.square(), kh2_t, kw2_t).clamp(min=0.0)).reshape(orig_shape)
    return lx_out, ly_out, sig_out


def unmix_dual_phase(
    lock_in_x: Union[torch.Tensor, np.ndarray],
    lock_in_y: Union[torch.Tensor, np.ndarray],
    theta_1_deg: Union[float, torch.Tensor, np.ndarray] = 0.0,
    theta_2_deg: Union[float, torch.Tensor, np.ndarray] = -34.0,
    min_sep_deg: float = 10.0,
) -> Dict[str, Any]:
    """
    Closed-form oblique `2 x 2` phase-division unmixing of two non-competing
    wave-coupled payloads sharing a single fluorophore readout channel.
    """
    is_tensor = isinstance(lock_in_x, torch.Tensor) or isinstance(lock_in_y, torch.Tensor)
    min_det = math.sin(math.radians(max(0.5, float(min_sep_deg))))

    if is_tensor:
        lx = lock_in_x.float() if isinstance(lock_in_x, torch.Tensor) else torch.as_tensor(lock_in_x, dtype=torch.float32)
        ly = lock_in_y.float() if isinstance(lock_in_y, torch.Tensor) else torch.as_tensor(lock_in_y, dtype=torch.float32, device=lx.device)
        t1_deg = torch.as_tensor(theta_1_deg, dtype=torch.float32, device=lx.device)
        t2_deg = torch.as_tensor(theta_2_deg, dtype=torch.float32, device=lx.device)
        deg2rad = math.pi / 180.0
        t1 = t1_deg * deg2rad
        t2 = t2_deg * deg2rad

        # Invert the 2x2 oblique phase-projection matrix [[cos(t1), cos(t2)], [sin(t1), sin(t2)]]
        # whose determinant sin(t2 - t1) sets the variance inflation factor (VIF = 1 / |sin(t2 - t1)|).
        det = torch.sin(t2 - t1)
        valid = torch.isfinite(det) & (det.abs() >= min_det)
        safe_det = torch.where(valid, det, torch.ones_like(det))

        s1 = (torch.sin(t2) * lx - torch.cos(t2) * ly) / safe_det
        s2 = (-torch.sin(t1) * lx + torch.cos(t1) * ly) / safe_det
        vif = 1.0 / safe_det.abs()

        nan_t = torch.full_like(s1, float("nan"))
        valid_b = valid.expand_as(s1) if valid.shape != s1.shape else valid
        s1 = torch.where(valid_b, s1, nan_t)
        s2 = torch.where(valid_b, s2, nan_t)
        vif_out = torch.where(valid, vif, torch.full_like(vif, float("nan")))

        return {
            "seat_1": s1,
            "seat_2": s2,
            "vif": vif_out,
            "theta_1_deg": t1_deg,
            "theta_2_deg": t2_deg,
            "valid": valid_b,
        }

    lx_np = np.asarray(lock_in_x, dtype=np.float32)
    ly_np = np.asarray(lock_in_y, dtype=np.float32)
    t1_deg_np = np.asarray(theta_1_deg, dtype=np.float32)
    t2_deg_np = np.asarray(theta_2_deg, dtype=np.float32)
    t1_np = np.deg2rad(t1_deg_np)
    t2_np = np.deg2rad(t2_deg_np)

    det_np = np.sin(t2_np - t1_np)
    valid_np = np.isfinite(det_np) & (np.abs(det_np) >= min_det)
    safe_det_np = np.where(valid_np, det_np, 1.0)

    s1_np = (np.sin(t2_np) * lx_np - np.cos(t2_np) * ly_np) / safe_det_np
    s2_np = (-np.sin(t1_np) * lx_np + np.cos(t1_np) * ly_np) / safe_det_np
    vif_np = np.where(valid_np, 1.0 / np.abs(safe_det_np), np.nan)

    valid_b_np = np.broadcast_to(valid_np, s1_np.shape)
    s1_np = np.where(valid_b_np, s1_np, np.nan).astype(np.float32, copy=False)
    s2_np = np.where(valid_b_np, s2_np, np.nan).astype(np.float32, copy=False)

    return {
        "seat_1": s1_np,
        "seat_2": s2_np,
        "vif": vif_np.astype(np.float32, copy=False) if np.ndim(vif_np) > 0 else float(vif_np),
        "theta_1_deg": t1_deg_np,
        "theta_2_deg": t2_deg_np,
        "valid": valid_b_np,
    }


def extract_cell_inspector_trace_bank(
    movie: Union[torch.Tensor, np.ndarray],
    masks: Union[torch.Tensor, np.ndarray],
    *,
    carrier_channel: int = 0,
    dt_s: Optional[float] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    z_score_map: Optional[Union[torch.Tensor, np.ndarray]] = None,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
    split_at: Optional[Union[str, int, Sequence[int]]] = None,
    detrend: str = "linear",
    detrend_window_s: Optional[Union[float, str]] = None,
    savgol_polyorder: int = 2,
    align_mode: str = "hilbert",
    phase_ref_slice: Optional[Tuple[int, int]] = None,
    return_delay_map: bool = False,
    device: Optional[str] = None,
    batch_pixels: int = 32768,
) -> Dict[str, Any]:
    """
    Vectorized extraction of all 4 single-cell Pixel Inspector trace views for every
    segmented cell in a single low-memory pass over the movie:

      - `peak_px`:       `(N, T, C)` raw trace of each cell's highest-carrier-SNR (or centroid) pixel.
      - `phase_aligned`: `(N, T, C)` carrier-phase-aligned trace across each cell/compartment:
                         * `align_mode="hilbert"` (default): continuous Hilbert phase rotation with
                           exact zero-sum common-mode rejection (`coherence_r <= 0.85`).
                         * `align_mode="time_shift"`: fractional-frame time-shift alignment
                           `x_p(t + tau_p)` strictly by each pixel's carrier arrival delay `tau_p(y, x)`
                           relative to the cell's `peak_yx` pixel (preserving anharmonic wave shape
                           and physical ADU peak-to-trough amplitude).
      - `pole_ab`:       `(N, T, C)` carrier-defined bipolar `(Pole A - Pole B) / 2` trace.
      - `cell_mean`:     `(N, T, C)` unweighted spatial mean across mask pixels.
      - `cell_ids`:      `(N,)` int32 sorted positive mask IDs.
      - `peak_yx`:       `(N, 2)` int32 `(row_y, col_x)` coordinates of each cell's peak pixel.

    Supports seam-safe piecewise evaluation (`segments` / `split_at`) and quadratic
    Savitzky-Golay slow-bleach detrending (`detrend="savgol"`) so acute stimulus or
    PFS meniscus seams never bleed across `PRE` / `POST` epochs. When `return_delay_map=True`,
    also returns `"arrival_delay_s_map"` `(H, W)` (seconds) and `"carrier_freq_hz"` `(N,)`.
    """
    from scipy.signal import hilbert

    from .cwt.utils import _resolve_temporal_segments
    from .tensor import extract_metadata

    resolved_meta = extract_metadata(movie, copy_obj=False)
    if (dt_s is None or float(dt_s) <= 0.0) and resolved_meta is not None and resolved_meta.dt_s:
        dt_s = float(resolved_meta.dt_s)

    if isinstance(movie, torch.Tensor):
        mov_t = movie.detach()
    else:
        mov_t = torch.from_numpy(np.asarray(movie))

    if mov_t.dim() == 5:
        mov_t = mov_t.max(dim=1).values
    elif mov_t.dim() == 3:
        mov_t = mov_t.unsqueeze(1)
    if mov_t.dim() != 4:
        raise ValueError(f"Expected 3D/4D/5D movie tensor, got shape {tuple(mov_t.shape)}")

    T, C, H, W = (int(x) for x in mov_t.shape)
    if T < 4 or C < 1:
        return {}

    al_mode = str(align_mode).strip().lower()
    if al_mode not in ("hilbert", "time_shift"):
        raise ValueError(f"Unsupported align_mode='{align_mode}'. Expected 'hilbert' or 'time_shift'.")
    det_mode = str(detrend).strip().lower() if detrend is not None else "linear"
    if det_mode not in ("linear", "savgol", "mean"):
        raise ValueError(f"Unsupported detrend='{detrend}'. Expected 'linear', 'savgol', or 'mean'.")

    seg_src = movie if hasattr(movie, "_metadata") else mov_t
    resolved_segs = _resolve_temporal_segments(seg_src, split_at=split_at, segments=segments)
    seg_list: List[Tuple[int, int]] = (
        [(int(a), int(b)) for a, b in resolved_segs if (int(b) - int(a)) >= 4]
        if resolved_segs is not None
        else [(0, T)]
    )
    if not seg_list:
        seg_list = [(0, T)]
    has_split = len(seg_list) > 1 or seg_list[0] != (0, T)

    m_np = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    if m_np.ndim == 3:
        m_np = m_np[m_np.shape[0] // 2]
    while m_np.ndim > 2:
        m_np = m_np[0]
    m_np = np.asarray(m_np, dtype=np.int64)
    if m_np.shape != (H, W):
        m_np = (
            torch.nn.functional.interpolate(
                torch.from_numpy(m_np.astype(np.float32))[None, None],
                size=(H, W),
                mode="nearest",
            )[0, 0]
            .long()
            .numpy()
        )

    fg_ys, fg_xs = np.nonzero(m_np > 0)
    M = int(len(fg_ys))
    if M == 0:
        return {}

    fg_labels = m_np[fg_ys, fg_xs]
    cell_ids_u, inv_idx = np.unique(fg_labels, return_inverse=True)
    N = int(len(cell_ids_u))
    inv_idx = inv_idx.astype(np.int64, copy=False)
    area_c = np.bincount(inv_idx, minlength=N).astype(np.float64)
    car_ch = int(np.clip(int(carrier_channel), 0, C - 1))

    # 1. Pick representative peak-carrier-SNR (or closest-to-centroid) interior pixel per cell
    z_2d: Optional[np.ndarray] = None
    if z_score_map is not None:
        z_arr = z_score_map.detach().cpu().numpy() if isinstance(z_score_map, torch.Tensor) else np.asarray(z_score_map)
        if z_arr.ndim == 4 and z_arr.shape[0] == 1:
            z_arr = z_arr[0]
        if z_arr.ndim == 3:
            z_arr = z_arr[min(car_ch, z_arr.shape[0] - 1)]
        while z_arr.ndim > 2:
            z_arr = z_arr[0]
        if z_arr.ndim == 2:
            if z_arr.shape != (H, W):
                z_arr = (
                    torch.nn.functional.interpolate(
                        torch.from_numpy(np.asarray(z_arr, dtype=np.float32))[None, None],
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    .numpy()
                )
            z_2d = np.asarray(z_arr, dtype=np.float64)

    cy_c = np.bincount(inv_idx, weights=fg_ys.astype(np.float64), minlength=N) / np.maximum(area_c, 1.0)
    cx_c = np.bincount(inv_idx, weights=fg_xs.astype(np.float64), minlength=N) / np.maximum(area_c, 1.0)
    dist2 = (fg_ys.astype(np.float64) - cy_c[inv_idx]) ** 2 + (fg_xs.astype(np.float64) - cx_c[inv_idx]) ** 2
    # Secondary score = negative centroid distance so ties or missing Z-scores pick closest-to-centroid
    if z_2d is not None:
        z_fg = z_2d[fg_ys, fg_xs]
        score_fg = np.where(np.isfinite(z_fg), z_fg, -1e30 - dist2)
    else:
        score_fg = -dist2

    # Pick argmax score per cell in O(M log M) via lexsort (last index per group = max score)
    order_pk = np.lexsort((score_fg, inv_idx))
    grp_end = np.r_[np.nonzero(np.diff(inv_idx[order_pk]))[0], M - 1]
    best_fg_idx = order_pk[grp_end]
    best_ys = fg_ys[best_fg_idx]
    best_xs = fg_xs[best_fg_idx]
    peak_yx = np.stack([best_ys, best_xs], axis=1).astype(np.int32)

    peak_px_t = mov_t[:, :, torch.from_numpy(best_ys), torch.from_numpy(best_xs)]  # (T, C, N)
    peak_px = peak_px_t.float().permute(2, 0, 1).contiguous().cpu().numpy().astype(np.float32, copy=False)

    # 2. Estimate shared cell carrier frequency bin k0 & per-pixel complex phasor z_car on carrier channel
    #    Use explicit `phase_ref_slice` when supplied, or the longest clean segment so pipetting/stimulus
    #    seams never corrupt spatial carrier phase estimation.
    from .utils import get_compute_device

    if phase_ref_slice is not None:
        ph_s0 = max(0, min(T - 4, int(phase_ref_slice[0])))
        ph_s1 = max(ph_s0 + 4, min(T, int(phase_ref_slice[1])))
    else:
        ph_s0, ph_s1 = max(seg_list, key=lambda ab: ab[1] - ab[0])
    T_ph = ph_s1 - ph_s0
    eff_dt_val = float(dt_s) if (dt_s is not None and float(dt_s) > 0.0) else 1.0

    dev = torch.device(device) if device is not None else get_compute_device(use_gpu=True)
    n_f = T_ph // 2 + 1
    k_lo, k_hi = min(2, max(1, n_f - 1)), max(1, n_f - 1)
    if dt_s is not None and float(dt_s) > 0:
        freqs_mhz = np.fft.rfftfreq(T_ph, d=eff_dt_val) * 1000.0
        if min_freq_mhz is not None and float(min_freq_mhz) > 0:
            cand_lo = np.where(freqs_mhz >= float(min_freq_mhz))[0]
            if len(cand_lo) > 0:
                k_lo = max(1, int(cand_lo[0]))
        if max_freq_mhz is not None and float(max_freq_mhz) > 0:
            cand_hi = np.where(freqs_mhz <= float(max_freq_mhz))[0]
            if len(cand_hi) > 0:
                k_hi = max(1, int(cand_hi[-1]))
        if k_hi < k_lo:
            k_lo, k_hi = 1, max(1, n_f - 1)

    K = k_hi - k_lo + 1
    bs = max(1024, int(batch_pixels))
    fft_dtype = torch.float64 if dev.type == "cpu" else torch.float32
    t_lin_d = torch.linspace(-1.0, 1.0, T_ph, dtype=fft_dtype, device=dev)
    denom_t_d = float(torch.sum(t_lin_d * t_lin_d).item()) or 1e-12
    win_d = torch.from_numpy(np.hanning(T_ph)).to(device=dev, dtype=fft_dtype)

    mov_car_cpu = mov_t[ph_s0:ph_s1, car_ch]  # (T_ph, H, W) view without copying memory
    fg_ys_t = torch.from_numpy(fg_ys)
    fg_xs_t = torch.from_numpy(fg_xs)
    inv_t_cpu = torch.from_numpy(inv_idx)

    # Pass 1: find shared cell carrier peak bin k0[c] (and parabolic sub-bin physical frequency)
    cell_pow = torch.zeros((K, N), dtype=torch.float64, device=dev)
    for s in range(0, M, bs):
        e = min(s + bs, M)
        blk = mov_car_cpu[:, fg_ys_t[s:e], fg_xs_t[s:e]].to(dev, dtype=fft_dtype)  # (T_ph, B)
        blk = torch.nan_to_num(blk, nan=0.0)
        blk_c = blk - blk.mean(dim=0, keepdim=True)
        slope = (blk_c * t_lin_d[:, None]).sum(dim=0, keepdim=True) / denom_t_d
        blk_det = blk_c - slope * t_lin_d[:, None]
        f_blk = torch.fft.rfft(blk_det * win_d[:, None], dim=0)[k_lo : k_hi + 1]  # (K, B)
        pow_blk = (f_blk.real.double() ** 2) + (f_blk.imag.double() ** 2)
        inv_b = inv_t_cpu[s:e].to(dev)
        cell_pow.index_add_(1, inv_b, pow_blk)

    rel_pk = torch.argmax(cell_pow, dim=0).cpu().numpy()  # (N,)
    k0_c = k_lo + rel_pk
    k0_c_d = torch.from_numpy(k0_c.astype(np.int64)).to(dev)

    # Sub-bin log-parabolic carrier frequency f0_hz[c] for physical arrival-delay conversion tau(x, y)
    cp_np = np.maximum(cell_pow.cpu().numpy(), 1e-18)  # (K, N)
    k_frac = k0_c.astype(np.float64)
    if K >= 3:
        mid_ok = (rel_pk > 0) & (rel_pk < (K - 1))
        if np.any(mid_ok):
            idx_m = np.where(mid_ok)[0]
            r_m = rel_pk[idx_m]
            la = 0.5 * np.log(cp_np[r_m - 1, idx_m])
            lb = 0.5 * np.log(cp_np[r_m, idx_m])
            lg = 0.5 * np.log(cp_np[r_m + 1, idx_m])
            den_p = la - 2.0 * lb + lg
            delta_p = np.where(np.abs(den_p) > 1e-12, np.clip(0.5 * (la - lg) / np.where(np.abs(den_p) > 1e-12, den_p, 1.0), -0.5, 0.5), 0.0)
            k_frac[idx_m] = k_frac[idx_m] + delta_p
    f0_hz_c = np.maximum(k_frac / (float(T_ph) * eff_dt_val), 1e-6)  # (N,)

    # Pass 2: gather complex carrier phasor z_car[p] at each cell's shared bin k0[c]
    z_car_r = np.empty(M, dtype=np.float64)
    z_car_i = np.empty(M, dtype=np.float64)
    for s in range(0, M, bs):
        e = min(s + bs, M)
        B = e - s
        blk = mov_car_cpu[:, fg_ys_t[s:e], fg_xs_t[s:e]].to(dev, dtype=fft_dtype)
        blk = torch.nan_to_num(blk, nan=0.0)
        blk_c = blk - blk.mean(dim=0, keepdim=True)
        slope = (blk_c * t_lin_d[:, None]).sum(dim=0, keepdim=True) / denom_t_d
        blk_det = blk_c - slope * t_lin_d[:, None]
        f_blk = torch.fft.rfft(blk_det * win_d[:, None], dim=0)  # (n_f, B)
        inv_b = inv_t_cpu[s:e].to(dev)
        k_b = k0_c_d[inv_b]
        z_b = f_blk[k_b, torch.arange(B, device=dev)]
        z_car_r[s:e] = z_b.real.double().cpu().numpy()
        z_car_i[s:e] = z_b.imag.double().cpu().numpy()

    z_car = z_car_r + 1j * z_car_i
    z_abs = np.abs(z_car)
    amp_sum_c = np.bincount(inv_idx, weights=z_abs, minlength=N)
    u = np.conj(z_car)
    u_sum_r = np.bincount(inv_idx, weights=u.real, minlength=N)
    u_sum_i = np.bincount(inv_idx, weights=u.imag, minlength=N)
    coherence_r_c = np.hypot(u_sum_r, u_sum_i) / np.maximum(amp_sum_c, 1e-12)
    wave_cm_c = (coherence_r_c <= 0.85) & (area_c >= 2.0)
    valid_amp_c = amp_sum_c >= 1e-12

    # 3a. Complex spatial weights for Continuous Phase-Aligned trace
    u_mean_c = (u_sum_r + 1j * u_sum_i) / np.maximum(area_c, 1.0)
    w_cpx_raw = np.where(wave_cm_c[inv_idx], u - u_mean_c[inv_idx], u)
    w_cpx_norm_c = np.bincount(inv_idx, weights=np.abs(w_cpx_raw), minlength=N)
    use_raw_c = valid_amp_c & (w_cpx_norm_c >= 1e-12)
    use_u_fb_c = valid_amp_c & (~use_raw_c)

    w_cpx = np.zeros(M, dtype=np.complex128)
    m_raw = use_raw_c[inv_idx]
    m_ufb = use_u_fb_c[inv_idx]
    m_flat = ~valid_amp_c[inv_idx]
    w_cpx[m_raw] = w_cpx_raw[m_raw] / w_cpx_norm_c[inv_idx[m_raw]]
    w_cpx[m_ufb] = u[m_ufb] / amp_sum_c[inv_idx[m_ufb]]
    w_cpx[m_flat] = 1.0 / np.maximum(area_c[inv_idx[m_flat]], 1.0)

    # 3b. Pure real spatial weights for Bipolar Pole A-B trace
    z_mean_c = (
        np.bincount(inv_idx, weights=z_car.real, minlength=N)
        + 1j * np.bincount(inv_idx, weights=z_car.imag, minlength=N)
    ) / np.maximum(area_c, 1.0)
    z_pole = np.where(wave_cm_c[inv_idx], z_car - z_mean_c[inv_idx], z_car)
    zp2 = z_pole * z_pole
    sq_sum_c = (
        np.bincount(inv_idx, weights=zp2.real, minlength=N)
        + 1j * np.bincount(inv_idx, weights=zp2.imag, minlength=N)
    )
    sq_scale_c = np.bincount(inv_idx, weights=np.abs(z_pole) ** 2, minlength=N)
    # Fallback angle when sq_sum vanishes: angle of max-|z_pole| pixel in that cell
    ord_zp = np.lexsort((np.abs(z_pole), inv_idx))
    end_zp = np.r_[np.nonzero(np.diff(inv_idx[ord_zp]))[0], M - 1]
    pk_zp_ang_c = np.angle(z_pole[ord_zp[end_zp]])
    theta0_c = np.where(
        np.abs(sq_sum_c) > 1e-6 * np.maximum(sq_scale_c, 1e-18),
        0.5 * np.angle(sq_sum_c),
        pk_zp_ang_c,
    )
    proj = np.real(z_pole * np.exp(-1j * theta0_c[inv_idx]))
    pos_part = np.maximum(proj, 0.0)
    neg_part = np.maximum(-proj, 0.0)
    pos_sum_c = np.bincount(inv_idx, weights=pos_part, minlength=N)
    neg_sum_c = np.bincount(inv_idx, weights=neg_part, minlength=N)
    bipolar_c = valid_amp_c & (pos_sum_c > 0.0) & (neg_sum_c > 0.0)

    w_pole = np.zeros(M, dtype=np.float64)
    m_bi = bipolar_c[inv_idx]
    m_bi_pos = m_bi & (proj > 0.0)
    m_bi_neg = m_bi & (proj < 0.0)
    m_uni = valid_amp_c[inv_idx] & (~m_bi)
    w_pole[m_bi_pos] = 0.5 * proj[m_bi_pos] / pos_sum_c[inv_idx[m_bi_pos]]
    w_pole[m_bi_neg] = -0.5 * (-proj[m_bi_neg]) / neg_sum_c[inv_idx[m_bi_neg]]
    w_pole[m_uni] = z_abs[m_uni] / amp_sum_c[inv_idx[m_uni]]
    w_pole[m_flat] = 1.0 / np.maximum(area_c[inv_idx[m_flat]], 1.0)

    w_mean = 1.0 / np.maximum(area_c[inv_idx], 1.0)

    # 4. Single batched scatter-sum pass over all channels: (T*C, B) -> 4 x (T*C, N)
    TC = T * C
    acc_mean = torch.zeros((TC, N), dtype=torch.float64, device=dev)
    acc_pole = torch.zeros((TC, N), dtype=torch.float64, device=dev)
    acc_cpx_r = torch.zeros((TC, N), dtype=torch.float64, device=dev)
    acc_cpx_i = torch.zeros((TC, N), dtype=torch.float64, device=dev)

    w_mean_t = torch.from_numpy(w_mean)
    w_pole_t = torch.from_numpy(w_pole)
    w_cr_t = torch.from_numpy(np.ascontiguousarray(w_cpx.real))
    w_ci_t = torch.from_numpy(np.ascontiguousarray(w_cpx.imag))

    for s in range(0, M, bs):
        e = min(s + bs, M)
        B = e - s
        pix_b = mov_t[:, :, fg_ys_t[s:e], fg_xs_t[s:e]].to(dev, dtype=torch.float64).reshape(TC, B)
        pix_b = torch.nan_to_num(pix_b, nan=0.0)
        inv_b = inv_t_cpu[s:e].to(dev)
        acc_mean.index_add_(1, inv_b, pix_b * w_mean_t[s:e].to(dev)[None, :])
        acc_pole.index_add_(1, inv_b, pix_b * w_pole_t[s:e].to(dev)[None, :])
        acc_cpx_r.index_add_(1, inv_b, pix_b * w_cr_t[s:e].to(dev)[None, :])
        acc_cpx_i.index_add_(1, inv_b, pix_b * w_ci_t[s:e].to(dev)[None, :])

    # Per-pixel carrier arrival delay tau_s[p] relative to each cell's peak_yx reference pixel
    # (falling back to the cell's highest-|z_car| pixel if peak_yx sits near a standing-wave node)
    ord_za = np.lexsort((z_abs, inv_idx))
    end_za = np.r_[np.nonzero(np.diff(inv_idx[ord_za]))[0], M - 1]
    max_za_idx_c = ord_za[end_za]
    ref_fg_idx_c = np.where(z_abs[best_fg_idx] >= 0.25 * z_abs[max_za_idx_c], best_fg_idx, max_za_idx_c)
    z_ref_c = z_car[ref_fg_idx_c]  # (N,)
    phi_rel_p = np.angle(z_car * np.conj(z_ref_c[inv_idx]))
    tau_s_p = -(phi_rel_p / (2.0 * math.pi * f0_hz_c[inv_idx]))
    lag_frames_p = tau_s_p / eff_dt_val

    # Reshape to (N, T, C) on CPU
    sum_mean = acc_mean.reshape(T, C, N).permute(2, 0, 1).cpu().numpy()
    sum_pole = acc_pole.reshape(T, C, N).permute(2, 0, 1).cpu().numpy()
    sum_r = acc_cpx_r.reshape(T, C, N).permute(2, 0, 1).cpu().numpy()
    sum_i = acc_cpx_i.reshape(T, C, N).permute(2, 0, 1).cpu().numpy()

    from .utils import resolve_savgol_window_frames, savgol_detrend_1d

    def _detrend_segment_ntc(seg_ntc: np.ndarray) -> np.ndarray:
        L_s = int(seg_ntc.shape[1])
        if L_s <= 1:
            return seg_ntc - np.mean(seg_ntc, axis=1, keepdims=True)
        if det_mode == "mean":
            return seg_ntc - np.mean(seg_ntc, axis=1, keepdims=True)
        if det_mode == "savgol":
            w_sg = resolve_savgol_window_frames(
                L_s,
                detrend_window_s=detrend_window_s,
                dt_s=eff_dt_val,
                min_freq_mhz=min_freq_mhz,
                polyorder=savgol_polyorder,
            )
            return (
                savgol_detrend_1d(torch.from_numpy(seg_ntc.astype(np.float32)), window_frames=w_sg, polyorder=savgol_polyorder, dim=1)
                .numpy()
                .astype(np.float64)
            )
        t_lin_s = np.linspace(-1.0, 1.0, L_s, dtype=np.float64)
        den_s = max(float(np.sum(t_lin_s**2)), 1e-12)
        c0 = seg_ntc - np.mean(seg_ntc, axis=1, keepdims=True)
        sl = np.sum(c0 * t_lin_s[None, :, None], axis=1, keepdims=True) / den_s
        return c0 - sl * t_lin_s[None, :, None]

    fill_seam = np.nan if has_split else 0.0
    pole_ab = np.full((N, T, C), fill_seam, dtype=np.float32)
    phase_aligned = np.full((N, T, C), fill_seam, dtype=np.float32)

    for s0, s1 in seg_list:
        pole_ab[:, s0:s1, :] = _detrend_segment_ntc(sum_pole[:, s0:s1, :]).astype(np.float32, copy=False)
        if al_mode == "hilbert":
            r_det = _detrend_segment_ntc(sum_r[:, s0:s1, :])
            i_det = _detrend_segment_ntc(sum_i[:, s0:s1, :])
            # Hilbert linearity per clean segment: Re(sum (w_r + i w_i) * (x + i H[x])) = sum w_r*x - H[sum w_i*x]
            hilb_i = np.imag(hilbert(i_det, axis=1))
            phase_aligned[:, s0:s1, :] = (r_det - hilb_i).astype(np.float32, copy=False)

    if al_mode == "time_shift":
        # Vectorized fractional-frame time-shift alignment x_p(t + lag_frames_p) per clean segment,
        # preserving anharmonic crest/trough waveform shape and physical ADU peak-to-trough amplitude.
        lag_t_all = torch.from_numpy(lag_frames_p.astype(np.float32))
        for s0, s1 in seg_list:
            L_s = int(s1 - s0)
            if L_s < 2:
                continue
            w_sg_seg = (
                resolve_savgol_window_frames(
                    L_s,
                    detrend_window_s=detrend_window_s,
                    dt_s=eff_dt_val,
                    min_freq_mhz=min_freq_mhz,
                    polyorder=savgol_polyorder,
                )
                if det_mode == "savgol"
                else 0
            )
            t_grid = torch.arange(L_s, dtype=torch.float32, device=dev)  # (L_s,)
            t_lin_seg = torch.linspace(-1.0, 1.0, L_s, dtype=torch.float32, device=dev)
            den_seg = float(torch.sum(t_lin_seg * t_lin_seg).item()) or 1e-12

            num_acc = torch.zeros((L_s * C, N), dtype=torch.float64, device=dev)
            cnt_acc = torch.zeros((L_s, N), dtype=torch.float64, device=dev)

            for p_s in range(0, M, bs):
                p_e = min(p_s + bs, M)
                B_p = p_e - p_s
                # Shape: (L_s, C, B_p) -> (B_p * C, L_s)
                raw_b = mov_t[s0:s1, :, fg_ys_t[p_s:p_e], fg_xs_t[p_s:p_e]].to(dev, dtype=torch.float32)
                raw_b = torch.nan_to_num(raw_b, nan=0.0)
                bc_l = raw_b.permute(2, 1, 0).reshape(B_p * C, L_s)

                if det_mode == "savgol":
                    det_bc = savgol_detrend_1d(bc_l, window_frames=w_sg_seg, polyorder=savgol_polyorder, dim=-1)
                elif det_mode == "mean":
                    det_bc = bc_l - bc_l.mean(dim=-1, keepdim=True)
                else:
                    c0_b = bc_l - bc_l.mean(dim=-1, keepdim=True)
                    sl_b = (c0_b * t_lin_seg[None, :]).sum(dim=-1, keepdim=True) / den_seg
                    det_bc = c0_b - sl_b * t_lin_seg[None, :]

                # Evaluate det_bc(t + lag_frames_p) via 1D linear interpolation
                lag_b = lag_t_all[p_s:p_e].to(dev)  # (B_p,)
                t_query = t_grid[None, :] + lag_b[:, None]  # (B_p, L_s)
                valid_q = (t_query >= 0.0) & (t_query <= float(L_s - 1))
                t_clamped = t_query.clamp(0.0, float(L_s - 1))
                idx0 = torch.floor(t_clamped).long()
                idx1 = (idx0 + 1).clamp(max=L_s - 1)
                frac = (t_clamped - idx0.float()).unsqueeze(1)  # (B_p, 1, L_s)

                det_bcl = det_bc.reshape(B_p, C, L_s)
                idx0_e = idx0.unsqueeze(1).expand(-1, C, -1)
                idx1_e = idx1.unsqueeze(1).expand(-1, C, -1)
                v0 = torch.gather(det_bcl, 2, idx0_e)
                v1 = torch.gather(det_bcl, 2, idx1_e)
                interp_bcl = (v0 + frac * (v1 - v0)) * valid_q.unsqueeze(1).float()

                # Scatter-sum valid shifted samples and pixel counts per cell: (L_s * C, B_p) -> (L_s * C, N)
                inv_b = inv_t_cpu[p_s:p_e].to(dev)
                num_acc.index_add_(1, inv_b, interp_bcl.permute(2, 1, 0).reshape(L_s * C, B_p).double())
                cnt_acc.index_add_(1, inv_b, valid_q.T.double())

            num_ntc = num_acc.reshape(L_s, C, N).permute(2, 0, 1).cpu().numpy()
            cnt_nt = cnt_acc.T.cpu().numpy()[:, :, None]  # (N, L_s, 1)
            seg_aligned = np.where(cnt_nt > 0.0, num_ntc / np.maximum(cnt_nt, 1.0), np.nan)
            phase_aligned[:, s0:s1, :] = seg_aligned.astype(np.float32, copy=False)

    cell_mean = sum_mean.astype(np.float32, copy=False)
    if has_split:
        cell_mean_split = np.full_like(cell_mean, np.nan)
        for s0, s1 in seg_list:
            cell_mean_split[:, s0:s1, :] = cell_mean[:, s0:s1, :]
        cell_mean = cell_mean_split

    out_bank: Dict[str, Any] = {
        "cell_ids": cell_ids_u.astype(np.int32, copy=False),
        "peak_px": peak_px,
        "phase_aligned": phase_aligned,
        "pole_ab": pole_ab,
        "cell_mean": cell_mean,
        "peak_yx": peak_yx,
        "coherence_r": coherence_r_c.astype(np.float32, copy=False),
        "carrier_freq_hz": f0_hz_c.astype(np.float32, copy=False),
        "_attrs": {
            "carrier_channel": int(car_ch),
            "dt_s": eff_dt_val,
            "n_cells": int(N),
            "n_frames": int(T),
            "n_channels": int(C),
            "align_mode": al_mode,
            "detrend": det_mode,
            "segments": [(int(a), int(b)) for a, b in seg_list],
            "format": "cellstream_cell_traces_v1",
        },
    }
    if return_delay_map:
        tau_map = np.full((H, W), np.nan, dtype=np.float32)
        tau_map[fg_ys, fg_xs] = tau_s_p.astype(np.float32)
        out_bank["arrival_delay_s_map"] = tau_map
    return out_bank
