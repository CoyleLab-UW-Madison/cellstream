"""
cellstream.spectral.trace_bank

Vectorized single-cell Pixel Inspector trace bank extraction (`peak_px`,
`phase_aligned` via Hilbert or fractional-frame time-shift, `pole_ab`, `cell_mean`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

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

    from ..cwt.utils import _resolve_temporal_segments
    from ..tensor import extract_metadata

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
    from ..utils import get_compute_device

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

    from ..utils import resolve_savgol_window_frames, savgol_detrend_1d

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
