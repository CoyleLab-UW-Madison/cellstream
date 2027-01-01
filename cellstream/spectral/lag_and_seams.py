"""
cellstream.spectral.lag_and_seams

Polynomial detrending, RMS envelope smoothing, Fourier inter-channel lag
compensation, and perturbation / PFS Z-slew seam detectors.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import normalize_dims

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
    from ..tensor import attach_metadata, resolve_image_and_metadata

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
    from ..tensor import extract_metadata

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

