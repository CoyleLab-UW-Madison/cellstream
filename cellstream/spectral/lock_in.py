"""
cellstream.spectral.lock_in

Carrier-locked phasor projection, spatial Gaussian lock-in smoothing,
and closed-form 2x2 oblique dual-phase unmixing.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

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

