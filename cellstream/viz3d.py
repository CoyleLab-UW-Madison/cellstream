"""
cellstream.viz3d

High-level 3D volumetric & optical-section visualization utilities:
- Anisotropic-to-isotropic 3D resampling (`(Z, Y, X)` physical voxel scaling)
- Single optical-slice FM-barcode and whole-domain scalar contour rendering
- Pure-PyTorch Beer-Lambert volumetric raycasting, 3D cutaway wedges, and semi-transparent shell views
- Offscreen 2x2 summary showcase card generation (`FigureCanvasAgg`)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

from matplotlib import colormaps as mpl_cmaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn.functional as F


def resample_isotropic_volume(
    vol: Union[np.ndarray, torch.Tensor],
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    target_um: Optional[float] = None,
    max_grid_size: int = 192,
    target_shape: Optional[Tuple[int, int, int]] = None,
    is_mask: bool = False,
) -> Tuple[torch.Tensor, float]:
    """
    Resample a 3D `(Z, Y, X)` or 4D `(C, Z, Y, X)` volume to isotropic cubic voxels
    using physical spacing `(dz_um, dy_um, dx_um)`.
    """
    t = torch.as_tensor(np.asarray(vol) if not isinstance(vol, torch.Tensor) else vol)
    squeeze_c = False
    if t.dim() == 3:
        work = t.unsqueeze(0).unsqueeze(0).float()  # (1, 1, Z, Y, X)
        squeeze_c = True
    elif t.dim() == 4:
        work = t.unsqueeze(0).float()  # (1, C, Z, Y, X)
    else:
        raise ValueError(f"Expected 3D (Z, Y, X) or 4D (C, Z, Y, X) volume, got {tuple(t.shape)}")

    _, _, Z, Y, X = work.shape
    dz, dy, dx = [max(float(v), 1e-4) for v in voxel_um]
    lz, ly, lx = Z * dz, Y * dy, X * dx
    max_l = max(lz, ly, lx, 1e-4)

    if target_shape is not None:
        z_out, y_out, x_out = [max(1, int(v)) for v in target_shape]
        eff_um = max_l / float(max(z_out, y_out, x_out))
    else:
        cap = max(8, int(max_grid_size))
        eff_um = float(target_um) if target_um is not None else max(min(dz, dy, dx), max_l / float(cap))
        z_out = max(1, min(cap, int(round(lz / eff_um))))
        y_out = max(1, min(cap, int(round(ly / eff_um))))
        x_out = max(1, min(cap, int(round(lx / eff_um))))

    if (z_out, y_out, x_out) == (Z, Y, X):
        res = work.squeeze(0)
    else:
        if is_mask:
            res = F.interpolate(work, size=(z_out, y_out, x_out), mode="nearest").squeeze(0)
        else:
            res = F.interpolate(work, size=(z_out, y_out, x_out), mode="trilinear", align_corners=False).squeeze(0)

    if squeeze_c:
        res = res.squeeze(0)
    if is_mask:
        res = res.round().to(dtype=torch.int64)
    return res, float(eff_um)


def apply_cutaway_wedge_mask(
    shape_or_mask: Union[Tuple[int, int, int], np.ndarray, torch.Tensor],
    azimuth_deg: float = 35.0,
    wedge_deg: float = 90.0,
    z_cut_frac: float = 0.15,
    center_zyx: Optional[Tuple[float, float, float]] = None,
) -> np.ndarray:
    """
    Return a boolean 3D mask of voxels KEPT after removing a front-facing angular
    cutaway sector (`wedge_deg` wide around `azimuth_deg` for `z >= z_cut_frac * Z`),
    exposing interior optical rings and equatorial cross-sections.
    """
    if isinstance(shape_or_mask, (np.ndarray, torch.Tensor)):
        arr = shape_or_mask.detach().cpu().numpy() if isinstance(shape_or_mask, torch.Tensor) else np.asarray(shape_or_mask)
        Z, Y, X = [int(s) for s in arr.shape[-3:]]
        if center_zyx is None and np.any(arr > 0):
            zs, ys, xs = np.where(arr > 0)
            cz, cy, cx = float(zs.mean()), float(ys.mean()), float(xs.mean())
        elif center_zyx is not None:
            cz, cy, cx = [float(c) for c in center_zyx]
        else:
            cz, cy, cx = 0.5 * (Z - 1), 0.5 * (Y - 1), 0.5 * (X - 1)
    else:
        Z, Y, X = [int(s) for s in shape_or_mask]
        cz, cy, cx = [float(c) for c in center_zyx] if center_zyx is not None else (0.5 * (Z - 1), 0.5 * (Y - 1), 0.5 * (X - 1))

    zz, yy, xx = np.ogrid[0:Z, 0:Y, 0:X]
    phi = np.degrees(np.arctan2(yy - cy, xx - cx))
    d_phi = ((phi - float(azimuth_deg) + 180.0) % 360.0) - 180.0
    z_floor = int(round(float(z_cut_frac) * Z))
    cut_region = (zz >= z_floor) & (np.abs(d_phi) <= 0.5 * float(wedge_deg))
    return ~cut_region


def _sample_colormap_rgb(values_norm: np.ndarray, cmap_name: str) -> np.ndarray:
    """Map `[0, 1]` array `(*shape,)` -> `(*shape, 3)` float32 RGB."""
    cm = mpl_cmaps.get_cmap(cmap_name)
    clipped = np.clip(np.nan_to_num(values_norm, nan=0.0), 0.0, 1.0)
    rgba = cm(clipped)
    return np.asarray(rgba[..., :3], dtype=np.float32)


def _paint_domain_map(
    labels: np.ndarray,
    domain_values: Union[Dict[int, float], Sequence[float], np.ndarray],
) -> np.ndarray:
    """Vectorized lookup mapping positive integer `labels` to float32 domain scalars (`nan` for unmapped)."""
    out = np.full(labels.shape, np.nan, dtype=np.float32)
    max_id = int(labels.max()) if labels.size > 0 else 0
    if max_id <= 0:
        return out
    lut = np.full((max_id + 1,), np.nan, dtype=np.float32)
    if isinstance(domain_values, dict):
        for k, v in domain_values.items():
            ik = int(k)
            if 1 <= ik <= max_id:
                lut[ik] = float(v)
    else:
        arr_v = np.asarray(domain_values, dtype=np.float32)
        n_fill = min(max_id, len(arr_v))
        if n_fill > 0:
            lut[1 : n_fill + 1] = arr_v[:n_fill]
    pos = labels > 0
    out[pos] = lut[labels[pos]]
    return out


def render_optical_slice_fm(
    freq_zyx: Union[np.ndarray, torch.Tensor],
    z_score_zyx: Union[np.ndarray, torch.Tensor],
    z_index: Optional[int] = None,
    structural_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_labels_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_values: Optional[Union[Dict[int, float], Sequence[float], np.ndarray]] = None,
    cmap: str = "turbo",
    scalar_cmap: str = "inferno",
    z_min: float = 3.5,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    bg_rgb: Tuple[float, float, float] = (0.04, 0.06, 0.09),
) -> np.ndarray:
    """
    Render a clean 2D RGB image `(H, W, 3)` from a single optical Z slice of a
    3D `(Z, H, W)` spectral volume (avoiding MIP Z-plane mixing). Optionally
    overlays per-domain scalar values onto segmented oscillatory contours.
    """
    f_arr = freq_zyx.detach().cpu().numpy() if isinstance(freq_zyx, torch.Tensor) else np.asarray(freq_zyx)
    z_arr = z_score_zyx.detach().cpu().numpy() if isinstance(z_score_zyx, torch.Tensor) else np.asarray(z_score_zyx)
    if f_arr.ndim == 2:
        f_arr = f_arr[np.newaxis, :, :]
        z_arr = z_arr[np.newaxis, :, :]

    Z, H, W = f_arr.shape
    if z_index is None:
        z_energy = np.where(z_arr >= float(z_min), z_arr, 0.0).sum(axis=(1, 2))
        if Z >= 4:
            lo_z, hi_z = Z // 4, (3 * Z + 3) // 4
            sub_e = z_energy[lo_z:hi_z]
            zi = lo_z + int(np.argmax(sub_e)) if float(sub_e.max()) > 0 else Z // 2
        else:
            zi = int(np.argmax(z_energy)) if float(z_energy.max()) > 0 else Z // 2
    else:
        zi = max(0, min(Z - 1, int(z_index)))

    f2 = f_arr[zi].astype(np.float32, copy=False)
    z2 = z_arr[zi].astype(np.float32, copy=False)
    canvas = np.empty((H, W, 3), dtype=np.float32)
    canvas[..., 0] = bg_rgb[0]
    canvas[..., 1] = bg_rgb[1]
    canvas[..., 2] = bg_rgb[2]

    if structural_zyx is not None:
        s_arr = structural_zyx.detach().cpu().numpy() if isinstance(structural_zyx, torch.Tensor) else np.asarray(structural_zyx)
        s2 = (s_arr[zi] if s_arr.ndim == 3 else s_arr).astype(np.float32, copy=False)
        p_lo, p_hi = np.percentile(s2, [2.0, 99.0])
        s_norm = np.clip((s2 - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0)
        tissue_alpha = np.clip((s_norm - 0.08) / 0.35, 0.0, 0.32)
        for ch in range(3):
            canvas[..., ch] = canvas[..., ch] * (1.0 - tissue_alpha) + 0.35 * s_norm * tissue_alpha
    else:
        s_norm = np.clip(z2 / max(float(z_min) * 2.0, 1.0), 0.0, 1.0)

    if domain_labels_zyx is not None and domain_values is not None:
        l_arr = domain_labels_zyx.detach().cpu().numpy() if isinstance(domain_labels_zyx, torch.Tensor) else np.asarray(domain_labels_zyx)
        l2 = (l_arr[zi] if l_arr.ndim == 3 else l_arr).astype(np.int64, copy=False)
        d2 = _paint_domain_map(l2, domain_values)
        fin = np.isfinite(d2)
        if np.any(fin):
            v0 = float(vmin) if vmin is not None else float(z_min)
            v1 = float(vmax) if vmax is not None else float(np.nanpercentile(d2[fin], 98.0))
            if v1 <= v0:
                v1 = v0 + 1.0
            active = fin & (d2 >= v0)
            quiet = (l2 > 0) & (~active)
            # Muted slate for quiet segmented domains
            for ch in range(3):
                canvas[quiet, ch] = 0.24 + 0.08 * s_norm[quiet]
            if np.any(active):
                d_norm = np.clip((d2 - v0) / (v1 - v0), 0.0, 1.0)
                rgb = _sample_colormap_rgb(d_norm, scalar_cmap)
                tex = 0.72 + 0.28 * np.clip(z2 / max(v0, 1.0), 0.0, 1.0)
                canvas[active] = np.clip(rgb[active] * tex[active, None], 0.0, 1.0)
        return np.clip(canvas, 0.0, 1.0)

    active = np.isfinite(f2) & np.isfinite(z2) & (z2 >= float(z_min))
    if np.any(active):
        v0 = float(vmin) if vmin is not None else float(np.nanpercentile(f2[active], 5.0))
        v1 = float(vmax) if vmax is not None else float(np.nanpercentile(f2[active], 95.0))
        if v1 <= v0:
            v1 = v0 + 1.0
        f_norm = np.clip((f2 - v0) / (v1 - v0), 0.0, 1.0)
        rgb = _sample_colormap_rgb(f_norm, cmap)
        bright = np.clip((z2 - 0.5 * float(z_min)) / max(1.5 * float(z_min), 1e-3), 0.25, 1.0)
        alpha = np.where(active, bright, 0.0)
        canvas = canvas * (1.0 - alpha[..., None]) + rgb * alpha[..., None]

    return np.clip(canvas, 0.0, 1.0)


def _camera_rotation_matrix(azimuth_deg: float, elevation_deg: float) -> torch.Tensor:
    """
    Build 3x3 right-handed rotation matrix `R` mapping camera coordinates `(x_c, y_c, z_c)`
    (`x_c` right, `y_c` down so `-y_c` is +Z up, `z_c` front-to-back ray depth)
    to object `(x_o, y_o, z_o)` coordinates, with `elevation_deg` measured above the XY horizon.
    """
    az = math.radians(float(azimuth_deg))
    el = math.radians(max(-89.0, min(89.0, float(elevation_deg))))
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    return torch.tensor(
        [
            [-sa, se * ca, -ce * ca],
            [ca, se * sa, -ce * sa],
            [0.0, -ce, -se],
        ],
        dtype=torch.float32,
    )


def _coerce_3d_array(
    arr: Union[np.ndarray, torch.Tensor],
    channel_index: int = 0,
) -> np.ndarray:
    """Convert `(H, W)`, `(Z, H, W)`, or `(C, Z, H, W)` array to contiguous `(Z, H, W)`."""
    np_arr = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    if np_arr.ndim == 2:
        np_arr = np_arr[np.newaxis, :, :]
    elif np_arr.ndim == 4:
        ch = max(0, min(np_arr.shape[0] - 1, int(channel_index)))
        np_arr = np_arr[ch]
    elif np_arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D spatial array, got shape {np_arr.shape}")
    return np.ascontiguousarray(np_arr)


def _raycast_rgba_volume_3d(
    rgb_np: np.ndarray,
    alpha_np: np.ndarray,
    azimuth_deg: float = -24.0,
    elevation_deg: float = 20.0,
    extinction: float = 0.22,
    shade_strength: float = 0.35,
    bg_rgb: Tuple[float, float, float] = (0.04, 0.06, 0.09),
    damp_shade: bool = False,
    device: Optional[str] = None,
) -> np.ndarray:
    """GPU/CPU-accelerated Beer-Lambert front-to-back raycast of an isotropic `(D, H, W, 3)` RGB + `(D, H, W)` alpha grid."""
    from .utils import get_compute_device

    D, H, W = alpha_np.shape
    dev = get_compute_device(use_gpu=True, preferred=device)

    R = _camera_rotation_matrix(azimuth_deg=azimuth_deg, elevation_deg=elevation_deg).to(dev)
    vol_np = np.concatenate([np.moveaxis(rgb_np, -1, 0), alpha_np[np.newaxis, ...]], axis=0)
    vol_rgba = torch.from_numpy(np.ascontiguousarray(vol_np, dtype=np.float32)).unsqueeze(0).to(dev)

    S = max(D, H, W)
    scale_aspect = 1.10 * torch.tensor([float(S) / float(W), float(S) / float(H), float(S) / float(D)], dtype=torch.float32, device=dev)
    M = torch.diag(scale_aspect) @ R
    theta = torch.zeros((1, 3, 4), dtype=torch.float32, device=dev)
    theta[0, :3, :3] = M

    with torch.no_grad():
        grid = F.affine_grid(theta, (1, 4, S, S, S), align_corners=True)
        try:
            rot_rgba = F.grid_sample(vol_rgba, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        except (NotImplementedError, RuntimeError):
            if dev.type == "mps":
                dev = torch.device("cpu")
                rot_rgba = F.grid_sample(vol_rgba.cpu(), grid.cpu(), mode="bilinear", padding_mode="zeros", align_corners=True)[0]
            else:
                raise
        rgb_rot = rot_rgba[:3]
        alpha_rot = rot_rgba[3].clamp(min=0.0)

        if float(shade_strength) > 0.0 and S >= 3:
            a_pad = F.pad(alpha_rot.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)[0, 0]
            gz = 0.5 * (a_pad[2:, 1:-1, 1:-1] - a_pad[:-2, 1:-1, 1:-1])
            gy = 0.5 * (a_pad[1:-1, 2:, 1:-1] - a_pad[1:-1, :-2, 1:-1])
            gx = 0.5 * (a_pad[1:-1, 1:-1, 2:] - a_pad[1:-1, 1:-1, :-2])
            gnorm = torch.sqrt((gx**2 + gy**2 + gz**2).clamp(min=1e-8))
            nx, ny, nz = -gx / gnorm, -gy / gnorm, -gz / gnorm
            lx, ly, lz = -0.45, -0.55, -0.70
            l_len = math.sqrt(lx * lx + ly * ly + lz * lz)
            ndotl = ((nx * lx + ny * ly + nz * lz) / l_len).clamp(min=0.0, max=1.0)
            grad_mag = (gnorm * 2.5).clamp(min=0.0, max=1.0)
            eff_shade = float(shade_strength) * (0.25 if damp_shade else 1.0) * grad_mag
            shade = (1.0 - eff_shade) + eff_shade * (0.25 + 0.75 * ndotl)
            rgb_shaded = rgb_rot * shade.unsqueeze(0)
        else:
            rgb_shaded = rgb_rot

        # Beer-Lambert front-to-back ray integration: each voxel slab absorbs fraction `a_step`
        # of remaining ray transmittance `trans` and contributes `trans * a_step * rgb_shaded`.
        a_step = 1.0 - torch.exp(-float(extinction) * alpha_rot)
        ones_front = torch.ones((1, S, S), dtype=a_step.dtype, device=dev)
        trans_body = torch.cumprod((1.0 - a_step[:-1]).clamp(min=1e-6), dim=0)
        trans = torch.cat([ones_front, trans_body], dim=0)
        weights = trans * a_step
        fg_rgb = (weights.unsqueeze(0) * rgb_shaded).sum(dim=1)
        total_alpha = weights.sum(dim=0).clamp(min=0.0, max=1.0)

        bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=dev).view(3, 1, 1)
        comp_rgb = fg_rgb + (1.0 - total_alpha.unsqueeze(0)) * bg_t
        out = np.clip(np.moveaxis(comp_rgb.detach().cpu().numpy(), 0, -1), 0.0, 1.0).astype(np.float32)
    return out


def render_volumetric_raycast(
    scalar_zyx: Union[np.ndarray, torch.Tensor],
    weight_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    structural_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_labels_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_values: Optional[Union[Dict[int, float], Sequence[float], np.ndarray]] = None,
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    azimuth_deg: float = -24.0,
    elevation_deg: float = 20.0,
    mode: str = "full",
    cutaway_deg: float = 90.0,
    cutaway_azimuth_deg: Optional[float] = None,
    z_cut_frac: float = 0.25,
    cmap: str = "turbo",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    weight_thresh: float = 3.5,
    extinction: float = 0.22,
    shade_strength: float = 0.35,
    max_grid_size: int = 160,
    bg_rgb: Tuple[float, float, float] = (0.04, 0.06, 0.09),
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Pure-PyTorch 3D Beer-Lambert volumetric raycaster supporting:
    - `mode="full"`: Opaque shaded 3D surface/volume rendering (FM barcodes or scalars)
    - `mode="cutaway"`: Carving out a front-facing `cutaway_deg` wedge to reveal interior slices
    - `mode="smoked_glass"`: Translucent structural shell with glowing emissive interior domains
    """
    mode_l = str(mode).lower()
    if mode_l not in ("full", "cutaway", "smoked_glass"):
        raise ValueError(f"Unknown render mode '{mode}'. Expected 'full', 'cutaway', or 'smoked_glass'.")

    scalar_3d = _coerce_3d_array(scalar_zyx)
    sc_iso, _ = resample_isotropic_volume(
        scalar_3d, voxel_um=voxel_um, max_grid_size=max_grid_size, is_mask=False
    )
    D, H, W = sc_iso.shape
    sc_np = sc_iso.detach().cpu().numpy()

    if weight_zyx is not None:
        wt_iso, _ = resample_isotropic_volume(
            _coerce_3d_array(weight_zyx), voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False
        )
        wt_np = wt_iso.detach().cpu().numpy()
    else:
        wt_np = np.where(np.isfinite(sc_np), sc_np, 0.0).astype(np.float32)

    if structural_zyx is not None:
        st_iso, _ = resample_isotropic_volume(
            _coerce_3d_array(structural_zyx), voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False
        )
        st_np = st_iso.detach().cpu().numpy()
        p_lo, p_hi = np.percentile(st_np, [5.0, 99.0])
        st_norm = np.clip((st_np - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        st_norm = np.clip(wt_np / max(float(weight_thresh) * 2.0, 1.0), 0.0, 1.0).astype(np.float32)

    lbl_np: Optional[np.ndarray] = None
    if domain_labels_zyx is not None:
        lbl_iso, _ = resample_isotropic_volume(
            _coerce_3d_array(domain_labels_zyx), voxel_um=voxel_um, target_shape=(D, H, W), is_mask=True
        )
        lbl_np = lbl_iso.detach().cpu().numpy()

    eff_scalar = sc_np.copy()
    quiet_domain_mask = np.zeros((D, H, W), dtype=bool)
    if lbl_np is not None:
        if domain_values is not None:
            painted = _paint_domain_map(lbl_np, domain_values)
            fin = np.isfinite(painted)
            eff_scalar = np.where(fin, painted, 0.0)
            active_mask = fin & (painted >= float(weight_thresh))
            quiet_domain_mask = (lbl_np > 0) & (~active_mask)
        else:
            active_mask = (lbl_np > 0) & np.isfinite(sc_np) & (wt_np >= float(weight_thresh))
            for cid in [int(x) for x in np.unique(lbl_np) if int(x) > 0]:
                cm = active_mask & (lbl_np == cid)
                if np.any(cm):
                    eff_scalar[cm] = float(np.median(sc_np[cm]))
            quiet_domain_mask = (lbl_np > 0) & (~active_mask)
    else:
        active_mask = np.isfinite(sc_np) & np.isfinite(wt_np) & (wt_np >= float(weight_thresh))

    if np.any(active_mask):
        v0 = float(vmin) if vmin is not None else float(np.nanpercentile(eff_scalar[active_mask], 5.0))
        v1 = float(vmax) if vmax is not None else float(np.nanpercentile(eff_scalar[active_mask], 95.0))
    else:
        v0, v1 = (0.0, 1.0)
    if v1 <= v0:
        v1 = v0 + 1.0

    val_norm = np.clip((eff_scalar - v0) / (v1 - v0), 0.0, 1.0)
    rgb_np = _sample_colormap_rgb(val_norm, cmap)
    alpha_np = np.zeros((D, H, W), dtype=np.float32)

    if mode_l == "smoked_glass":
        shell_mask = (st_norm > 0.12) & (~active_mask)
        rgb_np[shell_mask] = np.array([0.45, 0.50, 0.58], dtype=np.float32)
        alpha_np[shell_mask] = 0.08 * st_norm[shell_mask]
        if np.any(quiet_domain_mask):
            rgb_np[quiet_domain_mask] = np.array([0.38, 0.42, 0.48], dtype=np.float32)
            alpha_np[quiet_domain_mask] = 0.10
        alpha_np[active_mask] = 0.65 + 0.95 * np.clip(
            (wt_np[active_mask] - float(weight_thresh)) / max(float(weight_thresh) * 1.5, 1.0), 0.0, 1.0
        )
    else:
        if np.any(quiet_domain_mask):
            rgb_np[quiet_domain_mask] = np.array([0.32, 0.35, 0.40], dtype=np.float32)
            alpha_np[quiet_domain_mask] = 0.70
        if structural_zyx is not None:
            shell_mask = (st_norm > 0.22) & (~active_mask) & (~quiet_domain_mask)
            rgb_np[shell_mask] = np.array([0.28, 0.30, 0.35], dtype=np.float32)
            alpha_np[shell_mask] = 0.22 * st_norm[shell_mask]

        alpha_np[active_mask] = 1.0

    R = _camera_rotation_matrix(azimuth_deg=azimuth_deg, elevation_deg=elevation_deg)
    if mode_l == "cutaway":
        if cutaway_azimuth_deg is not None:
            wedge_az_deg = float(cutaway_azimuth_deg)
        else:
            cam_front = R @ torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
            wedge_az_deg = math.degrees(math.atan2(float(cam_front[1].item()), float(cam_front[0].item())))
        kept = apply_cutaway_wedge_mask(
            (alpha_np > 0.05),
            azimuth_deg=wedge_az_deg,
            wedge_deg=cutaway_deg,
            z_cut_frac=z_cut_frac,
        )
        alpha_np[~kept] = 0.0

    return _raycast_rgba_volume_3d(
        rgb_np=rgb_np,
        alpha_np=alpha_np,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        extinction=extinction,
        shade_strength=shade_strength,
        bg_rgb=bg_rgb,
        damp_shade=(mode_l == "smoked_glass"),
        device=device,
    )


def _coolwarm_heated_rgba(
    z_val: np.ndarray,
    st_norm: np.ndarray,
    tmask: np.ndarray,
    cmap_name: str = "coolwarm_heated",
) -> Tuple[np.ndarray, np.ndarray]:
    """Map signed 3D wave Z-scores into RGB + Beer-Lambert opacity over a smoked-glass tissue shell."""
    cl = str(cmap_name).lower()
    u = np.clip(z_val / 2.5, -1.0, 1.0)
    neg = np.clip(-u, 0.0, 1.0)
    pos = np.clip(u, 0.0, 1.0)
    base = np.array([0.20, 0.24, 0.32], dtype=np.float32)

    if cl == "coolwarm_heated":
        cool_mid = np.array([0.12, 0.48, 0.92], dtype=np.float32)
        cool_hi = np.array([0.48, 0.88, 1.00], dtype=np.float32)
        warm_lo = np.array([0.85, 0.14, 0.10], dtype=np.float32)
        warm_mid = np.array([1.00, 0.52, 0.06], dtype=np.float32)
        warm_hi = np.array([1.00, 0.95, 0.62], dtype=np.float32)
        c_rgb = np.where(
            (neg < 0.55)[..., None],
            base + (neg / 0.55)[..., None] * (cool_mid - base),
            cool_mid + ((neg - 0.55) / 0.45)[..., None] * (cool_hi - cool_mid),
        )
        w_rgb = np.where(
            (pos < 0.45)[..., None],
            base + (pos / 0.45)[..., None] * (warm_lo - base),
            np.where(
                (pos < 0.80)[..., None],
                warm_lo + ((pos - 0.45) / 0.35)[..., None] * (warm_mid - warm_lo),
                warm_mid + ((pos - 0.80) / 0.20)[..., None] * (warm_hi - warm_mid),
            ),
        )
        rgb = np.where((u >= 0.0)[..., None], w_rgb, c_rgb)
        alpha = 0.11 * st_norm + 0.52 * (neg**1.35) + 0.98 * (pos**1.15)
    elif cl in ("afmhot", "inferno"):
        pos_u = np.clip((z_val + 0.20) / 2.70, 0.0, 1.0)
        hot_rgb = _sample_colormap_rgb(pos_u, cl)
        blend = np.clip(pos_u / 0.25, 0.0, 1.0)
        rgb = base * (1.0 - blend[..., None]) + hot_rgb * blend[..., None]
        alpha = 0.11 * st_norm + 0.95 * (np.clip(z_val / 2.4, 0.0, 1.0) ** 1.15)
    elif cl == "coolwarm":
        cm_rgb = _sample_colormap_rgb(0.5 * (u + 1.0), "coolwarm")
        blend = np.clip(np.abs(u) / 0.22, 0.0, 1.0)
        rgb = base * (1.0 - blend[..., None]) + cm_rgb * blend[..., None]
        alpha = 0.11 * st_norm + 0.82 * (np.abs(u) ** 1.25)
    else:
        rgb = _sample_colormap_rgb(0.5 * (u + 1.0), cl)
        alpha = 0.12 * st_norm + 0.85 * (np.abs(u) ** 1.2)

    alpha = np.where(tmask, alpha, 0.0).astype(np.float32)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), alpha


def _extract_wave_frames_for_3d(
    vol_tzyx: np.ndarray,
    mode_l: str,
    t0: int,
    t1: int,
    frame_stride: int,
    subframe_interp: int,
    dt_s: float,
    min_freq_mhz: float,
    max_freq_mhz: float,
    tmask_raw: np.ndarray,
    device: str,
) -> list[np.ndarray]:
    """Extract normalized 3D wave Z-score frames `(Z, H, W)` memory-safely along Z-slabs."""
    T, Z, H, W = vol_tzyx.shape
    raw_idx = list(range(t0, t1, max(1, int(frame_stride))))
    if not raw_idx:
        raw_idx = [max(0, min(T - 1, t0))]

    if mode_l == "fm_wave_cutaway":
        pad_margin = 28
        w0 = max(0, raw_idx[0] - pad_margin)
        w1 = min(T, raw_idx[-1] + pad_margin + 1)
        T_win = w1 - w0
        dev = torch.device(device)
        pad_t = min(max(0, T_win - 1), max(4, T_win // 4)) if T_win > 1 else 0
        T_pad = T_win + 2 * pad_t
        freqs_mhz = torch.fft.fftfreq(T_pad, d=float(dt_s), device=dev) * 1000.0
        f_lo = 0.88 * float(min_freq_mhz)
        f_hi = 1.12 * float(max_freq_mhz)
        band_pos = (freqs_mhz >= f_lo) & (freqs_mhz <= f_hi)
        if not bool(band_pos.any()):
            f_mid = 0.5 * (f_lo + f_hi)
            pos_m = freqs_mhz > 0
            if bool(pos_m.any()):
                nearest = int(torch.argmin(torch.where(pos_m, (freqs_mhz - f_mid).abs(), torch.tensor(1e9, device=dev))).item())
                band_pos[nearest] = True
        mask_an = torch.where(band_pos, torch.tensor(2.0, device=dev), torch.tensor(0.0, device=dev))

        rel_idx = [r - w0 for r in raw_idx]
        n_sel = len(rel_idx)
        u_sel = np.empty((n_sel, Z, H, W), dtype=np.complex64)
        rms_raw = np.empty((Z, H, W), dtype=np.float32)

        with torch.no_grad():
            z_slab = 8
            for z0 in range(0, Z, z_slab):
                z1 = min(Z, z0 + z_slab)
                slab_t = torch.from_numpy(np.ascontiguousarray(vol_tzyx[w0:w1, z0:z1], dtype=np.float32)).to(dev)
                slab_t = slab_t - slab_t.mean(dim=0, keepdim=True)
                flat = slab_t.permute(1, 2, 3, 0).reshape(-1, T_win)
                if pad_t > 0:
                    flat_p = F.pad(flat.unsqueeze(1), (pad_t, pad_t), mode="reflect").squeeze(1)
                else:
                    flat_p = flat
                spec = torch.fft.fft(flat_p, dim=-1)
                u_p = torch.fft.ifft(spec * mask_an.unsqueeze(0), dim=-1)[:, pad_t : pad_t + T_win]
                u_slab = u_p.T.reshape(T_win, z1 - z0, H, W)
                rms_slab = torch.sqrt((u_slab.real**2).mean(dim=0).clamp(min=1e-12))
                u_sel[:, z0:z1] = u_slab[rel_idx].cpu().numpy()
                rms_raw[z0:z1] = rms_slab.cpu().numpy()

        rms_fg = rms_raw[tmask_raw] if np.any(tmask_raw) else rms_raw.ravel()
        rms_floor = max(1e-3, float(np.percentile(rms_fg, 30.0)))
        denom = np.maximum(rms_raw, rms_floor)

        do_polar = int(subframe_interp) > 1 and int(frame_stride) == 1 and n_sel >= 2
        if not do_polar:
            return [(u_sel[k].real / denom).astype(np.float32) for k in range(n_sel)]

        frames_out: list[np.ndarray] = []
        sub = int(subframe_interp)
        for k in range(n_sel - 1):
            u0 = u_sel[k]
            u1 = u_sel[k + 1]
            amp0 = np.abs(u0)
            amp1 = np.abs(u1)
            phi0 = np.angle(u0)
            cross = u1 * np.conj(u0)
            dphi = np.arctan2(cross.imag, cross.real)
            for s in range(sub):
                a = float(s) / float(sub)
                amp_i = (1.0 - a) * amp0 + a * amp1
                real_i = amp_i * np.cos(phi0 + a * dphi)
                frames_out.append((real_i / denom).astype(np.float32))
        frames_out.append((u_sel[-1].real / denom).astype(np.float32))
        return frames_out

    # responder_wave_cutaway: smooth detrended fluorescence dynamics preserving 2-15 min ERK waves
    pad_margin = 48
    w0 = max(0, raw_idx[0] - pad_margin)
    w1 = min(T, raw_idx[-1] + pad_margin + 1)
    win = np.ascontiguousarray(vol_tzyx[w0:w1], dtype=np.float32)
    T_win = win.shape[0]
    fast_k = min(3, T_win) if int(frame_stride) >= 2 else 1
    win_fast = uniform_filter1d(win, size=fast_k, axis=0, mode="nearest") if fast_k > 1 else win
    base_win = max(15, int(round(600.0 / max(float(dt_s), 0.5))))
    if T_win > base_win + 4:
        win_base = uniform_filter1d(win, size=base_win, axis=0, mode="nearest")
    else:
        win_base = win.mean(axis=0, keepdims=True)
    diff = win_fast - win_base
    med = np.median(diff, axis=0, keepdims=True)
    mad = np.median(np.abs(diff - med), axis=0) * 1.4826
    mad_fg = mad[tmask_raw] if np.any(tmask_raw) else mad.ravel()
    mad_floor = max(1e-3, float(np.percentile(mad_fg, 35.0)))
    z_win = diff / np.maximum(mad, mad_floor)[np.newaxis, ...]

    rel_idx = [r - w0 for r in raw_idx]
    z_sel = z_win[rel_idx]
    sub = int(subframe_interp)
    if sub <= 1 or len(z_sel) < 2:
        return [z_sel[k].astype(np.float32) for k in range(len(z_sel))]

    frames_out = []
    for k in range(len(z_sel) - 1):
        z0_arr, z1_arr = z_sel[k], z_sel[k + 1]
        for s in range(sub):
            a = float(s) / float(sub)
            frames_out.append(((1.0 - a) * z0_arr + a * z1_arr).astype(np.float32))
    frames_out.append(z_sel[-1].astype(np.float32))
    return frames_out


def _auto_select_wave_start(
    vol_tzyx: np.ndarray,
    span_raw: int,
    tmask_raw: np.ndarray,
    mode_l: str,
) -> int:
    """Pick the starting frame index with the highest spatial wave variance inside foreground tissue."""
    T = vol_tzyx.shape[0]
    if T <= span_raw + 1:
        return 0
    step_s = max(1, min(vol_tzyx.shape[2], vol_tzyx.shape[3]) // 32)
    z_step = max(1, vol_tzyx.shape[1] // 12)
    mask_s = tmask_raw[::z_step, ::step_s, ::step_s]
    sub_v = vol_tzyx[:, ::z_step, ::step_s, ::step_s].astype(np.float32)
    if not np.any(mask_s):
        mask_s = np.ones(sub_v.shape[1:], dtype=bool)
    vals = sub_v[:, mask_s]

    if mode_l == "fm_wave_cutaway":
        energy_t = np.mean((np.diff(vals, axis=0, prepend=vals[:1])) ** 2, axis=1)
    else:
        win_base = min(max(11, T // 6), 65)
        det = vals - uniform_filter1d(vals, size=win_base, axis=0, mode="nearest")
        energy_t = np.mean(det**2, axis=1)

    csum = np.concatenate([[0.0], np.cumsum(energy_t, dtype=np.float64)])
    max_start = max(0, T - span_raw)
    win_sums = csum[span_raw : span_raw + max_start + 1] - csum[: max_start + 1]
    return int(np.argmax(win_sums)) if len(win_sums) > 0 else 0


def render_volumetric_wave_movie(
    vol: Union[np.ndarray, torch.Tensor],
    freq_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    z_score_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    structural_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_labels_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    mode: str = "fm_wave_cutaway",
    wave_channel: int = 1,
    dt_s: float = 8.98,
    min_freq_mhz: float = 33.0,
    max_freq_mhz: float = 46.5,
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    start_frame: int = -1,
    num_frames: int = 24,
    frame_stride: int = 1,
    subframe_interp: int = 2,
    wave_cmap: str = "coolwarm_heated",
    azimuth_deg: float = 35.0,
    elevation_deg: float = 20.0,
    rock_angle_deg: float = 20.0,
    cutaway_deg: float = 90.0,
    cutaway_azimuth_deg: Optional[float] = 35.0,
    z_cut_frac: float = 0.25,
    vmin_freq: Optional[float] = None,
    vmax_freq: Optional[float] = None,
    z_min: float = 4.5,
    max_grid_size: int = 144,
    bg_rgb: Tuple[float, float, float] = (0.04, 0.06, 0.09),
    device: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Render an interactive 3D cutaway wave-playback movie `(N_frames, S, S, 3)` `uint8`:
    - `mode="fm_wave_cutaway"`: 90-degree cutaway 3D FM-barcoded tissue (`turbo`) overlaid with a
      semi-transparent cyan carrier-wave crest layer (`wave_channel`).
    - `mode="responder_wave_cutaway"`: Semi-transparent 90-degree cutaway structural shell with
      band-passed 3D responder waves (`wave_channel`) rendered inside in `wave_cmap`.
    """
    mode_l = str(mode).lower()
    if mode_l not in ("fm_wave_cutaway", "responder_wave_cutaway"):
        raise ValueError(f"Unknown 3D wave movie mode '{mode}'. Expected 'fm_wave_cutaway' or 'responder_wave_cutaway'.")

    arr = vol.detach().cpu().numpy() if isinstance(vol, torch.Tensor) else np.asarray(vol)
    if arr.ndim == 5:
        ch = max(0, min(arr.shape[2] - 1, int(wave_channel)))
        vol_tzyx = arr[:, :, ch]
    elif arr.ndim == 4:
        vol_tzyx = arr
    else:
        raise ValueError(f"Expected 5D (T, Z, C, Y, X) or 4D (T, Z, Y, X) timeseries, got {arr.shape}")

    from .utils import get_compute_device

    T, Z, H_raw, W_raw = vol_tzyx.shape
    eff_device = str(get_compute_device(use_gpu=True, preferred=device))

    if structural_zyx is not None:
        struct_raw = _coerce_3d_array(structural_zyx).astype(np.float32, copy=False)
    else:
        step_t = max(1, T // 16)
        struct_raw = vol_tzyx[::step_t].mean(axis=0).astype(np.float32)
    p_lo_r, p_hi_r = np.percentile(struct_raw, [5.0, 99.0])
    st_raw_norm = np.clip((struct_raw - p_lo_r) / max(float(p_hi_r - p_lo_r), 1e-6), 0.0, 1.0)
    tmask_raw = st_raw_norm > 0.14
    if not np.any(tmask_raw):
        tmask_raw = np.ones((Z, H_raw, W_raw), dtype=bool)

    span_raw = max(2, (int(num_frames) - 1) * max(1, int(frame_stride)) + 1)
    if int(start_frame) < 0:
        t0 = _auto_select_wave_start(vol_tzyx, span_raw=min(span_raw, T), tmask_raw=tmask_raw, mode_l=mode_l)
    else:
        t0 = max(0, min(max(0, T - 2), int(start_frame)))
    t1 = min(T, t0 + span_raw)

    wave_frames_raw = _extract_wave_frames_for_3d(
        vol_tzyx=vol_tzyx,
        mode_l=mode_l,
        t0=t0,
        t1=t1,
        frame_stride=max(1, int(frame_stride)),
        subframe_interp=max(1, int(subframe_interp)),
        dt_s=float(dt_s),
        min_freq_mhz=float(min_freq_mhz),
        max_freq_mhz=float(max_freq_mhz),
        tmask_raw=tmask_raw,
        device=eff_device,
    )

    st_iso, _ = resample_isotropic_volume(struct_raw, voxel_um=voxel_um, max_grid_size=max_grid_size, is_mask=False)
    D, H, W = st_iso.shape
    st_np = st_iso.detach().cpu().numpy()
    p_lo, p_hi = np.percentile(st_np, [5.0, 99.0])
    st_norm = np.clip((st_np - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)
    tmask_iso = st_norm > 0.14
    if not np.any(tmask_iso):
        tmask_iso = np.ones((D, H, W), dtype=bool)

    cut_az = float(cutaway_azimuth_deg) if cutaway_azimuth_deg is not None else float(azimuth_deg)
    kept_mask = apply_cutaway_wedge_mask(
        tmask_iso,
        azimuth_deg=cut_az,
        wedge_deg=float(cutaway_deg),
        z_cut_frac=float(z_cut_frac),
    )

    base_rgb_fm: Optional[np.ndarray] = None
    base_alpha_fm: Optional[np.ndarray] = None
    if mode_l == "fm_wave_cutaway":
        sc_raw = _coerce_3d_array(freq_zyx if freq_zyx is not None else struct_raw)
        sc_iso, _ = resample_isotropic_volume(sc_raw, voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False)
        sc_np = sc_iso.detach().cpu().numpy()
        if z_score_zyx is not None:
            wt_iso, _ = resample_isotropic_volume(
                _coerce_3d_array(z_score_zyx), voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False
            )
            wt_np = wt_iso.detach().cpu().numpy()
        else:
            wt_np = np.where(tmask_iso, float(z_min) + 1.0, 0.0).astype(np.float32)

        lbl_np = None
        if domain_labels_zyx is not None:
            lbl_iso, _ = resample_isotropic_volume(
                _coerce_3d_array(domain_labels_zyx), voxel_um=voxel_um, target_shape=(D, H, W), is_mask=True
            )
            lbl_np = lbl_iso.detach().cpu().numpy()

        eff_sc = sc_np.copy()
        if lbl_np is not None:
            active_fm = (lbl_np > 0) & np.isfinite(sc_np) & (wt_np >= float(z_min))
            for cid in [int(x) for x in np.unique(lbl_np) if int(x) > 0]:
                cm = active_fm & (lbl_np == cid)
                if np.any(cm):
                    eff_sc[cm] = float(np.median(sc_np[cm]))
            quiet_fm = (lbl_np > 0) & (~active_fm)
        else:
            active_fm = np.isfinite(sc_np) & np.isfinite(wt_np) & (wt_np >= float(z_min))
            quiet_fm = np.zeros((D, H, W), dtype=bool)

        if np.any(active_fm):
            v0 = float(vmin_freq) if vmin_freq is not None else float(np.nanpercentile(eff_sc[active_fm], 5.0))
            v1 = float(vmax_freq) if vmax_freq is not None else float(np.nanpercentile(eff_sc[active_fm], 95.0))
        else:
            v0, v1 = float(min_freq_mhz), float(max_freq_mhz)
        if v1 <= v0:
            v1 = v0 + 1.0
        f_norm = np.clip((eff_sc - v0) / (v1 - v0), 0.0, 1.0)
        rgb_fm = _sample_colormap_rgb(f_norm, "turbo")

        base_rgb_fm = np.zeros((D, H, W, 3), dtype=np.float32)
        base_alpha_fm = np.zeros((D, H, W), dtype=np.float32)
        shell = tmask_iso & (~active_fm) & (~quiet_fm)
        base_rgb_fm[shell] = np.array([0.24, 0.28, 0.35], dtype=np.float32)
        base_alpha_fm[shell] = 0.18 * st_norm[shell]
        if np.any(quiet_fm):
            base_rgb_fm[quiet_fm] = np.array([0.30, 0.34, 0.42], dtype=np.float32)
            base_alpha_fm[quiet_fm] = 0.55
        base_rgb_fm[active_fm] = 0.80 * rgb_fm[active_fm]
        base_alpha_fm[active_fm] = 0.90

    pearl = np.array([0.92, 0.98, 1.00], dtype=np.float32)[np.newaxis, :]
    n_out = len(wave_frames_raw)
    out_frames: list[np.ndarray] = []

    for k, w_raw in enumerate(wave_frames_raw):
        wz_iso, _ = resample_isotropic_volume(w_raw, voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False)
        wz = wz_iso.detach().cpu().numpy()
        az_k = float(azimuth_deg) + float(rock_angle_deg) * math.sin(2.0 * math.pi * float(k) / float(max(1, n_out)))

        if mode_l == "fm_wave_cutaway":
            assert base_rgb_fm is not None and base_alpha_fm is not None
            rgb = base_rgb_fm.copy()
            alpha = base_alpha_fm.copy()
            w_crest = np.clip((wz - 0.15) / 1.75, 0.0, 1.0) ** 1.15
            veil_mask = tmask_iso & (w_crest > 0.04)
            if np.any(veil_mask):
                wc = w_crest[veil_mask][:, np.newaxis]
                rgb[veil_mask] = np.clip(rgb[veil_mask] * (1.0 - 0.58 * wc) + pearl * (0.78 * wc), 0.0, 1.0)
                alpha[veil_mask] = np.maximum(
                    alpha[veil_mask],
                    (0.20 + 0.85 * w_crest[veil_mask]) * np.clip(st_norm[veil_mask] * 1.6, 0.35, 1.0),
                )
            alpha[~kept_mask] = 0.0
            rgb_f = _raycast_rgba_volume_3d(
                rgb_np=rgb,
                alpha_np=alpha,
                azimuth_deg=az_k,
                elevation_deg=elevation_deg,
                extinction=0.25,
                shade_strength=0.34,
                bg_rgb=bg_rgb,
                damp_shade=False,
                device=eff_device,
            )
        else:
            rgb, alpha = _coolwarm_heated_rgba(wz, st_norm=st_norm, tmask=tmask_iso, cmap_name=wave_cmap)
            alpha[~kept_mask] = 0.0
            rgb_f = _raycast_rgba_volume_3d(
                rgb_np=rgb,
                alpha_np=alpha,
                azimuth_deg=az_k,
                elevation_deg=elevation_deg,
                extinction=0.24,
                shade_strength=0.26,
                bg_rgb=bg_rgb,
                damp_shade=True,
                device=eff_device,
            )

        out_frames.append((np.clip(rgb_f, 0.0, 1.0) * 255.0).astype(np.uint8))
        if progress_cb is not None:
            progress_cb(k + 1, n_out)

    return np.stack(out_frames, axis=0)


def save_volumetric_wave_montage(
    output_path: Union[str, Path],
    fm_wave_movie: Optional[np.ndarray] = None,
    responder_wave_movie: Optional[np.ndarray] = None,
    title: str = "cellstream 3D Cutaway Wave Playback",
    fm_label: str = "FM Barcode Cutaway + Translucent Carrier Wave Overlay",
    responder_label: str = "Cutaway Sphere + Cool-Warm Heated Responder Wave",
) -> Path:
    """Save a 1- or 2-row × 4-column keyframe strip PNG summarizing 3D cutaway wave movies."""
    rows = []
    if fm_wave_movie is not None and len(fm_wave_movie) > 0:
        rows.append((fm_wave_movie, fm_label))
    if responder_wave_movie is not None and len(responder_wave_movie) > 0:
        rows.append((responder_wave_movie, responder_label))
    if not rows:
        raise ValueError("Provide at least one non-empty wave movie array.")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(rows)
    n_cols = 4
    fig = Figure(figsize=(13.6, 3.8 * n_rows + 0.6), dpi=150, facecolor="#0b0f17")
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_rows, n_cols)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for r_i, (mov, label) in enumerate(rows):
        picks = np.linspace(0, len(mov) - 1, num=n_cols).round().astype(int)
        for c_i, f_idx in enumerate(picks):
            ax = axes[r_i, c_i]
            ax.imshow(mov[f_idx], origin="upper")
            sub = label if c_i == 0 else f"Frame {int(f_idx) + 1}/{len(mov)}"
            ax.set_title(sub, color="#eef2f7", fontsize=9.5, fontweight="bold", loc="left" if c_i == 0 else "center", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#0b0f17")
            for sp in ax.spines.values():
                sp.set_edgecolor("#222b3a")

    fig.suptitle(title, color="#ffffff", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(str(out_p), facecolor="#0b0f17", dpi=150)
    return out_p


def save_volumetric_showcase_card(
    output_path: Union[str, Path],
    freq_zyx: Union[np.ndarray, torch.Tensor],
    z_score_zyx: Union[np.ndarray, torch.Tensor],
    structural_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    domain_labels_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    responder_values: Optional[Union[Dict[int, float], Sequence[float], np.ndarray]] = None,
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    title: str = "cellstream 3D Volumetric Spectral & Coupling Showcase",
    z_min: float = 3.5,
    max_grid_size: int = 160,
) -> Path:
    """
    Generate and save a 2x2 dark-background 3D visualization summary PNG:
      A. Single Optical Slice FM Barcode
      B. Full 3D Volumetric Beer-Lambert Raycast
      C. 3D 90-Degree Cutaway Wedge
      D. Semi-Transparent 3D Shell (Responder / Amplitude Overlay)
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    img_slice = render_optical_slice_fm(
        freq_zyx=freq_zyx,
        z_score_zyx=z_score_zyx,
        structural_zyx=structural_zyx,
        z_min=z_min,
    )
    img_full = render_volumetric_raycast(
        scalar_zyx=freq_zyx,
        weight_zyx=z_score_zyx,
        structural_zyx=structural_zyx,
        domain_labels_zyx=domain_labels_zyx,
        voxel_um=voxel_um,
        mode="full",
        cmap="turbo",
        weight_thresh=z_min,
        max_grid_size=max_grid_size,
    )
    img_cut = render_volumetric_raycast(
        scalar_zyx=freq_zyx,
        weight_zyx=z_score_zyx,
        structural_zyx=structural_zyx,
        domain_labels_zyx=domain_labels_zyx,
        voxel_um=voxel_um,
        azimuth_deg=35.0,
        elevation_deg=20.0,
        mode="cutaway",
        cutaway_deg=90.0,
        cutaway_azimuth_deg=35.0,
        cmap="turbo",
        weight_thresh=z_min,
        max_grid_size=max_grid_size,
    )
    img_smoke = render_volumetric_raycast(
        scalar_zyx=z_score_zyx,
        weight_zyx=z_score_zyx,
        structural_zyx=structural_zyx if structural_zyx is not None else z_score_zyx,
        domain_labels_zyx=domain_labels_zyx,
        domain_values=responder_values,
        voxel_um=voxel_um,
        azimuth_deg=-24.0,
        elevation_deg=22.0,
        mode="smoked_glass",
        cmap="afmhot",
        weight_thresh=z_min,
        max_grid_size=max_grid_size,
    )

    fig = Figure(figsize=(10.5, 9.2), dpi=150, facecolor="#0b0f17")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    panels = [
        (axes[0, 0], img_slice, "A. Optical Slice FM Barcode"),
        (axes[0, 1], img_full, "B. 3D Volumetric Beer-Lambert Raycast (FM)"),
        (axes[1, 0], img_cut, "C. 3D 90° Cutaway Wedge (Interior Cross-Section)"),
        (axes[1, 1], img_smoke, "D. Semi-Transparent 3D Shell (Coupled Response)"),
    ]
    for ax, im, subtitle in panels:
        ax.imshow(im, origin="upper")
        ax.set_title(subtitle, color="#eef2f7", fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#0b0f17")
        for sp in ax.spines.values():
            sp.set_edgecolor("#222b3a")

    fig.suptitle(title, color="#ffffff", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(str(out_p), facecolor="#0b0f17", dpi=150)
    return out_p
