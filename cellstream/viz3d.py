"""
cellstream.viz3d

High-level 3D volumetric & optical-section visualization utilities:
- Anisotropic-to-isotropic 3D resampling (`(Z, Y, X)` physical voxel scaling)
- Crackle-free single optical slice FM-barcode & whole-contour scalar rendering
- Pure-PyTorch Beer-Lambert volumetric raycasting, 3D cutaway wedges, and smoked-glass shells
- Offscreen 2x2 publication showcase card generation (`FigureCanvasAgg`)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

from matplotlib import colormaps as mpl_cmaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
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
    Render a crisp, crackle-free 2D RGB image `(H, W, 3)` from a single optical Z slice
    of a 3D `(Z, H, W)` spectral volume. Optionally overlays whole-domain scalar values
    onto each natural oscillatory contour (`domain_labels_zyx` + `domain_values`).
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

    sc_iso, _ = resample_isotropic_volume(
        scalar_zyx, voxel_um=voxel_um, max_grid_size=max_grid_size, is_mask=False
    )
    D, H, W = sc_iso.shape
    sc_np = sc_iso.detach().cpu().numpy()

    if weight_zyx is not None:
        wt_iso, _ = resample_isotropic_volume(
            weight_zyx, voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False
        )
        wt_np = wt_iso.detach().cpu().numpy()
    else:
        wt_np = np.where(np.isfinite(sc_np), sc_np, 0.0).astype(np.float32)

    if structural_zyx is not None:
        st_iso, _ = resample_isotropic_volume(
            structural_zyx, voxel_um=voxel_um, target_shape=(D, H, W), is_mask=False
        )
        st_np = st_iso.detach().cpu().numpy()
        p_lo, p_hi = np.percentile(st_np, [5.0, 99.0])
        st_norm = np.clip((st_np - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        st_norm = np.clip(wt_np / max(float(weight_thresh) * 2.0, 1.0), 0.0, 1.0).astype(np.float32)

    lbl_np: Optional[np.ndarray] = None
    if domain_labels_zyx is not None:
        lbl_iso, _ = resample_isotropic_volume(
            domain_labels_zyx, voxel_um=voxel_um, target_shape=(D, H, W), is_mask=True
        )
        lbl_np = lbl_iso.detach().cpu().numpy()

    # Optional whole-domain scalar painting for crisp single-cell glow / FM uniformity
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
            # Smooth domain frequencies softly while preserving interior structure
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
            # Direction from specimen center toward camera (`z_c = -1`) in object coordinates
            cam_front = R @ torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
            wedge_az_deg = math.degrees(math.atan2(float(cam_front[1].item()), float(cam_front[0].item())))
        kept = apply_cutaway_wedge_mask(
            (alpha_np > 0.05),
            azimuth_deg=wedge_az_deg,
            wedge_deg=cutaway_deg,
            z_cut_frac=z_cut_frac,
        )
        alpha_np[~kept] = 0.0

    # Assemble (1, 4, D, H, W) tensor and rotate into cubic camera volume (S, S, S)
    vol_rgba = torch.from_numpy(
        np.concatenate([np.moveaxis(rgb_np, -1, 0), alpha_np[np.newaxis, ...]], axis=0)
    ).unsqueeze(0).float()

    S = max(D, H, W)
    scale_aspect = 1.10 * torch.tensor([float(S) / float(W), float(S) / float(H), float(S) / float(D)], dtype=torch.float32)
    M = torch.diag(scale_aspect) @ R
    theta = torch.zeros((1, 3, 4), dtype=torch.float32)
    theta[0, :3, :3] = M

    grid = F.affine_grid(theta, (1, 4, S, S, S), align_corners=True)
    rot_rgba = F.grid_sample(vol_rgba, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    rgb_rot = rot_rgba[:3]      # (3, S, S, S)
    alpha_rot = rot_rgba[3].clamp(min=0.0)  # (S, S, S)

    # 3D opacity-gradient surface shading (emissive smoked-glass skips darkening inner cores)
    if float(shade_strength) > 0.0 and S >= 3:
        a_pad = F.pad(alpha_rot.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)[0, 0]
        gz = 0.5 * (a_pad[2:, 1:-1, 1:-1] - a_pad[:-2, 1:-1, 1:-1])
        gy = 0.5 * (a_pad[1:-1, 2:, 1:-1] - a_pad[1:-1, :-2, 1:-1])
        gx = 0.5 * (a_pad[1:-1, 1:-1, 2:] - a_pad[1:-1, 1:-1, :-2])
        gnorm = torch.sqrt((gx**2 + gy**2 + gz**2).clamp(min=1e-8))
        # Outward surface normal points along decreasing opacity (-grad)
        nx, ny, nz = -gx / gnorm, -gy / gnorm, -gz / gnorm
        lx, ly, lz = -0.45, -0.55, -0.70
        l_len = math.sqrt(lx * lx + ly * ly + lz * lz)
        ndotl = ((nx * lx + ny * ly + nz * lz) / l_len).clamp(min=0.0, max=1.0)
        grad_mag = (gnorm * 2.5).clamp(min=0.0, max=1.0)
        eff_shade = float(shade_strength) * (0.25 if mode_l == "smoked_glass" else 1.0) * grad_mag
        shade = (1.0 - eff_shade) + eff_shade * (0.25 + 0.75 * ndotl)
        rgb_shaded = rgb_rot * shade.unsqueeze(0)
    else:
        rgb_shaded = rgb_rot

    # Beer-Lambert front-to-back compositing along camera depth (dim=1 -> dim=0 after squeeze)
    a_step = 1.0 - torch.exp(-float(extinction) * alpha_rot)
    ones_front = torch.ones((1, S, S), dtype=a_step.dtype, device=a_step.device)
    trans_body = torch.cumprod((1.0 - a_step[:-1]).clamp(min=1e-6), dim=0)
    trans = torch.cat([ones_front, trans_body], dim=0)  # (S, S, S)
    weights = trans * a_step  # (S, S, S)
    fg_rgb = (weights.unsqueeze(0) * rgb_shaded).sum(dim=1)  # (3, S, S)
    total_alpha = weights.sum(dim=0).clamp(min=0.0, max=1.0)

    bg_t = torch.tensor(bg_rgb, dtype=torch.float32).view(3, 1, 1)
    comp_rgb = fg_rgb + (1.0 - total_alpha.unsqueeze(0)) * bg_t
    return np.clip(np.moveaxis(comp_rgb.detach().cpu().numpy(), 0, -1), 0.0, 1.0).astype(np.float32)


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
    Generate and save a 2x2 dark-background 3D visualization showcase PNG:
      A. Pure Optical Slice FM Barcode
      B. Full 3D Volumetric Beer-Lambert Raycast
      C. 3D 90° Cutaway Wedge
      D. Smoked-Glass 3D X-Ray Shell (Responder / Amplitude Glow)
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
        (axes[0, 0], img_slice, "A. Pure Optical Slice FM Barcode (Zero Z-Crackle)"),
        (axes[0, 1], img_full, "B. 3D Volumetric Beer-Lambert Raycast (FM)"),
        (axes[1, 0], img_cut, "C. 3D 90° Cutaway Wedge (Interior Cross-Section)"),
        (axes[1, 1], img_smoke, "D. Smoked-Glass 3D X-Ray Shell (Coupled Glow)"),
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
