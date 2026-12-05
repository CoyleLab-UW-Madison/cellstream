"""
cellstream.compartments

Multi-compartment segmentation and spatial organization helpers:
- Activity + morphology watershed segmentation when external masks are omitted
- DMD spatial control partitioning (IN_ROI / OUT_ROI / DARK_CONTROL)
- Nuclear vs. cytoplasmic compartment separation (area-split or neighbor-safe annulus)
- 1x iso-frequency wave-node bridging & frequency-cliff object segmentation
- Crofton boundary geometry and aclonal spatial coherence metrics
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage import filters as sk_filters
from skimage import morphology as sk_morph
from skimage import segmentation as sk_seg

logger = logging.getLogger(__name__)


def _robust_z(arr: np.ndarray) -> np.ndarray:
    med = float(np.nanmedian(arr))
    mad = float(np.nanmedian(np.abs(arr - med))) * 1.4826
    scale = max(mad, float(np.nanstd(arr)) * 0.25, 1e-6)
    return (arr - med) / scale


def segment_oscillatory_foreground(
    image: Union[torch.Tensor, np.ndarray],
    dt_s: float = 1.0,
    highpass_s: float = 45.0,
    min_area_px: int = 20,
    min_peak_distance_px: int = 4,
) -> np.ndarray:
    """
    Segment oscillatory cellular regions from `(T, C, Y, X)`, `(T, Y, X)`, or 5D
    image tensors by combining temporal-median intensity and high-pass oscillatory
    standard deviation with Otsu thresholding and distance-transform watershed.
    """
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 5:
        arr = arr.max(axis=1)
    if arr.ndim == 4:
        arr = arr.mean(axis=1)  # (T, Y, X)
    elif arr.ndim != 3:
        raise ValueError(f"Expected 3D, 4D, or 5D image array, got shape {arr.shape}")

    T, _, _ = arr.shape
    i_med = np.median(arr, axis=0)

    if T >= 4:
        sigma_t = max(1.0, min(float(T) / 3.0, float(highpass_s) / max(float(dt_s), 1e-3) / 3.0))
        lowpass = ndi.gaussian_filter1d(arr, sigma=sigma_t, axis=0, mode="reflect")
        osc_sd = np.std(arr - lowpass, axis=0)
    else:
        osc_sd = np.std(arr, axis=0)

    score = 0.5 * _robust_z(i_med) + 0.5 * _robust_z(osc_sd)
    if float(np.ptp(score)) <= 1e-6:
        return np.zeros(i_med.shape, dtype=np.int32)

    try:
        thresh = max(float(sk_filters.threshold_otsu(score)), 0.35)
    except Exception:
        thresh = 0.75
    fg = score > thresh
    fg = ndi.binary_fill_holes(fg)
    fg = sk_morph.remove_small_objects(fg, max(1, int(min_area_px)))
    if not np.any(fg):
        return np.zeros(i_med.shape, dtype=np.int32)

    dist = ndi.distance_transform_edt(fg)
    size = max(3, 2 * int(min_peak_distance_px) + 1)
    local_max = (dist == ndi.maximum_filter(dist, size=size)) & fg & (dist >= 1.5)
    markers, n_mark = ndi.label(local_max)
    if n_mark == 0:
        labels, _ = ndi.label(fg)
    else:
        labels = sk_seg.watershed(-dist, markers=markers, mask=fg)

    # Filter tiny fragments and relabel 1..K contiguously
    out = np.zeros_like(labels, dtype=np.int32)
    next_id = 1
    for cid in np.unique(labels):
        if cid == 0:
            continue
        m = labels == cid
        if int(m.sum()) >= int(min_area_px):
            out[m] = next_id
            next_id += 1
    return out


def partition_dmd_zones(
    label_mask: Union[np.ndarray, torch.Tensor],
    dmd_roi_mask: Union[np.ndarray, torch.Tensor],
    guard_dilation_px: int = 8,
) -> Dict[str, Any]:
    """
    Partition labeled objects relative to a boolean DMD stimulation mask into:
    - `in_roi`: stimulated cell pixels inside `dmd_roi_mask`
    - `out_roi`: unstimulated parts of stimulated cells outside `dilated_roi`
    - `dark_control`: completely unstimulated cells outside `dilated_roi`
    """
    lbl = label_mask.detach().cpu().numpy() if isinstance(label_mask, torch.Tensor) else np.asarray(label_mask)
    roi = dmd_roi_mask.detach().cpu().numpy() if isinstance(dmd_roi_mask, torch.Tensor) else np.asarray(dmd_roi_mask)
    roi_b = roi.astype(bool)

    if int(guard_dilation_px) > 0:
        dilated_roi = ndi.binary_dilation(roi_b, iterations=int(guard_dilation_px))
    else:
        dilated_roi = roi_b

    all_ids = [int(x) for x in np.unique(lbl) if int(x) > 0]
    stim_ids = sorted(int(x) for x in np.unique(lbl[roi_b]) if int(x) > 0)
    touched_dilated = set(int(x) for x in np.unique(lbl[dilated_roi]) if int(x) > 0)
    dark_ids = [cid for cid in all_ids if cid not in touched_dilated]

    stim_cell_mask = np.isin(lbl, stim_ids) if stim_ids else np.zeros_like(roi_b, dtype=bool)
    in_roi = (lbl > 0) & roi_b
    out_roi = stim_cell_mask & (~dilated_roi)
    dark_control = np.isin(lbl, dark_ids) if dark_ids else ((lbl > 0) & (~dilated_roi) & (~stim_cell_mask))

    return {
        "in_roi": in_roi,
        "out_roi": out_roi,
        "dark_control": dark_control,
        "dilated_roi": dilated_roi,
        "stim_cell_ids": stim_ids,
        "dark_cell_ids": dark_ids,
    }


def partition_nuclear_cytoplasmic_masks(
    masks: Union[np.ndarray, torch.Tensor],
    whole_cell_masks: Optional[Union[np.ndarray, torch.Tensor]] = None,
    area_split_ratios: Tuple[float, float] = (1.38, 1.70),
    guard_dilation_px: int = 1,
    annulus_width_px: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate nuclear (`M_nuc`) and cytoplasmic (`M_cyto`) integer label masks.
    Supports:
    1. Explicit `whole_cell_masks` (2D or 3D) paired with nuclear `masks`.
    2. 3D `(T, Y, X)` dynamic masks exhibiting mitotic/flash area expansion
       (`A(t) >= ratio_high * A_med` vs interphase `A(t) <= ratio_low * A_med`).
    3. 2D `(Y, X)` nuclear masks via neighbor-safe `expand_labels` cytoplasmic annulus.
    """
    nuc_arr = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    nuc_arr = nuc_arr.astype(np.int32, copy=True)

    if whole_cell_masks is not None:
        wc_arr = (
            whole_cell_masks.detach().cpu().numpy()
            if isinstance(whole_cell_masks, torch.Tensor)
            else np.asarray(whole_cell_masks)
        ).astype(np.int32, copy=False)

        if nuc_arr.ndim == 2 and wc_arr.ndim == 2:
            nuc_dil = ndi.binary_dilation(nuc_arr > 0, iterations=max(1, int(guard_dilation_px))) if guard_dilation_px > 0 else (nuc_arr > 0)
            cyto = np.where(nuc_dil, 0, wc_arr).astype(np.int32)
            return nuc_arr, cyto

        if nuc_arr.ndim == 2 and wc_arr.ndim == 3:
            nuc_arr = np.broadcast_to(nuc_arr[None, :, :], wc_arr.shape).copy()
        elif nuc_arr.ndim == 3 and wc_arr.ndim == 2:
            wc_arr = np.broadcast_to(wc_arr[None, :, :], nuc_arr.shape).copy()

        cyto = np.zeros_like(wc_arr, dtype=np.int32)
        for t in range(wc_arr.shape[0]):
            nuc_dil = (
                ndi.binary_dilation(nuc_arr[t] > 0, iterations=int(guard_dilation_px))
                if guard_dilation_px > 0
                else (nuc_arr[t] > 0)
            )
            cyto[t] = np.where(nuc_dil, 0, wc_arr[t])
        return nuc_arr, cyto

    # Dynamic 3D masks without explicit whole_cell_masks: inspect area expansion per track ID
    if nuc_arr.ndim == 3:
        T, H, W = nuc_arr.shape
        out_nuc = nuc_arr.copy()
        out_cyto = np.zeros_like(nuc_arr, dtype=np.int32)
        all_ids = [int(c) for c in np.unique(nuc_arr) if int(c) > 0]
        r_low, r_high = float(area_split_ratios[0]), float(area_split_ratios[1])

        for cid in all_ids:
            pix_t = (nuc_arr == cid).sum(axis=(1, 2))
            nonzero = pix_t[pix_t > 0]
            if len(nonzero) == 0:
                continue
            a_med = float(np.median(nonzero))
            if float(nonzero.max()) >= r_high * max(a_med, 1.0) and np.any(pix_t <= r_low * a_med):
                inter_frames = np.where((pix_t > 0) & (pix_t <= r_low * a_med))[0]
                flash_frames = np.where(pix_t >= r_high * a_med)[0]
                consensus_whole = (nuc_arr[flash_frames] == cid).mean(axis=0) >= 0.5
                for t in range(T):
                    if pix_t[t] == 0:
                        continue
                    if pix_t[t] > r_low * a_med:
                        nearest_t = int(inter_frames[np.argmin(np.abs(inter_frames - t))])
                        nuc_m = nuc_arr[nearest_t] == cid
                        out_nuc[t][out_nuc[t] == cid] = 0
                        out_nuc[t][nuc_m] = cid
                    else:
                        nuc_m = nuc_arr[t] == cid
                    nuc_dil = ndi.binary_dilation(nuc_m, iterations=max(1, int(guard_dilation_px)))
                    cyto_m = consensus_whole & (~nuc_dil)
                    out_cyto[t][cyto_m] = cid

        # Fill remaining non-expanded frames/cells with per-frame neighbor-safe annulus
        for t in range(T):
            if np.any(out_nuc[t] > 0) and not np.any(out_cyto[t] > 0):
                _, cyto_t = _annulus_2d(
                    out_nuc[t],
                    guard_dilation_px=guard_dilation_px,
                    annulus_width_px=annulus_width_px,
                )
                out_cyto[t] = cyto_t
        return out_nuc, out_cyto

    if nuc_arr.ndim == 2:
        return _annulus_2d(
            nuc_arr,
            guard_dilation_px=guard_dilation_px,
            annulus_width_px=annulus_width_px,
        )

    raise ValueError(f"Expected 2D or 3D label mask array, got {nuc_arr.ndim}D.")


def _annulus_2d(
    nuc_2d: np.ndarray,
    guard_dilation_px: int = 1,
    annulus_width_px: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    if not np.any(nuc_2d > 0):
        return nuc_2d.copy(), np.zeros_like(nuc_2d, dtype=np.int32)
    outer = sk_seg.expand_labels(nuc_2d, distance=max(1, int(guard_dilation_px) + int(annulus_width_px)))
    inner = sk_seg.expand_labels(nuc_2d, distance=max(0, int(guard_dilation_px))) if guard_dilation_px > 0 else nuc_2d
    cyto = np.where(inner > 0, 0, outer).astype(np.int32)
    return nuc_2d.copy(), cyto


def segment_isofreq_objects(
    freq_mhz: Union[np.ndarray, torch.Tensor],
    z_score: Union[np.ndarray, torch.Tensor],
    intensity_proj: Optional[Union[np.ndarray, torch.Tensor]] = None,
    z_thresh: float = 5.0,
    freq_cliff_mhz: float = 2.25,
    node_bridge_px: int = 2,
    min_area_px: int = 16,
) -> np.ndarray:
    """
    Segment coherent single-cell objects directly from oscillatory frequency and Z-score
    maps: bridges standing-wave amplitude nodes inside constant-frequency domains while
    cutting across intercellular frequency cliffs (`3x3` span >= `freq_cliff_mhz`).
    """
    f_map = freq_mhz.detach().cpu().numpy() if isinstance(freq_mhz, torch.Tensor) else np.asarray(freq_mhz)
    z_map = z_score.detach().cpu().numpy() if isinstance(z_score, torch.Tensor) else np.asarray(z_score)
    if f_map.ndim == 3:
        f_map = f_map[0]
    if z_map.ndim == 3:
        z_map = z_map[0]
    f_map = f_map.astype(np.float32, copy=False)
    z_map = z_map.astype(np.float32, copy=False)

    active = np.isfinite(f_map) & np.isfinite(z_map) & (z_map >= float(z_thresh))
    if not np.any(active):
        return np.zeros(f_map.shape, dtype=np.int32)

    # Interpolate inactive holes briefly to evaluate frequency continuity
    f_fill = np.where(active, f_map, 0.0)
    k_avg = ndi.uniform_filter(f_fill, size=3, mode="nearest") / np.maximum(
        ndi.uniform_filter(active.astype(np.float32), size=3, mode="nearest"), 1e-6
    )
    f_work = np.where(active, f_map, k_avg)

    f_max = ndi.maximum_filter(f_work, size=3, mode="nearest")
    f_min = ndi.minimum_filter(f_work, size=3, mode="nearest")
    f_span = f_max - f_min
    cliff = f_span >= float(freq_cliff_mhz)

    if int(node_bridge_px) > 0:
        closed = ndi.binary_closing(active, iterations=int(node_bridge_px))
        # Allow closing only across smooth constant-frequency nodes
        bridged = active | (closed & (f_span < 1.5))
    else:
        bridged = active

    separated = bridged & (~cliff)
    # Keep high-Z cliff edge interiors when needed
    lbl, _ = ndi.label(separated)
    if not np.any(lbl > 0):
        lbl, _ = ndi.label(bridged)

    out = np.zeros_like(lbl, dtype=np.int32)
    next_id = 1
    for cid in np.unique(lbl):
        if cid == 0:
            continue
        m = lbl == cid
        if int(m.sum()) >= int(min_area_px):
            out[m] = next_id
            next_id += 1
    return out


def _crofton_perimeter_px(binary_mask: np.ndarray) -> float:
    """Estimate Euclidean perimeter via 4-direction + diagonal Crofton boundary counts."""
    m = binary_mask.astype(np.uint8)
    b_h = int(np.sum(m[:, 1:] != m[:, :-1])) + int(np.sum(m[:, 0])) + int(np.sum(m[:, -1]))
    b_v = int(np.sum(m[1:, :] != m[:-1, :])) + int(np.sum(m[0, :])) + int(np.sum(m[-1, :]))
    b_d1 = int(np.sum(m[1:, 1:] != m[:-1, :-1]))
    b_d2 = int(np.sum(m[1:, :-1] != m[:-1, 1:]))
    # Classic 8-direction Crofton weights for 0/90 and 45/135 lattice spacing
    return float((math.pi / 4.0) * (0.5 * (b_h + b_v) + 0.5 * (b_d1 + b_d2) / math.sqrt(2.0)))


def compute_spatial_coherence_and_geometry(
    cell_df: pd.DataFrame,
    masks: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pixel_um: float = 1.0,
    radius_um: float = 45.0,
    freq_col: str = "freq_mhz_mean",
    stoich_col: Optional[str] = "log2_ED",
    min_stoich_diff: float = 0.38,
    shell_edges_um: Sequence[float] = (0.0, 22.0, 38.0, 56.0, 78.0),
) -> pd.DataFrame:
    """
    Attach Crofton geometry (`area_px`, `perimeter_crofton_px`, `circularity`) when
    `masks` are given, and spatial frequency synchronization metrics (`c_all`,
    `c_aclonal` restricted to `|Delta stoich| > min_stoich_diff`, and radial `r_half_um`).
    """
    out = cell_df.copy()
    if out.empty:
        return out

    if masks is not None:
        lbl = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
        if lbl.ndim == 3:
            lbl = lbl[0]
        areas, perims, circs, cys, cxs = [], [], [], [], []
        id_col = "cell_id" if "cell_id" in out.columns else ("label_id" if "label_id" in out.columns else None)
        for idx, row in out.iterrows():
            cid = int(row[id_col]) if id_col else int(idx) + 1
            m = lbl == cid
            a = int(m.sum())
            if a > 0:
                p = max(_crofton_perimeter_px(m), 1.0)
                c = min(1.0, float((4.0 * math.pi * a) / (p * p)))
                ys, xs = np.where(m)
                cy, cx = float(ys.mean()), float(xs.mean())
            else:
                p, c, cy, cx = np.nan, np.nan, np.nan, np.nan
            areas.append(a)
            perims.append(p)
            circs.append(c)
            cys.append(cy)
            cxs.append(cx)
        if "area_px" not in out.columns:
            out["area_px"] = areas
        out["perimeter_crofton_px"] = perims
        out["circularity"] = circs
        if "centroid_y" not in out.columns:
            out["centroid_y"] = cys
        if "centroid_x" not in out.columns:
            out["centroid_x"] = cxs

    if "centroid_y" not in out.columns or "centroid_x" not in out.columns or freq_col not in out.columns:
        return out

    xy = np.column_stack([out["centroid_x"].to_numpy(float), out["centroid_y"].to_numpy(float)]) * float(pixel_um)
    freqs = out[freq_col].to_numpy(float)
    n = len(out)

    has_stoich = stoich_col is not None and stoich_col in out.columns
    stoich = out[stoich_col].to_numpy(float) if has_stoich else np.zeros(n, dtype=float)

    c_all = np.full(n, np.nan, dtype=np.float32)
    c_aclonal = np.full(n, np.nan, dtype=np.float32)
    n_nbrs = np.zeros(n, dtype=np.int32)
    r_half = np.full(n, np.nan, dtype=np.float32)

    if n >= 2:
        df_scale = max(float(np.nanstd(freqs)), 2.5)
        dist = np.hypot(xy[:, 0:1] - xy[:, 0:1].T, xy[:, 1:2] - xy[:, 1:2].T)
        valid_f = np.isfinite(freqs)

        for i in range(n):
            if not valid_f[i]:
                continue
            nbr = valid_f & (dist[i] > 0.0) & (dist[i] <= float(radius_um))
            n_nbrs[i] = int(nbr.sum())
            if not np.any(nbr):
                continue
            sim = np.exp(-np.abs(freqs[nbr] - freqs[i]) / df_scale)
            c_all[i] = float(np.mean(sim))

            if has_stoich and np.isfinite(stoich[i]):
                ac_mask = nbr & np.isfinite(stoich) & (np.abs(stoich - stoich[i]) > float(min_stoich_diff))
                if np.any(ac_mask):
                    c_aclonal[i] = float(np.mean(np.exp(-np.abs(freqs[ac_mask] - freqs[i]) / df_scale)))

            # Radial half-decay across shells
            edges = list(shell_edges_um)
            base_sim = c_all[i]
            r_h = float(edges[-1])
            for e0, e1 in zip(edges[:-1], edges[1:]):
                sh = valid_f & (dist[i] > float(e0)) & (dist[i] <= float(e1))
                if np.any(sh):
                    sh_sim = float(np.mean(np.exp(-np.abs(freqs[sh] - freqs[i]) / df_scale)))
                    if sh_sim <= 0.5 * max(base_sim, 1e-6):
                        r_h = 0.5 * (float(e0) + float(e1))
                        break
            r_half[i] = r_h

    out["n_neighbors"] = n_nbrs
    out["c_all"] = c_all
    out["c_aclonal"] = c_aclonal
    out["r_half_um"] = r_half
    return out


def segment_isofreq_objects_3d(
    freq_mhz: Union[np.ndarray, torch.Tensor],
    z_score: Union[np.ndarray, torch.Tensor],
    carrier_channel: int = 0,
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    z_thresh: float = 5.0,
    freq_cliff_mhz: float = 2.25,
    node_bridge_um: float = 1.8,
    min_voxels: int = 20,
    max_domain_radius_um: Optional[float] = 16.0,
) -> np.ndarray:
    """
    Anisotropic 3D `(Z, Y, X)` iso-frequency domain segmentation: separates adjacent or
    axially stacked oscillatory domains across frequency cliffs (`freq_cliff_mhz`) while
    preserving hollow-nucleus perinuclear rings and bridging standing-wave nodes in XY.
    """
    f_arr = freq_mhz.detach().cpu().numpy() if isinstance(freq_mhz, torch.Tensor) else np.asarray(freq_mhz)
    z_arr = z_score.detach().cpu().numpy() if isinstance(z_score, torch.Tensor) else np.asarray(z_score)
    if f_arr.ndim == 4:
        f_arr = f_arr[min(int(carrier_channel), f_arr.shape[0] - 1)]
    if z_arr.ndim == 4:
        z_arr = z_arr[min(int(carrier_channel), z_arr.shape[0] - 1)]
    if f_arr.ndim != 3:
        raise ValueError(f"Expected 3D (Z, Y, X) or 4D (C, Z, Y, X) array, got shape {f_arr.shape}")

    f_map = f_arr.astype(np.float32, copy=False)
    z_map = z_arr.astype(np.float32, copy=False)
    Z, _, _ = f_map.shape
    dz, dy, dx = [max(float(v), 1e-3) for v in voxel_um]

    active = np.isfinite(f_map) & np.isfinite(z_map) & (z_map >= float(z_thresh))
    if not np.any(active):
        return np.zeros(f_map.shape, dtype=np.int32)

    kz = 3 if Z >= 3 else 1
    win_size = (kz, 3, 3)

    f_fill = np.where(active, f_map, 0.0)
    k_avg = ndi.uniform_filter(f_fill, size=win_size, mode="nearest") / np.maximum(
        ndi.uniform_filter(active.astype(np.float32), size=win_size, mode="nearest"), 1e-6
    )
    f_work = np.where(active, f_map, k_avg)

    f_span = ndi.maximum_filter(f_work, size=win_size, mode="nearest") - ndi.minimum_filter(
        f_work, size=win_size, mode="nearest"
    )

    it_xy = max(0, min(4, int(round(float(node_bridge_um) / max(dy, dx)))))
    if it_xy > 0:
        if dz > 1.5 * max(dy, dx):
            # Per-slice XY closing avoids artificially bridging distant cells across coarse Z spacing
            closed = np.stack([ndi.binary_closing(active[z], iterations=it_xy) for z in range(Z)], axis=0)
        else:
            closed = ndi.binary_closing(active, iterations=it_xy)
        bridged = active | (closed & (f_span < 0.75 * float(freq_cliff_mhz)))
    else:
        bridged = active

    separated = bridged & (f_span < float(freq_cliff_mhz))
    lbl, _ = ndi.label(separated)
    if not np.any(lbl > 0):
        lbl, _ = ndi.label(bridged)

    # Gently split oversized touching equal-frequency domains while keeping hollow-nucleus rings intact
    if max_domain_radius_um is not None and float(max_domain_radius_um) > 0:
        r_max = float(max_domain_radius_um)
        voxel_vol = dz * dy * dx
        max_vox = max(int(min_voxels) * 2, int(round((4.0 / 3.0 * math.pi * (r_max**3) * 2.5) / voxel_vol)))
        min_peak_um = max(3.0, 0.7 * r_max)
        fp_size = (
            max(1, min(Z, int(round(min_peak_um / dz)) * 2 + 1)),
            max(3, int(round(min_peak_um / dy)) * 2 + 1),
            max(3, int(round(min_peak_um / dx)) * 2 + 1),
        )

        refined = lbl.copy()
        next_new_id = int(lbl.max()) + 1
        for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
            cmask = lbl == cid
            if int(cmask.sum()) <= max_vox:
                continue
            filled = np.stack([ndi.binary_fill_holes(cmask[z]) for z in range(Z)], axis=0)
            dist = ndi.distance_transform_edt(filled, sampling=(dz, dy, dx))
            lmax = (dist == ndi.maximum_filter(dist, size=fp_size)) & filled & (dist >= min(dz, max(dy, dx)))
            markers, n_mark = ndi.label(lmax)
            if n_mark > 1:
                ws = sk_seg.watershed(-dist, markers=markers, mask=cmask)
                refined[cmask] = 0
                for sub_id in [int(s) for s in np.unique(ws) if int(s) > 0]:
                    refined[ws == sub_id] = next_new_id
                    next_new_id += 1
        lbl = refined

    out = np.zeros_like(lbl, dtype=np.int32)
    next_id = 1
    for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
        m = lbl == cid
        if int(m.sum()) >= int(min_voxels):
            out[m] = next_id
            next_id += 1
    return out


def track_isofreq_domains_4d(
    window_masks: Sequence[Union[np.ndarray, torch.Tensor]],
    window_freqs: Sequence[Union[np.ndarray, torch.Tensor]],
    window_times_s: Sequence[float],
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    max_disp_um: float = 12.0,
    max_df_mhz: float = 3.5,
    max_gap_windows: int = 2,
) -> Tuple[List[np.ndarray], pd.DataFrame]:
    """
    Track 3D iso-frequency domains across temporal windows in 4D `(z_um, y_um, x_um, freq_mhz)`
    feature space using Hungarian matching (`linear_sum_assignment`) with bounded gap closing.

    Returns `(relabeled_masks_list, tracks_df)`.
    """
    n_win = len(window_masks)
    if n_win == 0:
        return [], pd.DataFrame()

    dz, dy, dx = [float(v) for v in voxel_um]
    masks_np = [
        (m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)).astype(np.int32, copy=False)
        for m in window_masks
    ]
    freqs_np = [
        (f.detach().cpu().numpy() if isinstance(f, torch.Tensor) else np.asarray(f)).astype(np.float32, copy=False)
        for f in window_freqs
    ]

    # Extract per-window centroids and median carrier frequencies
    win_objects: List[List[Dict[str, Any]]] = []
    for w_idx in range(n_win):
        lbl = masks_np[w_idx]
        f_arr = freqs_np[w_idx]
        if f_arr.ndim == 4:
            f_arr = f_arr[0]
        objs: List[Dict[str, Any]] = []
        for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
            m = lbl == cid
            zs, ys, xs = np.where(m)
            f_vals = f_arr[m]
            fin = np.isfinite(f_vals)
            f_med = float(np.median(f_vals[fin])) if np.any(fin) else np.nan
            objs.append(
                {
                    "local_id": cid,
                    "z_um": float(zs.mean()) * dz,
                    "y_um": float(ys.mean()) * dy,
                    "x_um": float(xs.mean()) * dx,
                    "freq_mhz": f_med,
                    "n_vox": int(len(zs)),
                }
            )
        win_objects.append(objs)

    # Active tracks state: tid -> list of observation dicts
    next_tid = 1
    tracks: Dict[int, List[Dict[str, Any]]] = {}
    last_seen_win: Dict[int, int] = {}
    win_local_to_tid: List[Dict[int, int]] = [{} for _ in range(n_win)]

    for o in win_objects[0]:
        tid = next_tid
        next_tid += 1
        tracks[tid] = [{"win": 0, **o}]
        last_seen_win[tid] = 0
        win_local_to_tid[0][o["local_id"]] = tid

    r_max = max(float(max_disp_um), 1e-3)
    f_max = max(float(max_df_mhz), 1e-3)
    big_cost = 1e6

    for w_idx in range(1, n_win):
        objs = win_objects[w_idx]
        if not objs:
            continue
        eligible_tids = [
            tid for tid, lw in last_seen_win.items() if (w_idx - lw) <= (int(max_gap_windows) + 1)
        ]
        if not eligible_tids:
            for o in objs:
                tid = next_tid
                next_tid += 1
                tracks[tid] = [{"win": w_idx, **o}]
                last_seen_win[tid] = w_idx
                win_local_to_tid[w_idx][o["local_id"]] = tid
            continue

        cost = np.full((len(eligible_tids), len(objs)), big_cost, dtype=np.float64)
        for ti, tid in enumerate(eligible_tids):
            prev = tracks[tid][-1]
            for oi, o in enumerate(objs):
                dr = math.sqrt(
                    (o["z_um"] - prev["z_um"]) ** 2
                    + (o["y_um"] - prev["y_um"]) ** 2
                    + (o["x_um"] - prev["x_um"]) ** 2
                )
                df = abs(o["freq_mhz"] - prev["freq_mhz"]) if (np.isfinite(o["freq_mhz"]) and np.isfinite(prev["freq_mhz"])) else 0.0
                if dr <= r_max and df <= f_max:
                    cost[ti, oi] = math.sqrt((dr / r_max) ** 2 + (df / f_max) ** 2)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_objs = set()
        for r_i, c_i in zip(row_ind, col_ind):
            if cost[r_i, c_i] <= math.sqrt(2.0):
                tid = eligible_tids[r_i]
                o = objs[c_i]
                tracks[tid].append({"win": w_idx, **o})
                last_seen_win[tid] = w_idx
                win_local_to_tid[w_idx][o["local_id"]] = tid
                matched_objs.add(c_i)

        for oi, o in enumerate(objs):
            if oi not in matched_objs:
                tid = next_tid
                next_tid += 1
                tracks[tid] = [{"win": w_idx, **o}]
                last_seen_win[tid] = w_idx
                win_local_to_tid[w_idx][o["local_id"]] = tid

    relabeled: List[np.ndarray] = []
    for w_idx in range(n_win):
        src = masks_np[w_idx]
        dst = np.zeros_like(src, dtype=np.int32)
        for lid, tid in win_local_to_tid[w_idx].items():
            dst[src == lid] = tid
        relabeled.append(dst)

    rows: List[Dict[str, Any]] = []
    for tid in sorted(tracks.keys()):
        obs = tracks[tid]
        fs = [o["freq_mhz"] for o in obs if np.isfinite(o["freq_mhz"])]
        zs = [o["z_um"] for o in obs]
        ys = [o["y_um"] for o in obs]
        xs = [o["x_um"] for o in obs]
        vox = [o["n_vox"] for o in obs]
        t_first = float(window_times_s[obs[0]["win"]]) if obs[0]["win"] < len(window_times_s) else float(obs[0]["win"])
        t_last = float(window_times_s[obs[-1]["win"]]) if obs[-1]["win"] < len(window_times_s) else float(obs[-1]["win"])
        disp_xy = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        disp_3d = math.sqrt((zs[-1] - zs[0]) ** 2 + disp_xy**2)
        f_drift = (fs[-1] - fs[0]) if len(fs) >= 2 else 0.0
        rows.append(
            {
                "track_id": int(tid),
                "n_windows": int(len(obs)),
                "alive_frac": float(len(obs)) / float(n_win),
                "first_time_s": t_first,
                "last_time_s": t_last,
                "freq_med_mhz": float(np.median(fs)) if fs else np.nan,
                "freq_drift_mhz": float(f_drift),
                "disp_3d_um": float(disp_3d),
                "disp_xy_um": float(disp_xy),
                "mean_voxels": float(np.mean(vox)),
                "centroid_z_um": float(np.mean(zs)),
                "centroid_y_um": float(np.mean(ys)),
                "centroid_x_um": float(np.mean(xs)),
            }
        )

    return relabeled, pd.DataFrame(rows)
