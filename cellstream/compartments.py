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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    """Compatibility wrapper forwarding to `cellstream.workflows.opto_triage.partition_dmd_zones`."""
    from .workflows.opto_triage import partition_dmd_zones as _impl

    return _impl(label_mask=label_mask, dmd_roi_mask=dmd_roi_mask, guard_dilation_px=guard_dilation_px)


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


def compute_signed_boundary_distance(
    masks: Union[np.ndarray, torch.Tensor],
    *,
    max_exterior_px: int = 0,
    valid_box: Optional[Tuple[int, int, int, int]] = None,
    border_margin_px: int = 0,
    min_object_area_px: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a touching-cell-safe 2D signed Euclidean boundary-distance map `signed_dist`
    and Voronoi-clipped label ownership map `owner_labels` for any 2D `(Y, X)` mask:
      - `signed_dist > 0` inside segmented objects (`+1.0` at each object's own perimeter,
        increasing toward the deep interior; adjacent touching labels never fuse).
      - `signed_dist < 0` in background (`-1.0` at immediate 1-px exterior neighbor),
        assigned to the nearest object ID up to `max_exterior_px` via Voronoi `expand_labels`.

    Preserves original positive label IDs so downstream tables join 1-to-1 across shells.
    Returns `(clean_masks, signed_dist_float32, owner_labels_int32)`.
    """
    lbl = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    if lbl.ndim == 3:
        lbl = lbl[lbl.shape[0] // 2]
    if lbl.ndim != 2:
        raise ValueError(f"Expected 2D (Y, X) integer label mask, got shape {lbl.shape}.")
    lbl = lbl.astype(np.int32, copy=False)
    H, W = lbl.shape

    by0, by1, bx0, bx1 = 0, H, 0, W
    if valid_box is not None:
        vy0, vy1, vx0, vx1 = [int(v) for v in valid_box]
        by0, by1 = max(by0, vy0), min(by1, vy1)
        bx0, bx1 = max(bx0, vx0), min(bx1, vx1)
    if int(border_margin_px) > 0:
        m_px = int(border_margin_px)
        by0 = max(by0, m_px)
        by1 = min(by1, H - m_px)
        bx0 = max(bx0, m_px)
        bx1 = min(bx1, W - m_px)

    clean = np.zeros((H, W), dtype=np.int32)
    d_in = np.zeros((H, W), dtype=np.float32)
    min_a = max(1, int(min_object_area_px))

    slices = ndi.find_objects(lbl)
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sy, sx = slc
        if (valid_box is not None or int(border_margin_px) > 0) and (
            sy.start < by0 or sy.stop > by1 or sx.start < bx0 or sx.stop > bx1
        ):
            continue
        # Pad local bbox by 1 px so objects touching FOV edges get exact EDT to image border
        y0 = max(0, sy.start - 1)
        y1 = min(H, sy.stop + 1)
        x0 = max(0, sx.start - 1)
        x1 = min(W, sx.stop + 1)
        sub = lbl[y0:y1, x0:x1] == cid
        if int(sub.sum()) < min_a:
            continue
        edt = ndi.distance_transform_edt(sub).astype(np.float32)
        clean[y0:y1, x0:x1][sub] = cid
        d_in[y0:y1, x0:x1][sub] = edt[sub]

    ext_px = max(0, int(math.ceil(float(max_exterior_px))))
    if ext_px > 0 and np.any(clean > 0):
        owner = sk_seg.expand_labels(clean, distance=ext_px).astype(np.int32)
        d_out = ndi.distance_transform_edt(clean == 0).astype(np.float32)
        signed_dist = np.where(clean > 0, d_in, -d_out).astype(np.float32)
    else:
        owner = clean.copy()
        if np.any(clean > 0):
            d_out = ndi.distance_transform_edt(clean == 0).astype(np.float32)
            signed_dist = np.where(clean > 0, d_in, -d_out).astype(np.float32)
        else:
            signed_dist = d_in

    return clean, signed_dist, owner


def _filter_labels_min_pixels(label_img: np.ndarray, min_pixels: int) -> np.ndarray:
    """Zero out any positive label ID in `label_img` with fewer than `min_pixels` pixels."""
    mp = max(1, int(min_pixels))
    if mp <= 1 or not np.any(label_img > 0):
        return label_img
    max_id = int(label_img.max())
    counts = np.bincount(label_img.ravel(), minlength=max_id + 1)
    keep = counts >= mp
    keep[0] = False
    return np.where(keep[label_img], label_img, 0).astype(np.int32)


def build_boundary_shells(
    masks: Union[np.ndarray, torch.Tensor],
    shells: Mapping[str, Tuple[Optional[float], Optional[float]]],
    *,
    min_shell_area_px: int = 10,
    min_object_area_px: int = 1,
    valid_box: Optional[Tuple[int, int, int, int]] = None,
    border_margin_px: int = 0,
    fallback_shells: Optional[Mapping[str, float]] = None,
    return_distance_map: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], np.ndarray]]:
    """
    Slice any 2D `(Y, X)` segmentation mask (nuclei, Cellpose somas, or Auto-FM domains)
    into named concentric boundary-distance shells `dict[str, np.ndarray]` preserving
    original label IDs so the returned dictionary plugs directly into
    `cs.fft.process_image_cellstreams(..., masks=shells)` or
    `cs.cwt.process_cwt_image_cellstreams(..., masks=shells)`.

    Signed distance convention (in pixels):
      - `(0, None)`           : full object interior (`d > 0`)
      - `(r_in, None)`        : eroded interior core (`d >= r_in`, e.g. `(8, None)`)
      - `(r_lo, r_hi)` (`>=0`): inner cortical/nuclear rim (`max(1, r_lo) <= d < r_hi`)
      - `(-r_out, 0)`         : Voronoi-safe immediate outer halo (`-r_out <= d < 0`, i.e. `1..r_out px` outside)
      - `(-r_far, -r_guard)`  : jiggle-buffered exterior annulus (`-r_far <= d < -r_guard`, i.e. `(r_guard+1)..r_far px` outside)
    """
    max_ext = 0.0
    for lo, hi in shells.values():
        if lo is not None and float(lo) < 0.0:
            max_ext = max(max_ext, -float(lo))
        if hi is not None and float(hi) < 0.0:
            max_ext = max(max_ext, -float(hi))

    clean, signed_d, owner = compute_signed_boundary_distance(
        masks,
        max_exterior_px=int(math.ceil(max_ext)),
        valid_box=valid_box,
        border_margin_px=border_margin_px,
        min_object_area_px=min_object_area_px,
    )

    out_shells: Dict[str, np.ndarray] = {}
    fb_map = dict(fallback_shells or {})

    for name, (lo, hi) in shells.items():
        if lo is None and hi is None:
            sel = owner > 0
        elif hi is None:
            lo_f = float(lo)
            if lo_f <= 0.0 and abs(lo_f) < 1e-9:
                sel = clean > 0
            elif lo_f > 0.0:
                sel = (clean > 0) & (signed_d >= lo_f)
            else:
                sel = (owner > 0) & (signed_d >= lo_f)
        elif lo is None:
            hi_f = float(hi)
            sel = (owner > 0) & (signed_d < hi_f)
        else:
            lo_f, hi_f = float(lo), float(hi)
            if lo_f >= 0.0 and hi_f > 0.0:
                eff_lo = max(1.0, lo_f) if lo_f <= 1.0 else lo_f
                sel = (clean > 0) & (signed_d >= eff_lo) & (signed_d < hi_f)
            elif lo_f < 0.0 and hi_f <= 0.0:
                # Exterior ring: e.g. (-4, 0) -> 1..4 px outside (-4 <= -d_out < 0);
                # (-14, -4) -> 5..14 px outside (-14 <= -d_out < -4)
                sel = (clean == 0) & (owner > 0) & (signed_d >= lo_f) & (signed_d < hi_f)
            else:
                sel = (owner > 0) & (signed_d >= lo_f) & (signed_d < hi_f)

        raw_sh = np.where(sel, owner if (lo is None or float(lo) < 0.0) else clean, 0).astype(np.int32)
        filt_sh = _filter_labels_min_pixels(raw_sh, min_shell_area_px)

        if name in fb_map and np.any(clean > 0):
            fb_r = float(fb_map[name])
            max_id = int(clean.max())
            present_clean = np.bincount(clean.ravel(), minlength=max_id + 1) > 0
            present_sh = np.bincount(filt_sh.ravel(), minlength=max_id + 1) >= max(1, int(min_shell_area_px))
            missing_ids = np.where(present_clean & (~present_sh))[0]
            missing_ids = missing_ids[missing_ids > 0]
            if len(missing_ids) > 0:
                fb_sel = (clean > 0) & (signed_d >= fb_r) & np.isin(clean, missing_ids)
                fb_cand = _filter_labels_min_pixels(np.where(fb_sel, clean, 0).astype(np.int32), min_shell_area_px)
                filt_sh = np.where(filt_sh > 0, filt_sh, fb_cand).astype(np.int32)

        out_shells[str(name)] = filt_sh

    if return_distance_map:
        return out_shells, signed_d
    return out_shells


def build_erosion_cascade(
    masks: Union[np.ndarray, torch.Tensor],
    erosions_px: Sequence[float] = (0, 3, 6, 9),
    *,
    min_area_px: int = 30,
    valid_box: Optional[Tuple[int, int, int, int]] = None,
    border_margin_px: int = 0,
    prefix: str = "erode_",
) -> Dict[str, np.ndarray]:
    """
    Build an erosion robustness cascade `dict[str, np.ndarray]` across any 2D `(Y, X)`
    mask (nuclei, whole-cell somas, or Auto-FM domains) to test whether wave coupling
    plateaus cleanly into the interior vs. collapsing away from an edge-motion / neighbor
    PSF-bleed rim.

    Note: `fallback` is intentionally disabled here—cells that erode below `min_area_px`
    at depth `r` drop out (`0` -> `NaN`) at that tier rather than silently copying a
    shallower erosion mask, preventing artificial flat plateaus on small objects.
    """
    shell_specs: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for r in erosions_px:
        r_f = float(r)
        if r_f < 0.0:
            raise ValueError(f"erosions_px values must be >= 0, got {r}.")
        lbl_r = f"{int(r_f)}px" if abs(r_f - round(r_f)) < 1e-6 else f"{r_f:g}px"
        shell_specs[f"{prefix}{lbl_r}"] = (r_f, None)

    return build_boundary_shells(
        masks,
        shell_specs,
        min_shell_area_px=min_area_px,
        min_object_area_px=min_area_px,
        valid_box=valid_box,
        border_margin_px=border_margin_px,
        fallback_shells=None,
        return_distance_map=False,
    )


def build_nuclear_compartments(
    nuclear_masks: Union[np.ndarray, torch.Tensor],
    *,
    core_erosion_px: int = 8,
    fallback_core_px: Optional[int] = 5,
    fallback_trigger_area_px: int = 120,
    min_nuc_area_px: int = 120,
    min_core_area_px: int = 30,
    outer_rim_px: int = 4,
    cyto_guard_px: int = 4,
    cyto_width_px: int = 10,
    valid_box: Optional[Tuple[int, int, int, int]] = None,
    border_margin_px: int = 8,
    return_info: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], np.ndarray, pd.DataFrame]]:
    """
    Preset concentric anatomical compartment builder for nuclear-localized wave assays,
    built on `build_boundary_shells`:
      - `nuc_whole`    : full validated nucleus (`area >= min_nuc_area_px`)
      - `nuc_core`     : deep eroded nuclear interior (`d >= core_erosion_px`, with optional
                         per-nucleus fallback to `fallback_core_px` when deep core `< fallback_trigger_area_px`)
      - `nuc_rim_in`   : complementary inner nuclear rim (`nuc_whole & ~nuc_core`)
      - `nuc_rim_out`  : immediate outer nuclear-envelope jiggle zone (`1..outer_rim_px` outside)
      - `cyto_annulus` : jiggle-buffered Voronoi-safe cytoplasmic ring
                         (`(cyto_guard_px + 1)..(cyto_guard_px + cyto_width_px)` outside)
    """
    c_er = max(1, int(core_erosion_px))
    o_rm = max(1, int(outer_rim_px))
    c_gd = max(0, int(cyto_guard_px))
    c_wd = max(1, int(cyto_width_px))

    specs: Dict[str, Tuple[Optional[float], Optional[float]]] = {
        "nuc_whole": (0.0, None),
        "nuc_core": (float(c_er), None),
        "nuc_rim_in": (1.0, float(c_er)),
        "nuc_rim_out": (-float(o_rm), 0.0),
        "cyto_annulus": (-float(c_gd + c_wd), -float(c_gd)),
    }
    shells, signed_d = build_boundary_shells(
        nuclear_masks,
        specs,
        min_shell_area_px=min_core_area_px,
        min_object_area_px=min_nuc_area_px,
        valid_box=valid_box,
        border_margin_px=border_margin_px,
        fallback_shells=None,
        return_distance_map=True,
    )

    nuc_whole = shells["nuc_whole"]
    nuc_core = shells["nuc_core"]
    max_id = int(nuc_whole.max()) if np.any(nuc_whole > 0) else 0
    used_fb_ids: set[int] = set()

    if fallback_core_px is not None and int(fallback_core_px) < c_er and max_id > 0:
        fb_px = max(1, int(fallback_core_px))
        whole_cnts = np.bincount(nuc_whole.ravel(), minlength=max_id + 1)
        core_cnts = np.bincount(nuc_core.ravel(), minlength=max_id + 1)
        need_fb = np.where((whole_cnts >= min_nuc_area_px) & (core_cnts < max(min_core_area_px, int(fallback_trigger_area_px))))[0]
        need_fb = need_fb[need_fb > 0]
        if len(need_fb) > 0:
            fb_sel = (nuc_whole > 0) & (signed_d >= float(fb_px)) & np.isin(nuc_whole, need_fb)
            fb_mask = _filter_labels_min_pixels(np.where(fb_sel, nuc_whole, 0).astype(np.int32), min_core_area_px)
            fb_cnts = np.bincount(fb_mask.ravel(), minlength=max_id + 1)
            rescued = [int(cid) for cid in need_fb.tolist() if fb_cnts[cid] >= min_core_area_px]
            if rescued:
                used_fb_ids.update(rescued)
                replace_px = np.isin(nuc_whole, rescued)
                nuc_core = np.where(replace_px, fb_mask, nuc_core).astype(np.int32)

    # Drop any nucleus that could not form a valid core even after fallback so all compartments share valid nuclei
    if max_id > 0:
        valid_core_ids = np.where(np.bincount(nuc_core.ravel(), minlength=max_id + 1) >= min_core_area_px)[0]
        valid_core_ids = valid_core_ids[valid_core_ids > 0]
        keep_lut = np.zeros(max_id + 1, dtype=bool)
        keep_lut[valid_core_ids] = True
        nuc_whole = np.where(keep_lut[nuc_whole], nuc_whole, 0).astype(np.int32)
        nuc_core = np.where(keep_lut[nuc_core], nuc_core, 0).astype(np.int32)
        shells["nuc_rim_out"] = np.where(keep_lut[shells["nuc_rim_out"]], shells["nuc_rim_out"], 0).astype(np.int32)
        shells["cyto_annulus"] = np.where(keep_lut[shells["cyto_annulus"]], shells["cyto_annulus"], 0).astype(np.int32)

    # Keep nuc_rim_in as the exact complement of nuc_core inside nuc_whole
    shells["nuc_whole"] = nuc_whole
    shells["nuc_core"] = nuc_core
    shells["nuc_rim_in"] = np.where((nuc_whole > 0) & (nuc_core == 0), nuc_whole, 0).astype(np.int32)

    if not return_info:
        return shells

    rows: List[Dict[str, Any]] = []
    if max_id > 0:
        w_cnt = np.bincount(nuc_whole.ravel(), minlength=max_id + 1)
        c_cnt = np.bincount(nuc_core.ravel(), minlength=max_id + 1)
        ri_cnt = np.bincount(shells["nuc_rim_in"].ravel(), minlength=max_id + 1)
        cy_cnt = np.bincount(shells["cyto_annulus"].ravel(), minlength=max_id + 1)
        for cid in np.where(w_cnt > 0)[0].tolist():
            if cid <= 0:
                continue
            is_fb = cid in used_fb_ids
            rows.append(
                {
                    "cell_id": int(cid),
                    "whole_area_px": int(w_cnt[cid]),
                    "core_area_px": int(c_cnt[cid]),
                    "rim_in_area_px": int(ri_cnt[cid]),
                    "cyto_annulus_area_px": int(cy_cnt[cid]),
                    "core_erosion_px_used": int(fallback_core_px) if (is_fb and fallback_core_px is not None) else c_er,
                    "used_fallback_core": bool(is_fb),
                }
            )
    return shells, signed_d, pd.DataFrame(rows)


def compute_boundary_profile(
    feature_maps: Mapping[str, Any],
    masks: Union[np.ndarray, torch.Tensor],
    *,
    dist_range_px: Tuple[int, int] = (-12, 20),
    carrier_index: Optional[int] = None,
    channel_names: Optional[Sequence[str]] = None,
    cell_ids: Optional[Sequence[int]] = None,
    mean_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pixel_um: Optional[float] = None,
    min_bin_pixels: int = 20,
) -> pd.DataFrame:
    """
    Compute a channel-agnostic 1-pixel signed boundary-distance spatial lock-in profile
    across `dist_range_px = (-max_out_px, +max_in_px)` for any 2D mask (nuclear, soma,
    or Auto-FM domain) from `generate_vocoder_features(..., carrier_lock_outputs=True)`
    or `query_fft_features(..., lock_in=True)` outputs.

    Evaluates exact OLS carrier-weighted coupling `lock_in_kx_pct` (`100 * X_cw / A_car,cw`),
    dual-phase coupling `lock_in_dual_pct` (`100 * hypot(X_cw, Y_cw) / A_car,cw`),
    phase angle (`deg`), median pixel `lock_in_z`, and optional intensity + Sobel edge
    gradient `grad_adu_per_px` when `mean_image` `(C, Y, X)` is provided.
    """
    attrs = feature_maps.get("_attrs") if isinstance(feature_maps.get("_attrs"), dict) else {}
    car_idx = int(
        carrier_index
        if carrier_index is not None
        else attrs.get("carrier_channel", attrs.get("carrier_index", 0))
    )

    amp_t = feature_maps.get("amp_phys_locked")
    if amp_t is None:
        amp_t = feature_maps.get("queried_amplitude", feature_maps.get("amp_phys"))
    car_t = feature_maps.get("amp_phys", amp_t)
    lx_t = feature_maps.get("lock_in_x")
    ly_t = feature_maps.get("lock_in_y")
    lz_t = feature_maps.get("lock_in_z")
    if car_t is None or lx_t is None or ly_t is None:
        raise ValueError(
            "feature_maps must contain Cartesian lock-in tensors ('lock_in_x', 'lock_in_y') and amplitude "
            "(from `generate_vocoder_features(..., carrier_lock_outputs=True)` or `query_fft_features(..., lock_in=True)`)."
        )

    car_np = car_t.detach().cpu().numpy() if isinstance(car_t, torch.Tensor) else np.asarray(car_t)
    amp_np = amp_t.detach().cpu().numpy() if isinstance(amp_t, torch.Tensor) else np.asarray(amp_t)
    lx_np = lx_t.detach().cpu().numpy() if isinstance(lx_t, torch.Tensor) else np.asarray(lx_t)
    ly_np = ly_t.detach().cpu().numpy() if isinstance(ly_t, torch.Tensor) else np.asarray(ly_t)
    lz_np = (lz_t.detach().cpu().numpy() if isinstance(lz_t, torch.Tensor) else np.asarray(lz_t)) if lz_t is not None else None

    C, H, W = lx_np.shape
    car_ch = min(max(0, car_idx), C - 1)
    ch_names = list(channel_names) if (channel_names is not None and len(channel_names) == C) else [f"channel_{c}" for c in range(C)]

    d_lo, d_hi = int(dist_range_px[0]), int(dist_range_px[1])
    max_out = max(0, -d_lo)
    clean, signed_d, owner = compute_signed_boundary_distance(masks, max_exterior_px=max_out)
    if not np.any(clean > 0):
        return pd.DataFrame()

    if cell_ids is not None:
        keep_set = [int(c) for c in cell_ids if int(c) > 0]
        if not keep_set:
            return pd.DataFrame()
        in_scope = np.isin(owner, keep_set)
    else:
        in_scope = owner > 0

    mean_np: Optional[np.ndarray] = None
    grad_np: Optional[np.ndarray] = None
    if mean_image is not None:
        m_arr = mean_image.detach().cpu().numpy() if isinstance(mean_image, torch.Tensor) else np.asarray(mean_image)
        if m_arr.ndim == 2:
            m_arr = m_arr[None, :, :]
        mean_np = m_arr.astype(np.float32, copy=False)
        grad_np = np.stack(
            [
                np.hypot(ndi.sobel(mean_np[c], axis=0) / 8.0, ndi.sobel(mean_np[c], axis=1) / 8.0)
                for c in range(min(C, mean_np.shape[0]))
            ],
            axis=0,
        )

    eff_px_um = float(pixel_um) if (pixel_um is not None and float(pixel_um) > 0.0) else None
    if eff_px_um is None and isinstance(attrs.get("acquisition"), dict):
        vx = (attrs["acquisition"].get("voxel_um") or {}).get("x")
        if vx is not None and float(vx) > 0.0:
            eff_px_um = float(vx)

    car_2d = car_np[car_ch]
    rows: List[Dict[str, Any]] = []
    for b in range(d_lo, d_hi + 1):
        if b == 0:
            continue
        if b > 0:
            m = in_scope & (clean > 0) & (np.ceil(signed_d).astype(np.int32) == b)
            r_px = float(b) - 0.5
        else:
            m = in_scope & (clean == 0) & (np.ceil(-signed_d).astype(np.int32) == (-b))
            r_px = float(b) + 0.5
        n_px = int(m.sum())
        if n_px < max(1, int(min_bin_pixels)):
            continue

        w_car = np.maximum(car_2d[m].astype(np.float64), 1e-6)
        car_cw = float(np.average(car_2d[m].astype(np.float64), weights=w_car))
        denom = max(car_cw, 1e-6)

        for c in range(C):
            x_cw = float(np.average(lx_np[c][m].astype(np.float64), weights=w_car))
            y_cw = float(np.average(ly_np[c][m].astype(np.float64), weights=w_car))
            r_cw = math.hypot(x_cw, y_cw)
            rec: Dict[str, Any] = {
                "signed_dist_px": r_px,
                "bin_index": int(b),
                "channel": ch_names[c],
                "channel_index": int(c),
                "n_pixels": n_px,
                "carrier_amp_cw": car_cw,
                "locked_amp_mean": float(np.mean(amp_np[c][m])),
                "lock_in_x_cw": x_cw,
                "lock_in_y_cw": y_cw,
                "lock_in_amp_cw": r_cw,
                "lock_in_kx_pct": 100.0 * x_cw / denom,
                "lock_in_dual_pct": 100.0 * r_cw / denom,
                "lock_in_phase_deg": math.degrees(math.atan2(y_cw, x_cw)),
            }
            if eff_px_um is not None:
                rec["signed_dist_um"] = r_px * eff_px_um
            if lz_np is not None:
                rec["lock_in_z_median"] = float(np.median(lz_np[c][m]))
            if mean_np is not None and c < mean_np.shape[0]:
                rec["mean_adu"] = float(np.mean(mean_np[c][m]))
            if grad_np is not None and c < grad_np.shape[0]:
                rec["grad_adu_per_px"] = float(np.mean(grad_np[c][m]))
            rows.append(rec)

    return pd.DataFrame(rows)


def compute_compartment_qc_metrics(
    masks: Union[np.ndarray, torch.Tensor],
    mean_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    *,
    signal_channel: int = 0,
    pre_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    post_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    core_erosion_px: int = 5,
    cyto_guard_px: int = 4,
    cyto_width_px: int = 10,
    halo_ring_px: int = 8,
) -> pd.DataFrame:
    """
    Compute continuous, magnification-transparent morphological, partitioning, and
    physical stability QC metrics per segmented object (`cell_id >= 1`) without
    hardcoding construct-specific pass/fail cutoffs:
      - `area_px`, `core_area_px`, `perimeter_crofton_px`, `circularity`, `solidity`
      - When `mean_image` is supplied: `core_mean_adu`, `rim_in_mean_adu`, `annulus_mean_adu`,
        `dome_ratio` (`(core - bg) / (rim_in - bg)`, flagging rounded 3D mitotic spheres),
        `interior_to_annulus_ratio` (`nuc_to_cyto` enrichment on nuclear masks),
        and `neighbor_halo_contrast` (`core_med / exterior_p95`, flagging PSF bleed-in).
      - When registered `pre_image` and `post_image` epoch averages are supplied:
        `registered_crawl_px` (true biological centroid migration) and `core_stay_frac`
        (fraction of static eroded core staying inside locally thresholded foreground in both epochs).
    """
    max_ext = max(int(cyto_guard_px) + int(cyto_width_px), int(halo_ring_px))
    clean, signed_d, owner = compute_signed_boundary_distance(masks, max_exterior_px=max_ext)
    if not np.any(clean > 0):
        return pd.DataFrame()

    def _select_2d_ch(arr_in: Optional[Union[np.ndarray, torch.Tensor]]) -> Optional[np.ndarray]:
        if arr_in is None:
            return None
        a = arr_in.detach().cpu().numpy() if isinstance(arr_in, torch.Tensor) else np.asarray(arr_in)
        if a.ndim == 4:
            a = a.mean(axis=0)
        if a.ndim == 3:
            c_i = min(max(0, int(signal_channel)), a.shape[0] - 1)
            a = a[c_i]
        return a.astype(np.float32, copy=False)

    im_mean = _select_2d_ch(mean_image)
    im_pre = _select_2d_ch(pre_image)
    im_post = _select_2d_ch(post_image)
    if im_mean is None and im_pre is not None:
        im_mean = im_pre

    H, W = clean.shape
    bg_mean = float(np.percentile(im_mean, 10.0)) if im_mean is not None else 0.0
    bg_pre = float(np.percentile(im_pre, 10.0)) if im_pre is not None else 0.0
    bg_post = float(np.percentile(im_post, 10.0)) if im_post is not None else 0.0

    c_er = max(1, int(core_erosion_px))
    c_gd = max(0, int(cyto_guard_px))
    c_wd = max(1, int(cyto_width_px))
    h_px = max(2, int(halo_ring_px))

    slices = ndi.find_objects(clean)
    rows: List[Dict[str, Any]] = []
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        pad = max_ext + 4
        y0 = max(0, slc[0].start - pad)
        y1 = min(H, slc[0].stop + pad)
        x0 = max(0, slc[1].start - pad)
        x1 = min(W, slc[1].stop + pad)

        sub_clean = clean[y0:y1, x0:x1]
        sub_sd = signed_d[y0:y1, x0:x1]
        sub_own = owner[y0:y1, x0:x1]

        mw = sub_clean == cid
        area = int(mw.sum())
        if area == 0:
            continue
        mc = mw & (sub_sd >= float(c_er))
        if int(mc.sum()) < 4:
            mc = mw
        m_rim_in = mw & (~mc)
        if not np.any(m_rim_in):
            m_rim_in = mw
        m_ann = (sub_clean == 0) & (sub_own == cid) & (sub_sd >= -float(c_gd + c_wd)) & (sub_sd < -float(c_gd))

        # Tight bbox morphology for Crofton perimeter, circularity, and convex-hull solidity
        sy_t = slice(slc[0].start - y0, slc[0].stop - y0)
        sx_t = slice(slc[1].start - x0, slc[1].stop - x0)
        mw_tight = mw[sy_t, sx_t]
        perim = max(_crofton_perimeter_px(mw_tight), 1.0)
        circ = min(1.0, float((4.0 * math.pi * area) / (perim * perim)))
        chull = sk_morph.convex_hull_image(mw_tight)
        solidity = float(area / max(float(chull.sum()), 1.0))

        rec: Dict[str, Any] = {
            "cell_id": int(cid),
            "area_px": area,
            "core_area_px": int(mc.sum()),
            "perimeter_crofton_px": round(perim, 3),
            "circularity": round(circ, 4),
            "solidity": round(solidity, 4),
        }

        if im_mean is not None:
            p_m = np.maximum(im_mean[y0:y1, x0:x1] - bg_mean, 0.0)
            c_val = max(float(np.mean(p_m[mc])), 1.0)
            r_val = max(float(np.mean(p_m[m_rim_in])), 1.0)
            a_val = max(float(np.mean(p_m[m_ann])) if np.any(m_ann) else 1.0, 1.0)
            ext_ring = ndi.binary_dilation(mw, iterations=h_px) & (~mw)
            c_med = float(np.median(p_m[mc]))
            nbr_p95 = float(np.percentile(p_m[ext_ring], 95.0)) if np.any(ext_ring) else 1.0
            rec["core_mean_adu"] = round(float(np.mean(im_mean[y0:y1, x0:x1][mc])), 2)
            rec["rim_in_mean_adu"] = round(float(np.mean(im_mean[y0:y1, x0:x1][m_rim_in])), 2)
            rec["annulus_mean_adu"] = round(float(np.mean(im_mean[y0:y1, x0:x1][m_ann])), 2) if np.any(m_ann) else np.nan
            rec["dome_ratio"] = round(c_val / r_val, 4)
            rec["interior_to_annulus_ratio"] = round(c_val / a_val, 4) if np.any(m_ann) else np.nan
            rec["neighbor_halo_contrast"] = round(c_med / max(nbr_p95, 1e-3), 4)

        if im_pre is not None and im_post is not None:
            p_pre = np.maximum(im_pre[y0:y1, x0:x1] - bg_pre, 0.0)
            p_pst = np.maximum(im_post[y0:y1, x0:x1] - bg_post, 0.0)
            m_free = ndi.binary_dilation(mw, iterations=6) & ((sub_clean == 0) | mw)
            w_pre = p_pre * m_free
            w_pst = p_pst * m_free
            if float(w_pre.sum()) > 0.0 and float(w_pst.sum()) > 0.0:
                yy, xx = np.mgrid[0 : p_pre.shape[0], 0 : p_pre.shape[1]]
                cy_p = float((yy * w_pre).sum() / w_pre.sum())
                cx_p = float((xx * w_pre).sum() / w_pre.sum())
                cy_l = float((yy * w_pst).sum() / w_pst.sum())
                cx_l = float((xx * w_pst).sum() / w_pst.sum())
                crawl = float(math.hypot(cy_l - cy_p, cx_l - cx_p))
            else:
                crawl = np.nan

            loc_bg_p = float(np.percentile(p_pre, 10.0))
            loc_bg_l = float(np.percentile(p_pst, 10.0))
            pk_p = max(float(np.percentile(p_pre[mw], 85.0)) - loc_bg_p, 1e-3)
            pk_l = max(float(np.percentile(p_pst[mw], 85.0)) - loc_bg_l, 1e-3)
            fg_p = (p_pre - loc_bg_p) >= (0.35 * pk_p)
            fg_l = (p_pst - loc_bg_l) >= (0.35 * pk_l)
            er_it = min(4, max(1, c_er - 1))
            er_p = ndi.binary_erosion(fg_p, iterations=er_it)
            er_l = ndi.binary_erosion(fg_l, iterations=er_it)
            stay_frac = float((mc & er_p & er_l).sum()) / float(max(1, int(mc.sum())))
            rec["registered_crawl_px"] = round(crawl, 4) if np.isfinite(crawl) else np.nan
            rec["core_stay_frac"] = round(stay_frac, 4)

        rows.append(rec)

    return pd.DataFrame(rows)


def _rayleigh_cfar_z(n_band_bins: int, alpha_pixel: float = 0.025) -> float:
    """
    Theoretical Constant-False-Alarm-Rate (CFAR) spectral Z threshold for the maximum
    of `n_band_bins` Rayleigh-distributed noise amplitude bins:
      P(max_k R_k > r) ~= 1 - exp(-K * exp(-r^2 / 2)) ~= alpha_pixel.
    Maps exact Rayleigh threshold `r` to standardized `(R - mu_R) / sigma_R`.
    """
    k_eff = max(8, int(n_band_bins))
    r_thr = math.sqrt(2.0 * math.log(float(k_eff) / max(float(alpha_pixel), 1e-6)))
    mu_r = math.sqrt(math.pi / 2.0)
    sd_r = math.sqrt(2.0 - math.pi / 2.0)
    return (r_thr - mu_r) / sd_r


def _resolve_auto_z_thresh(
    z_map: np.ndarray,
    z_thresh: Union[float, str],
    n_band_bins: int = 80,
    alpha_pixel: float = 0.025,
) -> float:
    """Resolve explicit numeric `z_thresh` or Rayleigh CFAR + empirical background `'auto'`."""
    if not (isinstance(z_thresh, str) and z_thresh.strip().lower() == "auto"):
        return float(z_thresh)
    z_cfar = _rayleigh_cfar_z(n_band_bins, alpha_pixel=alpha_pixel)
    fin_z = z_map[np.isfinite(z_map) & (z_map > 0)]
    if len(fin_z):
        q25, q50 = np.percentile(fin_z, [25.0, 50.0])
        bg_mad_lo = max((q50 - q25) / 0.6745, 0.30)
        z_emp = float(q50 + 2.8 * bg_mad_lo)
        return float(np.clip(max(z_cfar, min(z_emp, z_cfar + 0.8)), 4.0, 5.6))
    return float(np.clip(z_cfar, 4.0, 5.6))


def _rag_merge_isofreq_2d(
    lbl: np.ndarray,
    f_map: np.ndarray,
    z_map: np.ndarray,
    merge_cliff: float,
    intensity_proj: Optional[np.ndarray] = None,
    node_gap_px: int = 0,
    merge_harmonics: bool = True,
) -> np.ndarray:
    """
    Post-watershed Region Adjacency Graph (RAG) healing for 2D FM-barcode masks:
      1. Merges touching iso-frequency regions (`|f_A - f_B| < merge_cliff`) unless
         separated by a clear dark membrane valley in `intensity_proj`.
      2. When `node_gap_px >= 2`, checks non-touching same-frequency stripes separated by
         a standing-wave node (`<= node_gap_px`) inside a bright fluorescence body.
      3. Merges small enclosed 2x/0.5x harmonic pockets back into their parent cell.
    """
    max_id = int(lbl.max())
    if max_id <= 1:
        return lbl

    areas = np.bincount(lbl.ravel(), minlength=max_id + 1)
    active_ids = np.where(areas > 0)[0]
    active_ids = active_ids[active_ids > 0]
    if len(active_ids) <= 1:
        return lbl

    f_med = np.full(max_id + 1, np.nan, dtype=np.float64)
    i_med = np.full(max_id + 1, np.nan, dtype=np.float64)
    slices = ndi.find_objects(lbl)
    has_int = intensity_proj is not None
    i_arr = np.asarray(intensity_proj, dtype=np.float64) if has_int else None
    if has_int and i_arr.ndim == 3:
        i_arr = i_arr[0]
    if has_int and i_arr.shape != lbl.shape:
        has_int = False
        i_arr = None

    for cid in active_ids.tolist():
        slc = slices[cid - 1]
        if slc is None:
            continue
        m = lbl[slc] == cid
        fv = f_map[slc][m]
        zv = z_map[slc][m]
        fin = np.isfinite(fv) & np.isfinite(zv)
        if np.any(fin):
            zf = zv[fin]
            ff = fv[fin]
            z_cut = np.percentile(zf, 40.0) if len(zf) >= 5 else -np.inf
            f_med[cid] = float(np.median(ff[zf >= z_cut]))
        if has_int and i_arr is not None:
            iv = i_arr[slc][m]
            if np.any(np.isfinite(iv)):
                i_med[cid] = float(np.nanmedian(iv))

    bg_int = (
        float(np.nanpercentile(i_arr[lbl == 0], 40.0))
        if (has_int and i_arr is not None and np.any(lbl == 0))
        else (float(np.nanpercentile(i_arr, 10.0)) if (has_int and i_arr is not None) else 0.0)
    )

    def _collect_pairs(
        label_img: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        eh = (label_img[:, 1:] != label_img[:, :-1]) & (label_img[:, 1:] > 0) & (label_img[:, :-1] > 0)
        ev = (label_img[1:, :] != label_img[:-1, :]) & (label_img[1:, :] > 0) & (label_img[:-1, :] > 0)
        pa = np.concatenate([label_img[:, :-1][eh], label_img[:-1, :][ev]])
        pb = np.concatenate([label_img[:, 1:][eh], label_img[1:, :][ev]])
        if len(pa) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None
        u = np.minimum(pa, pb)
        v = np.maximum(pa, pb)
        keys = u.astype(np.int64) * (max_id + 1) + v.astype(np.int64)
        uk, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        bi = None
        if has_int and i_arr is not None:
            bi_all = np.concatenate([
                0.5 * (i_arr[:, :-1][eh] + i_arr[:, 1:][eh]),
                0.5 * (i_arr[:-1, :][ev] + i_arr[1:, :][ev]),
            ])
            bi = np.bincount(inv, weights=bi_all, minlength=len(uk)) / np.maximum(cnts.astype(np.float64), 1.0)
        return uk, cnts, bi

    uk_dir, cnt_dir, bi_dir = _collect_pairs(lbl)

    perim = np.zeros(max_id + 1, dtype=np.int64)
    for dm, l1, l2 in [
        (lbl[:, 1:] != lbl[:, :-1], lbl[:, :-1], lbl[:, 1:]),
        (lbl[1:, :] != lbl[:-1, :], lbl[:-1, :], lbl[1:, :]),
    ]:
        p1, p2 = l1[dm], l2[dm]
        np.add.at(perim, p1[p1 > 0], 1)
        np.add.at(perim, p2[p2 > 0], 1)

    candidates: List[Tuple[float, int, int, bool]] = []
    seen_keys = set()
    for idx_e in range(len(uk_dir)):
        k_e = int(uk_dir[idx_e])
        seen_keys.add(k_e)
        r1 = k_e // (max_id + 1)
        r2 = k_e % (max_id + 1)
        f1, f2 = f_med[r1], f_med[r2]
        if not (np.isfinite(f1) and np.isfinite(f2)):
            continue
        df = abs(f1 - f2)
        cnt = int(cnt_dir[idx_e])

        dark_valley = False
        if has_int and bi_dir is not None and np.isfinite(i_med[r1]) and np.isfinite(i_med[r2]):
            lo_cell = min(i_med[r1], i_med[r2]) - bg_int
            bnd_above = float(bi_dir[idx_e]) - bg_int
            if lo_cell > 1e-6 and (bnd_above / lo_cell) < 0.55:
                dark_valley = True

        if df < merge_cliff and not dark_valley:
            candidates.append((df, r1, r2, False))
        elif merge_harmonics and not dark_valley:
            df_h = min(abs(f1 - 2.0 * f2), abs(2.0 * f1 - f2))
            if df_h < 1.25 * merge_cliff:
                small = r1 if areas[r1] <= areas[r2] else r2
                big = r2 if small == r1 else r1
                encl = cnt / max(float(perim[small]), 1.0)
                if encl >= 0.35 and areas[small] < 0.65 * areas[big]:
                    candidates.append((df_h + merge_cliff, r1, r2, True))

    if int(node_gap_px) >= 2:
        exp_lbl = sk_seg.expand_labels(lbl, distance=int(node_gap_px))
        uk_gap, cnt_gap, bi_gap = _collect_pairs(exp_lbl)
        for idx_e in range(len(uk_gap)):
            k_e = int(uk_gap[idx_e])
            if k_e in seen_keys:
                continue
            r1 = k_e // (max_id + 1)
            r2 = k_e % (max_id + 1)
            f1, f2 = f_med[r1], f_med[r2]
            if not (np.isfinite(f1) and np.isfinite(f2)):
                continue
            df = abs(f1 - f2)
            if df < 0.85 * merge_cliff and int(cnt_gap[idx_e]) >= 3:
                bridge_ok = True
                if has_int and bi_gap is not None and np.isfinite(i_med[r1]) and np.isfinite(i_med[r2]):
                    lo_cell = min(i_med[r1], i_med[r2]) - bg_int
                    bnd_above = float(bi_gap[idx_e]) - bg_int
                    if lo_cell > 1e-6 and (bnd_above / lo_cell) < 0.42:
                        bridge_ok = False
                if bridge_ok:
                    candidates.append((df + 0.25 * merge_cliff, r1, r2, False))

    if not candidates:
        return lbl

    candidates.sort(key=lambda x: x[0])

    parent = np.arange(max_id + 1, dtype=np.int32)
    comp_area = areas.astype(np.float64).copy()
    comp_freq = f_med.copy()

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for _, r1, r2, is_harm in candidates:
        p1, p2 = find(r1), find(r2)
        if p1 == p2:
            continue
        f1c, f2c = comp_freq[p1], comp_freq[p2]
        if is_harm:
            ok = min(abs(f1c - 2.0 * f2c), abs(2.0 * f1c - f2c)) < 1.35 * merge_cliff
        else:
            ok = abs(f1c - f2c) < 1.15 * merge_cliff
        if not ok:
            continue
        if comp_area[p1] < comp_area[p2]:
            p1, p2 = p2, p1
        parent[p2] = p1
        if not is_harm:
            tot = comp_area[p1] + comp_area[p2]
            comp_freq[p1] = (comp_freq[p1] * comp_area[p1] + comp_freq[p2] * comp_area[p2]) / max(tot, 1.0)
        comp_area[p1] += comp_area[p2]

    lut = np.zeros(max_id + 1, dtype=np.int32)
    for cid in range(1, max_id + 1):
        lut[cid] = find(cid)
    merged = lut[lbl]

    if int(node_gap_px) >= 2:
        slices_m = ndi.find_objects(merged)
        for cid_idx, slc in enumerate(slices_m, start=1):
            if slc is None:
                continue
            sub_m = merged[slc]
            cm = sub_m == cid_idx
            _, n_cc = ndi.label(cm)
            if n_cc > 1:
                pad_slc = tuple(
                    slice(max(0, s.start - int(node_gap_px)), min(dim, s.stop + int(node_gap_px)))
                    for s, dim in zip(slc, merged.shape)
                )
                sub_p = merged[pad_slc]
                cm_p = sub_p == cid_idx
                closed_p = ndi.binary_closing(cm_p, iterations=int(node_gap_px))
                add_px = closed_p & (~cm_p) & (sub_p == 0)
                sub_p[add_px] = cid_idx
    return merged


def segment_isofreq_objects(
    freq_mhz: Union[np.ndarray, torch.Tensor],
    z_score: Union[np.ndarray, torch.Tensor],
    intensity_proj: Optional[Union[np.ndarray, torch.Tensor]] = None,
    z_thresh: Union[float, str] = "auto",
    freq_cliff_mhz: Union[float, str] = "auto",
    node_bridge_px: Union[int, str] = "auto",
    min_area_px: Union[int, str] = "auto",
    *,
    df_step_mhz: Optional[float] = None,
    n_band_bins: int = 80,
    pixel_um: Optional[float] = None,
    max_domain_radius_px: Optional[float] = None,
    min_object_radius_px: float = 0.0,
    fill_holes: bool = True,
    rag_merge: bool = True,
    merge_harmonics: bool = True,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Scale-adaptive 2D FM-barcode segmentation from oscillatory frequency and spectral
    SNR (`z_score`) maps.

    Automatically adapts across downsampled widefield movies, high-magnification zoomed
    cells, and full-resolution tissues via Rayleigh CFAR SNR gating, spectral-resolution
    cliff scaling, intrinsic cliff-separated object radius (`r_char`), frequency-gradient
    watershed cliff-pixel recovery, Region Adjacency Graph (RAG) standing-wave & harmonic
    healing, and enclosed hollow-nucleus filling.

    All four primary thresholds (`z_thresh`, `freq_cliff_mhz`, `node_bridge_px`,
    `min_area_px`) accept either `"auto"` or explicit numeric values.
    """
    f_raw = freq_mhz.detach().cpu().numpy() if isinstance(freq_mhz, torch.Tensor) else np.asarray(freq_mhz)
    z_raw = z_score.detach().cpu().numpy() if isinstance(z_score, torch.Tensor) else np.asarray(z_score)
    if f_raw.ndim == 3:
        f_raw = f_raw[0]
    if z_raw.ndim == 3:
        z_raw = z_raw[0]
    f_raw = f_raw.astype(np.float32, copy=False)
    z_raw = z_raw.astype(np.float32, copy=False)
    H, W = f_raw.shape

    int_np: Optional[np.ndarray] = None
    if intensity_proj is not None:
        int_np = (
            intensity_proj.detach().cpu().numpy()
            if isinstance(intensity_proj, torch.Tensor)
            else np.asarray(intensity_proj)
        )
        if int_np.ndim == 3:
            int_np = int_np[0]
        int_np = int_np.astype(np.float32, copy=False)

    z_thr = _resolve_auto_z_thresh(z_raw, z_thresh=z_thresh, n_band_bins=n_band_bins)
    active = np.isfinite(f_raw) & np.isfinite(z_raw) & (z_raw >= z_thr)
    if not np.any(active):
        empty = np.zeros((H, W), dtype=np.int32)
        info = {"z_thresh": z_thr, "r_char_px": 0.0, "node_bridge_px": 0, "min_area_px": 0, "freq_cliff_mhz": 0.0, "n_objects": 0}
        return (empty, info) if return_info else empty

    # Spectral-resolution-aware frequency cliff
    if isinstance(freq_cliff_mhz, str) and freq_cliff_mhz.strip().lower() == "auto":
        if df_step_mhz is not None and float(df_step_mhz) > 0:
            f_cliff = max(1.85, 0.72 * float(df_step_mhz))
        else:
            f_cliff = 2.0
    else:
        f_cliff = float(freq_cliff_mhz)

    # Edge-preserving 3x3 active-pixel median denoising + gradient / span
    f_fill = np.where(active, f_raw, 0.0)
    act_f = active.astype(np.float32)
    f_local = ndi.uniform_filter(f_fill, size=3, mode="nearest") / np.maximum(
        ndi.uniform_filter(act_f, size=3, mode="nearest"), 1e-6
    )
    f_med = ndi.median_filter(np.where(active, f_raw, f_local), size=3, mode="nearest")
    f_work = np.where(active, f_med, f_local)

    f_span = ndi.maximum_filter(f_work, size=3, mode="nearest") - ndi.minimum_filter(f_work, size=3, mode="nearest")
    gy = np.zeros_like(f_work)
    gx = np.zeros_like(f_work)
    gy[1:, :] = np.abs(f_work[1:, :] - f_work[:-1, :])
    gx[:, 1:] = np.abs(f_work[:, 1:] - f_work[:, :-1])
    f_grad = np.maximum(
        np.maximum(gy, np.vstack([gy[1:, :], np.zeros((1, W), dtype=np.float32)])),
        np.maximum(gx, np.hstack([gx[:, 1:], np.zeros((H, 1), dtype=np.float32)])),
    )

    # Intrinsic object radius from cliff-separated cores (resistant to confluent monolayers & neurites)
    cores_init = active & (f_span < f_cliff)
    scale_src = cores_init if int(cores_init.sum()) >= 20 else active
    dist_cores = ndi.distance_transform_edt(scale_src)
    d_vals = dist_cores[scale_src]
    r_char = float(np.percentile(d_vals, 95.0)) if len(d_vals) >= 20 else 2.5

    if pixel_um is not None and float(pixel_um) > 0:
        px_um = float(pixel_um)
        auto_bridge = int(np.clip(round(max(1.6 / px_um, 0.25 * r_char)), 1, 5))
        auto_min_area = max(12, int(round(26.0 / (px_um * px_um))))
    else:
        auto_bridge = int(np.clip(round(0.32 * r_char), 1, 5))
        auto_min_area = int(np.clip(round(0.75 * math.pi * (max(r_char, 2.2) ** 1.45)), 12, 160))

    nb_px = (
        auto_bridge
        if (isinstance(node_bridge_px, str) and node_bridge_px.strip().lower() == "auto")
        else max(0, int(node_bridge_px))
    )
    min_a = (
        auto_min_area
        if (isinstance(min_area_px, str) and min_area_px.strip().lower() == "auto")
        else max(1, int(min_area_px))
    )

    # Local standing-wave node bridging (larger gaps handled by fluorescence-guarded RAG)
    close_it = min(nb_px, 2)
    if close_it > 0:
        closed = ndi.binary_closing(active, iterations=close_it)
        bridged = active | (closed & (f_span < 0.75 * f_cliff))
    else:
        bridged = active

    if min_a >= 16:
        bridged_clean = ndi.binary_opening(bridged, structure=np.ones((2, 2)))
        bridged_cand = bridged_clean | (active & (z_raw >= z_thr + 2.0))
        if np.any(bridged_cand):
            bridged = bridged_cand

    # Cut intercellular frequency cliffs -> pure seed cores -> watershed cliff-pixel recovery
    cliff = f_span >= f_cliff
    cores = bridged & (~cliff)
    markers, n_mark = ndi.label(cores)
    if n_mark == 0:
        markers, _ = ndi.label(bridged)

    seed_min = max(1, min(4, min_a // 2)) if min_a < 16 else max(4, min(min_a // 4, 16))
    if markers.max() > 0:
        ids_m, cnts_m = np.unique(markers[markers > 0], return_counts=True)
        keep_m = np.zeros(int(markers.max()) + 1, dtype=bool)
        for mid, cnt in zip(ids_m.tolist(), cnts_m.tolist()):
            if cnt >= seed_min:
                keep_m[mid] = True
        if np.any(keep_m):
            markers = np.where(keep_m[markers], markers, 0).astype(np.int32)

    if np.any(markers > 0):
        # Recover exact intercellular cliff rims (up to 2 px at normal SNR, 1 px at low z_thresh)
        # without flooding out across chaotic neurite webs or random-frequency noise halos.
        rim_it = 2 if z_thr >= 3.5 else 1
        ws_mask = bridged & ndi.binary_dilation(markers > 0, iterations=rim_it)
        lbl = sk_seg.watershed(f_grad, markers=markers, mask=ws_mask)
        unassigned = cores & (lbl == 0)
        if np.any(unassigned):
            u_lbl, _ = ndi.label(unassigned)
            u_ids, u_cnts = np.unique(u_lbl[u_lbl > 0], return_counts=True)
            next_u = int(lbl.max()) + 1
            for uid, ucnt in zip(u_ids.tolist(), u_cnts.tolist()):
                if ucnt >= min_a:
                    lbl[u_lbl == uid] = next_u
                    next_u += 1
    else:
        lbl = markers

    # Post-watershed RAG healing (iso-frequency + standing-wave nodes + enclosed harmonics)
    if rag_merge and lbl.max() > 1:
        gap_px = max(0, nb_px + (1 if r_char >= 8.0 else 0)) if nb_px > 0 else 0
        lbl = _rag_merge_isofreq_2d(
            lbl,
            f_work,
            z_raw,
            merge_cliff=0.88 * f_cliff,
            intensity_proj=int_np,
            node_gap_px=gap_px,
            merge_harmonics=merge_harmonics,
        )

    # Optional splitting of oversized touching equal-frequency domains
    if max_domain_radius_px is not None and float(max_domain_radius_px) > 0 and lbl.max() > 0:
        r_max = float(max_domain_radius_px)
        max_a = max(min_a * 2, int(round(math.pi * r_max * r_max * 2.2)))
        fp_sz = max(3, int(round(0.75 * r_max)) * 2 + 1)
        refined = lbl.copy()
        next_new = int(lbl.max()) + 1
        for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
            cmask = lbl == cid
            if int(cmask.sum()) <= max_a:
                continue
            filled_c = ndi.binary_fill_holes(cmask)
            dist = ndi.distance_transform_edt(filled_c)
            lmax = (dist == ndi.maximum_filter(dist, size=fp_sz)) & filled_c & (dist >= 2.0)
            sub_m, n_sub = ndi.label(lmax)
            if n_sub > 1:
                ws = sk_seg.watershed(-dist, markers=sub_m, mask=cmask)
                refined[cmask] = 0
                for sid in [int(s) for s in np.unique(ws) if int(s) > 0]:
                    refined[ws == sid] = next_new
                    next_new += 1
        lbl = refined

    # Per-object enclosed hollow-nucleus filling (applied before final min_area_px filtering
    # so cortical/perinuclear oscillatory rings include their non-oscillating nuclear interior).
    if fill_holes and lbl.max() > 0:
        slices = ndi.find_objects(lbl)
        hole_min_a = max(6, min_a // 3)
        for cid_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_l = lbl[slc]
            cm = sub_l == cid_idx
            a_c = int(cm.sum())
            if a_c < hole_min_a:
                continue
            filled_c = ndi.binary_fill_holes(cm)
            holes = filled_c & (~cm) & (sub_l == 0)
            n_h = int(holes.sum())
            if 0 < n_h <= int(0.85 * a_c):
                sub_l[holes] = cid_idx

    # Final area + optional minimum-radius filter and contiguous 1..K relabeling
    out = np.zeros((H, W), dtype=np.int32)
    ids_f, cnts_f = np.unique(lbl[lbl > 0], return_counts=True)
    r_min_req = float(min_object_radius_px) if (min_object_radius_px and float(min_object_radius_px) > 0) else 0.0
    slices_f = ndi.find_objects(lbl) if r_min_req > 0 else None
    next_id = 1
    for cid, cnt in zip(ids_f.tolist(), cnts_f.tolist()):
        if cnt < min_a:
            continue
        if r_min_req > 0 and slices_f is not None:
            slc = slices_f[cid - 1]
            if slc is None:
                continue
            sub_bin = np.pad(lbl[slc] == cid, 1, mode="constant", constant_values=False)
            max_r = float(ndi.distance_transform_edt(sub_bin).max())
            if max_r < r_min_req:
                continue
        out[lbl == cid] = next_id
        next_id += 1

    if return_info:
        info = {
            "z_thresh": round(float(z_thr), 3),
            "r_char_px": round(float(r_char), 2),
            "node_bridge_px": int(nb_px),
            "min_area_px": int(min_a),
            "freq_cliff_mhz": round(float(f_cliff), 3),
            "n_objects": int(next_id - 1),
        }
        return out, info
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


def compute_mask_geometry(
    cell_df: pd.DataFrame,
    masks: Union[np.ndarray, torch.Tensor],
) -> pd.DataFrame:
    """
    Attach general 2D Crofton mask morphology (`area_px`, `perimeter_crofton_px`,
    `circularity`, `centroid_y`, `centroid_x`) for each labeled object in `cell_df`.
    """
    out = cell_df.copy()
    if out.empty or masks is None:
        return out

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
    return out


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
    """Compatibility wrapper forwarding to `cellstream.workflows.stemcell_manifold.compute_spatial_coherence_and_geometry`."""
    from .workflows.stemcell_manifold import compute_spatial_coherence_and_geometry as _impl

    return _impl(
        cell_df=cell_df,
        masks=masks,
        pixel_um=pixel_um,
        radius_um=radius_um,
        freq_col=freq_col,
        stoich_col=stoich_col,
        min_stoich_diff=min_stoich_diff,
        shell_edges_um=shell_edges_um,
    )


def segment_isofreq_objects_3d(
    freq_mhz: Union[np.ndarray, torch.Tensor],
    z_score: Union[np.ndarray, torch.Tensor],
    carrier_channel: int = 0,
    voxel_um: Tuple[float, float, float] = (2.5, 0.8, 0.8),
    z_thresh: Union[float, str] = "auto",
    freq_cliff_mhz: Union[float, str] = "auto",
    node_bridge_um: Union[float, str] = 1.8,
    min_voxels: Union[int, str] = 20,
    max_domain_radius_um: Optional[float] = 16.0,
    *,
    df_step_mhz: Optional[float] = None,
    n_band_bins: int = 80,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Anisotropic 3D `(Z, Y, X)` iso-frequency domain segmentation: separates adjacent or
    axially stacked oscillatory domains across frequency cliffs (`freq_cliff_mhz`) with
    watershed boundary recovery while preserving hollow-nucleus perinuclear rings and
    bridging standing-wave nodes in XY.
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
    Z, H, W = f_map.shape
    dz, dy, dx = [max(float(v), 1e-3) for v in voxel_um]

    z_thr = _resolve_auto_z_thresh(z_map, z_thresh=z_thresh, n_band_bins=n_band_bins)
    active = np.isfinite(f_map) & np.isfinite(z_map) & (z_map >= z_thr)
    if not np.any(active):
        empty = np.zeros(f_map.shape, dtype=np.int32)
        info = {"z_thresh": z_thr, "freq_cliff_mhz": 0.0, "node_bridge_um": 0.0, "min_voxels": 0, "n_objects": 0}
        return (empty, info) if return_info else empty

    if isinstance(freq_cliff_mhz, str) and freq_cliff_mhz.strip().lower() == "auto":
        f_cliff = min(3.25, max(2.0, 0.75 * float(df_step_mhz))) if (df_step_mhz is not None and float(df_step_mhz) > 0) else 2.25
    else:
        f_cliff = float(freq_cliff_mhz)

    nb_um = 1.8 if (isinstance(node_bridge_um, str) and node_bridge_um.strip().lower() == "auto") else float(node_bridge_um)
    if isinstance(min_voxels, str) and min_voxels.strip().lower() == "auto":
        vox_vol = dz * dy * dx
        min_vox = max(15, int(round(32.0 / max(vox_vol, 0.1))))
    else:
        min_vox = max(1, int(min_voxels))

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

    it_xy = max(0, min(4, int(round(nb_um / max(dy, dx)))))
    if it_xy > 0:
        if dz > 1.5 * max(dy, dx):
            # Per-slice XY closing avoids artificially bridging distant cells across coarse Z spacing
            closed = np.stack([ndi.binary_closing(active[z], iterations=it_xy) for z in range(Z)], axis=0)
        else:
            closed = ndi.binary_closing(active, iterations=it_xy)
        bridged = active | (closed & (f_span < 0.75 * f_cliff))
    else:
        bridged = active

    separated = bridged & (f_span < f_cliff)
    markers, n_mark = ndi.label(separated)
    if n_mark == 0:
        lbl, _ = ndi.label(bridged)
    else:
        # Recover exact 1-voxel cliff rims without flooding into noisy random-frequency halos
        gz = np.zeros_like(f_work)
        gy = np.zeros_like(f_work)
        gx = np.zeros_like(f_work)
        if Z > 1:
            gz[1:, :, :] = np.abs(f_work[1:, :, :] - f_work[:-1, :, :])
            gz[:-1, :, :] = np.maximum(gz[:-1, :, :], gz[1:, :, :])
        gy[:, 1:, :] = np.abs(f_work[:, 1:, :] - f_work[:, :-1, :])
        gy[:, :-1, :] = np.maximum(gy[:, :-1, :], gy[:, 1:, :])
        gx[:, :, 1:] = np.abs(f_work[:, :, 1:] - f_work[:, :, :-1])
        gx[:, :, :-1] = np.maximum(gx[:, :, :-1], gx[:, :, 1:])
        f_grad = np.maximum(gz, np.maximum(gy, gx))
        ws_mask = bridged & ndi.binary_dilation(markers > 0, iterations=1)
        lbl = sk_seg.watershed(f_grad, markers=markers, mask=ws_mask)

    # Gently split oversized touching equal-frequency domains while keeping hollow-nucleus rings intact
    if max_domain_radius_um is not None and float(max_domain_radius_um) > 0:
        r_max = float(max_domain_radius_um)
        voxel_vol = dz * dy * dx
        max_vox = max(min_vox * 2, int(round((4.0 / 3.0 * math.pi * (r_max**3) * 2.5) / voxel_vol)))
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
            markers_sub, n_sub = ndi.label(lmax)
            if n_sub > 1:
                ws = sk_seg.watershed(-dist, markers=markers_sub, mask=cmask)
                refined[cmask] = 0
                for sub_id in [int(s) for s in np.unique(ws) if int(s) > 0]:
                    refined[ws == sub_id] = next_new_id
                    next_new_id += 1
        lbl = refined

    out = np.zeros_like(lbl, dtype=np.int32)
    next_id = 1
    for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
        m = lbl == cid
        if int(m.sum()) >= min_vox:
            out[m] = next_id
            next_id += 1

    if return_info:
        info = {
            "z_thresh": round(float(z_thr), 3),
            "freq_cliff_mhz": round(float(f_cliff), 3),
            "node_bridge_um": round(float(nb_um), 3),
            "min_voxels": int(min_vox),
            "n_objects": int(next_id - 1),
        }
        return out, info
    return out


def _bbox_and_crop_2d(mask: np.ndarray) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return (y0, y1, x0, x1), mask[y0:y1, x0:x1].copy()


def _bbox_and_crop_3d(mask: np.ndarray) -> Tuple[Tuple[int, int, int, int, int, int], np.ndarray]:
    zs, ys, xs = np.where(mask)
    z0, z1 = int(zs.min()), int(zs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return (z0, z1, y0, y1, x0, x1), mask[z0:z1, y0:y1, x0:x1].copy()


def _crop_iou(bbox_a: Tuple[int, ...], crop_a: np.ndarray, bbox_b: Tuple[int, ...], crop_b: np.ndarray) -> float:
    ndim = len(bbox_a) // 2
    slices_a = []
    slices_b = []
    for d in range(ndim):
        a0, a1 = bbox_a[2 * d], bbox_a[2 * d + 1]
        b0, b1 = bbox_b[2 * d], bbox_b[2 * d + 1]
        i0 = max(a0, b0)
        i1 = min(a1, b1)
        if i1 <= i0:
            return 0.0
        slices_a.append(slice(i0 - a0, i1 - a0))
        slices_b.append(slice(i0 - b0, i1 - b0))
    inter = int(np.count_nonzero(crop_a[tuple(slices_a)] & crop_b[tuple(slices_b)]))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(crop_a)) + int(np.count_nonzero(crop_b)) - inter
    return float(inter) / float(max(union, 1))


def _crops_within_margin(
    bbox_a: Tuple[int, ...],
    crop_a: np.ndarray,
    bbox_b: Tuple[int, ...],
    crop_b: np.ndarray,
    margin_px: int = 2,
) -> bool:
    ndim = len(bbox_a) // 2
    # Quick expanded bounding-box rejection
    for d in range(ndim):
        a0, a1 = bbox_a[2 * d], bbox_a[2 * d + 1]
        b0, b1 = bbox_b[2 * d], bbox_b[2 * d + 1]
        if a1 + margin_px <= b0 or b1 + margin_px <= a0:
            return False
    # Exact dilated overlap on shared minimal canvas
    starts = [min(bbox_a[2 * d], bbox_b[2 * d]) for d in range(ndim)]
    ends = [max(bbox_a[2 * d + 1], bbox_b[2 * d + 1]) for d in range(ndim)]
    shape = tuple(e - s for s, e in zip(starts, ends))
    ca = np.zeros(shape, dtype=bool)
    cb = np.zeros(shape, dtype=bool)
    sa = tuple(slice(bbox_a[2 * d] - starts[d], bbox_a[2 * d + 1] - starts[d]) for d in range(ndim))
    sb = tuple(slice(bbox_b[2 * d] - starts[d], bbox_b[2 * d + 1] - starts[d]) for d in range(ndim))
    ca[sa] = crop_a
    cb[sb] = crop_b
    if margin_px > 0:
        ca = ndi.binary_dilation(ca, iterations=int(margin_px))
    return bool(np.any(ca & cb))


def segment_fm_barcodes_timeseries(
    source: Union[torch.Tensor, np.ndarray, Any],
    *,
    window_s: Optional[float] = None,
    step_s: Optional[float] = None,
    window_frames: Optional[int] = None,
    step_frames: Optional[int] = None,
    carrier_channel: int = 0,
    dt_s: Optional[float] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    z_policy: str = "max",
    voxel_um: Optional[Union[Dict[str, Optional[float]], Sequence[float]]] = None,
    pixel_um: Optional[float] = None,
    z_thresh: Union[float, str] = "auto",
    freq_cliff_mhz: Union[float, str] = "auto",
    node_bridge_px: Union[int, str] = "auto",
    min_area_px: Union[int, str] = "auto",
    min_object_radius_px: float = 0.0,
    fill_holes: bool = True,
    rag_merge: bool = True,
    merge_harmonics: bool = True,
    detrend_degree: int = 1,
    window_mode: str = "hann",
    device: Optional[str] = None,
    return_maps: bool = True,
    **seg_kwargs: Any,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Generate time-resolved FM-barcode segmentation masks `(N_win, Y, X)` (or
    `(N_win, Z, Y, X)` for 5D volumes with `z_policy="keep"`) over a movie,
    `MovieStream`, or precomputed STFT/CWT feature dictionary.

    Returns untracked per-window integer masks (plus window timing and FM maps
    when `return_maps=True`). Pass `(window_masks, info)` directly into
    `cellstream.track_fm_barcodes(...)` to link windows into temporally
    consistent cell tracks ready for `cs.cwt`.
    """
    # --- Branch 1: Precomputed STFT / CWT dictionary ---
    if isinstance(source, dict) and "_attrs" in source:
        attrs = source.get("_attrs") if isinstance(source.get("_attrs"), dict) else {}
        ch_names = attrs.get("channel_names")
        ch_key: Any = carrier_channel
        if ch_key not in source:
            if isinstance(ch_names, (list, tuple)) and 0 <= int(carrier_channel) < len(ch_names) and ch_names[int(carrier_channel)] in source:
                ch_key = ch_names[int(carrier_channel)]
            else:
                ch_key = next((k for k, v in source.items() if k != "_attrs" and isinstance(v, dict) and "freq" in v), None)
        if ch_key is None or not isinstance(source.get(ch_key), dict) or "freq" not in source[ch_key]:
            raise ValueError("Precomputed STFT/CWT dictionary must contain a channel entry with 'freq'.")

        ch_d = source[ch_key]
        freq_raw = ch_d["freq"]
        f_t = freq_raw.detach().cpu().numpy() if isinstance(freq_raw, torch.Tensor) else np.asarray(freq_raw)
        if f_t.ndim == 4:
            f_t = f_t[:, 0]  # (T_feat, H, W)
        f_t = f_t.astype(np.float32, copy=False)

        freq_unit = str(attrs.get("freq_unit", "hz")).strip().lower()
        if freq_unit == "hz" and np.isfinite(f_t).any() and float(np.nanpercentile(f_t, 99)) < 2.0:
            f_t = f_t * 1000.0

        if "z_score" in ch_d:
            z_raw = ch_d["z_score"]
            z_t = z_raw.detach().cpu().numpy() if isinstance(z_raw, torch.Tensor) else np.asarray(z_raw)
            if z_t.ndim == 4:
                z_t = z_t[:, 0]
            z_t = z_t.astype(np.float32, copy=False)
        elif "amp" in ch_d:
            a_raw = ch_d["amp"]
            a_t = a_raw.detach().cpu().numpy() if isinstance(a_raw, torch.Tensor) else np.asarray(a_raw)
            if a_t.ndim == 4:
                a_t = a_t[:, 0]
            a_t = a_t.astype(np.float32, copy=False)
            # Robust per-frame spatial Z-score from amplitude map
            med = np.nanmedian(a_t, axis=(1, 2), keepdims=True)
            mad = np.nanmedian(np.abs(a_t - med), axis=(1, 2), keepdims=True) * 1.4826
            z_t = (a_t - med) / np.maximum(mad, 1e-6)
        else:
            raise ValueError("Precomputed STFT/CWT dictionary must include 'z_score' or 'amp' alongside 'freq'.")

        a_t_out = None
        if "amp" in ch_d:
            a_raw = ch_d["amp"]
            a_t_out = a_raw.detach().cpu().numpy() if isinstance(a_raw, torch.Tensor) else np.asarray(a_raw)
            if a_t_out.ndim == 4:
                a_t_out = a_t_out[:, 0]
            a_t_out = a_t_out.astype(np.float32, copy=False)

        T_feat, H, W = f_t.shape
        eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else float(attrs.get("effective_dt_s") or attrs.get("dt_s") or 1.0)
        acq = attrs.get("acquisition") if isinstance(attrs.get("acquisition"), dict) else {}
        eff_px_um = float(pixel_um) if (pixel_um is not None and float(pixel_um) > 0) else (
            float((acq.get("voxel_um") or {}).get("x")) if (acq.get("voxel_um") or {}).get("x") else None
        )

        if window_frames is not None:
            w_f = max(1, min(T_feat, int(window_frames)))
        elif window_s is not None:
            w_f = max(1, min(T_feat, int(round(float(window_s) / eff_dt))))
        else:
            w_f = 1 if T_feat <= 32 else max(4, T_feat // 8)

        if step_frames is not None:
            s_f = max(1, int(step_frames))
        elif step_s is not None:
            s_f = max(1, int(round(float(step_s) / eff_dt)))
        else:
            s_f = max(1, w_f if w_f <= 2 else w_f // 2)

        bounds: List[Tuple[int, int]] = []
        pos = 0
        while pos < T_feat:
            end = min(pos + w_f, T_feat)
            if end - pos >= 1:
                bounds.append((pos, end))
            if end >= T_feat:
                break
            pos += s_f

        masks_list: List[np.ndarray] = []
        f_list: List[np.ndarray] = []
        z_list: List[np.ndarray] = []
        a_list: List[np.ndarray] = []
        times_s: List[float] = []
        for i0, i1 in bounds:
            f_win = np.nanmedian(f_t[i0:i1], axis=0).astype(np.float32)
            z_win = np.nanmedian(z_t[i0:i1], axis=0).astype(np.float32)
            a_win = np.nanmedian(a_t_out[i0:i1], axis=0).astype(np.float32) if a_t_out is not None else z_win
            lbl_w = segment_isofreq_objects(
                f_win,
                z_win,
                z_thresh=z_thresh,
                freq_cliff_mhz=freq_cliff_mhz,
                node_bridge_px=node_bridge_px,
                min_area_px=min_area_px,
                pixel_um=eff_px_um,
                min_object_radius_px=min_object_radius_px,
                fill_holes=fill_holes,
                rag_merge=rag_merge,
                merge_harmonics=merge_harmonics,
            )
            masks_list.append(lbl_w.astype(np.int32))
            f_list.append(f_win)
            z_list.append(z_win)
            a_list.append(a_win)
            times_s.append(0.5 * float(i0 + i1 - 1) * eff_dt)

        masks_stack = torch.from_numpy(np.stack(masks_list, axis=0).astype(np.int32))
        info: Dict[str, Any] = {
            "window_bounds": bounds,
            "window_times_s": times_s,
            "freq_maps": np.stack(f_list, axis=0),
            "z_maps": np.stack(z_list, axis=0),
            "amp_maps": np.stack(a_list, axis=0),
            "dt_s": eff_dt,
            "n_frames": int(T_feat),
            "pixel_um": eff_px_um,
            "voxel_um": acq.get("voxel_um"),
            "is_3d": False,
        }
        return (masks_stack, info) if return_maps else masks_stack

    # --- Branch 2: MovieStream (ring-buffered streaming windows) or Raw Tensor/Array ---
    from .tensor import extract_metadata

    is_movie_stream = hasattr(source, "iter_temporal_windows") and hasattr(source, "metadata") and not isinstance(
        source, (torch.Tensor, np.ndarray)
    )
    resolved_meta = extract_metadata(source, copy_obj=True)
    acq = resolved_meta.to_dict() if resolved_meta is not None else {}
    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else float(acq.get("dt_s") or 1.0)
    eff_vox = voxel_um if voxel_um is not None else acq.get("voxel_um")
    eff_px_um = float(pixel_um) if (pixel_um is not None and float(pixel_um) > 0) else None
    if eff_px_um is None and isinstance(eff_vox, dict) and eff_vox.get("x"):
        eff_px_um = float(eff_vox["x"])
    elif eff_px_um is None and isinstance(eff_vox, (list, tuple)) and len(eff_vox) >= 2 and eff_vox[-1]:
        eff_px_um = float(eff_vox[-1])

    if is_movie_stream:
        T_tot = int((acq.get("sizes") or {}).get("T", 0))
    else:
        src_t = source if isinstance(source, torch.Tensor) else torch.as_tensor(np.asarray(source))
        T_tot = int(src_t.shape[0])

    if T_tot < 8:
        raise ValueError(f"segment_fm_barcodes_timeseries requires at least 8 frames, got T={T_tot}.")

    if window_frames is not None:
        w_f = max(8, min(T_tot, int(window_frames)))
    elif window_s is not None:
        w_f = max(8, min(T_tot, int(round(float(window_s) / eff_dt))))
    else:
        w_f = min(T_tot, max(24, T_tot // 4))

    if step_frames is not None:
        s_f = max(1, int(step_frames))
    elif step_s is not None:
        s_f = max(1, int(round(float(step_s) / eff_dt)))
    else:
        s_f = max(1, w_f // 2)

    masks_list = []
    f_list = []
    z_list = []
    a_list = []
    bounds = []
    times_s = []
    is_3d_out = False

    if is_movie_stream:
        win_iter = source.iter_temporal_windows(window_size=w_f, step_size=s_f, z_policy=z_policy)
    else:
        win_bounds_raw: List[Tuple[int, int]] = []
        pos = 0
        while pos < T_tot:
            end = min(pos + w_f, T_tot)
            if end - pos >= min(8, w_f):
                win_bounds_raw.append((pos, end))
            elif win_bounds_raw and end == T_tot and (T_tot - w_f) > win_bounds_raw[-1][0]:
                win_bounds_raw.append((max(0, T_tot - w_f), T_tot))
            if end >= T_tot:
                break
            pos += s_f
        win_iter = ((i0, i1, src_t[i0:i1]) for i0, i1 in win_bounds_raw)

    for i0, i1, w_tensor in win_iter:
        m_w, feat_w = segment_fm_barcodes(
            w_tensor,
            carrier_channel=carrier_channel,
            dt_s=eff_dt,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            z_policy=z_policy,
            voxel_um=eff_vox,
            pixel_um=eff_px_um,
            z_thresh=z_thresh,
            freq_cliff_mhz=freq_cliff_mhz,
            node_bridge_px=node_bridge_px,
            min_area_px=min_area_px,
            min_object_radius_px=min_object_radius_px,
            fill_holes=fill_holes,
            rag_merge=rag_merge,
            merge_harmonics=merge_harmonics,
            detrend_degree=detrend_degree,
            window_mode=window_mode,
            device=device,
            return_features=True,
            **seg_kwargs,
        )
        is_3d_out = bool((feat_w.get("info") or {}).get("is_3d", False))
        masks_list.append(m_w.astype(np.int32))
        f_list.append(np.asarray(feat_w["freq_mhz"], dtype=np.float32))
        z_list.append(np.asarray(feat_w["z_score"], dtype=np.float32))
        a_list.append(np.asarray(feat_w["amp_phys"], dtype=np.float32))
        bounds.append((int(i0), int(i1)))
        times_s.append(0.5 * float(i0 + i1 - 1) * eff_dt)

    masks_stack = torch.from_numpy(np.stack(masks_list, axis=0).astype(np.int32))
    info = {
        "window_bounds": bounds,
        "window_times_s": times_s,
        "freq_maps": np.stack(f_list, axis=0),
        "z_maps": np.stack(z_list, axis=0),
        "amp_maps": np.stack(a_list, axis=0),
        "dt_s": eff_dt,
        "n_frames": int(T_tot),
        "pixel_um": eff_px_um,
        "voxel_um": eff_vox,
        "is_3d": is_3d_out,
    }
    return (masks_stack, info) if return_maps else masks_stack


def track_fm_barcodes(
    window_masks: Union[Sequence[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor],
    window_freqs_or_info: Union[Dict[str, Any], Sequence[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor],
    window_times_s: Optional[Sequence[float]] = None,
    *,
    pixel_um: Optional[float] = None,
    voxel_um: Optional[Union[Dict[str, Optional[float]], Sequence[float]]] = None,
    max_disp_um: Optional[float] = None,
    max_disp_px: float = 25.0,
    max_df_mhz: float = 3.5,
    iou_weight: float = 0.6,
    freq_ema_alpha: float = 0.35,
    max_gap_windows: int = 2,
    coalesce_nodal_splits: bool = True,
    coalesce_df_mhz: float = 1.5,
    coalesce_dilate_px: int = 2,
    window_bounds: Optional[Sequence[Tuple[int, int]]] = None,
    expand_to_frames: Optional[int] = None,
    min_track_windows: int = 1,
) -> Tuple[torch.Tensor, pd.DataFrame]:
    """
    Lightweight, FM-aware 2D+T and 3D+T cell tracker linking per-window FM-barcode
    segmentation masks using joint spatial-IoU, centroid-displacement, and EMA-smoothed
    carrier-frequency (`|f - f_ema|`) Hungarian LAP matching with bounded gap closing
    and optional standing-wave nodal-waist coalescence.

    Parameters
    ----------
    window_masks : Tensor, ndarray, or sequence of 2D/3D integer label arrays
        Per-window masks `(N_win, Y, X)` or `(N_win, Z, Y, X)` from
        `segment_fm_barcodes_timeseries` (or any custom per-window mask stack).
    window_freqs_or_info : dict or sequence/array of frequency maps
        Either the `info` dict returned by `segment_fm_barcodes_timeseries`, or
        an `(N_win, ...)` array/sequence of per-pixel carrier frequency maps (mHz).
    expand_to_frames : int, optional
        If provided (e.g. `expand_to_frames=len(img)`), expands the `(N_win, ...)`
        tracked window labels onto a full frame-rate `(T, Y, X)` or `(T, Z, Y, X)`
        tensor ready to drop directly into `cs.cwt.process_cwt_image_cellstreams`.

    Returns
    -------
    tracked_masks : torch.Tensor (int32)
        Shape `(N_win, ...)` (or `(expand_to_frames, ...)` when expanded).
    tracks_df : pandas.DataFrame
        Per-track summary statistics (`track_id`, `n_windows`, `alive_frac`,
        `freq_med_mhz`, `freq_drift_mhz`, displacement, centroids, area/volume).
    """
    # Unpack info dict if passed directly from segment_fm_barcodes_timeseries
    info_dict: Dict[str, Any] = window_freqs_or_info if isinstance(window_freqs_or_info, dict) else {}
    if info_dict:
        raw_freqs = info_dict["freq_maps"]
        if window_times_s is None:
            window_times_s = info_dict.get("window_times_s")
        if window_bounds is None:
            window_bounds = info_dict.get("window_bounds")
        if pixel_um is None:
            pixel_um = info_dict.get("pixel_um")
        if voxel_um is None:
            voxel_um = info_dict.get("voxel_um")
    else:
        raw_freqs = window_freqs_or_info

    if isinstance(window_masks, torch.Tensor):
        masks_list = [window_masks[i].detach().cpu().numpy().astype(np.int32, copy=False) for i in range(window_masks.shape[0])]
    elif isinstance(window_masks, np.ndarray):
        masks_list = [window_masks[i].astype(np.int32, copy=False) for i in range(window_masks.shape[0])]
    else:
        masks_list = [
            (m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)).astype(np.int32, copy=False)
            for m in window_masks
        ]

    n_win = len(masks_list)
    if n_win == 0:
        return torch.empty((0,), dtype=torch.int32), pd.DataFrame()

    if isinstance(raw_freqs, torch.Tensor):
        freqs_list = [raw_freqs[i].detach().cpu().numpy().astype(np.float32, copy=False) for i in range(raw_freqs.shape[0])]
    elif isinstance(raw_freqs, np.ndarray):
        freqs_list = [raw_freqs[i].astype(np.float32, copy=False) for i in range(raw_freqs.shape[0])]
    else:
        freqs_list = [
            (f.detach().cpu().numpy() if isinstance(f, torch.Tensor) else np.asarray(f)).astype(np.float32, copy=False)
            for f in raw_freqs
        ]

    is_3d = masks_list[0].ndim == 3
    if not is_3d and masks_list[0].ndim != 2:
        raise ValueError(f"Expected 2D (Y, X) or 3D (Z, Y, X) masks per window, got ndim={masks_list[0].ndim}")

    # Resolve physical spacing (falls back cleanly to 1.0 = pixel coordinates)
    if is_3d:
        if isinstance(voxel_um, dict):
            dz = float(voxel_um.get("z") or 2.5)
            dy = float(voxel_um.get("y") or pixel_um or 1.0)
            dx = float(voxel_um.get("x") or pixel_um or 1.0)
        elif isinstance(voxel_um, (list, tuple)) and len(voxel_um) == 3:
            dz, dy, dx = float(voxel_um[0]), float(voxel_um[1]), float(voxel_um[2])
        else:
            px_fb = float(pixel_um) if (pixel_um is not None and float(pixel_um) > 0) else 1.0
            dz, dy, dx = 2.5 if pixel_um is not None else 1.0, px_fb, px_fb
        has_um = (voxel_um is not None) or (pixel_um is not None)
    else:
        if pixel_um is not None and float(pixel_um) > 0:
            dy = dx = float(pixel_um)
            has_um = True
        elif isinstance(voxel_um, dict) and (voxel_um.get("x") or voxel_um.get("y")):
            dx = float(voxel_um.get("x") or voxel_um.get("y"))
            dy = float(voxel_um.get("y") or dx)
            has_um = True
        elif isinstance(voxel_um, (list, tuple)) and len(voxel_um) >= 2 and voxel_um[-1]:
            dy, dx = float(voxel_um[-2]), float(voxel_um[-1])
            has_um = True
        else:
            dy = dx = 1.0
            has_um = False
        dz = 1.0

    r_max = float(max_disp_um) if (max_disp_um is not None and float(max_disp_um) > 0) else float(max_disp_px) * max(dy, dx)
    r_max = max(r_max, 1e-3)
    f_max = max(float(max_df_mhz), 1e-3)
    w_iou = float(np.clip(iou_weight, 0.0, 0.95))
    ema_a = float(np.clip(freq_ema_alpha, 0.05, 1.0))

    if window_times_s is None:
        times_arr = [float(i) for i in range(n_win)]
    else:
        times_arr = [float(t) for t in window_times_s]

    # Extract per-window object descriptors with compact bbox crops for fast exact IoU
    win_objects: List[List[Dict[str, Any]]] = []
    for w_idx in range(n_win):
        lbl = masks_list[w_idx]
        f_arr = freqs_list[w_idx]
        if is_3d and f_arr.ndim == 4:
            f_arr = f_arr[0]
        elif (not is_3d) and f_arr.ndim == 3:
            f_arr = f_arr[0]
        objs: List[Dict[str, Any]] = []
        for cid in [int(x) for x in np.unique(lbl) if int(x) > 0]:
            m = lbl == cid
            f_vals = f_arr[m]
            fin = np.isfinite(f_vals)
            f_med = float(np.median(f_vals[fin])) if np.any(fin) else np.nan
            if is_3d:
                zs, ys, xs = np.where(m)
                bbox, crop = _bbox_and_crop_3d(m)
                objs.append(
                    {
                        "local_id": cid,
                        "z": float(zs.mean()) * dz,
                        "y": float(ys.mean()) * dy,
                        "x": float(xs.mean()) * dx,
                        "freq_mhz": f_med,
                        "size": int(len(zs)),
                        "bbox": bbox,
                        "crop": crop,
                    }
                )
            else:
                ys, xs = np.where(m)
                bbox, crop = _bbox_and_crop_2d(m)
                objs.append(
                    {
                        "local_id": cid,
                        "z": 0.0,
                        "y": float(ys.mean()) * dy,
                        "x": float(xs.mean()) * dx,
                        "freq_mhz": f_med,
                        "size": int(len(ys)),
                        "bbox": bbox,
                        "crop": crop,
                    }
                )
        win_objects.append(objs)

    next_tid = 1
    tracks: Dict[int, List[Dict[str, Any]]] = {}
    track_f_ema: Dict[int, float] = {}
    last_seen_win: Dict[int, int] = {}
    win_local_to_tid: List[Dict[int, int]] = [{} for _ in range(n_win)]

    def _start_track(w_idx: int, o: Dict[str, Any]) -> int:
        nonlocal next_tid
        tid = next_tid
        next_tid += 1
        tracks[tid] = [{"win": w_idx, **o}]
        track_f_ema[tid] = o["freq_mhz"]
        last_seen_win[tid] = w_idx
        win_local_to_tid[w_idx][o["local_id"]] = tid
        return tid

    def _append_track(tid: int, w_idx: int, o: Dict[str, Any]) -> None:
        tracks[tid].append({"win": w_idx, **o})
        if np.isfinite(o["freq_mhz"]):
            prev_f = track_f_ema.get(tid, np.nan)
            track_f_ema[tid] = o["freq_mhz"] if not np.isfinite(prev_f) else ((1.0 - ema_a) * prev_f + ema_a * o["freq_mhz"])
        last_seen_win[tid] = w_idx
        win_local_to_tid[w_idx][o["local_id"]] = tid

    for o in win_objects[0]:
        _start_track(0, o)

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
                _start_track(w_idx, o)
            continue

        cost = np.full((len(eligible_tids), len(objs)), big_cost, dtype=np.float64)
        for ti, tid in enumerate(eligible_tids):
            prev = tracks[tid][-1]
            gap_steps = max(1, w_idx - prev["win"])
            r_gate = r_max * math.sqrt(float(gap_steps))
            f_ref = track_f_ema.get(tid, prev["freq_mhz"])
            for oi, o in enumerate(objs):
                dr = math.sqrt((o["z"] - prev["z"]) ** 2 + (o["y"] - prev["y"]) ** 2 + (o["x"] - prev["x"]) ** 2)
                iou = _crop_iou(prev["bbox"], prev["crop"], o["bbox"], o["crop"])
                df = abs(o["freq_mhz"] - f_ref) if (np.isfinite(o["freq_mhz"]) and np.isfinite(f_ref)) else 0.0
                if (dr <= r_gate or iou > 0.15) and df <= f_max:
                    disp_norm = min(dr / r_gate, 1.5)
                    spatial_term = (1.0 - w_iou) * disp_norm + w_iou * (1.0 - iou)
                    freq_term = df / f_max
                    gap_pen = 0.08 * float(gap_steps - 1)
                    cost[ti, oi] = math.sqrt(spatial_term**2 + freq_term**2) + gap_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_objs = set()
        matched_tids_this_win: Dict[int, Dict[str, Any]] = {}
        for r_i, c_i in zip(row_ind, col_ind):
            if cost[r_i, c_i] < big_cost * 0.5:
                tid = eligible_tids[r_i]
                o = objs[c_i]
                _append_track(tid, w_idx, o)
                matched_objs.add(c_i)
                matched_tids_this_win[tid] = o

        # Optional standing-wave nodal-waist coalescence: merge adjacent same-frequency split
        # fragments that touch a parent track matched in this window (or overlap its previous mask)
        for oi, o in enumerate(objs):
            if oi in matched_objs:
                continue
            merged_tid: Optional[int] = None
            if coalesce_nodal_splits and np.isfinite(o["freq_mhz"]):
                best_df = float(coalesce_df_mhz) + 1e-9
                for tid, m_obj in matched_tids_this_win.items():
                    f_ref = track_f_ema.get(tid, m_obj["freq_mhz"])
                    if not np.isfinite(f_ref):
                        continue
                    df_c = abs(o["freq_mhz"] - f_ref)
                    if df_c > float(coalesce_df_mhz):
                        continue
                    # Must touch/near-touch the matched twin OR overlap the track's previous mask
                    prev_obs = tracks[tid][-2] if len(tracks[tid]) >= 2 else m_obj
                    near_twin = _crops_within_margin(m_obj["bbox"], m_obj["crop"], o["bbox"], o["crop"], margin_px=coalesce_dilate_px)
                    overlaps_parent = _crop_iou(prev_obs["bbox"], prev_obs["crop"], o["bbox"], o["crop"]) > 0.05
                    if (near_twin or overlaps_parent) and df_c < best_df:
                        best_df = df_c
                        merged_tid = tid
            if merged_tid is not None:
                win_local_to_tid[w_idx][o["local_id"]] = merged_tid
                # Merge pixel count & bbox into the current window's observation for accurate geometry
                cur_obs = tracks[merged_tid][-1]
                cur_obs["size"] = int(cur_obs["size"]) + int(o["size"])
            else:
                _start_track(w_idx, o)

    # Filter tracks shorter than min_track_windows and assign contiguous track IDs 1..K
    keep_tids = [tid for tid in sorted(tracks.keys()) if len(tracks[tid]) >= max(1, int(min_track_windows))]
    tid_remap = {old_tid: new_idx + 1 for new_idx, old_tid in enumerate(keep_tids)}

    relabeled_list: List[np.ndarray] = []
    for w_idx in range(n_win):
        src = masks_list[w_idx]
        dst = np.zeros_like(src, dtype=np.int32)
        for lid, old_tid in win_local_to_tid[w_idx].items():
            new_tid = tid_remap.get(old_tid)
            if new_tid is not None:
                dst[src == lid] = new_tid
        relabeled_list.append(dst)

    relabeled_arr = np.stack(relabeled_list, axis=0)  # (N_win, ...)

    # Optionally expand window-level tracked masks onto full frame-rate (T, ...) stack
    if expand_to_frames is not None and int(expand_to_frames) > 0:
        T_out = int(expand_to_frames)
        if window_bounds is not None and len(window_bounds) == n_win:
            mids = np.array([0.5 * (float(a) + float(b) - 1.0) for a, b in window_bounds], dtype=np.float64)
        else:
            mids = np.linspace(0.0, float(max(T_out - 1, 0)), n_win, dtype=np.float64)
        frame_idx = np.arange(T_out, dtype=np.float64)
        nearest_win = np.argmin(np.abs(frame_idx[:, None] - mids[None, :]), axis=1)
        out_tensor = torch.from_numpy(relabeled_arr[nearest_win].astype(np.int32, copy=True))
    else:
        out_tensor = torch.from_numpy(relabeled_arr.astype(np.int32, copy=False))

    rows: List[Dict[str, Any]] = []
    for old_tid in keep_tids:
        new_tid = tid_remap[old_tid]
        obs = tracks[old_tid]
        fs = [o["freq_mhz"] for o in obs if np.isfinite(o["freq_mhz"])]
        zs = [o["z"] for o in obs]
        ys = [o["y"] for o in obs]
        xs = [o["x"] for o in obs]
        sizes = [o["size"] for o in obs]
        w0 = int(obs[0]["win"])
        w1 = int(obs[-1]["win"])
        t0 = times_arr[w0] if w0 < len(times_arr) else float(w0)
        t1 = times_arr[w1] if w1 < len(times_arr) else float(w1)
        disp_xy = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        row: Dict[str, Any] = {
            "track_id": int(new_tid),
            "n_windows": int(len(obs)),
            "alive_frac": float(len(obs)) / float(n_win),
            "first_win": w0,
            "last_win": w1,
            "first_time_s": float(t0),
            "last_time_s": float(t1),
            "freq_med_mhz": float(np.median(fs)) if fs else np.nan,
            "freq_start_mhz": float(fs[0]) if fs else np.nan,
            "freq_end_mhz": float(fs[-1]) if fs else np.nan,
            "freq_drift_mhz": float(fs[-1] - fs[0]) if len(fs) >= 2 else 0.0,
            "disp_xy_um" if has_um else "disp_xy_px": float(disp_xy),
            "mean_voxels" if is_3d else "mean_area_px": float(np.mean(sizes)),
            "centroid_y": float(np.mean(ys)) / dy,
            "centroid_x": float(np.mean(xs)) / dx,
        }
        if is_3d:
            row["disp_3d_um" if has_um else "disp_3d_vox"] = float(math.sqrt((zs[-1] - zs[0]) ** 2 + disp_xy**2))
            row["centroid_z"] = float(np.mean(zs)) / dz
        rows.append(row)

    return out_tensor, pd.DataFrame(rows)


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


def extract_fm_maps_from_fft(
    fft_features: Dict[str, Any],
    carrier_index: int = 0,
    cutoff_frequency_bin: int = 3,
    max_bin: Optional[int] = None,
    dt_s: Optional[float] = None,
    n_frames: Optional[int] = None,
    main_lobe_exclusion_bins: int = 2,
) -> Dict[str, Any]:
    """
    Extract sub-bin log-parabolic frequency maps and main-lobe/sub-band-excluded
    spectral SNR (`z_score`) directly from a `generate_fft_features(...)` dictionary.
    """
    amp_key = "full_amplitude" if "full_amplitude" in fft_features else "normalized_amplitude"
    if amp_key not in fft_features:
        raise ValueError("fft_features must contain 'full_amplitude' or 'normalized_amplitude'.")

    amp_t = fft_features[amp_key]
    if not isinstance(amp_t, torch.Tensor):
        amp_t = torch.as_tensor(np.asarray(amp_t))
    if amp_t.dim() == 4:
        c_idx = min(max(0, int(carrier_index)), int(amp_t.shape[1]) - 1)
        amp = amp_t[:, c_idx].detach().cpu().float()  # (F, H, W)
    elif amp_t.dim() == 3:
        amp = amp_t.detach().cpu().float()
    else:
        raise ValueError(f"Expected 3D or 4D FFT amplitude tensor, got shape {tuple(amp_t.shape)}")

    F_tot, H, W = amp.shape
    lo = max(1, min(int(cutoff_frequency_bin), F_tot - 2))
    hi = F_tot if max_bin is None else max(lo + 2, min(int(max_bin), F_tot))
    sub = amp[lo:hi]  # (K, H, W)
    K = int(sub.shape[0])

    # Suppress monotonic 1/f edge ramps by preferring interior local spectral maxima when possible
    if K >= 3:
        is_loc = torch.zeros_like(sub, dtype=torch.bool)
        is_loc[1:-1] = (sub[1:-1] >= sub[:-2]) & (sub[1:-1] >= sub[2:])
        scored = torch.where(is_loc, sub, torch.full_like(sub, -1.0))
        has_loc = is_loc.any(dim=0)
        rel_loc = scored.argmax(dim=0)
        rel_raw = sub.argmax(dim=0)
        rel_k = torch.where(has_loc, rel_loc, rel_raw)
    else:
        rel_k = sub.argmax(dim=0)

    pk_bin = lo + rel_k
    pk_mag = amp.gather(0, pk_bin.unsqueeze(0)).squeeze(0)

    # 3-point log-parabolic sub-bin interpolation
    kp = (pk_bin - 1).clamp(1, F_tot - 1).unsqueeze(0)
    kn = (pk_bin + 1).clamp(1, F_tot - 1).unsqueeze(0)
    a = torch.log(amp.gather(0, kp).squeeze(0).clamp(min=1e-12))
    b = torch.log(pk_mag.clamp(min=1e-12))
    g = torch.log(amp.gather(0, kn).squeeze(0).clamp(min=1e-12))
    den = a - 2.0 * b + g
    can_i = (pk_bin > 1) & (pk_bin < (F_tot - 1)) & (den.abs() > 1e-12)
    dp = torch.where(can_i, 0.5 * (a - g) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    subbin = pk_bin.float() + dp

    # Main-lobe & sub-band-excluded noise floor over [lo .. F_tot-1]
    bg_start = lo if (F_tot - lo) >= 8 else 1
    pos_mag = amp[bg_start:]
    bins_p = torch.arange(bg_start, F_tot).view(-1, 1, 1)
    bm = (
        ((bins_p - pk_bin.unsqueeze(0)).abs() > int(main_lobe_exclusion_bins))
        & ((bins_p - 2 * pk_bin.unsqueeze(0)).abs() > 1)
    )
    cnt = bm.float().sum(dim=0)
    bm = torch.where(cnt.unsqueeze(0) >= 2.0, bm, bins_p != pk_bin.unsqueeze(0))
    cnt = bm.float().sum(dim=0).clamp(min=1.0)
    mu = (pos_mag * bm.float()).sum(dim=0) / cnt
    sd = torch.sqrt((((pos_mag - mu.unsqueeze(0)) ** 2) * bm.float()).sum(dim=0) / cnt.clamp(min=2.0))
    z_map = ((pk_mag - mu) / (sd + 1e-8)).numpy().astype(np.float32)

    # Resolve dt_s / n_frames from fft_features["_attrs"] if available
    attrs = fft_features.get("_attrs") if isinstance(fft_features.get("_attrs"), dict) else {}
    acq = attrs.get("acquisition") if isinstance(attrs.get("acquisition"), dict) else {}
    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else (float(acq["dt_s"]) if acq.get("dt_s") else None)
    eff_n = int(n_frames) if n_frames is not None else (int((acq.get("sizes") or {}).get("T", 0)) or (2 * (F_tot - 1)))

    if eff_dt is not None and eff_dt > 0 and eff_n > 0:
        df_mhz = 1000.0 / (float(eff_n) * eff_dt)
        freq_map = (subbin * df_mhz).numpy().astype(np.float32)
        units = "mHz"
    else:
        df_mhz = 1.0
        freq_map = subbin.numpy().astype(np.float32)
        units = "bins"

    return {
        "freq_mhz": freq_map,
        "z_score": z_map,
        "amp_peak": pk_mag.numpy().astype(np.float32),
        "df_step_mhz": float(df_mhz),
        "n_band_bins": int(K),
        "units": units,
    }


def segment_fm_barcodes(
    image: Union[torch.Tensor, np.ndarray],
    *,
    carrier_channel: int = 0,
    dt_s: Optional[float] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    cutoff_frequency_bin: Optional[int] = None,
    max_bin: Optional[int] = None,
    z_policy: str = "max",
    voxel_um: Optional[Union[Dict[str, Optional[float]], Sequence[float]]] = None,
    pixel_um: Optional[float] = None,
    z_thresh: Union[float, str] = "auto",
    freq_cliff_mhz: Union[float, str] = "auto",
    node_bridge_px: Union[int, str] = "auto",
    min_area_px: Union[int, str] = "auto",
    max_domain_radius_px: Optional[float] = None,
    min_object_radius_px: float = 0.0,
    fill_holes: bool = True,
    rag_merge: bool = True,
    merge_harmonics: bool = True,
    node_bridge_um: Union[float, str] = 1.8,
    min_voxels: Union[int, str] = 20,
    max_domain_radius_um: Optional[float] = 16.0,
    detrend_degree: int = 1,
    window_mode: str = "hann",
    register: bool = False,
    fft_features: Optional[Dict[str, Any]] = None,
    metadata: Optional[Any] = None,
    acquisition_metadata: Optional[Any] = None,
    save_masks_path: Optional[Union[str, Any]] = None,
    device: Optional[str] = None,
    return_features: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    General-purpose, mask-free 2D or 3D FM-barcode auto-segmentation.

    Automatically detects and segments oscillating cells directly from a time-series
    movie (`(T, Y, X)`, `(T, C, Y, X)`, or 5D `(T, Z, C, Y, X)`) without requiring
    Cellpose or pre-existing masks. Uses the sub-bin Phase Vocoder (or precomputed
    `fft_features`) followed by scale-adaptive `segment_isofreq_objects` (2D) or
    `segment_isofreq_objects_3d` (3D when 5D with `z_policy="keep"`).

    Parameters
    ----------
    image : torch.Tensor or np.ndarray
        Input microscopy movie `(T, Y, X)`, `(T, C, Y, X)`, or `(T, Z, C, Y, X)`.
    carrier_channel : int, default 0
        Oscillatory carrier channel index (e.g., MinD).
    dt_s : float, optional
        Frame interval in seconds (auto-read from `acquisition_metadata` when omitted;
        defaults to `1.0`).
    min_freq_mhz, max_freq_mhz : float, optional
        Physical carrier search band in mHz. When omitted, derived from
        `cutoff_frequency_bin` / `max_bin` or a drift-safe default band.
    z_policy : str, default "max"
        For 5D Z-stacks: `"keep"` produces 3D `(Z, Y, X)` masks via
        `segment_isofreq_objects_3d`; `"max"` or `"spectral_3d"` produces 2D `(Y, X)` masks.
    z_thresh, freq_cliff_mhz, node_bridge_px, min_area_px : float/int or "auto"
        Segmentation thresholds; `"auto"` adapts across resolutions and frame counts.
    min_object_radius_px : float, default 0.0
        Optional minimum inscribed object radius in pixels (e.g., `3.0` to keep somata
        and suppress thin neurites).
    register : bool, default False
        If `True`, runs wave-safe rigid registration prior to FM-barcode extraction.
    save_masks_path : str or Path, optional
        If provided, saves the resulting integer label mask as a TIFF file.
    return_features : bool, default False
        If `True`, returns `(masks, features_dict)` containing `freq_mhz`, `z_score`,
        `amp_phys`, `intensity_proj`, and `info`.
    """
    from .spectral import generate_vocoder_features
    from .tensor import resolve_image_and_metadata
    from .utils import _coerce_tensor, get_compute_device, normalize_dims

    raw_img, resolved_meta, _ = resolve_image_and_metadata(
        image,
        metadata=metadata,
        acquisition_metadata=acquisition_metadata,
        z_policy=z_policy,
        float_for_dsp=True,
    )
    img_t = _coerce_tensor(raw_img, float_for_dsp=True)
    acq = resolved_meta.to_dict() if resolved_meta is not None else (
        dict(acquisition_metadata) if isinstance(acquisition_metadata, dict) else {}
    )

    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else float(acq.get("dt_s") or 1.0)
    eff_vox = voxel_um if voxel_um is not None else acq.get("voxel_um")
    eff_px_um = float(pixel_um) if (pixel_um is not None and float(pixel_um) > 0) else None
    if eff_px_um is None and isinstance(eff_vox, dict) and eff_vox.get("x"):
        eff_px_um = float(eff_vox["x"])
    elif eff_px_um is None and isinstance(eff_vox, (list, tuple)) and len(eff_vox) >= 2 and eff_vox[-1]:
        eff_px_um = float(eff_vox[-1])

    is_5d = img_t.dim() == 5
    keep_3d = is_5d and str(z_policy).lower() == "keep"

    if keep_3d:
        T, Z_dim, C, H, W = img_t.shape
        car_idx = min(max(0, int(carrier_channel)), C - 1)
        work = img_t
        if register and T >= 3:
            from .registration import register_wave_safe_3d

            work = register_wave_safe_3d(work, reg_channel=car_idx, dt_s=eff_dt)
        int_proj = work[:, :, car_idx].float().mean(dim=0).detach().cpu().numpy()  # (Z, H, W)
        car_slice = work[:, :, car_idx : car_idx + 1]
    else:
        if is_5d and str(z_policy).lower() == "spectral_3d":
            T, _, C, H, W = img_t.shape
            car_idx = min(max(0, int(carrier_channel)), C - 1)
            work = img_t
            int_proj = work[:, :, car_idx].float().max(dim=1).values.mean(dim=0).detach().cpu().numpy()
            car_slice = work[:, :, car_idx : car_idx + 1]
        else:
            work = normalize_dims(img_t, 1, z_policy=z_policy)
            T, C, H, W = work.shape
            car_idx = min(max(0, int(carrier_channel)), C - 1)
            if register and T >= 3:
                from .registration import register_wave_safe

                work = register_wave_safe(work, reg_channel=car_idx, dt_s=eff_dt)
            int_proj = work[:, car_idx].float().mean(dim=0).detach().cpu().numpy()  # (H, W)
            car_slice = work[:, car_idx : car_idx + 1]

    df_mhz = 1000.0 / (float(max(T, 1)) * eff_dt)
    nyq_mhz = 500.0 / eff_dt

    # Resolve carrier search frequency band [f_min, f_max] in mHz
    if min_freq_mhz is not None and float(min_freq_mhz) > 0:
        f_min = float(min_freq_mhz)
    elif cutoff_frequency_bin is not None and int(cutoff_frequency_bin) > 0:
        f_min = max(1.0, float(cutoff_frequency_bin) * df_mhz)
    else:
        lo_bin = max(3, min(10, int(round(0.015 * T))))
        f_min = max(4.0, lo_bin * df_mhz)

    if max_freq_mhz is not None and float(max_freq_mhz) > f_min:
        f_max = min(nyq_mhz * 0.98, float(max_freq_mhz))
    elif max_bin is not None and int(max_bin) > 1:
        f_max = min(nyq_mhz * 0.98, float(max_bin) * df_mhz)
    else:
        f_max = max(f_min + 2.0 * df_mhz, nyq_mhz * 0.95)

    dev_str = str(device) if device is not None else str(get_compute_device(use_gpu=True))

    voc_dict: Optional[Dict[str, Any]] = None
    if fft_features is not None and not keep_3d:
        lo_b = int(cutoff_frequency_bin) if (cutoff_frequency_bin is not None and int(cutoff_frequency_bin) > 0) else max(2, int(round(f_min / df_mhz)))
        hi_b = int(max_bin) if (max_bin is not None and int(max_bin) > lo_b) else min(T // 2 + 1, int(math.ceil(f_max / df_mhz)) + 1)
        fm_ext = extract_fm_maps_from_fft(
            fft_features,
            carrier_index=car_idx,
            cutoff_frequency_bin=lo_b,
            max_bin=hi_b,
            dt_s=eff_dt,
            n_frames=T,
        )
        f_arr = fm_ext["freq_mhz"]
        z_arr = fm_ext["z_score"]
        amp_arr = fm_ext["amp_peak"]
        df_step = float(fm_ext["df_step_mhz"])
        n_band_bins = int(fm_ext["n_band_bins"])
    else:
        voc_dict = generate_vocoder_features(
            car_slice,
            dt_s=eff_dt,
            min_freq_mhz=f_min,
            max_freq_mhz=f_max,
            detrend_degree=detrend_degree,
            window_mode=window_mode,
            carrier_channel=0,
            z_policy="keep" if keep_3d else ("spectral_3d" if (is_5d and str(z_policy).lower() == "spectral_3d") else "max"),
            device=dev_str,
            compact=True,
        )
        f_arr = voc_dict["freq_mhz"][0].detach().cpu().numpy()
        z_arr = voc_dict["z_score"][0].detach().cpu().numpy()
        amp_arr = voc_dict["amp_phys"][0].detach().cpu().numpy()
        v_attrs = voc_dict.get("_attrs") or {}
        df_step = float(v_attrs.get("df_mhz") or df_mhz)
        n_band_bins = int(v_attrs.get("n_band_bins") or max(8, int(round((f_max - f_min) / max(df_step, 1e-6)))))

    if keep_3d:
        if isinstance(eff_vox, dict):
            vox_zyx = (
                float(eff_vox.get("z") or 2.5),
                float(eff_vox.get("y") or eff_px_um or 0.8),
                float(eff_vox.get("x") or eff_px_um or 0.8),
            )
        elif isinstance(eff_vox, (list, tuple)) and len(eff_vox) == 3:
            vox_zyx = (float(eff_vox[0]), float(eff_vox[1]), float(eff_vox[2]))
        else:
            px_fb = eff_px_um or 0.8
            vox_zyx = (2.5, px_fb, px_fb)
        masks, info = segment_isofreq_objects_3d(
            f_arr,
            z_arr,
            voxel_um=vox_zyx,
            z_thresh=z_thresh,
            freq_cliff_mhz=freq_cliff_mhz,
            node_bridge_um=node_bridge_um,
            min_voxels=min_voxels,
            max_domain_radius_um=max_domain_radius_um,
            df_step_mhz=df_step,
            n_band_bins=n_band_bins,
            return_info=True,
        )
    else:
        masks, info = segment_isofreq_objects(
            f_arr,
            z_arr,
            intensity_proj=int_proj,
            z_thresh=z_thresh,
            freq_cliff_mhz=freq_cliff_mhz,
            node_bridge_px=node_bridge_px,
            min_area_px=min_area_px,
            df_step_mhz=df_step,
            n_band_bins=n_band_bins,
            pixel_um=eff_px_um,
            max_domain_radius_px=max_domain_radius_px,
            min_object_radius_px=min_object_radius_px,
            fill_holes=fill_holes,
            rag_merge=rag_merge,
            merge_harmonics=merge_harmonics,
            return_info=True,
        )

    info["min_freq_mhz"] = round(float(f_min), 3)
    info["max_freq_mhz"] = round(float(f_max), 3)
    info["dt_s"] = float(eff_dt)
    info["carrier_channel"] = int(car_idx)
    info["is_3d"] = bool(keep_3d)

    if save_masks_path is not None:
        from pathlib import Path
        import tifffile

        out_p = Path(save_masks_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_dtype = np.uint16 if int(masks.max()) < 65535 else np.int32
        tifffile.imwrite(str(out_p), masks.astype(save_dtype))
        info["saved_masks_path"] = str(out_p)

    if return_features:
        out_feat = {
            "freq_mhz": f_arr,
            "z_score": z_arr,
            "amp_phys": amp_arr,
            "intensity_proj": int_proj,
            "vocoder": voc_dict,
            "info": info,
        }
        if acq:
            out_feat["_attrs"] = {"acquisition": acq, "dt_s": float(eff_dt)}
        return masks, out_feat
    return masks


_FM_AUTO_SEG_KEYS = (
    "z_thresh",
    "freq_cliff_mhz",
    "node_bridge_px",
    "min_area_px",
    "max_domain_radius_px",
    "min_object_radius_px",
    "fill_holes",
    "rag_merge",
    "merge_harmonics",
    "pixel_um",
    "detrend_degree",
    "window_mode",
    "register",
)


def pop_auto_segment_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Extract optional FM auto-segmentation keyword arguments from a pipeline kwargs dict."""
    out: Dict[str, Any] = {}
    nested = kwargs.pop("auto_segment_kwargs", None)
    if isinstance(nested, dict):
        out.update(nested)
    for k in _FM_AUTO_SEG_KEYS:
        if k in kwargs:
            out[k] = kwargs.pop(k)
    return out


def resolve_or_auto_segment_masks(
    image: torch.Tensor,
    masks: Any,
    *,
    carrier_channel: int = 0,
    auto_segment: Any = None,
    auto_segment_kwargs: Optional[Dict[str, Any]] = None,
    sampling: Optional[Dict[str, Any]] = None,
    acquisition_metadata: Optional[Dict[str, Any]] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    cutoff_frequency_bin: Optional[int] = None,
    max_bin: Optional[int] = None,
    save_masks_path: Optional[Union[str, Any]] = None,
    device: Optional[str] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    """
    Return existing `masks` unchanged or auto-generate 2D masks from `image` via
    FM-barcode segmentation (`segment_fm_barcodes`) or oscillatory foreground fallback.
    """
    if masks is not None:
        return masks, None

    if auto_segment is False or (isinstance(auto_segment, str) and auto_segment.strip().lower() in ("none", "false", "off")):
        raise ValueError("masks is None and auto_segment is disabled. Provide masks or set auto_segment='isofreq'.")

    method = "isofreq" if (auto_segment is None or auto_segment is True) else str(auto_segment).strip().lower()
    from .tensor import extract_metadata

    resolved_meta = extract_metadata(image, acquisition_metadata, copy_obj=False)
    acq = resolved_meta.to_dict() if resolved_meta is not None else (
        dict(acquisition_metadata) if isinstance(acquisition_metadata, dict) else {}
    )
    dt_s: Optional[float] = None
    if isinstance(sampling, dict) and sampling.get("fs") and float(sampling["fs"]) > 0:
        dt_s = 1.0 / float(sampling["fs"])
    elif acq.get("dt_s"):
        dt_s = float(acq["dt_s"])

    seg_kw = dict(auto_segment_kwargs or {})

    if method in ("foreground", "otsu"):
        min_a = seg_kw.get("min_area_px", 20)
        min_a_int = 20 if isinstance(min_a, str) else int(min_a)
        lbl_np = segment_oscillatory_foreground(image, dt_s=float(dt_s or 1.0), min_area_px=min_a_int)
        info: Dict[str, Any] = {"method": "foreground", "n_objects": int(lbl_np.max())}
        if save_masks_path is not None:
            from pathlib import Path
            import tifffile

            out_p = Path(save_masks_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(str(out_p), lbl_np.astype(np.uint16 if int(lbl_np.max()) < 65535 else np.int32))
            info["saved_masks_path"] = str(out_p)
        return torch.from_numpy(lbl_np.astype(np.int64)), info

    lbl_np, feat = segment_fm_barcodes(
        image,
        carrier_channel=int(carrier_channel or 0),
        dt_s=dt_s,
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        cutoff_frequency_bin=cutoff_frequency_bin,
        max_bin=max_bin,
        acquisition_metadata=acq,
        save_masks_path=save_masks_path,
        device=device,
        return_features=True,
        **seg_kw,
    )
    info = dict(feat.get("info") or {})
    info["method"] = "isofreq"
    logger.info(
        "Auto-segmented %d oscillating cell(s) via FM barcodes (carrier ch=%d, z_thresh=%s, freq_cliff=%s mHz, min_area=%s px).",
        info.get("n_objects", int(lbl_np.max())),
        int(carrier_channel or 0),
        info.get("z_thresh"),
        info.get("freq_cliff_mhz"),
        info.get("min_area_px"),
    )
    return torch.from_numpy(lbl_np.astype(np.int64)), info
