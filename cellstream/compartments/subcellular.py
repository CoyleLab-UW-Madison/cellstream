"""
cellstream.compartments.subcellular

Oscillatory foreground segmentation, DMD spatial zone partitioning,
nuclear/cytoplasmic compartment separation, boundary shells/profiles,
Crofton morphology geometry, and aclonal spatial coherence metrics.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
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
    from ..workflows.opto_triage import partition_dmd_zones as _impl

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
    freq_col: str = "carrier_freq_mhz",
    stoich_col: Optional[str] = "log2_ED",
    min_stoich_diff: float = 0.38,
    shell_edges_um: Sequence[float] = (0.0, 22.0, 38.0, 56.0, 78.0),
) -> pd.DataFrame:
    """Compatibility wrapper forwarding to `cellstream.workflows.stemcell_manifold.compute_spatial_coherence_and_geometry`."""
    from ..workflows.stemcell_manifold import compute_spatial_coherence_and_geometry as _impl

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

