"""
cellstream.compartments.tracking

Sliding-window FM barcode segmentation, Hungarian FM domain tracking,
and 4D `(z, y, x, f*)` volumetric domain tracking.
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

from .fm_segment import segment_fm_barcodes, segment_isofreq_objects

logger = logging.getLogger(__name__)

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
    from ..tensor import extract_metadata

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

