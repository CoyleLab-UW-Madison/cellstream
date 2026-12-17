"""
cellstream.workflows.opto_triage

Optogenetic DMD stimulation response and triage workflow:
- Bounded streaming and temporal striding via `MovieStream`
- Wave-safe block-median drift screening and warp
- DMD ROI rasterization and `IN_ROI` / `OUT_ROI` / `DARK_CONTROL` partitioning
- Piecewise PRE / ON / POST Phase Vocoder comparison and 10-state phenotype classification
  (`SHORT_PRE_NO_BASELINE`, `NO_PRE_OR_ON_WAVES`, `WAVE_SILENCE`, `AM_DROP_FM_SPEEDUP`,
   `AM_ATTENUATION`, `FM_SLOWDOWN`, `FM_SPEEDUP`, `WAVE_AWAKEN_CARGO`,
   `LOCALIZATION_ONLY`, `NO_CLEAR_EFFECT`)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from ..compartments import segment_oscillatory_foreground
from ..io import discover_image_and_mask_pairs, load_masks_optional, open_stream, save_dataframe_safely
from ..registration import register_wave_safe
from ..spectral import generate_vocoder_features

logger = logging.getLogger(__name__)


def rasterize_dmd_rois(dmd_rois: Sequence[Dict[str, Any]], height: int, width: int) -> np.ndarray:
    """
    Rasterize Nikon `StimulationROI` parameter dicts on a `(height, width)` grid
    using normalized `[-1, 1]` Y-down coordinates.
    """
    mask = np.zeros((int(height), int(width)), dtype=bool)
    if not dmd_rois or height <= 0 or width <= 0:
        return mask

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    for r in dmd_rois:
        cx = (float(r.get("centerX", 0.0)) + 1.0) * 0.5 * width
        cy = (float(r.get("centerY", 0.0)) + 1.0) * 0.5 * height
        rx = max(0.5, float(r.get("sizeX", 0.0)) * 0.25 * width)
        ry = max(0.5, float(r.get("sizeY", 0.0)) * 0.25 * height)
        dx = xx - cx
        dy = yy - cy
        rot = float(r.get("rotationZ", 0.0) or 0.0)
        if abs(rot) > 1e-6:
            c, s = math.cos(rot), math.sin(rot)
            dx_r = c * dx + s * dy
            dy_r = -s * dx + c * dy
        else:
            dx_r, dy_r = dx, dy

        st = str(r.get("shapeType", "Rectangle"))
        if st in ("Rectangle", "Square"):
            m = (np.abs(dx_r) <= rx) & (np.abs(dy_r) <= ry)
        elif st in ("Circle", "Ellipse"):
            m = ((dx_r / rx) ** 2 + (dy_r / ry) ** 2) <= 1.0
        elif st == "Ring":
            r2 = (dx_r / rx) ** 2 + (dy_r / ry) ** 2
            ratio = r.get("innerToOuterRatio")
            if ratio is not None and 0.0 < float(ratio) < 1.0:
                m = (r2 <= 1.0) & (r2 >= (float(ratio) ** 2))
            else:
                m = r2 <= 1.0
        elif st in ("Polygon", "Bezier") and r.get("basePoints"):
            from matplotlib.path import Path as MplPath

            pts = np.asarray(r["basePoints"], dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] >= 2:
                poly_px = np.column_stack(
                    [(pts[:, 0] + 1.0) * 0.5 * width, (pts[:, 1] + 1.0) * 0.5 * height]
                )
                grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
                m = MplPath(poly_px).contains_points(grid_pts).reshape(height, width)
            else:
                m = (np.abs(dx_r) <= rx) & (np.abs(dy_r) <= ry)
        else:
            m = (np.abs(dx_r) <= rx) & (np.abs(dy_r) <= ry)
        mask |= m
    return mask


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

    # Dilate the DMD polygon by `guard_dilation_px` so optical scatter / diffraction halos
    # around the illumination boundary never contaminate `out_roi` or `dark_control` baselines.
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


def _zone_stats(
    voc: Dict[str, torch.Tensor],
    raw_seg: torch.Tensor,
    mask: np.ndarray,
    ch: int,
    z_thresh: float,
) -> Dict[str, float]:
    n_px = int(mask.sum())
    if n_px == 0:
        return {
            "n_px": 0,
            "osc_frac": 0.0,
            "med_z": np.nan,
            "med_amp": np.nan,
            "med_freq_mhz": np.nan,
            "mean_intensity": np.nan,
        }
    z_map = voc["z_score"][ch].numpy()
    a_map = voc["amp_phys"][ch].numpy()
    f_map = voc["freq_mhz"][ch].numpy()
    i_map = raw_seg[:, ch].float().mean(dim=0).numpy()

    z_v = z_map[mask]
    a_v = a_map[mask]
    f_v = f_map[mask]
    i_v = i_map[mask]
    osc = z_v >= float(z_thresh)
    return {
        "n_px": n_px,
        "osc_frac": float(np.mean(osc)),
        "med_z": float(np.nanmedian(z_v)),
        "med_amp": float(np.nanmedian(a_v[osc])) if np.any(osc) else float(np.nanmedian(a_v)),
        "med_freq_mhz": float(np.nanmedian(f_v[osc])) if np.any(osc) else np.nan,
        "mean_intensity": float(np.nanmean(i_v)),
    }


def _classify_opto_phenotype(
    pre_in: Optional[Dict[str, float]],
    on_in: Optional[Dict[str, float]],
    pre_dark: Optional[Dict[str, float]],
    on_dark: Optional[Dict[str, float]],
    pre_cargo: Optional[Dict[str, float]] = None,
    on_cargo: Optional[Dict[str, float]] = None,
) -> Tuple[str, str, float, float, float]:
    if pre_in is None:
        return "SHORT_PRE_NO_BASELINE", "NO_DARK_CELLS", np.nan, np.nan, 0.0
    if on_in is None:
        return "NO_CLEAR_EFFECT", "NO_DARK_CELLS", np.nan, np.nan, 0.0

    # Evaluate dark-control sanity
    qc_flag = "NO_DARK_CELLS"
    if pre_dark and on_dark and pre_dark["n_px"] > 0 and on_dark["n_px"] > 0:
        if pre_dark["osc_frac"] >= 0.08:
            dark_amp_ratio = on_dark["med_amp"] / max(pre_dark["med_amp"], 1e-6)
            dark_f_shift = (
                abs(on_dark["med_freq_mhz"] - pre_dark["med_freq_mhz"]) / max(pre_dark["med_freq_mhz"], 1e-6)
                if np.isfinite(on_dark["med_freq_mhz"]) and np.isfinite(pre_dark["med_freq_mhz"])
                else 0.0
            )
            if dark_amp_ratio < 0.45 or dark_f_shift > 0.25:
                qc_flag = "STRAY_LIGHT_OR_GLOBAL_DRIFT"
            else:
                qc_flag = "CLEAN_DARK_CONTROL"
        else:
            qc_flag = "CLEAN_DARK_CONTROL"

    amp_ratio = on_in["med_amp"] / max(pre_in["med_amp"], 1e-6) if np.isfinite(pre_in["med_amp"]) else np.nan
    freq_ratio = (
        on_in["med_freq_mhz"] / max(pre_in["med_freq_mhz"], 1e-6)
        if np.isfinite(on_in["med_freq_mhz"]) and np.isfinite(pre_in["med_freq_mhz"])
        else np.nan
    )
    int_ratio = (
        on_in["mean_intensity"] / max(abs(pre_in["mean_intensity"]), 1e-6)
        if np.isfinite(pre_in["mean_intensity"])
        else 1.0
    )

    cargo_gain = 0.0
    if pre_cargo and on_cargo and np.isfinite(on_cargo["osc_frac"]) and np.isfinite(pre_cargo["osc_frac"]):
        cargo_gain = on_cargo["osc_frac"] - pre_cargo["osc_frac"]

    if pre_in["osc_frac"] < 0.05 and on_in["osc_frac"] < 0.05:
        if cargo_gain >= 0.15:
            return "WAVE_AWAKEN_CARGO", qc_flag, amp_ratio, freq_ratio, 1.5
        if abs(int_ratio - 1.0) >= 0.20:
            return "LOCALIZATION_ONLY", qc_flag, amp_ratio, freq_ratio, 1.0
        return "NO_PRE_OR_ON_WAVES", qc_flag, amp_ratio, freq_ratio, 0.0

    score = abs(1.0 - (amp_ratio if np.isfinite(amp_ratio) else 1.0)) + abs(
        1.0 - (freq_ratio if np.isfinite(freq_ratio) else 1.0)
    )

    if on_in["osc_frac"] < 0.05 or (np.isfinite(amp_ratio) and amp_ratio < 0.30):
        return "WAVE_SILENCE", qc_flag, amp_ratio, freq_ratio, max(score, 1.5)
    if cargo_gain >= 0.20:
        return "WAVE_AWAKEN_CARGO", qc_flag, amp_ratio, freq_ratio, max(score, 1.4)
    if np.isfinite(amp_ratio) and amp_ratio < 0.70 and np.isfinite(freq_ratio) and freq_ratio >= 1.15:
        return "AM_DROP_FM_SPEEDUP", qc_flag, amp_ratio, freq_ratio, score
    if np.isfinite(amp_ratio) and amp_ratio < 0.70:
        return "AM_ATTENUATION", qc_flag, amp_ratio, freq_ratio, score
    if np.isfinite(freq_ratio) and freq_ratio <= 0.85:
        return "FM_SLOWDOWN", qc_flag, amp_ratio, freq_ratio, score
    if np.isfinite(freq_ratio) and freq_ratio >= 1.15:
        return "FM_SPEEDUP", qc_flag, amp_ratio, freq_ratio, score
    if abs(int_ratio - 1.0) >= 0.20:
        return "LOCALIZATION_ONLY", qc_flag, amp_ratio, freq_ratio, max(score, 1.0)
    return "NO_CLEAR_EFFECT", qc_flag, amp_ratio, freq_ratio, score


def _resolve_epochs(
    epochs_spec: Optional[Sequence[Dict[str, Any]]],
    T: int,
    dt_s: float,
) -> List[Dict[str, Any]]:
    if not epochs_spec:
        return [{"name": "PRE", "state": "PRE", "i0": 0, "i1": T, "power_pct": 0.0}]
    out: List[Dict[str, Any]] = []
    for idx, ep in enumerate(epochs_spec):
        if "i0" in ep and "i1" in ep:
            i0 = max(0, min(T, int(ep["i0"])))
            i1 = max(i0, min(T, int(ep["i1"])))
        else:
            t0 = float(ep.get("t0_s", 0.0))
            t1 = float(ep.get("t1_s", T * dt_s))
            i0 = max(0, min(T, int(round(t0 / max(dt_s, 1e-6)))))
            i1 = max(i0, min(T, int(round(t1 / max(dt_s, 1e-6)))))
        state = str(ep.get("state", "PRE" if idx == 0 else "ON")).upper()
        if state == "CLEAN":
            state = "PRE"
        out.append(
            {
                "name": str(ep.get("name", f"{state}_{idx}")),
                "state": state,
                "i0": i0,
                "i1": i1,
                "power_pct": float(ep.get("power_pct", 0.0)),
            }
        )
    return out


def run_opto_triage_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    cargo_channel: Optional[int] = None,
    min_freq_mhz: float = 5.0,
    max_freq_mhz: float = 80.0,
    register: bool = True,
    drift_threshold_px: float = 2.5,
    temporal_block_s: float = 60.0,
    target_stream_dt_s: Optional[float] = 1.5,
    downsample_large_px: int = 1024,
    guard_dilation_px: int = 8,
    epochs_override: Optional[Sequence[Dict[str, Any]]] = None,
    dmd_roi_override: Optional[Sequence[Dict[str, Any]]] = None,
    z_thresh: float = 4.5,
    min_area_px: int = 16,
    z_policy: str = "max",
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute mode-aware OptoMinDE DMD stimulation triage across a file or folder.
    """
    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    out_dir = Path(output) if output else (Path(images_directory).parent / "opto_triage_results")
    cache_dir = out_dir / "per_run_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    epoch_rows: List[Dict[str, Any]] = []

    for img_fp, mask_fp in pairs:
        load_z = "max" if str(z_policy).lower() in ("keep", "spectral_3d") else z_policy
        with open_stream(str(img_fp)) as stream:
            meta = stream.metadata
            dt_raw = float(meta.dt_s or 1.0)
            t_stride = 1
            if target_stream_dt_s and dt_raw < 0.25 * float(target_stream_dt_s):
                t_stride = max(1, int(round(float(target_stream_dt_s) / dt_raw)))
            max_dim = max(int(meta.sizes.get("Y", 0)), int(meta.sizes.get("X", 0)))
            ds_by = 0.5 if max_dim >= int(downsample_large_px) else None

            img_t = stream.to_tensor(t_stride=t_stride, downsample_by=ds_by, z_policy=load_z)
            meta_eff = meta.transformed(downsample_by=ds_by, t_stride=t_stride, z_reduced=True)

        T, C, H, W = img_t.shape
        dt_eff = float(meta_eff.dt_s or dt_raw)

        raw_mask = load_masks_optional(mask_fp, downsample_by=ds_by)
        max_drift = 0.0
        if register and T >= 3:
            res_reg = register_wave_safe(
                img_t,
                masks=raw_mask,
                reg_channel=carrier_channel,
                dt_s=dt_eff,
                temporal_block_s=temporal_block_s,
                drift_threshold_px=drift_threshold_px,
                return_shifts=True,
            )
            if raw_mask is not None:
                img_t, raw_mask, shifts = res_reg
            else:
                img_t, shifts = res_reg
            max_drift = float(shifts.abs().max().item()) if shifts.numel() > 0 else 0.0

        if raw_mask is None:
            raw_mask = torch.from_numpy(segment_oscillatory_foreground(img_t, dt_s=dt_eff, min_area_px=min_area_px))
        lbl_2d = raw_mask[0].numpy() if raw_mask.dim() == 3 else raw_mask.numpy()

        rois = list(dmd_roi_override) if dmd_roi_override is not None else list(meta_eff.dmd_rois or [])
        roi_mask = rasterize_dmd_rois(rois, H, W)
        zones = partition_dmd_zones(lbl_2d, roi_mask, guard_dilation_px=guard_dilation_px)

        ep_spec = epochs_override if epochs_override is not None else meta_eff.epochs
        epochs = _resolve_epochs(ep_spec, T, dt_eff)

        pre_in_stats = pre_dark_stats = pre_cargo_stats = None
        on_in_stats = on_dark_stats = on_cargo_stats = None

        for ep in epochs:
            i0, i1 = ep["i0"], ep["i1"]
            if i1 - i0 < 6:
                continue
            seg = img_t[i0:i1]
            deg = 2 if (i1 - i0) * dt_eff >= 45.0 else 1
            voc = generate_vocoder_features(
                seg,
                dt_s=dt_eff,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                detrend_degree=deg,
                carrier_channel=carrier_channel,
                channel_delays_s=meta_eff.channel_delays_s,
                device=device,
            )

            z_map = {}
            for zname in ("in_roi", "out_roi", "dark_control"):
                st = _zone_stats(voc, seg, zones[zname], carrier_channel, z_thresh=z_thresh)
                z_map[zname] = st
                epoch_rows.append(
                    {
                        "filename": img_fp.name,
                        "epoch_name": ep["name"],
                        "epoch_state": ep["state"],
                        "zone": zname.upper(),
                        "i0": i0,
                        "i1": i1,
                        **st,
                    }
                )

            cargo_st = None
            if cargo_channel is not None and int(cargo_channel) < C:
                cargo_st = _zone_stats(voc, seg, zones["in_roi"], int(cargo_channel), z_thresh=z_thresh)

            if ep["state"] == "PRE" and pre_in_stats is None:
                pre_in_stats = z_map["in_roi"]
                pre_dark_stats = z_map["dark_control"]
                pre_cargo_stats = cargo_st
            elif ep["state"] == "ON" and on_in_stats is None:
                on_in_stats = z_map["in_roi"]
                on_dark_stats = z_map["dark_control"]
                on_cargo_stats = cargo_st

        phenotype, qc_flag, amp_ratio, freq_ratio, obj_score = _classify_opto_phenotype(
            pre_in_stats,
            on_in_stats,
            pre_dark_stats,
            on_dark_stats,
            pre_cargo_stats,
            on_cargo_stats,
        )

        summary_rows.append(
            {
                "filename": img_fp.name,
                "dt_s": dt_eff,
                "t_stride": t_stride,
                "n_frames": T,
                "n_rois": len(rois),
                "in_roi_px": int(zones["in_roi"].sum()),
                "out_roi_px": int(zones["out_roi"].sum()),
                "dark_px": int(zones["dark_control"].sum()),
                "max_drift_px": max_drift,
                "qc_flag": qc_flag,
                "phenotype": phenotype,
                "amp_ratio_on_pre": amp_ratio,
                "freq_ratio_on_pre": freq_ratio,
                "objective_score": obj_score,
                "pre_in_freq_mhz": pre_in_stats["med_freq_mhz"] if pre_in_stats else np.nan,
                "on_in_freq_mhz": on_in_stats["med_freq_mhz"] if on_in_stats else np.nan,
                "pre_in_amp": pre_in_stats["med_amp"] if pre_in_stats else np.nan,
                "on_in_amp": on_in_stats["med_amp"] if on_in_stats else np.nan,
            }
        )

        np.savez_compressed(
            str(cache_dir / f"{img_fp.stem}_triage.npz"),
            median_img=img_t[:, carrier_channel].median(dim=0).values.cpu().numpy().astype(np.float16),
            roi_mask=roi_mask.astype(np.uint8),
            in_roi=zones["in_roi"].astype(np.uint8),
            out_roi=zones["out_roi"].astype(np.uint8),
            dark_control=zones["dark_control"].astype(np.uint8),
        )

    summary_df = pd.DataFrame(summary_rows)
    epoch_df = pd.DataFrame(epoch_rows)
    sum_path = save_dataframe_safely(summary_df, dataframe_output_path or (out_dir / "opto_triage_summary.parquet"))
    ep_path = save_dataframe_safely(epoch_df, out_dir / "opto_epoch_details.parquet")

    return {
        "summary_df": summary_df,
        "epoch_df": epoch_df,
        "summary_path": str(sum_path),
        "epoch_path": str(ep_path),
    }
