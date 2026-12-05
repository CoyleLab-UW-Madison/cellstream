"""
cellstream.workflows.coupling

Carrier-coupled CWT responder workflow for multi-channel signaling experiments:
- Wave-safe registration and label-mask warping
- Auto-detected or epoch-defined pre/post perturbation split CWT
- Hardware filter-turret phase compensation and signed `cos(dphi)` lock-in
- Background noise-floor subtraction and control-calibrated responder tiers
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..compartments import segment_oscillatory_foreground
from ..io import load_image, save_dataframe_safely
from ..metadata import AcquisitionMetadata
from ..registration import register_wave_safe
from ..spectral import (
    compute_piecewise_coupled_cwt,
    detect_perturbation_gap,
    quantify_net_coupling_and_responders,
)
from ._common import (
    discover_image_and_mask_pairs,
    extract_cell_traces_from_stack,
    load_masks_optional,
)

logger = logging.getLogger(__name__)


def _segments_from_epochs(epochs: Sequence[Dict[str, Any]], T: int) -> Optional[Tuple[List[Tuple[int, int]], slice, slice]]:
    if not epochs:
        return None
    pre_eps = [e for e in epochs if str(e.get("state", "")).upper() == "PRE"]
    post_eps = [e for e in epochs if str(e.get("state", "")).upper() in ("ON", "POST")]
    if pre_eps and post_eps:
        p0, p1 = int(pre_eps[0]["i0"]), int(pre_eps[0]["i1"])
        q0, q1 = int(post_eps[0]["i0"]), int(epochs[-1]["i1"])
        if p1 - p0 >= 6 and q1 - q0 >= 6:
            return [(p0, p1), (q0, q1)], slice(p0, p1), slice(q0, q1)
    return None


def run_carrier_coupling_workflow(
    images_directory,
    masks_directory=None,
    output=None,
    carrier_channel: int = 0,
    signal_channels: Optional[Sequence[int]] = None,
    channel_names: Optional[Sequence[str]] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    num_scales: int = 24,
    morlet_w: float = 6.0,
    register: bool = True,
    temporal_block_s: Optional[float] = None,
    auto_detect_perturbation: bool = True,
    split_window_s: Optional[Sequence[float]] = None,
    pre_end_frame: Optional[int] = None,
    post_start_frame: Optional[int] = None,
    control_pattern: Optional[str] = None,
    fp_alpha: float = 0.02,
    min_run_frames: int = 4,
    min_area_px: int = 16,
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
    save_traces: bool = True,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the end-to-end carrier-coupled CWT responder analysis across a file or folder.
    """
    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    out_dir = Path(output) if output else (Path(images_directory).parent / "coupling_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_bundles: List[Dict[str, Any]] = []
    for img_fp, mask_fp in pairs:
        load_z = "max" if str(z_policy).lower() in ("keep", "spectral_3d") else z_policy
        img_t, meta_raw = load_image(
            str(img_fp),
            downsample_by=downsample_by,
            z_policy=load_z,
            return_metadata=True,
        )
        meta = meta_raw if isinstance(meta_raw, AcquisitionMetadata) else AcquisitionMetadata.from_dict(meta_raw)
        T, C, H, W = img_t.shape
        dt_s = float(meta.dt_s or 1.0)
        delays = list(channel_delays_s) if channel_delays_s is not None else list(meta.channel_delays_s or [0.0] * C)

        raw_mask = load_masks_optional(mask_fp, downsample_by=downsample_by)
        if register and T >= 3:
            if raw_mask is not None:
                img_t, raw_mask = register_wave_safe(
                    img_t,
                    masks=raw_mask,
                    reg_channel=carrier_channel,
                    dt_s=dt_s,
                    temporal_block_s=temporal_block_s,
                )
            else:
                img_t = register_wave_safe(
                    img_t,
                    reg_channel=carrier_channel,
                    dt_s=dt_s,
                    temporal_block_s=temporal_block_s,
                )

        if raw_mask is None:
            raw_mask = torch.from_numpy(segment_oscillatory_foreground(img_t, dt_s=dt_s, min_area_px=min_area_px))

        cell_ids, traces_nct, areas, centroids = extract_cell_traces_from_stack(img_t, raw_mask)
        if len(cell_ids) == 0:
            logger.warning(f"No segmented cells found in {img_fp.name}; skipping.")
            continue

        # Determine clean split segments (never blur across pipetting/stim jumps)
        segments: List[Tuple[int, int]]
        pre_slice: slice
        post_slice: slice
        if split_window_s is not None and len(split_window_s) == 2:
            s0 = max(4, int(round(float(split_window_s[0]) / dt_s)))
            s1 = min(T - 4, max(s0 + 1, int(round(float(split_window_s[1]) / dt_s))))
            segments, pre_slice, post_slice = [(0, s0), (s1, T)], slice(0, s0), slice(s1, T)
        else:
            ep_seg = _segments_from_epochs(meta.epochs, T)
            if ep_seg is not None:
                segments, pre_slice, post_slice = ep_seg
            elif auto_detect_perturbation:
                gap = detect_perturbation_gap(img_t)
                if gap is not None:
                    s0, s1 = gap
                    segments, pre_slice, post_slice = [(0, s0), (s1, T)], slice(0, s0), slice(s1, T)
                else:
                    mid = int(pre_end_frame) if pre_end_frame is not None else max(4, T // 3)
                    p0 = int(post_start_frame) if post_start_frame is not None else mid
                    segments, pre_slice, post_slice = [(0, T)], slice(0, mid), slice(p0, T)
            else:
                mid = int(pre_end_frame) if pre_end_frame is not None else max(4, T // 3)
                p0 = int(post_start_frame) if post_start_frame is not None else mid
                segments, pre_slice, post_slice = [(0, T)], slice(0, mid), slice(p0, T)

        cwt_res = compute_piecewise_coupled_cwt(
            traces_nct,
            dt_s=dt_s,
            segments=segments,
            carrier_channel=carrier_channel,
            signal_channels=signal_channels,
            channel_delays_s=delays,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            num_scales=num_scales,
            morlet_w=morlet_w,
            device=device,
        )

        is_ctrl = bool(control_pattern and re.search(str(control_pattern), img_fp.name))
        meta_rows = pd.DataFrame(
            {
                "filename": img_fp.name,
                "cell_id": cell_ids,
                "cell_uid": [f"{img_fp.stem}__cell_{cid}" for cid in cell_ids],
                "area_px": areas,
                "centroid_y": centroids[:, 0],
                "centroid_x": centroids[:, 1],
                "dt_s": dt_s,
                "is_control_movie": is_ctrl,
            }
        )
        run_bundles.append(
            {
                "meta_df": meta_rows,
                "cwt": cwt_res,
                "pre_slice": pre_slice,
                "post_slice": post_slice,
                "T": T,
                "is_ctrl": np.full(len(cell_ids), is_ctrl, dtype=bool),
            }
        )

    if not run_bundles:
        empty_df = pd.DataFrame()
        target = dataframe_output_path or (out_dir / "coupling_metrics.parquet")
        save_dataframe_safely(empty_df, target)
        return {"metrics_df": empty_df, "traces_bundle": {}}

    # Pool compatible temporal shapes for cohort-wide NONOSC + control FP calibration
    t_vals = {b["T"] for b in run_bundles}
    all_metrics: List[pd.DataFrame] = []
    final_traces: Dict[str, Any] = {}

    if len(t_vals) == 1:
        sig_chs = run_bundles[0]["cwt"]["signal_channels"]
        pooled_cwt = {
            "dt_s": run_bundles[0]["cwt"]["dt_s"],
            "freqs_mhz": run_bundles[0]["cwt"]["freqs_mhz"],
            "segments": run_bundles[0]["cwt"]["segments"],
            "artifact_mask": np.logical_or.reduce([b["cwt"]["artifact_mask"] for b in run_bundles]),
            "carrier_channel": carrier_channel,
            "signal_channels": sig_chs,
            "carrier_amp": np.concatenate([b["cwt"]["carrier_amp"] for b in run_bundles], axis=0),
            "carrier_freq_mhz": np.concatenate([b["cwt"]["carrier_freq_mhz"] for b in run_bundles], axis=0),
            "carrier_phase": np.concatenate([b["cwt"]["carrier_phase"] for b in run_bundles], axis=0),
            "amp_mag": {c: np.concatenate([b["cwt"]["amp_mag"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "amp_in_phase": {c: np.concatenate([b["cwt"]["amp_in_phase"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "amp_quad": {c: np.concatenate([b["cwt"]["amp_quad"][c] for b in run_bundles], axis=0) for c in sig_chs},
            "dphi_rad": {c: np.concatenate([b["cwt"]["dphi_rad"][c] for b in run_bundles], axis=0) for c in sig_chs},
        }
        ctrl_vec = np.concatenate([b["is_ctrl"] for b in run_bundles], axis=0)
        q_df, tr_bundle = quantify_net_coupling_and_responders(
            pooled_cwt,
            pre_slice=run_bundles[0]["pre_slice"],
            post_slice=run_bundles[0]["post_slice"],
            is_control_cell=ctrl_vec if np.any(ctrl_vec) else None,
            fp_alpha=fp_alpha,
            min_run_frames=min_run_frames,
        )
        meta_cat = pd.concat([b["meta_df"] for b in run_bundles], ignore_index=True)
        merged_df = pd.concat([meta_cat.reset_index(drop=True), q_df.reset_index(drop=True)], axis=1)
        all_metrics.append(merged_df)
        final_traces = tr_bundle
    else:
        for b in run_bundles:
            q_df, tr_b = quantify_net_coupling_and_responders(
                b["cwt"],
                pre_slice=b["pre_slice"],
                post_slice=b["post_slice"],
                is_control_cell=b["is_ctrl"] if np.any(b["is_ctrl"]) else None,
                fp_alpha=fp_alpha,
                min_run_frames=min_run_frames,
            )
            all_metrics.append(pd.concat([b["meta_df"].reset_index(drop=True), q_df.reset_index(drop=True)], axis=1))
            final_traces = tr_b

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    if channel_names:
        for idx_c, cname in enumerate(channel_names):
            old = f"ch{idx_c}_"
            ren = {col: col.replace(old, f"{cname}_", 1) for col in metrics_df.columns if col.startswith(old)}
            if ren:
                metrics_df = metrics_df.rename(columns=ren)

    out_table = Path(dataframe_output_path) if dataframe_output_path else (out_dir / "coupling_metrics.parquet")
    saved_table = save_dataframe_safely(metrics_df, out_table, fallback_csv=True)

    npz_path = out_dir / "coupling_traces.npz"
    if save_traces and final_traces:
        save_payload: Dict[str, Any] = {
            "cell_uid": np.asarray(metrics_df["cell_uid"].tolist()),
            "carrier_amp": final_traces["carrier_amp"],
            "carrier_freq_mhz": final_traces["carrier_freq_mhz"],
            "artifact_mask": final_traces["artifact_mask"],
        }
        for ch, arr in final_traces["dk_net"].items():
            save_payload[f"ch{ch}_dk_net"] = arr
            save_payload[f"ch{ch}_k_net"] = final_traces["k_net"][ch]
            save_payload[f"ch{ch}_noise_floor"] = final_traces["noise_floors"][ch]
        np.savez_compressed(str(npz_path), **save_payload)

    return {
        "metrics_df": metrics_df,
        "metrics_path": str(saved_table),
        "traces_path": str(npz_path) if save_traces else None,
        "traces_bundle": final_traces,
    }
