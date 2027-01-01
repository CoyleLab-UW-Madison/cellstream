"""
cellstream.cwt.process

High-level Continuous Wavelet Transform (CWT) microscopy pipelines: single-movie,
multi-epoch (`{"pre": ..., "post": ...}`), folder-batch, and Zarr-store processing
with automatic FM-barcode cell segmentation and Carrier-Weighted Spatial Lock-In.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch
import zarr
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.tree import Tree
    from rich.table import Table
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False

from ..io import load_image, load_masks, create_zarr_array, save_dataframe_safely
from ..utils import downsample, normalize_dims, filter_masks_by_area
from .utils import (
    _resolve_temporal_segments,
    generate_cwt_image_cellstreams,
    extract_cwt_cellstreams,
    extract_lock_in_cellstreams,
)


def _augment_outputs_for_spatial_lock_in(
    channel_outputs: Optional[Dict[Any, Sequence[str]]],
    carrier_channel: Optional[int],
    spatial_weight: str = "carrier",
) -> Tuple[Optional[Dict[Any, List[str]]], Dict[Any, Set[str]]]:
    """
    Ensure `lock_in_x` / `lock_in_y` (and carrier `amp` when `spatial_weight='carrier'`)
    are computed internally so mask aggregation performs true Spatial Lock-In before
    polar conversion, tracking temporary keys for clean removal afterward.
    """
    if channel_outputs is None:
        return None, {}
    exec_co: Dict[Any, List[str]] = {ch: list(outs) for ch, outs in channel_outputs.items()}
    temp_added: Dict[Any, Set[str]] = {}
    need_carrier_weight = False

    for ch, outs in list(exec_co.items()):
        want_coupling_pct = "lock_in_coupling_pct" in outs
        if ("lock_in" in outs) or ("lock_in_phase" in outs) or want_coupling_pct:
            for aux in ("lock_in_x", "lock_in_y"):
                if aux not in outs:
                    outs.append(aux)
                    temp_added.setdefault(ch, set()).add(aux)
            if str(spatial_weight).strip().lower() == "carrier" or want_coupling_pct:
                need_carrier_weight = True
        if "carrier_weighted_amp" in outs and str(spatial_weight).strip().lower() == "carrier":
            need_carrier_weight = True

    if need_carrier_weight and carrier_channel is not None:
        c_outs = exec_co.setdefault(carrier_channel, [])
        if "amp" not in c_outs:
            c_outs.append("amp")
            temp_added.setdefault(carrier_channel, set()).add("amp")

    return exec_co, temp_added


def _resolve_carrier_amp_tensor(
    cwt_features: Dict[Any, Any],
    carrier_channel: Optional[int],
    channel_names: Optional[Sequence[str]] = None,
) -> Optional[torch.Tensor]:
    """Retrieve the carrier channel's amplitude movie `(T, B, Y, X)` for spatial lock-in weighting."""
    if carrier_channel is None:
        return None
    cand_keys: List[Any] = [carrier_channel]
    if channel_names is not None and 0 <= int(carrier_channel) < len(channel_names):
        cand_keys.insert(0, channel_names[int(carrier_channel)])
    for ck in cand_keys:
        ch_dict = cwt_features.get(ck)
        if isinstance(ch_dict, dict) and "amp" in ch_dict:
            return ch_dict["amp"]
    return None


def _cleanup_temp_cwt_features(
    cwt_features: Dict[Any, Any],
    temp_added: Dict[Any, Set[str]],
    channel_names: Optional[Sequence[str]] = None,
) -> None:
    """Strip temporary Cartesian helper tensors (`lock_in_x`, `lock_in_y`, carrier `amp`) after aggregation."""
    for ch_idx, tmp_keys in temp_added.items():
        key_name = (
            channel_names[int(ch_idx)]
            if (channel_names is not None and isinstance(ch_idx, int) and 0 <= ch_idx < len(channel_names))
            else ch_idx
        )
        ch_dict = cwt_features.get(key_name)
        if isinstance(ch_dict, dict):
            for tk in tmp_keys:
                ch_dict.pop(tk, None)
            if len(ch_dict) == 0:
                cwt_features.pop(key_name, None)
        attrs = cwt_features.get("_attrs")
        if isinstance(attrs, dict) and isinstance(attrs.get("channel_outputs"), dict):
            co_d = attrs["channel_outputs"]
            if ch_idx in co_d:
                co_d[ch_idx] = [k for k in co_d[ch_idx] if k not in tmp_keys]
                if len(co_d[ch_idx]) == 0:
                    co_d.pop(ch_idx, None)


def _extract_cwt_feature_trajectories_for_channel(
    features_dict: Dict[str, torch.Tensor],
    masks: Union[np.ndarray, torch.Tensor],
    carrier_amp: Optional[torch.Tensor] = None,
    skip_keys: Iterable[str] = (),
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    spatial_weight: str = "carrier",
    lock_in_smooth_frames: int = 5,
    nan_for_missing: bool = False,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Extract `(means, stds)` per requested feature in `features_dict`, routing
    `lock_in` / `lock_in_phase` through Carrier-Weighted Spatial Lock-In and
    `phase` / `phase_difference` through circular statistics.
    """
    extracted = {}
    li_cache = None
    want_li = any(
        (k in features_dict) and (k not in skip_keys)
        for k in ("lock_in", "lock_in_phase", "lock_in_coupling_pct")
    ) or (
        ("lock_in_coupling_pct" not in skip_keys)
        and ("lock_in_x" in features_dict)
        and ("lock_in_y" in features_dict)
        and (carrier_amp is not None)
    )
    if want_li and ("lock_in_x" in features_dict) and ("lock_in_y" in features_dict):
        li_cache = extract_lock_in_cellstreams(
            features_dict["lock_in_x"],
            features_dict["lock_in_y"],
            masks,
            carrier_amp=carrier_amp,
            phase_mode=phase_mode,
            phase_offset_deg=phase_offset_deg,
            spatial_weight=spatial_weight,
            lock_in_smooth_frames=lock_in_smooth_frames,
            nan_for_missing=nan_for_missing,
        )

    sw_carrier = str(spatial_weight).strip().lower() == "carrier"
    w_opt = carrier_amp if sw_carrier else None

    iter_keys = list(features_dict.keys())
    if (
        li_cache is not None
        and "lock_in_coupling_pct" in li_cache
        and "lock_in_coupling_pct" not in iter_keys
        and ("_want_coupling_pct" in skip_keys)
    ):
        iter_keys.append("lock_in_coupling_pct")

    for feat_key in iter_keys:
        if feat_key in skip_keys:
            continue
        if feat_key in ("lock_in", "lock_in_phase", "lock_in_coupling_pct") and li_cache is not None and feat_key in li_cache:
            means, stds = li_cache[feat_key]
        elif feat_key == "carrier_weighted_amp":
            means, stds = extract_cwt_cellstreams(features_dict[feat_key], masks, weights=carrier_amp, nan_for_missing=nan_for_missing)
        elif feat_key == "phase_difference":
            means, stds = extract_cwt_cellstreams(
                features_dict[feat_key], masks, weights=w_opt, circular=True, circular_wrap="2pi", nan_for_missing=nan_for_missing
            )
        elif feat_key == "phase":
            means, stds = extract_cwt_cellstreams(
                features_dict[feat_key], masks, circular=True, circular_wrap="signed", nan_for_missing=nan_for_missing
            )
        else:
            means, stds = extract_cwt_cellstreams(features_dict[feat_key], masks, nan_for_missing=nan_for_missing)
        extracted[feat_key] = (means, stds)
    return extracted

def process_cwt_image_cellstreams(
    image: Any,
    masks: Optional[Union[np.ndarray, torch.Tensor, Mapping[str, Union[np.ndarray, torch.Tensor]]]] = None,
    min_scale: int = 80,
    max_scale: int = 180,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    blocks: Union[int, str] = 10,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    downsample_by: Optional[float] = None,
    normalize_histogram: bool = True,
    mean_center: bool = False,
    carrier_channel: Optional[int] = None,
    channel_names: Optional[Union[str, Sequence[str]]] = None,
    channel_outputs: Optional[Dict[int, Sequence[str]]] = None,
    sampling: Optional[Dict[str, Any]] = None,
    image_filename: Optional[str] = None,
    masks_filename: Optional[str] = None,
    crop_zarrs: bool = False,
    crop_output_path: Optional[str] = None,
    crop_kwargs: Optional[Dict[str, Any]] = None,
    dataframe_output_path: Optional[str] = None,
    min_area: Optional[int] = None,
    split_at: Optional[Union[str, int, Sequence[int]]] = None,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
    fg_only: Union[bool, str] = "auto",
    fg_stride: int = 1,
    *,
    device: Optional[Union[str, torch.device]] = None,
    include_background: bool = False,
    **cwt_kwargs: Any,
) -> Union[pd.DataFrame, Tuple[Any, ...]]:
    """
    Full CWT-based processing pipeline for a single microscopy stack `(T, C, Y, X)` /
    `(T, Z, C, Y, X)` (or `{epoch: image}` mapping) and optional `(Y, X)` / `(T, Y, X)`
    cell label masks.

    - When `image` is a dict such as `{"pre": pre_img, "post": post_img}`, each
      segment is transformed independently (zero cross-gap wavelet bleed), tracked
      `(T_total, Y, X)` masks are sliced automatically per epoch (or static `(Y, X)`
      masks are reused), and a single tidy DataFrame with an `'epoch'` column is returned.
    - When `split_at` (int frame, list of frames, or `'auto'` perturbation gap detector)
      or `segments=[(i0, i1), ...]` is supplied on a single movie, both the pixelwise CWT
      and temporal lock-in smoothing run independently on each clean interval so wavelets
      never bleed across drug-addition or optical-stimulation seams.
    - Supports physical frequency passbands via `min_freq_mhz` / `max_freq_mhz` (`mHz`)
      with frame interval `dt_s` (`s`), and outputs phase lags in `rad` / `deg`.
    - When `masks` is `None`, automatically segments oscillating cells via FM barcodes
      (`cellstream.segment_fm_barcodes`) before extracting single-cell CWT trajectories.
    """
    # --- Multi-movie dict input: {"pre": pre, "post": post} ---
    if isinstance(image, dict):
        if len(image) == 0:
            return pd.DataFrame()
        from ..fft.process import _resolve_epoch_masks

        ep_items = list(image.items())
        z_pol = cwt_kwargs.get("z_policy", "max")
        ep_masks = _resolve_epoch_masks(masks, ep_items, z_policy=z_pol)
        ret_masks_outer = bool(cwt_kwargs.pop("return_masks", False))
        shared_auto_mask = None
        dfs = []
        frame_offset = 0
        time_offset_s = 0.0
        has_time_s = False
        eff_dt_global = None
        for ep_name, ep_img in ep_items:
            ep_m = ep_masks[ep_name]
            if ep_m is None and shared_auto_mask is not None:
                ep_m = shared_auto_mask
            ep_kw = dict(cwt_kwargs)
            ep_kw["return_masks"] = (ep_m is None) or ret_masks_outer
            res = process_cwt_image_cellstreams(
                ep_img,
                masks=ep_m,
                min_scale=min_scale,
                max_scale=max_scale,
                num_filter_banks=num_filter_banks,
                normalize_amplitudes=normalize_amplitudes,
                blocks=blocks,
                use_gpu=use_gpu,
                bank_method=bank_method,
                downsample_by=downsample_by,
                normalize_histogram=normalize_histogram,
                mean_center=mean_center,
                carrier_channel=carrier_channel,
                channel_names=channel_names,
                channel_outputs=channel_outputs,
                sampling=sampling,
                image_filename=image_filename or str(ep_name),
                masks_filename=masks_filename,
                crop_zarrs=False,
                dataframe_output_path=None,
                min_area=min_area,
                split_at=split_at,
                segments=segments,
                fg_only=fg_only,
                fg_stride=fg_stride,
                device=device,
                include_background=include_background,
                **ep_kw,
            )
            if isinstance(res, tuple):
                df_ep, m_ep = res[0], res[-1]
                if shared_auto_mask is None:
                    shared_auto_mask = m_ep
            else:
                df_ep = res
            if df_ep.empty:
                continue
            df_ep = df_ep.copy()
            t_seg = int(df_ep["frame"].max()) + 1
            df_ep.insert(0, "epoch", str(ep_name))
            df_ep["epoch_frame"] = df_ep["frame"].astype(np.int64)
            df_ep["frame"] = df_ep["epoch_frame"] + frame_offset
            ep_dt = df_ep.attrs.get("dt_s")
            if "time_s" in df_ep.columns:
                has_time_s = True
                df_ep["epoch_time_s"] = df_ep["time_s"].astype(np.float64)
                df_ep["time_s"] = df_ep["epoch_time_s"] + time_offset_s
                if ep_dt is not None and float(ep_dt) > 0:
                    eff_dt_global = float(ep_dt)
                    time_offset_s += float(t_seg) * float(ep_dt)
                else:
                    time_offset_s = float(df_ep["time_s"].max()) + 1.0
            frame_offset += t_seg
            dfs.append(df_ep)
        df_all = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        if has_time_s and eff_dt_global is not None:
            df_all.attrs["dt_s"] = eff_dt_global
        if dataframe_output_path is not None:
            ext = os.path.splitext(dataframe_output_path)[1].lower()
            target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
            save_dataframe_safely(df_all, target_path)
        if ret_masks_outer:
            return df_all, (shared_auto_mask if shared_auto_mask is not None else ep_masks[ep_items[0][0]])
        return df_all

    # Support 'min_mask_size' alias for 'min_area'
    if "min_mask_size" in cwt_kwargs:
        val = cwt_kwargs.pop("min_mask_size")
        if min_area is None:
            min_area = val

    save_full_field = cwt_kwargs.pop("save_full_field", False)
    save_raw_timeseries = cwt_kwargs.pop("save_raw_timeseries", False)
    save_processed_timeseries = cwt_kwargs.pop("save_processed_timeseries", False)
    rich_progress = cwt_kwargs.get("rich_progress", None)
    z_policy = cwt_kwargs.pop("z_policy", "max")
    metadata_arg = cwt_kwargs.pop("metadata", None)
    acquisition_metadata = cwt_kwargs.pop("acquisition_metadata", None)
    dt_s_arg = cwt_kwargs.pop("dt_s", None)
    min_freq_mhz = cwt_kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = cwt_kwargs.pop("max_freq_mhz", None)
    auto_segment = cwt_kwargs.pop("auto_segment", None)
    save_masks_path = cwt_kwargs.pop("save_masks_path", None)
    return_masks = bool(cwt_kwargs.pop("return_masks", False))
    cwt_kwargs.pop("output", None)
    from ..compartments import pop_auto_segment_kwargs, resolve_or_auto_segment_masks
    from ..tensor import extract_metadata, sampling_from_metadata
    auto_seg_kw = pop_auto_segment_kwargs(cwt_kwargs)

    explicit_meta = metadata_arg if metadata_arg is not None else acquisition_metadata
    image = normalize_dims(image, 1, z_policy=z_policy)

    if downsample_by is not None:
        image = downsample(image, downsample_by)
        if masks is not None:
            if isinstance(masks, Mapping):
                masks = {mk: downsample(mv, downsample_by, is_mask=True) for mk, mv in masks.items()}
            else:
                masks = downsample(masks, downsample_by, is_mask=True)

    T = image.shape[0]
    C_in = image.shape[1]
    resolved_meta = extract_metadata(image, explicit_meta, copy_obj=True)
    if resolved_meta is not None:
        if explicit_meta is not None and downsample_by is not None and not hasattr(image, "_metadata"):
            resolved_meta = resolved_meta.transformed(downsample_by=downsample_by, z_reduced=True)
        resolved_meta.sizes["T"] = int(T)
        resolved_meta.sizes["C"] = int(C_in)
        resolved_meta.sizes["Y"] = int(image.shape[2])
        resolved_meta.sizes["X"] = int(image.shape[3])
        acquisition_metadata = resolved_meta.to_dict()

    if isinstance(channel_names, str) and channel_names.strip().lower() == "auto":
        channel_names = list(resolved_meta.channel_names) if (resolved_meta is not None and len(resolved_meta.channel_names) == C_in) else None

    sampling = sampling_from_metadata(resolved_meta, T, dt_s=dt_s_arg, sampling=sampling)

    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(int(C_in))}

    if (min_freq_mhz is not None or max_freq_mhz is not None) and sampling is not None:
        from ..metadata import freq_mhz_to_cwt_scales

        min_scale, max_scale = freq_mhz_to_cwt_scales(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=sampling.get("N", T),
            wavelet=cwt_kwargs.get("wavelet", "gmw"),
            nv=cwt_kwargs.get("nv", 32),
        )

    if masks is None:
        from ..utils import get_compute_device
        seg_car = int(carrier_channel) if carrier_channel is not None else 0
        seg_dev = str(device) if device is not None else str(get_compute_device(use_gpu=use_gpu))
        masks, _ = resolve_or_auto_segment_masks(
            image,
            masks=None,
            carrier_channel=seg_car,
            auto_segment=auto_segment,
            auto_segment_kwargs=auto_seg_kw,
            sampling=sampling,
            acquisition_metadata=acquisition_metadata,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            save_masks_path=save_masks_path,
            device=seg_dev,
        )
        if masks_filename is None:
            masks_filename = os.path.basename(str(save_masks_path)) if save_masks_path else "auto_fm_masks"

    if min_area is not None:
        if isinstance(masks, Mapping):
            masks = {mk: filter_masks_by_area(mv, min_area) for mk, mv in masks.items()}
        else:
            masks = filter_masks_by_area(masks, min_area)
        
    if save_processed_timeseries:
        cwt_kwargs["return_timeseries"] = True

    phase_mode_val = cwt_kwargs.get("phase_mode", "dual_phase")
    spatial_weight_val = cwt_kwargs.get("spatial_weight", "carrier")
    lock_in_smooth_val = int(cwt_kwargs.get("lock_in_smooth_frames", 5))
    nan_for_missing_val = bool(cwt_kwargs.pop("nan_for_missing", False))
    exec_co, temp_added = _augment_outputs_for_spatial_lock_in(
        channel_outputs, carrier_channel, spatial_weight=spatial_weight_val
    )

    resolved_segs = _resolve_temporal_segments(image, split_at=split_at, segments=segments)
    has_split_segs = bool(
        resolved_segs is not None and (len(resolved_segs) > 1 or resolved_segs[0] != (0, T))
    )

    is_multi_mask = isinstance(masks, Mapping)
    masks_map: Dict[str, torch.Tensor] = (
        {
            str(mk): (mv if isinstance(mv, torch.Tensor) else torch.as_tensor(np.asarray(mv)))
            for mk, mv in masks.items()
        }
        if is_multi_mask
        else {"all": (masks if isinstance(masks, torch.Tensor) else torch.as_tensor(np.asarray(masks)))}
    )
    total_mask_slots = (
        max((int(mt.max().item()) for mt in masks_map.values() if mt.numel() > 0), default=0) + 1
    )

    need_zarr_2d = bool(crop_zarrs or save_full_field or save_raw_timeseries or save_processed_timeseries)
    fg_mode = str(fg_only).strip().lower() if isinstance(fg_only, str) else ("true" if bool(fg_only) else "false")
    if fg_mode not in ("auto", "true", "false"):
        raise ValueError(f"Unsupported fg_only='{fg_only}'. Expected 'auto', True, or False.")

    H_img, W_img = int(image.shape[2]), int(image.shape[3])
    union_fg_2d = torch.zeros((H_img, W_img), dtype=torch.bool)
    for mt in masks_map.values():
        m_work = mt.squeeze(1) if mt.dim() == 4 else mt
        if m_work.dim() == 3:
            union_fg_2d |= (m_work > 0).any(dim=0).cpu()
        elif m_work.dim() == 2:
            union_fg_2d |= (m_work > 0).cpu()
        else:
            raise ValueError(f"Expected 2D or 3D mask tensor, got {mt.dim()}D.")

    stride_eff = max(1, int(fg_stride))
    if stride_eff > 1:
        subgrid_2d = torch.zeros((H_img, W_img), dtype=torch.bool)
        subgrid_2d[::stride_eff, ::stride_eff] = True
        union_fg_2d &= subgrid_2d

    fg_ys, fg_xs = torch.where(union_fg_2d)
    m_fg_count = int(fg_ys.numel())
    use_fg_compact = (
        (not need_zarr_2d)
        and (m_fg_count > 0)
        and (
            (fg_mode == "true")
            or (fg_mode == "auto" and (m_fg_count < int(0.85 * H_img * W_img) or stride_eff > 1))
        )
    )

    cwt_exec_kw = dict(cwt_kwargs)
    if min_freq_mhz is not None:
        cwt_exec_kw["min_freq_mhz"] = min_freq_mhz
    if max_freq_mhz is not None:
        cwt_exec_kw["max_freq_mhz"] = max_freq_mhz

    if use_fg_compact:
        # Compact foreground-only fast path: gather only segmented foreground traces `(T, C, M_fg, 1)`
        # so multi-GB full-FOV `(T, B, Y, X)` CWT feature cubes are never allocated.
        from ..tensor import attach_metadata
        from ..utils import _normalize_compact_4d, compute_frame_norm_stats

        if normalize_histogram is not False:
            src_for_norm = _normalize_compact_4d(image, 1)
            cwt_exec_kw["_precomputed_norm_stats"] = compute_frame_norm_stats(src_for_norm)

        fg_img = torch.empty((T, C_in, m_fg_count, 1), dtype=image.dtype)
        ys_dev = fg_ys.to(image.device)
        xs_dev = fg_xs.to(image.device)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            fg_img[t0:t1, :, :, 0] = image[t0:t1][:, :, ys_dev, xs_dev].cpu()
        if resolved_meta is not None:
            fg_meta = resolved_meta.transformed(z_reduced=True)
            fg_meta.sizes["Y"] = m_fg_count
            fg_meta.sizes["X"] = 1
            fg_img = attach_metadata(fg_img, fg_meta, copy_metadata=False)
        else:
            fg_meta = None

        cwt_features = generate_cwt_image_cellstreams(
            fg_img,
            min_scale=min_scale,
            max_scale=max_scale,
            num_filter_banks=num_filter_banks,
            normalize_amplitudes=normalize_amplitudes,
            blocks=blocks,
            use_gpu=use_gpu,
            bank_method=bank_method,
            normalize_histogram=normalize_histogram,
            mean_center=mean_center,
            carrier_channel=carrier_channel,
            channel_names=channel_names,
            channel_outputs=exec_co,
            sampling=sampling,
            metadata=fg_meta,
            split_at=None,
            segments=resolved_segs if has_split_segs else None,
            device=device,
            **cwt_exec_kw,
        )
        eval_masks_map: Dict[str, torch.Tensor] = {}
        for mk, mt in masks_map.items():
            m_work = mt.squeeze(1) if mt.dim() == 4 else mt
            m_cpu = m_work.cpu()
            if m_cpu.dim() == 3:
                eval_masks_map[mk] = m_cpu[:, fg_ys, fg_xs].unsqueeze(-1)
            else:
                eval_masks_map[mk] = m_cpu[fg_ys, fg_xs].unsqueeze(-1)
    else:
        fg_2d_arg = union_fg_2d if (fg_mode == "true" or stride_eff > 1) else None
        cwt_features = generate_cwt_image_cellstreams(
            image,
            min_scale=min_scale,
            max_scale=max_scale,
            num_filter_banks=num_filter_banks,
            normalize_amplitudes=normalize_amplitudes,
            blocks=blocks,
            use_gpu=use_gpu,
            bank_method=bank_method,
            normalize_histogram=normalize_histogram,
            mean_center=mean_center,
            carrier_channel=carrier_channel,
            channel_names=channel_names,
            channel_outputs=exec_co,
            sampling=sampling,
            metadata=resolved_meta,
            fg_mask=fg_2d_arg,
            fg_stride=1,
            split_at=None,
            segments=resolved_segs if has_split_segs else None,
            device=device,
            **cwt_exec_kw,
        )
        eval_masks_map = masks_map

    if acquisition_metadata is not None and isinstance(cwt_features.get("_attrs"), dict):
        cwt_features["_attrs"]["acquisition"] = acquisition_metadata

    carrier_amp_tensor = _resolve_carrier_amp_tensor(cwt_features, carrier_channel, channel_names)

    # Determine active mask IDs across all frames and submasks so background (0) and
    # absent gap IDs in non-contiguous masks are excluded by default.
    cwt_present_sets = [
        np.unique((mt.detach().cpu().numpy() if isinstance(mt, torch.Tensor) else np.asarray(mt)).astype(np.int64, copy=False))
        for mt in masks_map.values()
        if mt.numel() > 0
    ]
    cwt_all_present = np.unique(np.concatenate(cwt_present_sets)) if cwt_present_sets else np.array([], dtype=np.int64)
    cwt_active_fg = cwt_all_present[cwt_all_present > 0]
    active_ids_cwt = (
        np.unique(np.concatenate([np.array([0], dtype=np.int64), cwt_active_fg]))
        if include_background
        else cwt_active_fg
    )

    # Compile results into a tidy/long-form dataframe using vectorized ops
    dfs = []
    fast_cell_summary = {}

    for mask_name, masks_t in eval_masks_map.items():
        for ch_key, features_dict in cwt_features.items():
            if ch_key == "_attrs" or not isinstance(features_dict, dict):
                continue
            ch_idx_lookup = (
                channel_names.index(ch_key)
                if (channel_names is not None and ch_key in channel_names)
                else ch_key
            )
            skip_set = set(temp_added.get(ch_idx_lookup, set()))
            req_outs_ch = channel_outputs.get(ch_idx_lookup, ()) if channel_outputs is not None else ()
            if "lock_in_coupling_pct" in req_outs_ch and "lock_in_coupling_pct" not in features_dict:
                skip_set.add("_want_coupling_pct")

            if has_split_segs:
                # Extract and smooth each clean segment independently so temporal lock-in smoothing
                # never smears across stimulation jumps or propagates NaN out of excised gaps.
                extracted_ch = {}
                for seg_idx, (i0, i1) in enumerate(resolved_segs):
                    seg_fdict = {fk: ft[i0:i1] for fk, ft in features_dict.items()}
                    seg_masks = masks_t[i0:i1] if masks_t.dim() >= 3 else masks_t
                    seg_car = carrier_amp_tensor[i0:i1] if carrier_amp_tensor is not None else None
                    seg_ext = _extract_cwt_feature_trajectories_for_channel(
                        seg_fdict,
                        seg_masks,
                        carrier_amp=seg_car,
                        skip_keys=skip_set,
                        phase_mode=phase_mode_val,
                        phase_offset_deg=float(cwt_kwargs.get("phase_offset_deg", 0.0)),
                        spatial_weight=spatial_weight_val,
                        lock_in_smooth_frames=lock_in_smooth_val,
                        nan_for_missing=nan_for_missing_val,
                    )
                    for fk, (m_seg, s_seg) in seg_ext.items():
                        if fk not in extracted_ch:
                            nb_seg = int(m_seg.shape[1])
                            extracted_ch[fk] = (
                                torch.full((total_mask_slots, nb_seg, T), float("nan"), dtype=m_seg.dtype),
                                torch.full((total_mask_slots, nb_seg, T), float("nan"), dtype=s_seg.dtype),
                            )
                        nc_seg = int(m_seg.shape[0])
                        extracted_ch[fk][0][:nc_seg, :, i0:i1] = m_seg
                        extracted_ch[fk][1][:nc_seg, :, i0:i1] = s_seg
            else:
                raw_ext = _extract_cwt_feature_trajectories_for_channel(
                    features_dict,
                    masks_t,
                    carrier_amp=carrier_amp_tensor,
                    skip_keys=skip_set,
                    phase_mode=phase_mode_val,
                    phase_offset_deg=float(cwt_kwargs.get("phase_offset_deg", 0.0)),
                    spatial_weight=spatial_weight_val,
                    lock_in_smooth_frames=lock_in_smooth_val,
                    nan_for_missing=nan_for_missing_val,
                )
                extracted_ch = {}
                fill_v = float("nan") if nan_for_missing_val else 0.0
                for fk, (m_v, s_v) in raw_ext.items():
                    if int(m_v.shape[0]) < total_mask_slots:
                        nb_v = int(m_v.shape[1])
                        m_pad = torch.full((total_mask_slots, nb_v, T), fill_v, dtype=m_v.dtype)
                        s_pad = torch.full((total_mask_slots, nb_v, T), fill_v, dtype=s_v.dtype)
                        m_pad[: int(m_v.shape[0])] = m_v
                        s_pad[: int(s_v.shape[0])] = s_v
                        extracted_ch[fk] = (m_pad, s_pad)
                    else:
                        extracted_ch[fk] = (m_v, s_v)

            for feat_key, (means, stds) in extracted_ch.items():
                means_np = means.detach().cpu().numpy()
                stds_np = stds.detach().cpu().numpy()
                if use_fg_compact and not is_multi_mask:
                    # Background slot 0 was intentionally excluded in foreground-only extraction
                    bg_fill = np.nan if nan_for_missing_val else 0.0
                    means_np = means_np.copy()
                    stds_np = stds_np.copy()
                    means_np[0] = bg_fill
                    stds_np[0] = bg_fill

                num_cells, num_banks, T_len = means_np.shape

                # --- Per-Cell Summary Statistics for Zarr Attributes ---
                if mask_name == next(iter(eval_masks_map)):
                    use_nan = has_split_segs or nan_for_missing_val
                    temp_mean = np.nanmean(means_np, axis=-1) if use_nan else means_np.mean(axis=-1)
                    temp_std = np.nanmean(stds_np, axis=-1) if use_nan else stds_np.mean(axis=-1)
                    for c_idx in range(num_cells):
                        for b_idx in range(num_banks):
                            key = f"ch{ch_key}_{feat_key}_bank{b_idx}"
                            fast_cell_summary.setdefault(c_idx, {})[f"{key}_mean"] = temp_mean[c_idx, b_idx].item()
                            fast_cell_summary[c_idx][f"{key}_std"] = temp_std[c_idx, b_idx].item()

                # --- Tidy Long-Form DataFrame Assembly ---
                sel_cids = active_ids_cwt[active_ids_cwt < num_cells]
                if sel_cids.size == 0:
                    continue
                means_sel = means_np[sel_cids]
                stds_sel = stds_np[sel_cids]

                cell_ids, bank_indices, frames = np.meshgrid(
                    sel_cids,
                    np.arange(num_banks),
                    np.arange(T_len),
                    indexing="ij",
                )

                df_cols: Dict[str, Any] = {
                    "cell_id": cell_ids.ravel(),
                    "frame": frames.ravel(),
                }
                eff_dt_cwt = (cwt_features.get("_attrs") or {}).get("dt_s")
                if eff_dt_cwt is not None and float(eff_dt_cwt) > 0:
                    df_cols["time_s"] = frames.ravel().astype(np.float64) * float(eff_dt_cwt)
                df_cols.update(
                    {
                        "channel": ch_key,
                        "feature": feat_key,
                        "filter_bank": bank_indices.ravel(),
                        "mean": means_sel.ravel(),
                        "std": stds_sel.ravel(),
                    }
                )
                if is_multi_mask:
                    df_cols["mask_type"] = mask_name
                df_part = pd.DataFrame(df_cols)
                if image_filename is not None:
                    df_part["image_filename"] = image_filename
                if masks_filename is not None:
                    df_part["mask_filename"] = masks_filename

                dfs.append(df_part)

    _cleanup_temp_cwt_features(cwt_features, temp_added, channel_names)
            
    if not dfs:
        df = pd.DataFrame()
    else:
        df = pd.concat(dfs, ignore_index=True)
    if acquisition_metadata is not None:
        df.attrs["acquisition"] = acquisition_metadata
    if (cwt_features.get("_attrs") or {}).get("dt_s") is not None:
        df.attrs["dt_s"] = float(cwt_features["_attrs"]["dt_s"])

    # --- Optional Saving / Cropping ---
    crop_root = None
    if crop_zarrs or save_full_field or save_raw_timeseries or save_processed_timeseries:
        from ..io import write_unified_zarr, _sanitize_metadata

        if crop_output_path is None:
            base = os.path.splitext(image_filename)[0] if image_filename else "image"
            crop_output_path = f"{base}_cwt_crops.zarr"

        ckw = dict(crop_kwargs or {})
        if rich_progress is not None:
            ckw["rich_progress"] = rich_progress
        # Ensure mask is 2-D for crop_zarr_from_masks
        masks_2d = next(iter(masks_map.values())) if is_multi_mask else masks
        if hasattr(masks_2d, 'dim'):
            while masks_2d.dim() > 2:
                masks_2d = masks_2d.max(dim=0).values if hasattr(masks_2d.max(dim=0), 'values') else masks_2d.max(dim=0)[0] if isinstance(masks_2d.max(dim=0), tuple) else masks_2d.max(dim=0)
        elif hasattr(masks_2d, 'ndim'):
            while masks_2d.ndim > 2:
                masks_2d = masks_2d.max(axis=0)
                
        # Restructure features
        parent_key = "timeseries" if "timeseries" in cwt_features else "raw_timeseries"
        features_dict = {
            "cwt": {
                parent_key: {},
                "_attrs": cwt_features.get("_attrs", {})
            }
        }
            
        for k, v in cwt_features.items():
            if k in ["raw_timeseries", "timeseries", "_attrs"]:
                continue
            features_dict["cwt"][parent_key][f"channel_{k}"] = v

        processed_data = cwt_features.get("timeseries", None)

        logger.info(f"Writing unified Zarr to {crop_output_path}...")
        crop_root = write_unified_zarr(
            output_path=crop_output_path,
            raw_data=image,
            processed_data=processed_data,
            features_dict=features_dict,
            masks=masks_2d,
            save_full_field=save_full_field,
            save_raw_timeseries=save_raw_timeseries,
            save_processed_timeseries=save_processed_timeseries,
            crop_zarrs=crop_zarrs,
            crop_kwargs=ckw,
            acquisition_metadata=acquisition_metadata,
        )
        
        # Calculate raw expression means
        if crop_zarrs and crop_root is not None and "cells" in crop_root:
            import scipy.ndimage as ndi
            img_np = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
            masks_2d_np = masks_2d.detach().cpu().numpy() if hasattr(masks_2d, "detach") else np.asarray(masks_2d)
            
            raw_means = {}
            cell_ids = df["cell_id"].unique() if not df.empty else []
            if len(cell_ids) > 0:
                if img_np.ndim == 4: # T, C, Y, X
                    time_avg = img_np.mean(axis=0) # C, Y, X
                    for c in range(time_avg.shape[0]):
                        means_c = ndi.mean(time_avg[c], labels=masks_2d_np, index=cell_ids)
                        for i, cid in enumerate(cell_ids):
                            raw_means.setdefault(cid, {})[f"raw_ch{c}_mean"] = float(means_c[i])
                elif img_np.ndim == 3: # T, Y, X
                    time_avg = img_np.mean(axis=0) # Y, X
                    means_c = ndi.mean(time_avg, labels=masks_2d_np, index=cell_ids)
                    for i, cid in enumerate(cell_ids):
                        raw_means.setdefault(cid, {})["raw_ch0_mean"] = float(means_c[i])

            # Attach per-cell extracted stats from DataFrame to each cell group
            if len(fast_cell_summary) > 0:
                keys = list(crop_root["cells"].group_keys())
                
                rich_progress = cwt_kwargs.get("rich_progress")
                attach_task = None
                if ckw.get("show_progress", False):
                    if rich_progress is not None:
                        attach_task = rich_progress.add_task("[bold green]Attaching CWT metadata...", total=len(keys))
                        iterable = keys
                    elif RICH_AVAILABLE:
                        from rich.progress import track
                        iterable = track(keys, description="[bold green]Attaching CWT metadata...", console=console)
                    else:
                        from tqdm.auto import tqdm
                        iterable = tqdm(keys, desc="Attaching CWT metadata", leave=False)
                else:
                    iterable = keys
                
                for cell_key in iterable:
                    if rich_progress is not None and attach_task is not None:
                        rich_progress.advance(attach_task)
                    cell_group = crop_root["cells"][cell_key]
                    label_id = cell_group.attrs.get("label_id", None)
                    if label_id is not None and label_id in fast_cell_summary:
                        summary = fast_cell_summary[label_id].copy()
                            
                        # Add raw expression means
                        if label_id in raw_means:
                            summary.update(raw_means[label_id])
                            
                        try:
                            # Batch update the Zarr attributes in a single disk IO write
                            cell_group.attrs.update({
                                f"extracted_{k}": v for k, v in _sanitize_metadata(summary).items()
                            })
                        except Exception as e:
                            logger.warning(f"Could not attach attributes to {cell_key}: {e}")

    # --- Save DataFrame ---
    if dataframe_output_path is not None:
        ext = os.path.splitext(dataframe_output_path)[1].lower()
        target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
        if ext not in [".parquet", ".csv", ".txt", ".tsv"]:
            logger.warning(f"Unsupported extension {ext} for dataframe_output_path. Defaulting to CSV.")
        save_dataframe_safely(df, target_path)

    # --- Return ---
    out = [df]
    if crop_zarrs:
        out.append(crop_root)
    if return_masks:
        out.append(masks)
    return out[0] if len(out) == 1 else tuple(out)

def process_folder_cwt_cellstreams(
    images_directory: str,
    masks_directory: Optional[str] = None,
    dataframe_output_path: Optional[str] = None,
    min_area: Optional[int] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Batch-process all microscopy movies (`.nd2`, `.tif`, `.tiff`) in a folder or
    single file path into a combined tidy single-cell CWT trajectory DataFrame.
    When `masks_directory` is `None`, oscillating-cell masks are auto-generated
    via FM-barcode segmentation (`cellstream.segment_fm_barcodes`).
    """
    # Support 'min_mask_size' alias for 'min_area'
    if "min_mask_size" in kwargs:
        val = kwargs.pop("min_mask_size")
        if min_area is None:
            min_area = val

    out_dir_opt = kwargs.pop("output", None)
    save_auto_masks = bool(kwargs.pop("save_auto_masks", True))
    save_auto_masks_dir = kwargs.pop("save_auto_masks_dir", None)
    if save_auto_masks and save_auto_masks_dir is None:
        if out_dir_opt:
            save_auto_masks_dir = os.path.join(str(out_dir_opt), "auto_masks")
        elif kwargs.get("crop_output_dir"):
            save_auto_masks_dir = os.path.join(str(kwargs["crop_output_dir"]), "auto_masks")
        elif dataframe_output_path:
            save_auto_masks_dir = os.path.join(os.path.dirname(os.path.abspath(str(dataframe_output_path))), "auto_masks")

    if os.path.isfile(images_directory):
        base_dir = os.path.dirname(os.path.abspath(images_directory))
        images = [os.path.basename(images_directory)]
    else:
        base_dir = images_directory
        images = sorted(os.listdir(images_directory))
    data = []
    
    progress_cb = kwargs.get("progress_callback")
    show_progress = kwargs.get("show_progress", True)
    
    import contextlib
    if progress_cb is None and show_progress and RICH_AVAILABLE:
        progress_ctx = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console
        )
    else:
        progress_ctx = contextlib.nullcontext()
        
    with progress_ctx as progress:
        if progress_cb is not None:
            iterator = images
        elif show_progress:
            if RICH_AVAILABLE:
                task = progress.add_task("[bold green]Processing CWT folders...", total=len(images))
                iterator = images
                kwargs["rich_progress"] = progress
            else:
                from tqdm.auto import tqdm
                iterator = tqdm(images, desc="Processing CWT folders")
        else:
            iterator = images
            
        for image_filename in iterator:
            if progress_cb is not None:
                progress_cb()
            if RICH_AVAILABLE and progress_cb is None and show_progress:
                progress.update(task, description=f"[bold green]Processing CWT: {image_filename}")
            
            name, ext = os.path.splitext(image_filename)
            ext = ext.lower().lstrip(".")
            
            if ext in ["nd2", "tif", "tiff"]:
                image_path = os.path.join(base_dir, image_filename)
                mask_path = None
                masks_filename = None

                if masks_directory is not None:
                    if os.path.isfile(masks_directory):
                        mask_path = masks_directory
                        masks_filename = os.path.basename(masks_directory)
                    else:
                        masks_filename = f"{name}_masks.tif"
                        cand = os.path.join(masks_directory, masks_filename)
                        if os.path.exists(cand):
                            mask_path = cand
                        else:
                            masks_filename_alt = f"{name}_masks.tiff"
                            cand_alt = os.path.join(masks_directory, masks_filename_alt)
                            if os.path.exists(cand_alt):
                                mask_path = cand_alt
                                masks_filename = masks_filename_alt

                    if mask_path is None and not kwargs.get("auto_segment"):
                        logger.warning(f" Mask file not found for {image_filename} in {masks_directory}. Skipping.")
                        continue
                    
                z_policy = kwargs.get("z_policy", "max")
                ds_by = kwargs.get("downsample_by", None)
                image, acq_meta = load_image(
                    image_path,
                    downsample_by=ds_by,
                    z_policy=z_policy,
                    return_metadata=True,
                )
                masks = load_masks(mask_path, downsample_by=ds_by, z_policy=z_policy) if mask_path is not None else None
                
                img_kwargs = kwargs.copy()
                img_kwargs["downsample_by"] = None
                img_kwargs["acquisition_metadata"] = acq_meta
                if masks is None and save_auto_masks and save_auto_masks_dir and "save_masks_path" not in img_kwargs:
                    img_kwargs["save_masks_path"] = os.path.join(save_auto_masks_dir, f"{name}_fm_masks.tif")
                if img_kwargs.get("crop_zarrs") and "crop_output_path" not in img_kwargs:
                    crop_dir = img_kwargs.pop("crop_output_dir", out_dir_opt or base_dir)
                    img_kwargs["crop_output_path"] = os.path.join(crop_dir, f"{name}_cwt_crops.zarr")
                else:
                    img_kwargs.pop("crop_output_dir", None)
                    
                try:
                    pos_data_for_image = process_cwt_image_cellstreams(
                        image,
                        masks,
                        image_filename=image_filename,
                        masks_filename=masks_filename,
                        min_area=min_area,
                        **img_kwargs,
                    )
                    df_part = pos_data_for_image[0] if isinstance(pos_data_for_image, tuple) else pos_data_for_image
                    if not df_part.empty:
                        data.append(df_part)
                except Exception as e:
                    logger.error(f"Error processing {image_filename}: {e}")
                    
                if RICH_AVAILABLE and progress_cb is None and show_progress:
                    progress.advance(task)
                
    if not data:
        df = pd.DataFrame()
    else:
        df = pd.concat(data, ignore_index=True)
        
    if dataframe_output_path is not None:
        ext = os.path.splitext(dataframe_output_path)[1].lower()
        target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
        if ext not in [".parquet", ".csv", ".txt", ".tsv"]:
            logger.warning(f"Unsupported extension {ext} for dataframe_output_path. Defaulting to CSV.")
        save_dataframe_safely(df, target_path)
            
    return df

def process_cell(
    cell_group: zarr.Group,
    device: Optional[str] = None,
    force_recompute: bool = False,
    parent_mask: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Compute CWT features for a single cropped cell group inside a Zarr store,
    writing per-channel CWT arrays `(T, num_banks, Y, X)` under `<cell>/cwt`
    and returning `(processed, df_rows)`.
    """
    from ..utils import empty_device_cache, get_compute_device

    if device is None:
        device = str(get_compute_device(use_gpu=True))

    raw_keys = [k for k, v in cell_group.items() if hasattr(v, 'shape') and len(v.shape) >= 3 and k not in ['phase', 'mask', 'thumbnail']]
    
    if not raw_keys:
        top_mask = None
        if 'mask' in cell_group:
            top_mask = torch.from_numpy(cell_group['mask'][:].astype('float32'))
            
        found_subchannels = False
        any_processed = False
        collected_rows = []
        for key in list(cell_group.keys()):
            subgroup = cell_group[key]
            if isinstance(subgroup, zarr.Group):
                sub_res = process_cell(subgroup, force_recompute=force_recompute, device=device, parent_mask=top_mask, **kwargs)
                sub_ok, sub_rows = sub_res if isinstance(sub_res, tuple) else (bool(sub_res), [])
                if sub_ok:
                    any_processed = True
                    collected_rows.extend(sub_rows)
                found_subchannels = True
                
        if not found_subchannels:
            logger.info(f"Skipping {cell_group.name}: No raw timeseries found.")
        return any_processed, collected_rows

    cwt_group = cell_group.require_group('cwt')
    
    if not force_recompute and len(cwt_group.keys()) > 0:
        return False, []

    mask = None
    if 'mask' in cell_group:
        mask = torch.from_numpy(cell_group['mask'][:].astype('float32'))
    elif parent_mask is not None:
        mask = parent_mask
        
    if mask is not None:
        mask = mask.squeeze()

    rich_progress = kwargs.pop('rich_progress', None)
    rich_cell_name = kwargs.pop('rich_cell_name', cell_group.name)
    image_name = kwargs.pop('image_name', "")
    if rich_progress is not None:
        kwargs['rich_progress'] = rich_progress
        kwargs['rich_cell_name'] = rich_cell_name
        
    processed_any = False
    
    cell_id_match = re.search(r'cell_(\d+)', cell_group.name)
    label_id = int(cell_id_match.group(1)) if cell_id_match else cell_group.name.split('/')[-1]
    
    df_rows = []
    
    for rk in raw_keys:
        raw_arr = torch.from_numpy(cell_group[rk][:].astype('float32'))
        if raw_arr.ndim == 3:
            raw_arr = raw_arr.unsqueeze(1)

        cell_kw = dict(kwargs)
        co_in = cell_kw.get("channel_outputs")
        car_ch = cell_kw.get("carrier_channel")
        ch_names = cell_kw.get("channel_names")
        pm_val = cell_kw.get("phase_mode", "dual_phase")
        sw_val = cell_kw.get("spatial_weight", "carrier")
        li_sm_val = int(cell_kw.get("lock_in_smooth_frames", 5))
        exec_co, temp_added = _augment_outputs_for_spatial_lock_in(co_in, car_ch, spatial_weight=sw_val)
        if exec_co is not None:
            cell_kw["channel_outputs"] = exec_co

        features = generate_cwt_image_cellstreams(raw_arr, use_gpu=(str(device) != 'cpu'), **cell_kw)
        carrier_amp_t = _resolve_carrier_amp_tensor(features, car_ch, ch_names)

        single_mask_t = None
        if mask is not None:
            mask_np = mask.numpy() if hasattr(mask, 'numpy') else np.asarray(mask)
            valid_pixels = mask_np > 0
            if valid_pixels.sum() > 0:
                single_mask_t = torch.from_numpy(valid_pixels.astype(np.int32))

        target_group = cwt_group.require_group(rk)

        for ch_key, ch_features in list(features.items()):
            if ch_key == '_attrs' or not isinstance(ch_features, dict):
                continue
            ch_idx_lookup = (
                ch_names.index(ch_key)
                if (ch_names is not None and ch_key in ch_names)
                else ch_key
            )
            skip_set = temp_added.get(ch_idx_lookup, set())

            extracted_cell = {}
            if single_mask_t is not None:
                extracted_cell = _extract_cwt_feature_trajectories_for_channel(
                    ch_features,
                    single_mask_t,
                    carrier_amp=carrier_amp_t,
                    skip_keys=skip_set,
                    phase_mode=pm_val,
                    spatial_weight=sw_val,
                    lock_in_smooth_frames=li_sm_val,
                )

            ch_group = target_group.require_group(f"channel_{ch_key}")

            for feat_name, feat_val in list(ch_features.items()):
                if feat_name in skip_set:
                    continue
                if feat_name in ch_group:
                    del ch_group[feat_name]

                feat_val = feat_val.detach().cpu().numpy() if hasattr(feat_val, 'detach') else np.asarray(feat_val)

                chunks = (1, 1, feat_val.shape[-2], feat_val.shape[-1]) if feat_val.ndim >= 3 else True
                if feat_val.ndim == 3:
                    feat_val = np.expand_dims(feat_val, axis=1)  # match CWT axis convention
                    chunks = (1, 1, feat_val.shape[2], feat_val.shape[3])

                create_zarr_array(
                    ch_group,
                    name=feat_name,
                    data=feat_val,
                    chunks=chunks,
                    compressor="default",
                    overwrite=True,
                )

                # --- Inline Aggregation (label 1 of single-cell mask) ---
                if feat_name in extracted_cell:
                    m_t, s_t = extracted_cell[feat_name]
                    # m_t shape is (2, num_banks, T_len); index 1 is the foreground cell
                    spatial_mean = m_t[1].detach().cpu().numpy().T  # (T_len, num_banks)
                    spatial_std = s_t[1].detach().cpu().numpy().T

                    T_len, num_banks = spatial_mean.shape
                    for t in range(T_len):
                        for b in range(num_banks):
                            df_rows.append({
                                "image_filename": image_name,
                                "cell_id": label_id,
                                "frame": t,
                                "channel": ch_key,
                                "feature": feat_name,
                                "filter_bank": b,
                                "mean": float(spatial_mean[t, b]),
                                "std": float(spatial_std[t, b]),
                            })

                    temp_mean = spatial_mean.mean(axis=0)
                    temp_std = spatial_std.mean(axis=0)

                    attrs_update = {}
                    for b in range(num_banks):
                        key = f"ch{ch_key}_{feat_name}_bank{b}"
                        attrs_update[f"{key}_mean"] = float(temp_mean[b])
                        attrs_update[f"{key}_std"] = float(temp_std[b])

                    cwt_stats = dict(cell_group.attrs.get('cwt_stats', {}))
                    cwt_stats.update(attrs_update)
                    cell_group.attrs.update({'cwt_stats': cwt_stats})

        _cleanup_temp_cwt_features(features, temp_added, ch_names)
        if '_attrs' in features:
            target_group.attrs.update({'cwt_processing': features['_attrs']})

        processed_any = True

    empty_device_cache(device)
        
    return processed_any, df_rows

def process_zarr_store(
    zarr_path: str,
    force: bool = False,
    process_full_field: Optional[bool] = None,
    **kwargs: Any,
) -> Optional[bool]:
    """
    Process an existing Zarr store with CWT feature extraction across either all
    per-cell spatial crops (`process_full_field=False`) or the full-field `(T, C, Y, X)`
    movie (`process_full_field=True`), exporting a tidy summary table alongside the store.
    When `process_full_field=None` (default), selects full-field mode automatically for
    uncropped movie stores and cropped-cell mode when a `cells/` group exists.
    """
    logger.info(f"Opening Zarr store: {zarr_path}")
    from ..io import open_pipeline_zarr

    store = open_pipeline_zarr(zarr_path, mode='a')

    if process_full_field is None:
        process_full_field = ("cells" not in store) and (
            ("processed" in store) or ("raw_timeseries" in store)
        )
    
    if process_full_field:
        if "processed" in store:
            full_field_arr = store["processed"]
            parent_key = "processed"
        elif "raw_timeseries" in store:
            full_field_arr = store["raw_timeseries"]
            parent_key = "raw_timeseries"
        else:
            logger.error("No raw_timeseries or processed found for full field processing.")
            return False
            
        logger.info(f"Processing full-field for {zarr_path}")
        image_tensor = torch.from_numpy(np.asarray(full_field_arr[:]).astype("float32"))
        if image_tensor.dim() == 5:
            image_tensor = normalize_dims(image_tensor, 1, z_policy=kwargs.get("z_policy", "max"))
        elif image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(1)
            
        want_li_cwt = bool(
            kwargs.get("lock_in", False)
            or kwargs.get("return_lock_in", False)
            or kwargs.get("return_lock_in_phase", False)
        )
        n_ch_cwt = int(image_tensor.shape[1])
        car_ch_cwt = min(max(0, int(kwargs.get("carrier_channel", 0) or 0)), max(0, n_ch_cwt - 1))
        if "channel_outputs" not in kwargs:
            channel_outputs = {car_ch_cwt: ["amp", "freq", "phase", "z_score"]}
            # Populate all remaining channels relative to the carrier channel
            for i in range(n_ch_cwt):
                if i != car_ch_cwt:
                    channel_outputs[i] = ["amp", "phase", "z_score", "phase_difference"]
            kwargs["channel_outputs"] = channel_outputs
        if want_li_cwt:
            co_mut = {k: list(v) for k, v in kwargs["channel_outputs"].items()}
            for ch_i in range(n_ch_cwt):
                feats_i = list(co_mut.get(ch_i, ["amp", "phase"]))
                for req_k in ("amp", "lock_in", "lock_in_x", "lock_in_y", "lock_in_phase"):
                    if req_k not in feats_i:
                        feats_i.append(req_k)
                co_mut[ch_i] = feats_i
            kwargs["channel_outputs"] = co_mut
            kwargs.setdefault("carrier_channel", car_ch_cwt)
            
        from ..utils import get_compute_device
        default_dev = str(get_compute_device(use_gpu=True))
        use_gpu = kwargs.get("use_gpu", kwargs.get("device", default_dev) != 'cpu')
        acq_meta = dict(store.attrs["acquisition"]) if "acquisition" in store.attrs and isinstance(store.attrs["acquisition"], dict) else None
        sampling = kwargs.get("sampling", None)
        if sampling is None and acq_meta and acq_meta.get("fs_hz"):
            sampling = {"fs": float(acq_meta["fs_hz"]), "N": int(image_tensor.shape[0])}

        min_freq_mhz = kwargs.get("min_freq_mhz", None)
        max_freq_mhz = kwargs.get("max_freq_mhz", None)

        kwargs_no_device = {k: v for k, v in kwargs.items() if k not in [
            "device", "use_gpu", "process_full_field", "crop_zarrs", 
            "images", "masks", "output", "input", "crop_output_dir", "dataframe_output_path",
            "min_area", "min_mask_size", "min_freq_mhz", "max_freq_mhz", "sampling", "z_policy",
            "lock_in", "return_lock_in", "return_lock_in_phase", "save_cell_table",
        ]}
        if "split_at_frame" in kwargs_no_device:
            saf = kwargs_no_device.pop("split_at_frame")
            if "split_at" not in kwargs_no_device and saf is not None and int(saf) > 0:
                kwargs_no_device["split_at"] = int(saf)
        if isinstance(kwargs_no_device.get("wavelet"), str) and kwargs_no_device["wavelet"].strip().startswith("("):
            import ast
            try:
                kwargs_no_device["wavelet"] = ast.literal_eval(kwargs_no_device["wavelet"])
            except Exception:
                pass
        kwargs_no_device.setdefault("blocks", "auto")
        if want_li_cwt:
            # Preserve physical ADU units for phase-sensitive lock-in unless explicitly overridden
            kwargs_no_device.setdefault("normalize_histogram", False)
            kwargs_no_device.setdefault("mean_center", True)
        if acq_meta is not None and "metadata" not in kwargs_no_device:
            kwargs_no_device["metadata"] = acq_meta
        if sampling is not None:
            kwargs_no_device["sampling"] = sampling
        if (min_freq_mhz is not None or max_freq_mhz is not None) and sampling is not None:
            from ..metadata import freq_mhz_to_cwt_scales

            lo_s, hi_s = freq_mhz_to_cwt_scales(
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                fs_hz=sampling["fs"],
                n_frames=sampling.get("N", image_tensor.shape[0]),
                wavelet=kwargs_no_device.get("wavelet", "gmw"),
                nv=kwargs_no_device.get("nv", 32),
            )
            kwargs_no_device["min_scale"] = lo_s
            kwargs_no_device["max_scale"] = hi_s
            kwargs_no_device.setdefault("freq_unit", "mhz")
        
        import contextlib
        if RICH_AVAILABLE:
            progress_ctx = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console
            )
        else:
            progress_ctx = contextlib.nullcontext()
            
        temp_added_ff = {}
        if kwargs.get("crop_zarrs", False) and "masks" in store:
            exec_co_ff, temp_added_ff = _augment_outputs_for_spatial_lock_in(
                kwargs_no_device.get("channel_outputs"),
                kwargs_no_device.get("carrier_channel"),
                spatial_weight=kwargs_no_device.get("spatial_weight", "carrier"),
            )
            if exec_co_ff is not None:
                kwargs_no_device["channel_outputs"] = exec_co_ff

        with progress_ctx as progress:
            if RICH_AVAILABLE:
                kwargs_no_device['rich_progress'] = progress
            cwt_features = generate_cwt_image_cellstreams(image_tensor, use_gpu=use_gpu, **kwargs_no_device)
            carrier_amp_ff = _resolve_carrier_amp_tensor(
                cwt_features,
                kwargs_no_device.get("carrier_channel"),
                kwargs_no_device.get("channel_names"),
            )
            # Stash temporary lock_in_x / lock_in_y tensors for cell summary extraction before writing Zarr
            stashed_li_xy = {}
            ch_names_ff = kwargs_no_device.get("channel_names")
            for ch_i, tkeys in temp_added_ff.items():
                kname = (
                    ch_names_ff[int(ch_i)]
                    if (ch_names_ff is not None and isinstance(ch_i, int) and 0 <= ch_i < len(ch_names_ff))
                    else ch_i
                )
                ch_d = cwt_features.get(kname)
                if isinstance(ch_d, dict):
                    stashed_li_xy[kname] = {tk: ch_d[tk] for tk in tkeys if tk in ch_d}
            _cleanup_temp_cwt_features(cwt_features, temp_added_ff, ch_names_ff)
        
            if RICH_AVAILABLE:
                write_task = progress.add_task("[bold blue]Writing full-field CWT to Zarr...", total=None)
                
            cwt_group = store.require_group("cwt")
            features_group = cwt_group.require_group(parent_key)
            
            if "_attrs" in cwt_features:
                features_group.attrs.update(cwt_features["_attrs"])
                
            for ch_key, ch_features in cwt_features.items():
                if ch_key in ["raw_timeseries", "timeseries", "_attrs"]:
                    continue
                ch_group = features_group.require_group(f"ch_{ch_key}")
                for feat_name, feat_val in ch_features.items():
                    feat_val_np = feat_val.detach().cpu().numpy() if hasattr(feat_val, 'detach') else np.asarray(feat_val)
                    chunks = (1, 1, feat_val_np.shape[-2], feat_val_np.shape[-1]) if feat_val_np.ndim >= 3 else True
                    if feat_val_np.ndim == 3:
                        feat_val_np = np.expand_dims(feat_val_np, axis=1) # match CWT axis convention
                        chunks = (1, 1, feat_val_np.shape[2], feat_val_np.shape[3])
                    
                    if feat_name in ch_group:
                        del ch_group[feat_name]
                    create_zarr_array(
                        ch_group,
                        name=feat_name,
                        data=feat_val_np,
                        chunks=chunks,
                        compressor="default",
                        overwrite=True,
                    )
            
            if RICH_AVAILABLE:
                progress.update(write_task, total=1, completed=1, description="[bold green]Wrote full-field CWT to Zarr")

        # Export native single-cell CWT trajectory table when masks exist
        if "masks" in store and bool(kwargs.get("save_cell_table", True)):
            try:
                masks_arr_cwt = np.asarray(store["masks"][:])
                masks_t_cwt = torch.from_numpy(masks_arr_cwt.astype(np.int64))
                while masks_t_cwt.dim() > 2:
                    masks_t_cwt = masks_t_cwt[masks_t_cwt.shape[0] // 2]
                if int(masks_t_cwt.max().item()) > 0:
                    eff_ch_names = (
                        list(acq_meta["channel_names"])
                        if (acq_meta and isinstance(acq_meta.get("channel_names"), list) and len(acq_meta["channel_names"]) == int(image_tensor.shape[1]))
                        else [f"ch{c}" for c in range(int(image_tensor.shape[1]))]
                    )
                    m_np_cwt = masks_t_cwt.numpy()
                    valid_cids = [int(cid) for cid in np.unique(m_np_cwt) if int(cid) > 0]
                    rows_cwt = []
                    per_ch_traj = {}
                    t_len_cwt = None
                    for ch_key, f_dict in cwt_features.items():
                        if ch_key in ["_attrs", "raw_timeseries", "timeseries"] or not isinstance(f_dict, dict):
                            continue
                        merged_d = dict(f_dict)
                        extra_xy = stashed_li_xy.get(ch_key, {})
                        merged_d.update(extra_xy)
                        ex_ch = _extract_cwt_feature_trajectories_for_channel(
                            merged_d,
                            masks_t_cwt,
                            carrier_amp=carrier_amp_ff,
                            skip_keys=set(extra_xy.keys()),
                            phase_mode=kwargs_no_device.get("phase_mode", "dual_phase"),
                            phase_offset_deg=float(kwargs_no_device.get("phase_offset_deg", 0.0)),
                            spatial_weight=kwargs_no_device.get("spatial_weight", "carrier"),
                            lock_in_smooth_frames=int(kwargs_no_device.get("lock_in_smooth_frames", 5)),
                        )
                        cname = eff_ch_names[int(ch_key)] if (isinstance(ch_key, int) and 0 <= int(ch_key) < len(eff_ch_names)) else str(ch_key)
                        for f_k, (means_t, _) in ex_ch.items():
                            m_arr = means_t.detach().cpu().numpy()  # (num_cells, num_banks, T)
                            if t_len_cwt is None:
                                t_len_cwt = int(m_arr.shape[-1])
                            per_ch_traj[f"{cname}_{f_k}_mean"] = m_arr[:, 0, :]
                    if t_len_cwt is not None and valid_cids and per_ch_traj:
                        dt_cwt = (1.0 / float(sampling["fs"])) if (sampling and sampling.get("fs")) else 1.0
                        t_stride_cwt = max(1, int(kwargs_no_device.get("temporal_stride", 1) or 1))
                        time_s_vec = np.arange(t_len_cwt, dtype=np.float32) * float(dt_cwt * t_stride_cwt)
                        n_c = len(valid_cids)
                        df_cols_cwt = {
                            "cell_id": np.repeat(np.asarray(valid_cids, dtype=np.int64), t_len_cwt),
                            "frame": np.tile(np.arange(t_len_cwt, dtype=np.int64), n_c),
                            "time_s": np.tile(time_s_vec, n_c),
                        }
                        for col_k, mat_nt in per_ch_traj.items():
                            df_cols_cwt[col_k] = mat_nt[valid_cids, :].reshape(-1).astype(np.float32)
                        df_cwt = pd.DataFrame(df_cols_cwt)
                        stem_z = os.path.basename(str(zarr_path).rstrip("/\\"))
                        if stem_z.lower().endswith(".zarr"):
                            stem_z = stem_z[:-5]
                        from ..io import should_persist_sidecars, write_dataframe_to_zarr_group

                        if should_persist_sidecars(store):
                            out_tbl_dir = kwargs.get("output") or os.path.dirname(os.path.abspath(str(zarr_path)))
                            tbl_path = os.path.join(str(out_tbl_dir), f"{stem_z}_cwt_cells.parquet")
                            saved_tbl = save_dataframe_safely(df_cwt, tbl_path)
                            store.attrs["cwt_cells_table"] = str(saved_tbl)
                        write_dataframe_to_zarr_group(store, "cwt_cells", df_cwt)
            except Exception as e:
                logger.warning(f"Failed to export full-field CWT cell table for {zarr_path}: {e}")

                
        if kwargs.get("crop_zarrs", False):
            if "masks" in store:
                masks = store["masks"][:]
                from ..spatial.crop import crop_zarr_from_masks
                
                features_for_crop = {
                    f"ch_{k}": v for k, v in cwt_features.items() if k not in ["raw_timeseries", "timeseries", "_attrs"]
                }
                if "_attrs" in cwt_features:
                    features_for_crop["_attrs"] = cwt_features["_attrs"]
                    
                crop_dict = {
                    "cwt": {
                        parent_key: features_for_crop
                    }
                }
                ckw = kwargs.get("crop_kwargs", {})
                for k in ["min_mask_size", "padding_fraction", "min_padding_px", "min_area"]:
                    if k in kwargs:
                        ckw[k if k != "min_area" else "min_mask_size"] = kwargs[k]
                
                crop_zarr_from_masks(
                    features=crop_dict,
                    label_image=masks,
                    output_path=store.require_group("cells"),
                    **ckw
                )
                
                # --- Fast Metadata Extraction ---
                try:
                    from .utils import extract_cwt_cellstreams
                    masks_tensor = torch.from_numpy(masks) if not isinstance(masks, torch.Tensor) else masks
                    if hasattr(masks_tensor, 'dim'):
                        while masks_tensor.dim() > 2:
                            masks_tensor = masks_tensor.max(dim=0).values if hasattr(masks_tensor.max(dim=0), 'values') else masks_tensor.max(dim=0)[0] if isinstance(masks_tensor.max(dim=0), tuple) else masks_tensor.max(dim=0)
                    elif hasattr(masks_tensor, 'ndim'):
                        while masks_tensor.ndim > 2:
                            masks_tensor = masks_tensor.max(axis=0)

                    fast_cell_summary = {}
                    for ch_key, features_dict in cwt_features.items():
                        if ch_key in ["_attrs", "raw_timeseries", "timeseries"] or not isinstance(features_dict, dict):
                            continue
                        merged_ch_dict = dict(features_dict)
                        extra_xy = stashed_li_xy.get(ch_key, {})
                        merged_ch_dict.update(extra_xy)
                        extracted_ff = _extract_cwt_feature_trajectories_for_channel(
                            merged_ch_dict,
                            masks_tensor,
                            carrier_amp=carrier_amp_ff,
                            skip_keys=set(extra_xy.keys()),
                            phase_mode=kwargs_no_device.get("phase_mode", "dual_phase"),
                            spatial_weight=kwargs_no_device.get("spatial_weight", "carrier"),
                            lock_in_smooth_frames=int(kwargs_no_device.get("lock_in_smooth_frames", 5)),
                        )
                        for feat_key, (means, stds) in extracted_ff.items():
                            means_np = means.detach().cpu().numpy()
                            stds_np = stds.detach().cpu().numpy()
                            num_cells, num_banks, T_len = means_np.shape
                            temp_mean = means_np.mean(axis=-1)
                            temp_std = stds_np.mean(axis=-1)
                            for c_idx in range(num_cells):
                                for b_idx in range(num_banks):
                                    key = f"ch{ch_key}_{feat_key}_bank{b_idx}"
                                    fast_cell_summary.setdefault(c_idx, {})[f"{key}_mean"] = temp_mean[c_idx, b_idx].item()
                                    fast_cell_summary[c_idx][f"{key}_std"] = temp_std[c_idx, b_idx].item()
                                    
                    cells_group = store.require_group("cells")
                    from ..io import _sanitize_metadata
                    for cell_key in cells_group.keys():
                        cell_group = cells_group[cell_key]
                        label_id = cell_group.attrs.get("label_id", None)
                        if label_id is not None and label_id in fast_cell_summary:
                            cell_group.attrs.update({
                                f"extracted_{k}": v for k, v in _sanitize_metadata(fast_cell_summary[label_id]).items()
                            })
                except Exception as e:
                    logger.warning(f"Failed to attach fast cell stats: {e}")
            else:
                logger.warning("No masks found, cannot crop.")
                
        return True
    
    if 'cells' in store:
        cells_group = store['cells']
        cell_ids = list(cells_group.keys())
    else:
        cell_ids = [k for k in store.keys() if k.startswith('cell_')]
        if not cell_ids:
            logger.error("Store does not contain a 'cells' group or any 'cell_' root groups.")
            return
        cells_group = store

    if RICH_AVAILABLE:
        tree = Tree(f"[bold blue]{zarr_path}[/bold blue]")
        num_cells = len(cell_ids)
        num_subchannels = 0
        
        for idx, cell_id in enumerate(cell_ids):
            if idx < 5:
                cell_node = tree.add(f"[cyan]{cell_id}[/cyan]")
            
            if isinstance(cells_group[cell_id], zarr.Group):
                raw_keys = [k for k, v in cells_group[cell_id].items() if hasattr(v, 'shape') and len(v.shape) >= 3 and k not in ['phase', 'mask', 'thumbnail']]
                if raw_keys:
                    if idx < 5:
                        for rk in raw_keys:
                            cell_node.add(f"[blue]{rk}[/blue] [green](Timeseries found)[/green]")
                    num_subchannels += len(raw_keys)
                        
        if num_cells > 5:
            tree.add(f"... and {num_cells - 5} more cells")
            
        tree.add(f"Found [bold cyan]{num_cells}[/bold cyan] cells, [bold cyan]{num_subchannels}[/bold cyan] channels ready for processing.")
        console.print(tree)
        
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console
        )
        
        stats = {'processed': 0, 'skipped': 0, 'errors': 0}
        start_time = time.time()
        
        all_df_rows = []
        image_name = os.path.basename(zarr_path).replace("_crops.zarr", "")
        
        with progress:
            main_task = progress.add_task("[bold green]Processing CWT features...", total=len(cell_ids))
            sub_task = progress.add_task("[cyan]Computing CWT...", total=100)
            kwargs['rich_progress'] = progress
            kwargs['rich_sub_task'] = sub_task
            kwargs['image_name'] = image_name
            
            for cell_id in cell_ids:
                try:
                    kwargs['rich_cell_name'] = cell_id
                    res = process_cell(cells_group[cell_id], force_recompute=force, **kwargs)
                    if isinstance(res, tuple):
                        processed, rows = res
                    else:
                        processed, rows = res, []
                        
                    if processed:
                        stats['processed'] += 1
                        all_df_rows.extend(rows)
                    else:
                        stats['skipped'] += 1
                except Exception as e:
                    stats['errors'] += 1
                    console.print(f"[red][ ERROR ][/red] {cell_id}: {e}")
                progress.advance(main_task)
                
        elapsed = time.time() - start_time
        table = Table(title="CWT Processing Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        table.add_row("Total Cells", str(num_cells))
        table.add_row("Processed", str(stats['processed']))
        table.add_row("Skipped", str(stats['skipped']))
        table.add_row("Errors", str(stats['errors']))
        table.add_row("Time Taken", f"{elapsed:.1f}s")
        console.print(table)
        
        if all_df_rows:
            from ..io import should_persist_sidecars, write_dataframe_to_zarr_group

            df = pd.DataFrame(all_df_rows)
            write_dataframe_to_zarr_group(store, "cwt_features", df)
            if should_persist_sidecars(store):
                out_pq = zarr_path.replace('.zarr', '_cwt_features.parquet')
                saved_p = save_dataframe_safely(df, out_pq)
                logger.info(f"Saved aggregated dataframe to {saved_p}")
    else:
        all_df_rows = []
        image_name = os.path.basename(zarr_path).replace("_crops.zarr", "")
        kwargs['image_name'] = image_name
        
        for cell_id in tqdm(cell_ids, desc="Processing CWT features", position=0, leave=True):
            try:
                res = process_cell(cells_group[cell_id], force_recompute=force, **kwargs)
                if isinstance(res, tuple):
                    all_df_rows.extend(res[1])
            except Exception as e:
                logger.error(f"Error processing {cell_id}: {e}")
                
        if all_df_rows:
            from ..io import should_persist_sidecars, write_dataframe_to_zarr_group

            df = pd.DataFrame(all_df_rows)
            write_dataframe_to_zarr_group(store, "cwt_features", df)
            if should_persist_sidecars(store):
                out_pq = zarr_path.replace('.zarr', '_cwt_features.parquet')
                saved_p = save_dataframe_safely(df, out_pq)
                logger.info(f"Saved aggregated dataframe to {saved_p}")
            
    return True
