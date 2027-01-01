"""
cellstream.fft.process

High-level FFT-based image and Zarr processing pipelines for single-cell
oscillation profiling.

Functions
---------
- `process_image_cellstreams`:
    Analyzes a single `(T, C, Y, X)` movie (or `{epoch: movie}` dictionary) and
    segmentation mask set via FFT feature extraction, carrier-locked peak querying,
    optional SNR/amplitude mask thresholding, and single-cell aggregation.
- `process_folder_cellstreams`:
    Batch-processes all matching image/mask pairs in a directory.
- `process_cell` / `process_zarr_store` / `extract_fft_cell_table_from_store`:
    Computes FFT features and single-cell spatial lock-in tables on cropped cell
    Zarr groups or full-field Zarr stores.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import zarr
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)
try:
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.tree import Tree
    from rich.console import Console
    from rich.table import Table
    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from ..io import load_image, load_masks, _sanitize_metadata, create_zarr_array, save_dataframe_safely
from ..utils import downsample, normalize_dims, filter_masks_by_area
from ..analysis import extract_single_cell_data, create_dataframe, reshape_to_longform
from .utils import _vocoder_to_queried_fft_features, _want_fft_lock_in, generate_fft_features, query_fft_features


def _collapse_mask_for_static_fft(mask_t: Any) -> torch.Tensor | None:
    """Ensure a segmentation mask is 2D `(Y, X)` for static FFT aggregation (selecting the midpoint frame if 3D `(T, Y, X)`)."""
    if mask_t is None:
        return None
    if not isinstance(mask_t, torch.Tensor):
        mask_t = torch.as_tensor(np.asarray(mask_t))
    if mask_t.dim() == 3:
        return mask_t[mask_t.shape[0] // 2]
    return mask_t


def _resolve_epoch_masks(
    masks: Any,
    epoch_items: Sequence[tuple[str, Any]],
    z_policy: str = "max",
) -> dict[str, Any]:
    """Resolve per-epoch segmentation masks for a mapping of `{epoch_name: movie}` temporal segments."""
    if masks is None:
        return {name: None for name, _ in epoch_items}
    ep_names = [name for name, _ in epoch_items]
    if isinstance(masks, dict) and set(ep_names).issubset(set(masks.keys())):
        return {name: masks[name] for name in ep_names}
    if isinstance(masks, dict):
        # Mask-type dict like {"all": ..., "nuc": ...} is shared across all epochs
        return {name: masks for name in ep_names}

    m_t = masks if isinstance(masks, torch.Tensor) else torch.as_tensor(np.asarray(masks))
    if m_t.dim() >= 3:
        # Slice a dynamic 3D tracked mask along time to match contiguous epoch lengths
        seg_lens = [int(normalize_dims(seg, 1, z_policy=z_policy).shape[0]) for _, seg in epoch_items]
        if int(m_t.shape[0]) == sum(seg_lens):
            out = {}
            cur = 0
            for (name, _), t_len in zip(epoch_items, seg_lens):
                out[name] = m_t[cur : cur + t_len]
                cur += t_len
            return out
    return {name: m_t for name in ep_names}


def process_image_cellstreams(
    image: Any,
    masks: Any = None,
    cutoff_frequency_bin: int = 0,
    carrier_index: int = 0,
    channel_names: Sequence[str] | str | None = None,
    threshold_cutoffs: Mapping[str, float] | None = None,
    return_fft_features: bool = False,
    image_filename: str | None = None,
    masks_filename: str | None = None,
    downsample_by: float | None = None,
    crop_zarrs: bool = False,
    crop_output_path: str | None = None,
    crop_kwargs: Mapping[str, Any] | None = None,
    dataframe_output_path: str | None = None,
    min_area: int | float | None = None,
    vocoder: bool = False,
    include_background: bool = False,
    carrier_channel: int | None = None,
    lock_in: bool | None = None,
    config: Any = None,
    lock_in_config: Any = None,
    **kwargs: Any,
) -> pd.DataFrame | tuple[Any, ...]:
    """
    Full FFT-based single-cell profiling pipeline for a `(T, C, Y, X)` movie (or
    `{epoch: image}` dictionary) and optional 2D/3D cell segmentation masks.

    When `masks` is `None`, automatically segments oscillating cells directly from
    the carrier channel's spatial FM barcodes (`cellstream.segment_fm_barcodes`)
    using `auto_segment="isofreq"` (or `"foreground"`).

    Parameters
    ----------
    image : torch.Tensor, CellStreamTensor, or dict[str, Any]
        Time-resolved input movie of shape `(T, C, Y, X)`, or an ordered dict of
        named temporal epochs such as `{"pre": pre_img, "post": post_img}`. When a
        dict is passed, each epoch is analyzed independently and concatenated into
        a single `pandas.DataFrame` with an `'epoch'` column.
    vocoder : bool, default False
        If True, uses the 2-subwindow Hann Phase Vocoder (`generate_vocoder_features`)
        for sub-bin frequency estimation (`frequencies_mhz` in `mHz`), main-lobe and
        harmonic-excluded CFAR `queried_z_score`, physical oscillation amplitude, and
        automatic filter-turret phase lag compensation (`dt_s` / `channel_delays_s` in `s`).

    Returns
    -------
    pandas.DataFrame or tuple
        Single-cell wide-form summary `DataFrame` (or a tuple appending `fft_features`,
        `crop_root`, and/or `masks` when requested via boolean flags).
    """
    from ..configs import FMSegmentConfig, LockInConfig, VocoderConfig

    # Merge optional typed config dataclasses (flat kwargs take priority when provided)
    if isinstance(config, VocoderConfig):
        if carrier_channel is None and carrier_index == 0 and config.carrier_channel != 0:
            carrier_channel = config.carrier_channel
        kwargs.setdefault("min_freq_mhz", config.min_freq_mhz)
        kwargs.setdefault("max_freq_mhz", config.max_freq_mhz)
        kwargs.setdefault("detrend_degree", config.detrend_degree)
        kwargs.setdefault("main_lobe_exclusion_bins", config.main_lobe_exclusion_bins)
        kwargs.setdefault("subwindow_frac", config.subwindow_frac)
        kwargs.setdefault("demodulate_envelope", config.demodulate_envelope)
        kwargs.setdefault("window_mode", config.window_mode)
        kwargs.setdefault("z_policy", config.z_policy)
        kwargs.setdefault("compensate_channel_delays", config.compensate_channel_delays)
    elif isinstance(config, FMSegmentConfig):
        if carrier_channel is None and carrier_index == 0 and config.carrier_channel != 0:
            carrier_channel = config.carrier_channel
        for k_f, v_f in config.to_dict().items():
            if k_f != "carrier_channel" and v_f is not None:
                kwargs.setdefault(k_f, v_f)

    li_cfg = lock_in_config if isinstance(lock_in_config, LockInConfig) else (
        config if isinstance(config, LockInConfig) else None
    )
    if li_cfg is not None:
        if lock_in is None:
            lock_in = bool(li_cfg.lock_in)
        kwargs.setdefault("phase_mode", li_cfg.phase_mode)
        kwargs.setdefault("spatial_weight", li_cfg.spatial_weight)
        kwargs.setdefault("phase_offset_sec", li_cfg.phase_offset_sec)
        kwargs.setdefault("phase_offset_rad", li_cfg.phase_offset_rad)
        kwargs.setdefault("phase_offset_deg", li_cfg.phase_offset_deg)
        kwargs.setdefault("lock_in_smooth_px", li_cfg.lock_in_smooth_px)
        kwargs.setdefault("compensate_channel_delays", li_cfg.compensate_channel_delays)

    if carrier_channel is not None:
        carrier_index = int(carrier_channel)
    if lock_in is not None:
        kwargs["lock_in"] = bool(lock_in)

    # Multi-epoch dispatch (e.g., pre- vs. post-stimulus intervals) sharing a consistent cell mask
    if isinstance(image, dict):
        if len(image) == 0:
            return pd.DataFrame()
        ep_items = list(image.items())
        z_pol = kwargs.get("z_policy", "max")
        ep_masks = _resolve_epoch_masks(masks, ep_items, z_policy=z_pol)
        ret_masks_outer = bool(kwargs.pop("return_masks", False))
        shared_auto_mask = None
        dfs = []
        feat_by_ep = {}
        for idx_ep, (ep_name, ep_img) in enumerate(ep_items):
            ep_m = ep_masks[ep_name]
            if ep_m is None and shared_auto_mask is not None:
                ep_m = shared_auto_mask
            ep_kw = dict(kwargs)
            ep_kw["return_masks"] = (ep_m is None) or ret_masks_outer
            res = process_image_cellstreams(
                ep_img,
                masks=ep_m,
                cutoff_frequency_bin=cutoff_frequency_bin,
                carrier_index=carrier_index,
                channel_names=channel_names,
                threshold_cutoffs=threshold_cutoffs,
                return_fft_features=return_fft_features,
                image_filename=image_filename or str(ep_name),
                masks_filename=masks_filename,
                downsample_by=downsample_by,
                crop_zarrs=False,
                dataframe_output_path=None,
                min_area=min_area,
                vocoder=vocoder,
                include_background=include_background,
                **ep_kw,
            )
            if isinstance(res, tuple):
                df_ep = res[0]
                cursor_r = 1
                if return_fft_features:
                    feat_by_ep[ep_name] = res[cursor_r]
                    cursor_r += 1
                if ep_kw["return_masks"] and cursor_r < len(res):
                    if shared_auto_mask is None:
                        shared_auto_mask = res[cursor_r]
            else:
                df_ep = res
            df_ep = df_ep.copy()
            df_ep.insert(0, "epoch", str(ep_name))
            dfs.append(df_ep)
        df_all = pd.concat(dfs, ignore_index=True)
        if dataframe_output_path is not None:
            ext = os.path.splitext(dataframe_output_path)[1].lower()
            target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
            save_dataframe_safely(df_all, target_path)
        out = [df_all]
        if return_fft_features:
            out.append(feat_by_ep)
        if ret_masks_outer:
            out.append(shared_auto_mask if shared_auto_mask is not None else ep_masks[ep_items[0][0]])
        return out[0] if len(out) == 1 else tuple(out)

    save_full_field = kwargs.pop("save_full_field", False)
    save_raw_timeseries = kwargs.pop("save_raw_timeseries", False)
    save_processed_timeseries = kwargs.pop("save_processed_timeseries", False)
    z_policy = kwargs.pop("z_policy", "max")
    metadata_arg = kwargs.pop("metadata", None)
    acquisition_metadata = kwargs.pop("acquisition_metadata", None)
    dt_s_arg = kwargs.pop("dt_s", None)
    min_freq_mhz = kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = kwargs.pop("max_freq_mhz", None)
    sampling = kwargs.pop("sampling", None)
    auto_segment = kwargs.pop("auto_segment", None)
    save_masks_path = kwargs.pop("save_masks_path", None)
    return_masks = bool(kwargs.pop("return_masks", False))
    vocoder_features_arg = kwargs.pop("vocoder_features", None)
    kwargs.pop("output", None)
    from ..compartments import pop_auto_segment_kwargs, resolve_or_auto_segment_masks
    from ..io import canonicalize_cell_table, sanitize_channel_names
    from ..tensor import extract_metadata, sampling_from_metadata
    auto_seg_kw = pop_auto_segment_kwargs(kwargs)

    explicit_meta = metadata_arg if metadata_arg is not None else acquisition_metadata
    image = normalize_dims(image, 1, z_policy=z_policy)

    if downsample_by is not None:
        image = downsample(image, downsample_by)
        if masks is not None:
            masks = downsample(masks, downsample_by, is_mask=True)

    T, C, X, Y = image.shape
    resolved_meta = extract_metadata(image, explicit_meta, copy_obj=True)
    if resolved_meta is not None:
        if explicit_meta is not None and downsample_by is not None and not hasattr(image, "_metadata"):
            resolved_meta = resolved_meta.transformed(downsample_by=downsample_by, z_reduced=True)
        resolved_meta.sizes["T"] = int(T)
        resolved_meta.sizes["C"] = int(C)
        resolved_meta.sizes["Y"] = int(X)
        resolved_meta.sizes["X"] = int(Y)
        acquisition_metadata = resolved_meta.to_dict()

    if isinstance(channel_names, str) and channel_names.strip().lower() == "auto":
        channel_names = list(resolved_meta.channel_names) if (resolved_meta is not None and len(resolved_meta.channel_names) == C) else None
    elif channel_names is None and resolved_meta is not None and len(resolved_meta.channel_names) == C:
        channel_names = list(resolved_meta.channel_names)
    if channel_names is not None and len(channel_names) != C:
        raise ValueError(f"Expected {C} channel names, got {len(channel_names)}")
    channel_names = sanitize_channel_names(channel_names, C)

    sampling = sampling_from_metadata(resolved_meta, T, dt_s=dt_s_arg, sampling=sampling)

    # Convert physical oscillation band bounds (mHz) into discrete FFT bin indices when frame rate is known
    if (min_freq_mhz is not None or max_freq_mhz is not None) and sampling is not None:
        from ..metadata import freq_mhz_to_fft_bins

        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=sampling.get("N", T),
        )
        if min_freq_mhz is not None and cutoff_frequency_bin == 0:
            cutoff_frequency_bin = lo_bin
        if max_freq_mhz is not None and kwargs.get("max_bin") is None:
            kwargs["max_bin"] = hi_bin

    lock_in_flag = bool(
        kwargs.get("lock_in", False)
        or kwargs.get("return_lock_in", False)
        or kwargs.get("return_lock_in_phase", False)
    )
    phase_mode_val = str(kwargs.get("phase_mode", "dual_phase")).strip().lower()
    if phase_mode_val == "seat_angle":
        phase_mode_val = "custom_angle"
    spatial_weight_val = str(kwargs.get("spatial_weight", "carrier")).strip().lower()
    phase_offset_sec_val = float(kwargs.get("phase_offset_sec", 0.0))
    phase_offset_rad_val = float(kwargs.get("phase_offset_rad", 0.0))
    phase_offset_deg_val = float(kwargs.get("phase_offset_deg", 0.0))
    want_lock_in = _want_fft_lock_in(
        kwargs.get("fft_features_to_process"),
        lock_in=lock_in_flag,
        phase_mode=phase_mode_val,
    )

    eff_detrend = kwargs.get("detrend_degree", auto_seg_kw.get("detrend_degree"))
    eff_win_mode = kwargs.get("window_mode", kwargs.get("window", auto_seg_kw.get("window_mode", "hann")))

    # When `vocoder=True`, compute Phase Vocoder once (or reuse caller-supplied `vocoder_features`)
    # so mask-free FM auto-segmentation and single-cell extraction share the exact same maps.
    voc_out = vocoder_features_arg if isinstance(vocoder_features_arg, Mapping) else None
    if vocoder and voc_out is None:
        from ..spectral import generate_vocoder_features

        logger.info(f"Running Phase Vocoder peak extraction using channel {carrier_index} as carrier...")
        eff_dt = (1.0 / float(sampling["fs"])) if (sampling is not None and sampling.get("fs")) else (
            float(resolved_meta.dt_s) if (resolved_meta is not None and resolved_meta.dt_s) else 1.0
        )
        df_mhz = 1000.0 / (float(max(1, T)) * eff_dt)
        nyq_mhz = 500.0 / eff_dt
        f_min_v = float(min_freq_mhz) if min_freq_mhz is not None else max(df_mhz, float(max(1, cutoff_frequency_bin)) * df_mhz)
        if max_freq_mhz is not None:
            f_max_v = float(max_freq_mhz)
        elif kwargs.get("max_bin") is not None:
            f_max_v = min(nyq_mhz * 0.98, float(kwargs["max_bin"]) * df_mhz)
        else:
            f_max_v = nyq_mhz * 0.95
        voc_out = generate_vocoder_features(
            image,
            dt_s=eff_dt,
            min_freq_mhz=f_min_v,
            max_freq_mhz=max(f_min_v + df_mhz, f_max_v),
            detrend_degree=int(eff_detrend if eff_detrend is not None else 1),
            main_lobe_exclusion_bins=int(kwargs.get("main_lobe_exclusion_bins", 2)),
            subwindow_frac=float(kwargs.get("subwindow_frac", 0.75)),
            demodulate_envelope=bool(kwargs.get("demodulate_envelope", False)),
            window_mode=eff_win_mode or "hann",
            carrier_channel=int(carrier_index),
            batch_size=kwargs.get("batch_size", "auto"),
            device=kwargs.get("device"),
            metadata=resolved_meta,
            compensate_channel_delays=bool(kwargs.get("compensate_channel_delays", True)),
            lock_in=True,
            phase_mode=phase_mode_val,
            phase_offset_sec=phase_offset_sec_val,
            phase_offset_rad=phase_offset_rad_val,
            phase_offset_deg=phase_offset_deg_val,
            lock_in_smooth_px=float(kwargs.get("lock_in_smooth_px", 0.0) or 0.0),
        )

    # Automatically segment oscillating domains from spatial FM barcodes when no external mask is provided
    if masks is None:
        masks, _ = resolve_or_auto_segment_masks(
            image,
            masks=None,
            carrier_channel=carrier_index,
            auto_segment=auto_segment,
            auto_segment_kwargs=auto_seg_kw,
            sampling=sampling,
            acquisition_metadata=acquisition_metadata,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            cutoff_frequency_bin=cutoff_frequency_bin if cutoff_frequency_bin > 0 else None,
            max_bin=kwargs.get("max_bin"),
            save_masks_path=save_masks_path,
            vocoder_features=dict(voc_out) if voc_out is not None else None,
            device=kwargs.get("device"),
        )
        if masks_filename is None:
            masks_filename = os.path.basename(str(save_masks_path)) if save_masks_path else "auto_fm_masks"

    if min_area is not None:
        masks = filter_masks_by_area(masks, min_area)

    if isinstance(masks, dict):
        masks = {k: _collapse_mask_for_static_fft(v) for k, v in masks.items()}
    else:
        masks = _collapse_mask_for_static_fft(masks)

    mean_image = image.mean(axis=0)

    need_full_fft = bool(
        (not vocoder)
        or want_lock_in
        or return_fft_features
        or crop_zarrs
        or save_full_field
        or save_raw_timeseries
        or save_processed_timeseries
    )

    fft_features = None
    if need_full_fft:
        logger.info("Generating FFT features...")
        fft_gen_kw = dict(kwargs)
        if save_processed_timeseries:
            fft_gen_kw["return_timeseries"] = True
        if vocoder and want_lock_in:
            # Align full-spectrum preprocessing with Phase Vocoder so empirical off-carrier null matches
            fft_gen_kw.setdefault("normalize_histogram", False)
            fft_gen_kw.setdefault("detrend_degree", int(eff_detrend if eff_detrend is not None else 1))
            fft_gen_kw.setdefault("window", eff_win_mode or "hann")
            if min_freq_mhz is not None:
                fft_gen_kw.setdefault("min_freq_mhz", min_freq_mhz)
            if max_freq_mhz is not None:
                fft_gen_kw.setdefault("max_freq_mhz", max_freq_mhz)
        fft_features = generate_fft_features(
            image,
            metadata=resolved_meta,
            sampling=sampling,
            **fft_gen_kw,
        )
        if acquisition_metadata is not None and isinstance(fft_features.get("_attrs"), dict):
            fft_features["_attrs"]["acquisition"] = acquisition_metadata

    if vocoder and voc_out is not None:
        req_feats = kwargs.get("fft_features_to_process") or ["full_amplitude", "normalized_amplitude", "z_score", "phase"]
        queried_fft_features = _vocoder_to_queried_fft_features(
            voc_out,
            fft_features_to_process=req_feats,
            cutoff_frequency_bin=cutoff_frequency_bin,
            carrier_index=int(carrier_index),
            eff_sampling=sampling,
            resolved_meta=resolved_meta,
            want_lock_in=want_lock_in,
            phase_mode=phase_mode_val,
            phase_offset_deg=phase_offset_deg_val,
            spatial_weight=spatial_weight_val,
        )
        if fft_features is not None and isinstance(fft_features.get("_attrs"), dict):
            fft_features["_attrs"]["vocoder"] = True
    else:
        logger.info(f"Querying FFT features using channel {carrier_index} as carrier...")
        queried_fft_features = query_fft_features(
            fft_features, cutoff_frequency_bin, carrier_index, sampling=sampling, **kwargs
        )

    # Normalize input mask(s) to a named dictionary and optionally create SNR-gated sub-cellular submasks
    if isinstance(masks, dict):
        masks_dict = {k: v.clone() for k, v in masks.items()}
    else:
        masks_dict = {"all": masks.clone()}

    if threshold_cutoffs is not None:
        for feature_name, threshold in threshold_cutoffs.items():
            queried_feature_key = f"queried_{feature_name}"
            if queried_feature_key in queried_fft_features.keys():
                feature_vals = queried_fft_features[queried_feature_key][carrier_index]
                mask = (feature_vals > threshold).int() * masks.clone()
                masks_dict[f"thresh_{queried_feature_key}_at_{threshold}"] = mask.to(
                    dtype=torch.int64
                )
            else:
                logger.warning(f" Feature '{queried_feature_key}' not found in queried_fft_features. Skipping threshold.")

    # Aggregate pixelwise spectral features and carrier-weighted lock-in phasors per segmented cell
    logger.info("Extracting single-cell data...")
    results = extract_single_cell_data(
        masks_dict,
        queried_fft_features,
        mean_image,
        carrier_index=int(carrier_index),
        phase_mode=phase_mode_val,
        phase_offset_deg=phase_offset_deg_val,
        spatial_weight=spatial_weight_val,
        full_fft_features=fft_features,
    )

    logger.info("making dataframe...")
    # Determine active mask IDs and vectorized O(H*W) geometry (`area_px`, `centroid_y`, `centroid_x`)
    # so non-contiguous / area-filtered masks never emit phantom zero-pixel rows.
    primary_mask_geom = masks_dict.get("all", next(iter(masks_dict.values())))
    m_geom_np = (
        primary_mask_geom.detach().cpu().numpy()
        if isinstance(primary_mask_geom, torch.Tensor)
        else np.asarray(primary_mask_geom)
    )
    while m_geom_np.ndim > 2:
        m_geom_np = m_geom_np.max(axis=0)
    m_geom_np = m_geom_np.astype(np.int64, copy=False)

    active_id_sets = [np.unique(m_geom_np)]
    for mk_k, mk_v in masks_dict.items():
        if mk_v is primary_mask_geom:
            continue
        arr_k = mk_v.detach().cpu().numpy() if isinstance(mk_v, torch.Tensor) else np.asarray(mk_v)
        active_id_sets.append(np.unique(arr_k.astype(np.int64, copy=False)))
    all_present_ids = np.unique(np.concatenate(active_id_sets)) if active_id_sets else np.array([], dtype=np.int64)
    active_fg_ids = all_present_ids[all_present_ids > 0]
    valid_ids_arg = (
        np.unique(np.concatenate([np.array([0], dtype=np.int64), active_fg_ids]))
        if include_background
        else active_fg_ids
    )

    df_raw = create_dataframe(
        results,
        channel_names,
        image_filename,
        masks_filename,
        include_background=include_background,
        valid_ids=valid_ids_arg,
    )
    max_cid_geom = max(
        int(m_geom_np.max()) if m_geom_np.size > 0 else 0,
        int(df_raw["cell_id"].max()) if len(df_raw) > 0 else 0,
    )
    flat_m_g = m_geom_np.ravel()
    yy_g = np.repeat(np.arange(m_geom_np.shape[0], dtype=np.float64), m_geom_np.shape[1])
    xx_g = np.tile(np.arange(m_geom_np.shape[1], dtype=np.float64), m_geom_np.shape[0])
    cnt_g = np.bincount(flat_m_g, minlength=max_cid_geom + 1)
    sy_g = np.bincount(flat_m_g, weights=yy_g, minlength=max_cid_geom + 1)
    sx_g = np.bincount(flat_m_g, weights=xx_g, minlength=max_cid_geom + 1)
    cids_g = df_raw["cell_id"].astype(int).to_numpy()
    areas_g = cnt_g[cids_g].astype(int)
    cys_g = np.where(areas_g > 0, sy_g[cids_g] / np.maximum(areas_g, 1), np.nan)
    cxs_g = np.where(areas_g > 0, sx_g[cids_g] / np.maximum(areas_g, 1), np.nan)
    df_raw.insert(1, "area_px", areas_g)
    df_raw.insert(2, "centroid_y", cys_g)
    df_raw.insert(3, "centroid_x", cxs_g)

    df = canonicalize_cell_table(
        df_raw,
        channel_names=channel_names,
        carrier_channel=int(carrier_index),
        source_file=image_filename,
        position=getattr(resolved_meta, "position_index", None) if resolved_meta is not None else None,
    )
    if acquisition_metadata is not None:
        df.attrs["acquisition"] = acquisition_metadata
    if sampling is not None and sampling.get("fs"):
        df.attrs["dt_s"] = 1.0 / float(sampling["fs"])

    # --- Optional Saving / Cropping ---
    crop_root = None
    if crop_zarrs or save_full_field or save_raw_timeseries or save_processed_timeseries:
        from ..io import write_unified_zarr, _sanitize_metadata

        if crop_output_path is None:
            base = os.path.splitext(image_filename)[0] if image_filename else "image"
            crop_output_path = f"{base}_crops.zarr"

        ckw = dict(crop_kwargs or {})
        if "rich_progress" in kwargs:
            ckw["rich_progress"] = kwargs["rich_progress"]

        # Get the primary mask (the "all" key in the masks_dict)
        primary_mask = masks_dict.get("all", next(iter(masks_dict.values())))

        # Ensure mask is 2-D for crop_zarr_from_masks
        if primary_mask.dim() > 2:
            while primary_mask.dim() > 2:
                primary_mask = primary_mask.max(dim=0).values if hasattr(primary_mask.max(dim=0), 'values') else primary_mask.max(dim=0)[0] if isinstance(primary_mask.max(dim=0), tuple) else primary_mask.max(dim=0)

        # Restructure features
        parent_key = "timeseries" if "timeseries" in fft_features else "raw_timeseries"
        features_dict = {
            "fft": {
                parent_key: {},
                "_attrs": fft_features.get("_attrs", {})
            }
        }
            
        for k, v in fft_features.items():
            if k in ["raw_timeseries", "timeseries", "_attrs"]:
                continue
            features_dict["fft"][parent_key][f"channel_{k}"] = v

        processed_data = fft_features.get("timeseries", None)

        logger.info(f"Writing unified Zarr to {crop_output_path}...")
        crop_root = write_unified_zarr(
            output_path=crop_output_path,
            raw_data=image,
            processed_data=processed_data,
            features_dict=features_dict,
            masks=primary_mask,
            save_full_field=save_full_field,
            save_raw_timeseries=save_raw_timeseries,
            save_processed_timeseries=save_processed_timeseries,
            crop_zarrs=crop_zarrs,
            crop_kwargs=ckw,
            acquisition_metadata=acquisition_metadata,
        )

        # Attach per-cell extracted stats from DataFrame to each cell group
        if crop_zarrs and crop_root is not None and "cells" in crop_root:
            keys = list(crop_root["cells"].group_keys())
            
            rich_progress = kwargs.get("rich_progress")
            attach_task = None
            if ckw.get("show_progress", False):
                if rich_progress is not None:
                    attach_task = rich_progress.add_task("[bold green]Attaching FFT metadata...", total=len(keys))
                    iterable = keys
                elif RICH_AVAILABLE:
                    from rich.progress import track
                    iterable = track(keys, description="[bold green]Attaching FFT metadata...", console=console)
                else:
                    from tqdm.auto import tqdm
                    iterable = tqdm(keys, desc="Attaching FFT metadata", leave=False)
            else:
                iterable = keys
                
            for cell_key in iterable:
                if rich_progress is not None and attach_task is not None:
                    rich_progress.advance(attach_task)
                cell_group = crop_root["cells"][cell_key]
                label_id = cell_group.attrs.get("label_id", None)
                if label_id is not None and label_id in df["cell_id"].values:
                    row = df[df["cell_id"] == label_id].iloc[0]
                    extracted = {}
                    for col in row.index:
                        if col in ("cell_id", "image_filename", "mask_filename"):
                            continue
                        val = row[col]
                        # Convert numpy types to Python builtins for zarr attrs
                        if hasattr(val, "item"):
                            val = val.item()
                        extracted[col] = val
                    try:
                        # Batch update the Zarr attributes in a single disk IO write
                        cell_group.attrs.update({
                            f"extracted_{k}": v for k, v in _sanitize_metadata(extracted).items()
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
    if return_fft_features:
        out.append(fft_features)
    if crop_zarrs:
        out.append(crop_root)
    if return_masks:
        out.append(masks_dict.get("all", next(iter(masks_dict.values()))))
    return out[0] if len(out) == 1 else tuple(out)


def process_folder_cellstreams(
    images_directory: str | os.PathLike[str],
    masks_directory: str | os.PathLike[str] | None = None,
    dataframe_output_path: str | os.PathLike[str] | None = None,
    min_area: int | float | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Batch-process all microscopy movies (and optional segmentation masks) in a
    directory or single file via FFT feature extraction and single-cell aggregation.

    When `masks_directory` is `None` (or a movie lacks a matching mask and `auto_segment`
    is enabled), oscillating-cell masks are automatically generated via FM-barcode
    segmentation (`cellstream.segment_fm_barcodes`) and optionally saved to disk.

    Parameters
    ----------
    images_directory : str or os.PathLike
        Path to a directory containing input image files (`.tif`, `.tiff`, `.nd2`), or a single image file.
    masks_directory : str, os.PathLike, or None, optional
        Path to directory containing corresponding `<stem>_masks.tif` files, or `None` for auto FM masks.
    dataframe_output_path : str, os.PathLike, or None, optional
        Optional output table path (`.parquet`, `.csv`, `.tsv`).
    min_area : int, float, or None, optional
        Minimum segmented cell area in pixels.
    **kwargs : Any
        Forwarded to `process_image_cellstreams`.

    Returns
    -------
    pandas.DataFrame
        Combined wide-form DataFrame of per-cell oscillation summaries across all processed movies.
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
                task = progress.add_task("[bold green]Processing FFT folders...", total=len(images))
                iterator = images
                kwargs["rich_progress"] = progress
            else:
                from tqdm.auto import tqdm
                iterator = tqdm(images, desc="Processing FFT folders")
        else:
            iterator = images
            
        for image_filename in iterator:
            if progress_cb is not None:
                progress_cb()
            if RICH_AVAILABLE and progress_cb is None and show_progress:
                progress.update(task, description=f"[bold green]Processing FFT: {image_filename}")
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
                    img_kwargs["crop_output_path"] = os.path.join(crop_dir, f"{name}_crops.zarr")
                else:
                    img_kwargs.pop("crop_output_dir", None)
                    
                try:
                    pos_data_for_image = process_image_cellstreams(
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
    device: str | None = None,
    force_recompute: bool = False,
    parent_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[bool, list[dict[str, Any]]]:
    """
    Compute per-pixel FFT spectra and carrier-queried summaries for a single cropped
    cell group inside a Zarr store, writing maps under `cell_group['fft']` and
    returning `(processed_any, df_rows)`.
    """
    from ..utils import empty_device_cache, get_compute_device
    if device is None:
        device = str(get_compute_device(use_gpu=True))

    # Discover 3D/4D time-series arrays inside the cropped cell group (recursing into nested channel subgroups if needed)
    raw_keys = [k for k, v in cell_group.items() if hasattr(v, 'shape') and len(v.shape) >= 3 and k not in ['phase', 'mask', 'thumbnail']]
    
    if not raw_keys:
        top_mask = None
        if 'mask' in cell_group:
            top_mask = torch.from_numpy(cell_group['mask'][:].astype('float32'))
            
        found_subchannels = False
        any_processed = False
        for key in list(cell_group.keys()):
            subgroup = cell_group[key]
            if isinstance(subgroup, zarr.Group):
                res = process_cell(subgroup, force_recompute=force_recompute, device=device, parent_mask=top_mask, **kwargs)
                if isinstance(res, tuple):
                    processed, _ = res
                else:
                    processed = res
                    
                if processed:
                    any_processed = True
                found_subchannels = True
                
        if not found_subchannels:
            logger.info(f"Skipping {cell_group.name}: No raw timeseries found.")
        return any_processed, []

    fft_group = cell_group.require_group('fft')
    
    if not force_recompute and len(fft_group.keys()) > 0:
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
            
        kwargs_copy = kwargs.copy()
        save_spec_crop = bool(kwargs_copy.pop("save_full_spectra", kwargs_copy.pop("save_spectra", True)))
        if "save_spectra" in kwargs_copy:
            kwargs_copy.pop("save_spectra")
        cutoff_frequency_bin = kwargs_copy.pop("cutoff_frequency_bin", 0)
        carrier_index = kwargs_copy.pop("carrier_index", kwargs_copy.pop("carrier_channel", 0))
        
        features = generate_fft_features(raw_arr, device=device, **kwargs_copy)
        
        queried_features = query_fft_features(
            features, cutoff_frequency_bin, carrier_index, **kwargs_copy
        )
        features.update(queried_features)
        
        target_group = fft_group.require_group(rk)
        target_group.attrs["save_full_spectra"] = save_spec_crop
        if not save_spec_crop:
            for sk in FULL_SPECTRA_KEYS:
                if sk in target_group:
                    del target_group[sk]
        
        for feat_name, feat_val in features.items():
            if feat_name == '_attrs': continue
            if (not save_spec_crop) and (feat_name in FULL_SPECTRA_KEYS):
                continue
            
            if feat_name in target_group:
                del target_group[feat_name]
                
            feat_val = feat_val.detach().cpu().numpy() if hasattr(feat_val, 'detach') else np.asarray(feat_val)
                
            chunks = (1, 1, feat_val.shape[-2], feat_val.shape[-1]) if feat_val.ndim >= 3 else True
            if feat_val.ndim == 3:
                # Some queried features are (C, X, Y)
                feat_val = np.expand_dims(feat_val, axis=0) # Make it (1, C, X, Y)
                chunks = (1, feat_val.shape[1], feat_val.shape[-2], feat_val.shape[-1])
                
            create_zarr_array(
                target_group,
                name=feat_name,
                data=feat_val,
                chunks=chunks,
                compressor="default",
                overwrite=True,
            )
            
            if mask is not None:
                mask_np = mask.numpy() if hasattr(mask, 'numpy') else np.asarray(mask)
                valid_pixels = mask_np > 0
                if valid_pixels.sum() > 0:
                    spatial_mean = feat_val[..., valid_pixels].mean(axis=-1)
                    spatial_std = feat_val[..., valid_pixels].std(axis=-1)
                    
                    df_row = {"image_filename": image_name, "cell_id": label_id}
                    
                    if spatial_mean.ndim == 2:
                        F_len, C_len = spatial_mean.shape
                        for f in range(F_len):
                            for c in range(C_len):
                                key = f"ch{c}_{feat_name}_f{f}"
                                df_row[f"{key}_mean"] = float(spatial_mean[f, c])
                                df_row[f"{key}_std"] = float(spatial_std[f, c])
                                
                        df_rows.append(df_row)
                        
                        freq_mean = spatial_mean.mean(axis=0)
                        freq_std = spatial_std.mean(axis=0)
                        attrs_update = {}
                        for c in range(C_len):
                            key = f"ch{c}_{feat_name}_avgfreq"
                            attrs_update[f"{key}_mean"] = float(freq_mean[c])
                            attrs_update[f"{key}_std"] = float(freq_std[c])
                            
                        fft_stats = dict(cell_group.attrs.get('fft_stats', {}))
                        fft_stats.update(attrs_update)
                        cell_group.attrs.update({'fft_stats': fft_stats})
                        
                    elif spatial_mean.ndim == 1:
                        C_len = spatial_mean.shape[0]
                        attrs_update = {}
                        for c in range(C_len):
                            key = f"ch{c}_{feat_name}"
                            df_row[f"{key}_mean"] = float(spatial_mean[c])
                            df_row[f"{key}_std"] = float(spatial_std[c])
                            attrs_update[f"{key}_mean"] = float(spatial_mean[c])
                            attrs_update[f"{key}_std"] = float(spatial_std[c])
                            
                        df_rows.append(df_row)
                        fft_stats = dict(cell_group.attrs.get('fft_stats', {}))
                        fft_stats.update(attrs_update)
                        cell_group.attrs.update({'fft_stats': fft_stats})
            
        if '_attrs' in features:
            target_group.attrs.update({'fft_processing': features['_attrs']})
            
        processed_any = True

    empty_device_cache(device)
        
    return processed_any, df_rows

FULL_SPECTRA_KEYS = ("full_amplitude", "normalized_amplitude", "phase", "z_score")


def extract_fft_cell_table_from_store(
    store: zarr.Group,
    zarr_path: str | os.PathLike[str],
    *,
    output: str | os.PathLike[str] | None = None,
    acq_meta: Mapping[str, Any] | None = None,
    channel_names: Sequence[str] | str | None = None,
    carrier_index: int | None = None,
    phase_mode: str | None = None,
    phase_offset_deg: float | None = None,
    spatial_weight: str | None = None,
    mean_img: torch.Tensor | None = None,
    queried_features: Mapping[str, Any] | None = None,
    full_fft_only: Mapping[str, Any] | None = None,
    image_tensor: torch.Tensor | None = None,
    min_freq_mhz: float | None = None,
    max_freq_mhz: float | None = None,
    device: str | torch.device | None = None,
    save_cell_traces: bool = True,
) -> pd.DataFrame | None:
    """
    Build and persist the single-cell FFT and carrier-weighted spatial lock-in summary
    table (`<stem>_fft_cells.parquet` and `store["tables"]["fft_cells"]`) whenever both
    `masks` and full-field `fft` maps exist in `store` (regardless of whether `fft` or
    `segment_domains` ran first).

    Returns
    -------
    pandas.DataFrame or None
        Extracted foreground (`cell_id > 0`) summary DataFrame with `area_px`,
        `centroid_y`, and `centroid_x`, or `None` when masks or FFT maps are absent.
    """
    if "masks" not in store:
        return None
    masks_arr = np.asarray(store["masks"][:])
    masks_2d = _collapse_mask_for_static_fft(masks_arr)
    if masks_2d is None or int(masks_2d.max().item()) <= 0:
        return None

    # Reconstruct 2D carrier-queried maps from persisted Zarr arrays when not supplied in memory
    fg_attrs = {}
    if queried_features is None:
        if "fft" not in store:
            return None
        fft_g = store["fft"]
        fg = None
        for fk in ("processed", "raw_timeseries"):
            if fk in fft_g:
                fg = fft_g[fk]
                break
        if fg is None:
            return None
        fg_attrs = dict(getattr(fg, "attrs", {}) or {})
        q_maps = {}
        for k in list(fg.keys()):
            if k in FULL_SPECTRA_KEYS or k in ("_attrs", "raw_timeseries", "timeseries"):
                continue
            arr = np.asarray(fg[k][:])
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim in (2, 3):
                q_maps[k] = torch.from_numpy(np.ascontiguousarray(arr))
        if not q_maps:
            return None
        queried_features = q_maps
        if mean_img is None and "mean_levels" in q_maps:
            mean_img = q_maps["mean_levels"].float()
        if mean_img is None:
            for ts_k in ("processed", "raw_timeseries"):
                if ts_k in store:
                    ts_np = np.asarray(store[ts_k][:], dtype=np.float32)
                    if ts_np.ndim == 5:
                        ts_np = ts_np.max(axis=1)
                    if ts_np.ndim == 3:
                        ts_np = ts_np[:, None, :, :]
                    mean_img = torch.from_numpy(ts_np.mean(axis=0))
                    break

    if acq_meta is None and "acquisition" in store.attrs and isinstance(store.attrs["acquisition"], dict):
        acq_meta = dict(store.attrs["acquisition"])

    q_attrs = queried_features.get("_attrs") if isinstance(queried_features.get("_attrs"), dict) else {}
    car_idx = carrier_index
    if car_idx is None:
        car_idx = fg_attrs.get("carrier_index", q_attrs.get("carrier_index", fg_attrs.get("carrier_channel", 0)))
    car_idx = int(car_idx or 0)
    pm_eff = phase_mode if phase_mode is not None else fg_attrs.get("phase_mode", q_attrs.get("phase_mode"))
    po_eff = phase_offset_deg if phase_offset_deg is not None else fg_attrs.get("phase_offset_deg", q_attrs.get("phase_offset_deg"))
    sw_eff = spatial_weight if spatial_weight is not None else fg_attrs.get("spatial_weight", q_attrs.get("spatial_weight"))

    n_ch = None
    if mean_img is not None and mean_img.dim() >= 3:
        n_ch = int(mean_img.shape[0])
    else:
        for kv, vv in queried_features.items():
            if kv != "_attrs" and hasattr(vv, "ndim") and vv.ndim == 3:
                n_ch = int(vv.shape[0])
                break
    if mean_img is None and n_ch is not None:
        mean_img = torch.zeros((n_ch, int(masks_2d.shape[0]), int(masks_2d.shape[1])), dtype=torch.float32)

    q_clean = {k: v for k, v in queried_features.items() if k != "mean_levels"}
    sc_res = extract_single_cell_data(
        {"all": masks_2d},
        q_clean,
        mean_img,
        carrier_index=int(car_idx),
        phase_mode=pm_eff,
        phase_offset_deg=po_eff,
        spatial_weight=sw_eff,
        full_fft_features=full_fft_only,
    )
    ch_names_cfg = channel_names if channel_names is not None else fg_attrs.get("channel_names")
    if isinstance(ch_names_cfg, str) and ch_names_cfg.strip().lower() == "auto":
        ch_names_cfg = None
    if ch_names_cfg is not None and n_ch is not None and len(ch_names_cfg) != int(n_ch):
        ch_names_cfg = None
    if ch_names_cfg is None and acq_meta and acq_meta.get("channel_names"):
        if n_ch is None or len(acq_meta["channel_names"]) == int(n_ch):
            ch_names_cfg = list(acq_meta["channel_names"])

    from ..io import canonicalize_cell_table, sanitize_channel_names, should_persist_sidecars, write_dataframe_to_zarr_group

    stem_z = os.path.basename(str(zarr_path).rstrip("/\\"))
    if stem_z.lower().endswith(".zarr"):
        stem_z = stem_z[:-5]
    src_file = (
        os.path.basename(str(acq_meta["source_path"]))
        if isinstance(acq_meta, dict) and acq_meta.get("source_path")
        else f"{stem_z}.zarr"
    )
    pos_idx = acq_meta.get("position_index") if isinstance(acq_meta, dict) else None
    n_ch_eff = int(n_ch) if n_ch is not None else (len(ch_names_cfg) if ch_names_cfg else 0)
    san_ch_names = sanitize_channel_names(ch_names_cfg, n_ch_eff) if n_ch_eff > 0 else None

    # Vectorized O(H*W) cell geometry (`area_px`, `centroid_y`, `centroid_x`) & active-label filtering
    # so non-contiguous / area-filtered masks never emit phantom `area_px == 0` rows.
    m_np = masks_2d.detach().cpu().numpy().astype(np.int64, copy=False)
    max_cid = int(m_np.max()) if m_np.size > 0 else 0
    flat_m = m_np.ravel()
    yy_flat = np.repeat(np.arange(m_np.shape[0], dtype=np.float64), m_np.shape[1])
    xx_flat = np.tile(np.arange(m_np.shape[1], dtype=np.float64), m_np.shape[0])
    cnt_all = np.bincount(flat_m, minlength=max_cid + 1)
    sy_all = np.bincount(flat_m, weights=yy_flat, minlength=max_cid + 1)
    sx_all = np.bincount(flat_m, weights=xx_flat, minlength=max_cid + 1)
    active_fg_ids = np.flatnonzero(cnt_all[1:]) + 1

    df_cells_raw = create_dataframe(
        sc_res,
        san_ch_names,
        image_filename=stem_z,
        masks_filename="masks",
        include_background=False,
        valid_ids=active_fg_ids,
    )
    df_cells_raw = df_cells_raw.reset_index(drop=True)
    cids_arr = df_cells_raw["cell_id"].astype(int).to_numpy()
    areas = cnt_all[cids_arr].astype(int)
    cys = np.where(areas > 0, sy_all[cids_arr] / np.maximum(areas, 1), np.nan)
    cxs = np.where(areas > 0, sx_all[cids_arr] / np.maximum(areas, 1), np.nan)
    df_cells_raw.insert(1, "area_px", areas)
    df_cells_raw.insert(2, "centroid_y", cys)
    df_cells_raw.insert(3, "centroid_x", cxs)

    df_cells = canonicalize_cell_table(
        df_cells_raw,
        channel_names=san_ch_names,
        carrier_channel=int(car_idx),
        movie_stem=stem_z,
        source_file=src_file,
        position=int(pos_idx) if pos_idx is not None else None,
    )

    if should_persist_sidecars(store):
        out_tbl_dir = output or os.path.dirname(os.path.abspath(str(zarr_path)))
        tbl_path = os.path.join(str(out_tbl_dir), f"{stem_z}_cells.parquet")
        saved_tbl = save_dataframe_safely(df_cells, tbl_path)
        store.attrs["cells_table"] = str(saved_tbl)

    write_dataframe_to_zarr_group(store, "cells", df_cells)

    # Staple compact per-cell Pixel Inspector trace bank (`peak_px`, `phase_aligned`, `pole_ab`, `cell_mean`)
    if save_cell_traces:
        try:
            ts_src = image_tensor
            if ts_src is None:
                for ts_k in ("processed", "raw_timeseries"):
                    if ts_k in store:
                        ts_src = torch.from_numpy(np.ascontiguousarray(store[ts_k][:]))
                        break
            if ts_src is not None:
                from ..spectral import extract_cell_inspector_trace_bank

                eff_dt = None
                if isinstance(acq_meta, dict):
                    eff_dt = acq_meta.get("dt_s")
                    if eff_dt is None and acq_meta.get("fs_hz"):
                        eff_dt = 1.0 / float(acq_meta["fs_hz"])
                eff_min_f = min_freq_mhz if min_freq_mhz is not None else fg_attrs.get("min_freq_mhz", q_attrs.get("min_freq_mhz"))
                eff_max_f = max_freq_mhz if max_freq_mhz is not None else fg_attrs.get("max_freq_mhz", q_attrs.get("max_freq_mhz"))
                z_map = queried_features.get("queried_z_score") if isinstance(queried_features, dict) else None
                trace_bank = extract_cell_inspector_trace_bank(
                    ts_src,
                    masks_2d,
                    carrier_channel=int(car_idx),
                    dt_s=eff_dt,
                    min_freq_mhz=eff_min_f,
                    max_freq_mhz=eff_max_f,
                    z_score_map=z_map,
                    device=device,
                )
                if trace_bank and "cell_ids" in trace_bank:
                    if "cell_traces" in store:
                        del store["cell_traces"]
                    ct_grp = store.create_group("cell_traces")
                    for tk, tv in trace_bank.items():
                        if tk == "_attrs":
                            if isinstance(tv, dict):
                                ct_grp.attrs.update(tv)
                            continue
                        create_zarr_array(
                            ct_grp,
                            name=tk,
                            data=np.asarray(tv),
                            chunks=True,
                            compressor="default",
                            overwrite=True,
                        )
        except Exception as exc:
            logger.warning(f"Could not staple cell_traces bank into {zarr_path}: {exc}")

    return df_cells


def process_zarr_store(
    zarr_path: str,
    force: bool = False,
    process_full_field: bool | None = None,
    **kwargs: Any,
) -> bool | None:
    """
    Compute FFT features across all cropped cells (`process_full_field=False`) or
    the full-field `(T, C, Y, X)` movie (`process_full_field=True`) of a Zarr store.
    When `process_full_field=None` (default), automatically selects full-field mode
    for uncropped movie stores and cropped-cell mode when a `cells/` group exists.

    Parameters
    ----------
    save_full_spectra : bool, optional
        (Alias: `save_spectra`.) When `process_full_field=True`, defaults to `False`
        so only the collapsed 2D `queried_*` and `lock_in*` maps are persisted to Zarr
        (avoiding 4D `(n_bins, C, Y, X)` spectrum-cube bloat while still computing
        exact complex-vector single-cell tables in memory). Set `True` to also persist
        `full_amplitude`, `normalized_amplitude`, `phase`, and `z_score` 4D cubes.
        When `process_full_field=False` (cropped per-cell stores), defaults to `True`.

    Returns
    -------
    bool or None
        `True`/`False` in full-field mode, or `None` after batch cropped-cell processing.
    """
    logger.info(f"Opening Zarr store: {zarr_path}")
    from ..io import open_pipeline_zarr

    store = open_pipeline_zarr(zarr_path, mode='a')

    if process_full_field is None:
        process_full_field = ("cells" not in store) and (
            ("processed" in store) or ("raw_timeseries" in store)
        )
    
    if process_full_field:
        raw_save_spec = kwargs.get("save_full_spectra", kwargs.get("save_spectra", False))
        save_spectra_eff = bool(raw_save_spec)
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
        req_z_policy = str(kwargs.get("z_policy", "max")).strip().lower()
        # Unified 2D/3D Phase Vocoder path: preserve 5D (T, Z, C, Y, X) volumes when vocoder=True & z_policy='keep'
        if image_tensor.dim() == 5 and bool(kwargs.get("vocoder", False)) and req_z_policy == "keep":
            from ..stages.spectral import run_vocoder_stage

            car_idx_3d = int(kwargs.get("carrier_channel", kwargs.get("carrier_index", 0)) or 0)
            want_li_3d = bool(
                kwargs.get("lock_in", False)
                or kwargs.get("return_lock_in", False)
                or kwargs.get("carrier_lock_outputs", False)
            )
            run_vocoder_stage(
                zarr_path=zarr_path,
                output=kwargs.get("output"),
                carrier_channel=car_idx_3d,
                min_freq_mhz=float(kwargs.get("min_freq_mhz") or 8.0),
                max_freq_mhz=float(kwargs.get("max_freq_mhz") or 65.0),
                demodulate_envelope=bool(kwargs.get("demodulate_envelope", False)),
                window_mode=str(kwargs.get("window_mode", kwargs.get("window", "hann")) or "hann"),
                z_policy="keep",
                device=kwargs.get("device"),
                lock_in=want_li_3d,
                phase_mode=str(kwargs.get("phase_mode", "dual_phase")),
                phase_offset_sec=float(kwargs.get("phase_offset_sec", 0.0)),
                phase_offset_rad=float(kwargs.get("phase_offset_rad", 0.0)),
                lock_in_smooth_px=float(kwargs.get("lock_in_smooth_px", 0.0) or 0.0),
            )
            return True

        if image_tensor.dim() == 5:
            image_tensor = normalize_dims(image_tensor, 1, z_policy=kwargs.get("z_policy", "max"))
        elif image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(1)
            
        from ..utils import get_compute_device
        device = kwargs.get("device", str(get_compute_device(use_gpu=True)))
        acq_meta = dict(store.attrs["acquisition"]) if "acquisition" in store.attrs and isinstance(store.attrs["acquisition"], dict) else None
        sampling = kwargs.get("sampling", None)
        if sampling is None and acq_meta and acq_meta.get("fs_hz"):
            sampling = {"fs": float(acq_meta["fs_hz"]), "N": int(image_tensor.shape[0])}

        min_freq_mhz = kwargs.get("min_freq_mhz", None)
        max_freq_mhz = kwargs.get("max_freq_mhz", None)

        kwargs_no_device = {k: v for k, v in kwargs.items() if k not in [
            "device", "process_full_field", "crop_zarrs",
            "images", "masks", "output", "input", "crop_output_dir", "dataframe_output_path",
            "min_area", "min_mask_size", "min_freq_mhz", "max_freq_mhz", "sampling", "z_policy",
            "channel_names", "save_cell_table", "save_cell_traces", "save_full_spectra", "save_spectra",
        ]}
        if kwargs_no_device.get("vocoder", False):
            # Preserve physical ADU units, linear detrending, and Hann tapering by default for Phase Vocoder runs
            kwargs_no_device.setdefault("return_timeseries", True)
            kwargs_no_device.setdefault("normalize_histogram", False)
            kwargs_no_device.setdefault("detrend_degree", 1)
            kwargs_no_device.setdefault("window", "hann")
        if (min_freq_mhz is not None or max_freq_mhz is not None) and sampling is not None:
            from ..metadata import freq_mhz_to_fft_bins

            lo_b, hi_b = freq_mhz_to_fft_bins(
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                fs_hz=sampling["fs"],
                n_frames=sampling.get("N", image_tensor.shape[0]),
            )
            if min_freq_mhz is not None and kwargs_no_device.get("cutoff_frequency_bin", 0) == 0:
                kwargs_no_device["cutoff_frequency_bin"] = lo_b
            if max_freq_mhz is not None and kwargs_no_device.get("max_bin") is None:
                kwargs_no_device["max_bin"] = hi_b
        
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
            
        with progress_ctx as progress:
            if RICH_AVAILABLE:
                kwargs_no_device['rich_progress'] = progress
            cutoff_frequency_bin = kwargs_no_device.pop("cutoff_frequency_bin", 0)
            carrier_index = kwargs_no_device.pop("carrier_index", kwargs_no_device.pop("carrier_channel", 0))
            use_voc_direct = bool(kwargs_no_device.get("vocoder", False)) and (not save_spectra_eff)

            if use_voc_direct:
                # Skip allocating and computing a discarded 4D full-spectrum cube when Phase Vocoder runs directly
                max_b_seed = max(2, int(kwargs_no_device.get("max_bin") or (int(image_tensor.shape[0]) // 2 + 1)))
                fft_features = {
                    "full_amplitude": torch.zeros((max_b_seed, int(image_tensor.shape[1]), 1, 1)),
                    "_attrs": {"n_frames": int(image_tensor.shape[0])},
                }
                full_fft_only = None
                queried_features = query_fft_features(
                    fft_features,
                    cutoff_frequency_bin,
                    carrier_index,
                    sampling=sampling,
                    metadata=acq_meta,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    image=image_tensor,
                    device=device,
                    **kwargs_no_device,
                )
                fft_features = dict(queried_features)
            else:
                fft_features = generate_fft_features(
                    image_tensor,
                    device=device,
                    metadata=acq_meta,
                    sampling=sampling,
                    **kwargs_no_device,
                )
                queried_features = query_fft_features(
                    fft_features,
                    cutoff_frequency_bin,
                    carrier_index,
                    sampling=sampling,
                    metadata=acq_meta,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    **kwargs_no_device,
                )
                full_fft_only = {k: v for k, v in fft_features.items()}
                fft_features.update(queried_features)

            mean_img = image_tensor.mean(dim=0)
            fft_features.setdefault("mean_levels", mean_img)
        
            if RICH_AVAILABLE:
                write_task = progress.add_task("[bold blue]Writing full-field FFT to Zarr...", total=None)
                
            fft_group = store.require_group("fft")
            features_group = fft_group.require_group(parent_key)
            
            if "_attrs" in fft_features:
                features_group.attrs.update(fft_features["_attrs"])
            features_group.attrs["save_full_spectra"] = bool(save_spectra_eff)
            features_group.attrs["carrier_index"] = int(carrier_index)
            features_group.attrs["vocoder"] = bool(kwargs_no_device.get("vocoder", False))
            features_group.attrs["lock_in_smooth_px"] = float(kwargs_no_device.get("lock_in_smooth_px", 0.0) or 0.0)
            if kwargs_no_device.get("phase_mode") is not None:
                features_group.attrs["phase_mode"] = str(kwargs_no_device["phase_mode"])
            if kwargs_no_device.get("phase_offset_deg") is not None:
                features_group.attrs["phase_offset_deg"] = float(kwargs_no_device["phase_offset_deg"])
            if kwargs_no_device.get("spatial_weight") is not None:
                features_group.attrs["spatial_weight"] = str(kwargs_no_device["spatial_weight"])
            if kwargs.get("channel_names") is not None:
                features_group.attrs["channel_names"] = kwargs["channel_names"]
            if min_freq_mhz is not None:
                features_group.attrs["min_freq_mhz"] = float(min_freq_mhz)
            if max_freq_mhz is not None:
                features_group.attrs["max_freq_mhz"] = float(max_freq_mhz)
            if not save_spectra_eff:
                for sk in FULL_SPECTRA_KEYS:
                    if sk in features_group:
                        del features_group[sk]
                
            for feat_name, feat_val in fft_features.items():
                if feat_name in ["_attrs", "raw_timeseries", "timeseries"]:
                    continue
                if (not save_spectra_eff) and (feat_name in FULL_SPECTRA_KEYS):
                    continue
                feat_val_np = feat_val.detach().cpu().numpy() if hasattr(feat_val, 'detach') else np.asarray(feat_val)
                if feat_name == "argmaxes" and feat_val_np.dtype == np.int64:
                    feat_val_np = feat_val_np.astype(np.int32, copy=False)
                chunks = (1, 1, feat_val_np.shape[-2], feat_val_np.shape[-1]) if feat_val_np.ndim >= 3 else True
                if feat_val_np.ndim == 3:
                    # Some queried features are (C, X, Y)
                    feat_val_np = np.expand_dims(feat_val_np, axis=0) # Make it (1, C, X, Y)
                    chunks = (1, feat_val_np.shape[1], feat_val_np.shape[-2], feat_val_np.shape[-1])
                    
                if feat_name in features_group:
                    del features_group[feat_name]
                create_zarr_array(
                    features_group,
                    name=feat_name,
                    data=feat_val_np,
                    chunks=chunks,
                    compressor="default",
                    overwrite=True,
                )
                
            if RICH_AVAILABLE:
                progress.update(write_task, total=1, completed=1, description="[bold green]Wrote full-field FFT to Zarr")

        # Persist top-level carrier `freq_mhz` and `z_score` maps when vocoder=True so downstream
        # `segment_domains` / `viz` stages reuse them directly without redundant vocoder runs.
        if bool(kwargs_no_device.get("vocoder", False)) and "frequencies_mhz" in queried_features and "queried_z_score" in queried_features:
            f_car_np = queried_features["frequencies_mhz"][int(carrier_index)].detach().cpu().numpy()
            z_car_np = queried_features["queried_z_score"][int(carrier_index)].detach().cpu().numpy()
            for top_k, top_arr in (("freq_mhz", f_car_np), ("z_score", z_car_np)):
                if top_k in store:
                    del store[top_k]
                create_zarr_array(store, name=top_k, data=np.asarray(top_arr, dtype=np.float32), chunks=True, compressor="default", overwrite=True)
            if "queried_amplitude" in queried_features:
                a_car_np = queried_features["queried_amplitude"][int(carrier_index)].detach().cpu().numpy()
                if "amp_phys" in store:
                    del store["amp_phys"]
                create_zarr_array(store, name="amp_phys", data=np.asarray(a_car_np, dtype=np.float32), chunks=True, compressor="default", overwrite=True)
            store.attrs["carrier_channel"] = int(carrier_index)

        # Export native single-cell FFT / Carrier-Weighted Spatial Lock-In summary table when masks exist
        if "masks" in store and bool(kwargs.get("save_cell_table", True)):
            try:
                extract_fft_cell_table_from_store(
                    store,
                    zarr_path,
                    output=kwargs.get("output"),
                    acq_meta=acq_meta,
                    channel_names=kwargs.get("channel_names"),
                    carrier_index=int(carrier_index),
                    phase_mode=kwargs_no_device.get("phase_mode"),
                    phase_offset_deg=kwargs_no_device.get("phase_offset_deg"),
                    spatial_weight=kwargs_no_device.get("spatial_weight"),
                    mean_img=mean_img,
                    queried_features=queried_features,
                    full_fft_only=full_fft_only,
                    image_tensor=image_tensor,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    device=device,
                    save_cell_traces=bool(kwargs.get("save_cell_traces", True)),
                )
            except Exception as e:
                logger.warning(f"Failed to export full-field FFT cell table for {zarr_path}: {e}")
            
        if kwargs.get("crop_zarrs", False):
            if "masks" in store:
                masks = store["masks"][:]
                from ..spatial.crop import crop_zarr_from_masks
                
                features_for_crop = {
                    k: v
                    for k, v in fft_features.items()
                    if k not in ["raw_timeseries", "timeseries", "_attrs"]
                    and (save_spectra_eff or k not in FULL_SPECTRA_KEYS)
                }
                if "_attrs" in fft_features:
                    features_for_crop["_attrs"] = fft_features["_attrs"]
                    
                crop_dict = {
                    "fft": {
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
                    masks_tensor = torch.from_numpy(masks) if not isinstance(masks, torch.Tensor) else masks
                    if hasattr(masks_tensor, 'dim'):
                        while masks_tensor.dim() > 2:
                            masks_tensor = masks_tensor.max(dim=0).values if hasattr(masks_tensor.max(dim=0), 'values') else masks_tensor.max(dim=0)[0] if isinstance(masks_tensor.max(dim=0), tuple) else masks_tensor.max(dim=0)
                    elif hasattr(masks_tensor, 'ndim'):
                        while masks_tensor.ndim > 2:
                            masks_tensor = masks_tensor.max(axis=0)
                    
                    from ..utils import scatter_mean_std
                    flat_masks = masks_tensor.flatten().long().to(device)
                    num_cells = int(flat_masks.max().item()) + 1
                    
                    fast_cell_summary = {}
                    for feat_name, feat_tensor in fft_features.items():
                        if feat_name in ["_attrs", "raw_timeseries", "timeseries"]: continue
                        flat_feat = feat_tensor.reshape(*feat_tensor.shape[:-2], -1).to(device)
                        
                        means, stds = scatter_mean_std(flat_feat, flat_masks, dim=-1, dim_size=num_cells, unbiased=True)
                        
                        means_np = means.detach().cpu().numpy()
                        stds_np = stds.detach().cpu().numpy()
                        
                        if means_np.ndim == 3:
                            # Shape: (F, C, num_cells) -> Average over F
                            temp_mean = means_np.mean(axis=0)
                            temp_std = stds_np.mean(axis=0)
                        elif means_np.ndim == 2:
                            # Shape: (C, num_cells)
                            temp_mean = means_np
                            temp_std = stds_np
                        else:
                            continue
                            
                        num_channels = temp_mean.shape[0]
                        
                        for c_idx in range(1, num_cells):
                            for ch in range(num_channels):
                                key = f"{feat_name}_ch{ch}"
                                fast_cell_summary.setdefault(c_idx, {})[f"{key}_mean"] = float(temp_mean[ch, c_idx])
                                fast_cell_summary[c_idx][f"{key}_std"] = float(temp_std[ch, c_idx])
                                
                    cells_group = store.require_group("cells")
                    from ..io import _sanitize_metadata
                    for cell_key in cells_group.keys():
                        cell_group = cells_group[cell_key]
                        label_id = cell_group.attrs.get("label_id", None)
                        if label_id is not None and label_id in fast_cell_summary:
                            cell_group.attrs.update({
                                f"extracted_fft_{k}": v for k, v in _sanitize_metadata(fast_cell_summary[label_id]).items()
                            })
                except Exception as e:
                    logger.warning(f"Failed to attach fast cell stats for FFT: {e}")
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
    else:
        progress = None
        
    all_dfs = []
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    with progress or tqdm(total=len(cell_ids), desc="Processing FFT") as pbar:
        if progress:
            task = progress.add_task("[cyan]Processing FFT features...", total=len(cell_ids))
            sub_task = progress.add_task("[magenta]Computing FFT...", total=100)
            kwargs['rich_sub_task'] = sub_task
        else:
            task = None
        
        t0 = time.time()
        for cell_id in cell_ids:
            cell_group = cells_group[cell_id]
            if progress:
                progress.update(task, description=f"[cyan]Processing {cell_id}...")
            
            try:
                processed, dfs = process_cell(
                    cell_group, 
                    force_recompute=force, 
                    rich_progress=progress,
                    rich_cell_name=cell_id,
                    image_name=os.path.basename(zarr_path),
                    **kwargs
                )
                if processed:
                    processed_count += 1
                else:
                    skipped_count += 1
                    
                if dfs:
                    all_dfs.extend(dfs)
                    
            except Exception as e:
                logger.error(f"Error processing {cell_id}: {e}")
                if progress:
                    progress.console.print(f"[red][ ERROR ][/red] {cell_id}: {e}")
                error_count += 1
                
            if progress:
                progress.advance(task)
            else:
                pbar.update(1)
                
        t1 = time.time()

    if all_dfs:
        from ..io import should_persist_sidecars, write_dataframe_to_zarr_group

        df = pd.DataFrame(all_dfs)
        write_dataframe_to_zarr_group(store, "fft_features", df)
        if should_persist_sidecars(store):
            df_path = zarr_path.replace('.zarr', '_fft_features.parquet')
            saved_p = save_dataframe_safely(df, df_path)
            if progress:
                progress.console.print(f"[green]Saved summary to {saved_p}[/green]")

    if RICH_AVAILABLE:
        table = Table(title="FFT Processing Summary", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Total Cells", str(len(cell_ids)))
        table.add_row("Processed", str(processed_count))
        table.add_row("Skipped", str(skipped_count))
        table.add_row("Errors", str(error_count))
        table.add_row("Time Taken", f"{t1-t0:.1f}s")
        
        console.print(table)
