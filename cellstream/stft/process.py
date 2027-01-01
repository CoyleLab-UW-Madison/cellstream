"""
cellstream.stft.process

High-level Short-Time Fourier Transform (STFT) processing pipelines for
tracking slow oscillation frequency drift and amplitude trajectories across
single cells in long live-cell recordings.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from ..io import load_image, load_masks, save_dataframe_safely
from ..utils import downsample, normalize_dims
from .utils import extract_stft_cellstreams, generate_stft_image_cellstreams


def process_stft_image_cellstreams(
    image: Any,
    masks: Any = None,
    min_bin: int = 0,
    max_bin: int = 100,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    blocks: int | str = 10,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    downsample_by: float | None = None,
    normalize_histogram: bool = True,
    mean_center: bool = True,
    carrier_channel: int | None = None,
    channel_names: Sequence[str] | str | None = None,
    channel_outputs: Mapping[int, Sequence[str]] | None = None,
    sampling: Mapping[str, Any] | None = None,
    image_filename: str | None = None,
    masks_filename: str | None = None,
    *,
    device: str | Any | None = None,
    include_background: bool = False,
    **torch_stft_kwargs: Any,
) -> pd.DataFrame | tuple[Any, ...]:
    """
    Full STFT-based single-cell trajectory pipeline for a `(T, C, Y, X)` movie
    (or `{epoch: image}` dictionary) and optional 2D `(Y, X)` or 3D `(T, Y, X)`
    cell segmentation masks.

    When `masks` is `None`, automatically segments oscillating cells via spatial
    FM barcodes (`cellstream.segment_fm_barcodes`) before aggregating per-cell
    sliding-window STFT trajectories (`mean` and `std` over `frame` and `time_s` in `s`).

    Returns
    -------
    pandas.DataFrame or tuple
        Tidy long-form `DataFrame` with columns `cell_id`, `frame`, optional `time_s`,
        `channel`, `feature`, `filter_bank`, `mean`, and `std` (or a tuple appending
        `crop_root` and/or `masks` when requested).
    """
    # Multi-epoch dispatch: analyze each epoch independently without filter bleeding across epoch boundaries
    if isinstance(image, dict):
        if len(image) == 0:
            return pd.DataFrame()
        from ..fft.process import _resolve_epoch_masks

        ep_items = list(image.items())
        z_pol = torch_stft_kwargs.get("z_policy", "max")
        ep_masks = _resolve_epoch_masks(masks, ep_items, z_policy=z_pol)
        ret_masks_outer = bool(torch_stft_kwargs.pop("return_masks", False))
        df_out_path = torch_stft_kwargs.pop("dataframe_output_path", None)
        shared_auto_mask = None
        dfs = []
        frame_offset = 0
        time_offset_s = 0.0
        eff_dt_global = None
        for ep_name, ep_img in ep_items:
            ep_m = ep_masks[ep_name]
            if ep_m is None and shared_auto_mask is not None:
                ep_m = shared_auto_mask
            ep_kw = dict(torch_stft_kwargs)
            ep_kw["return_masks"] = (ep_m is None) or ret_masks_outer
            ep_kw["crop_zarrs"] = False
            ep_kw["dataframe_output_path"] = None
            res = process_stft_image_cellstreams(
                ep_img,
                masks=ep_m,
                min_bin=min_bin,
                max_bin=max_bin,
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
        if eff_dt_global is not None:
            df_all.attrs["dt_s"] = eff_dt_global
        if df_out_path is not None:
            ext = os.path.splitext(df_out_path)[1].lower()
            target_path = df_out_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{df_out_path}.csv"
            save_dataframe_safely(df_all, target_path)
        if ret_masks_outer:
            return df_all, (shared_auto_mask if shared_auto_mask is not None else ep_masks[ep_items[0][0]])
        return df_all

    save_full_field = torch_stft_kwargs.pop("save_full_field", False)
    save_raw_timeseries = torch_stft_kwargs.pop("save_raw_timeseries", False)
    save_processed_timeseries = torch_stft_kwargs.pop("save_processed_timeseries", False)
    crop_zarrs = torch_stft_kwargs.pop("crop_zarrs", False)
    crop_output_path = torch_stft_kwargs.pop("crop_output_path", None)
    crop_kwargs = torch_stft_kwargs.pop("crop_kwargs", None)
    rich_progress = torch_stft_kwargs.pop("rich_progress", None)
    min_area = torch_stft_kwargs.pop("min_area", None)
    dataframe_output_path = torch_stft_kwargs.pop("dataframe_output_path", None)
    z_policy = torch_stft_kwargs.pop("z_policy", "max")
    metadata_arg = torch_stft_kwargs.pop("metadata", None)
    acquisition_metadata = torch_stft_kwargs.pop("acquisition_metadata", None)
    dt_s_arg = torch_stft_kwargs.pop("dt_s", None)
    min_freq_mhz = torch_stft_kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = torch_stft_kwargs.pop("max_freq_mhz", None)
    auto_segment = torch_stft_kwargs.pop("auto_segment", None)
    save_masks_path = torch_stft_kwargs.pop("save_masks_path", None)
    return_masks = bool(torch_stft_kwargs.pop("return_masks", False))
    torch_stft_kwargs.pop("output", None)
    from ..compartments import pop_auto_segment_kwargs, resolve_or_auto_segment_masks
    from ..tensor import extract_metadata, sampling_from_metadata

    auto_seg_kw = pop_auto_segment_kwargs(torch_stft_kwargs)

    explicit_meta = metadata_arg if metadata_arg is not None else acquisition_metadata
    image = normalize_dims(image, 1, z_policy=z_policy)

    if downsample_by is not None:
        image = downsample(image, downsample_by)
        if masks is not None:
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
        resolved_ch_names: Sequence[str] | None = (
            list(resolved_meta.channel_names)
            if (resolved_meta is not None and len(resolved_meta.channel_names) == C_in)
            else None
        )
    else:
        resolved_ch_names = list(channel_names) if channel_names is not None else None

    sampling = sampling_from_metadata(resolved_meta, T, dt_s=dt_s_arg, sampling=sampling)

    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(int(C_in))}

    # Convert physical frequency band limits (mHz) into discrete STFT bin indices for window length n_fft
    if (min_freq_mhz is not None or max_freq_mhz is not None) and sampling is not None:
        from ..metadata import freq_mhz_to_fft_bins

        n_fft_eff = int(torch_stft_kwargs.get("n_fft", 256))
        lo_b, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=n_fft_eff,
        )
        if min_freq_mhz is not None and min_bin == 0:
            min_bin = lo_b
        if max_freq_mhz is not None and hi_b is not None:
            max_bin = hi_b

    # Auto-segment oscillating domains from carrier FM barcodes when external cell masks are omitted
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
        from ..utils import filter_masks_by_area

        masks = filter_masks_by_area(masks, min_area)

    if save_processed_timeseries:
        torch_stft_kwargs["return_timeseries"] = True

    from ..cwt.process import (
        _augment_outputs_for_spatial_lock_in,
        _cleanup_temp_cwt_features,
        _extract_cwt_feature_trajectories_for_channel,
        _resolve_carrier_amp_tensor,
    )

    # Temporarily ensure signed Cartesian (lock_in_x, lock_in_y) and carrier amplitude maps are computed
    # whenever spatial lock-in is requested, so averaging happens coherently over complex phasors per cell
    phase_mode_val = torch_stft_kwargs.get("phase_mode", "dual_phase")
    spatial_weight_val = torch_stft_kwargs.get("spatial_weight", "carrier")
    lock_in_smooth_val = int(torch_stft_kwargs.get("lock_in_smooth_frames", 3))
    exec_co, temp_added = _augment_outputs_for_spatial_lock_in(
        channel_outputs, carrier_channel, spatial_weight=spatial_weight_val
    )

    stft_features = generate_stft_image_cellstreams(
        image,
        min_bin=min_bin,
        max_bin=max_bin,
        num_filter_banks=num_filter_banks,
        normalize_amplitudes=normalize_amplitudes,
        blocks=blocks,
        use_gpu=use_gpu,
        bank_method=bank_method,
        normalize_histogram=normalize_histogram,
        mean_center=mean_center,
        carrier_channel=carrier_channel,
        channel_names=resolved_ch_names,
        channel_outputs=exec_co,
        sampling=sampling,
        metadata=resolved_meta,
        device=device,
        **torch_stft_kwargs,
    )
    if acquisition_metadata is not None and isinstance(stft_features.get("_attrs"), dict):
        stft_features["_attrs"]["acquisition"] = acquisition_metadata

    carrier_amp_tensor = _resolve_carrier_amp_tensor(stft_features, carrier_channel, resolved_ch_names)

    # Align 3D tracked masks `(T, Y, X)` to STFT window center frames (`k * hop_length`) when `hop_length > 1`
    stft_attrs = stft_features.get("_attrs") or {}
    t_out_stft = int(stft_attrs.get("output_T") or 0)
    hop_eff = max(1, int(stft_attrs.get("hop_length") or torch_stft_kwargs.get("hop_length", 1)))
    masks_for_extract = masks
    if t_out_stft > 0 and hasattr(masks, "ndim") and int(masks.ndim) == 3 and int(masks.shape[0]) != t_out_stft:
        center_idx = np.clip(np.arange(t_out_stft, dtype=np.int64) * hop_eff, 0, int(masks.shape[0]) - 1)
        masks_for_extract = masks[center_idx]

    # Determine active mask IDs across all frames (2D or 3D tracked masks) so background (0) and
    # absent gap IDs in non-contiguous masks are excluded by default.
    m_all_np = (
        masks_for_extract.detach().cpu().numpy()
        if hasattr(masks_for_extract, "detach")
        else np.asarray(masks_for_extract)
    )
    present_ids = np.unique(m_all_np.astype(np.int64, copy=False))
    active_fg_ids = present_ids[present_ids > 0]
    active_ids_stft = (
        np.unique(np.concatenate([np.array([0], dtype=np.int64), active_fg_ids]))
        if include_background
        else active_fg_ids
    )

    # Aggregate pixelwise STFT feature movies into tidy single-cell trajectories
    dfs = []

    for ch_key, features_dict in stft_features.items():
        if ch_key == "_attrs" or not isinstance(features_dict, dict):
            continue
        ch_idx_lookup = (
            resolved_ch_names.index(ch_key)
            if (resolved_ch_names is not None and ch_key in resolved_ch_names)
            else ch_key
        )
        skip_set = temp_added.get(ch_idx_lookup, set())
        extracted_ch = _extract_cwt_feature_trajectories_for_channel(
            features_dict,
            masks_for_extract,
            carrier_amp=carrier_amp_tensor,
            skip_keys=skip_set,
            phase_mode=phase_mode_val,
            phase_offset_deg=float(torch_stft_kwargs.get("phase_offset_deg", 0.0)),
            spatial_weight=spatial_weight_val,
            lock_in_smooth_frames=lock_in_smooth_val,
        )
        for feat_key, (means, stds) in extracted_ch.items():
            means_np = means.detach().cpu().numpy()
            stds_np = stds.detach().cpu().numpy()

            num_cells, num_banks, T_len = means_np.shape
            sel_cids = active_ids_stft[active_ids_stft < num_cells]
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

            df_cols: dict[str, Any] = {
                "cell_id": cell_ids.ravel(),
                "frame": frames.ravel(),
            }
            eff_dt_stft = (stft_features.get("_attrs") or {}).get("effective_dt_s") or (stft_features.get("_attrs") or {}).get("dt_s")
            if eff_dt_stft is not None and float(eff_dt_stft) > 0:
                df_cols["time_s"] = frames.ravel().astype(np.float64) * float(eff_dt_stft)
            df_cols.update({
                "channel": ch_key,
                "feature": feat_key,
                "filter_bank": bank_indices.ravel(),
                "mean": means_sel.ravel(),
                "std": stds_sel.ravel(),
            })
            df_part = pd.DataFrame(df_cols)
            if image_filename is not None:
                df_part["image_filename"] = image_filename
            if masks_filename is not None:
                df_part["mask_filename"] = masks_filename

            dfs.append(df_part)

    _cleanup_temp_cwt_features(stft_features, temp_added, resolved_ch_names)

    if not dfs:
        df = pd.DataFrame()
    else:
        df = pd.concat(dfs, ignore_index=True)
    if acquisition_metadata is not None:
        df.attrs["acquisition"] = acquisition_metadata
    eff_dt_attr = (stft_features.get("_attrs") or {}).get("effective_dt_s") or (stft_features.get("_attrs") or {}).get("dt_s")
    if eff_dt_attr is not None:
        df.attrs["dt_s"] = float(eff_dt_attr)

    # Optionally write full-field and/or per-cell cropped STFT Zarr archives
    crop_root = None
    if crop_zarrs or save_full_field or save_raw_timeseries or save_processed_timeseries:
        from ..io import write_unified_zarr

        if crop_output_path is None:
            base = os.path.splitext(image_filename)[0] if image_filename else "image"
            crop_output_path = f"{base}_stft_crops.zarr"

        ckw = dict(crop_kwargs or {})
        if rich_progress is not None:
            ckw["rich_progress"] = rich_progress

        masks_2d = masks
        if hasattr(masks_2d, "dim"):
            while masks_2d.dim() > 2:
                masks_2d = masks_2d.max(dim=0).values if hasattr(masks_2d.max(dim=0), "values") else masks_2d.max(dim=0)[0] if isinstance(masks_2d.max(dim=0), tuple) else masks_2d.max(dim=0)
        elif hasattr(masks_2d, "ndim"):
            while masks_2d.ndim > 2:
                masks_2d = masks_2d.max(axis=0)

        parent_key = "timeseries" if "timeseries" in stft_features else "raw_timeseries"
        features_dict: dict[str, Any] = {
            "stft": {
                parent_key: {},
                "_attrs": stft_features.get("_attrs", {}),
            }
        }

        for k, v in stft_features.items():
            if k in ["raw_timeseries", "timeseries", "_attrs"]:
                continue
            features_dict["stft"][parent_key][f"channel_{k}"] = v

        processed_data = stft_features.get("timeseries", None)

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

    if dataframe_output_path is not None:
        ext = os.path.splitext(dataframe_output_path)[1].lower()
        target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
        if ext not in [".parquet", ".csv", ".txt", ".tsv"]:
            logger.warning(f"Unsupported extension {ext} for dataframe_output_path. Defaulting to CSV.")
        save_dataframe_safely(df, target_path)

    out: list[Any] = [df]
    if crop_zarrs:
        out.append(crop_root)
    if return_masks:
        out.append(masks)
    return out[0] if len(out) == 1 else tuple(out)


def process_folder_stft_cellstreams(
    images_directory: str | os.PathLike[str],
    masks_directory: str | os.PathLike[str] | None = None,
    dataframe_output_path: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Batch-process all microscopy movies (and optional `<stem>_masks.tif` files) in
    a folder or single file via STFT feature extraction, returning a combined tidy
    long-form `pandas.DataFrame` of single-cell oscillation trajectories.

    When `masks_directory` is `None`, oscillating-cell masks are auto-generated via
    FM-barcode segmentation (`cellstream.segment_fm_barcodes`).
    """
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
        images = [os.path.basename(str(images_directory))]
    else:
        base_dir = str(images_directory)
        images = sorted(os.listdir(images_directory))
    data = []
    progress_cb = kwargs.get("progress_callback")
    show_progress = kwargs.get("show_progress", True)

    import contextlib

    if progress_cb is None and show_progress and RICH_AVAILABLE:
        progress_ctx: Any = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
    else:
        progress_ctx = contextlib.nullcontext()

    with progress_ctx as progress:
        if progress_cb is not None:
            iterator: Any = images
        elif show_progress:
            if RICH_AVAILABLE:
                task = progress.add_task("[bold green]Processing STFT folders...", total=len(images))
                iterator = images
                kwargs["rich_progress"] = progress
            else:
                from tqdm.auto import tqdm

                iterator = tqdm(images, desc="Processing STFT folders")
        else:
            iterator = images

        for image_filename in iterator:
            if progress_cb is not None:
                progress_cb()
            if RICH_AVAILABLE and progress_cb is None and show_progress:
                progress.update(task, description=f"[bold green]Processing STFT: {image_filename}")
            name, ext = os.path.splitext(image_filename)
            ext = ext.lower().lstrip(".")

            if ext in ["nd2", "tif", "tiff"]:
                image_path = os.path.join(base_dir, image_filename)
                mask_path = None
                masks_filename = None

                # Pair each movie with `<stem>_masks.tif(f)` when an external masks directory is given
                if masks_directory is not None:
                    if os.path.isfile(masks_directory):
                        mask_path = str(masks_directory)
                        masks_filename = os.path.basename(str(masks_directory))
                    else:
                        masks_filename = f"{name}_masks.tif"
                        cand = os.path.join(str(masks_directory), masks_filename)
                        if os.path.exists(cand):
                            mask_path = cand
                        else:
                            masks_filename_alt = f"{name}_masks.tiff"
                            cand_alt = os.path.join(str(masks_directory), masks_filename_alt)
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
                stft_kw = dict(kwargs)
                stft_kw["downsample_by"] = None
                stft_kw["acquisition_metadata"] = acq_meta
                if masks is None and save_auto_masks and save_auto_masks_dir and "save_masks_path" not in stft_kw:
                    stft_kw["save_masks_path"] = os.path.join(save_auto_masks_dir, f"{name}_fm_masks.tif")

                try:
                    pos_data_for_image = process_stft_image_cellstreams(
                        image,
                        masks,
                        image_filename=image_filename,
                        masks_filename=masks_filename,
                        **stft_kw,
                    )
                    df_part = pos_data_for_image[0] if isinstance(pos_data_for_image, tuple) else pos_data_for_image
                    if not df_part.empty:
                        data.append(df_part)
                except Exception as e:
                    logger.error(f"Error processing {image_filename}: {e}")

                if RICH_AVAILABLE and progress_cb is None and show_progress:
                    progress.advance(task)

    if not data:
        return pd.DataFrame()

    df = pd.concat(data, ignore_index=True)
    if dataframe_output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(str(dataframe_output_path))), exist_ok=True)
        save_dataframe_safely(df, str(dataframe_output_path))

    return df
