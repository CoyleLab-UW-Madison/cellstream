"""
cellstream.stft.process

High-level Short-Time Fourier Transform (STFT) processing pipelines for
tracking slow frequency drift and oscillatory amplitude across long recordings.
"""

import logging
logger = logging.getLogger(__name__)
import os
try:
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.console import Console
    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
import pandas as pd
import numpy as np

from ..io import load_image, load_masks, save_dataframe_safely
from ..utils import downsample, normalize_dims
from .utils import generate_stft_image_cellstreams, extract_stft_cellstreams

def process_stft_image_cellstreams(
    image,
    masks,
    min_bin=0,
    max_bin=100,
    num_filter_banks=1,
    normalize_amplitudes=False,
    blocks=10,
    use_gpu=False,
    bank_method="max_pool",
    downsample_by=None,
    normalize_histogram=True,
    mean_center=True,
    carrier_channel=None,
    channel_names=None,
    channel_outputs=None,
    sampling=None,
    image_filename=None,
    masks_filename=None,
    **torch_stft_kwargs,
):
    """
    Full STFT-based processing pipeline for a single image stack and mask set.
    Generates a tidy pandas DataFrame containing extracted single-cell trajectories.
    """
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
    acquisition_metadata = torch_stft_kwargs.pop("acquisition_metadata", None)
    min_freq_mhz = torch_stft_kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = torch_stft_kwargs.pop("max_freq_mhz", None)

    image = normalize_dims(image, 1, z_policy=z_policy)
    
    if min_area is not None:
        from ..utils import filter_masks_by_area
        masks = filter_masks_by_area(masks, min_area)

    if downsample_by is not None:
        image = downsample(image, downsample_by)
        masks = downsample(masks, downsample_by, is_mask=True)

    T = image.shape[0]
    if sampling is None and isinstance(acquisition_metadata, dict) and acquisition_metadata.get("fs_hz"):
        sampling = {"fs": float(acquisition_metadata["fs_hz"]), "N": T}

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

    if save_processed_timeseries:
        torch_stft_kwargs["return_timeseries"] = True

    from ..cwt.process import (
        _augment_outputs_for_spatial_lock_in,
        _cleanup_temp_cwt_features,
        _extract_cwt_feature_trajectories_for_channel,
        _resolve_carrier_amp_tensor,
    )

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
        channel_names=channel_names,
        channel_outputs=exec_co,
        sampling=sampling,
        **torch_stft_kwargs,
    )
    if acquisition_metadata is not None and isinstance(stft_features.get("_attrs"), dict):
        stft_features["_attrs"]["acquisition"] = acquisition_metadata

    carrier_amp_tensor = _resolve_carrier_amp_tensor(stft_features, carrier_channel, channel_names)

    # Compile results into a tidy/long-form dataframe using vectorized ops
    dfs = []

    for ch_key, features_dict in stft_features.items():
        if ch_key == "_attrs" or not isinstance(features_dict, dict):
            continue
        ch_idx_lookup = (
            channel_names.index(ch_key)
            if (channel_names is not None and ch_key in channel_names)
            else ch_key
        )
        skip_set = temp_added.get(ch_idx_lookup, set())
        extracted_ch = _extract_cwt_feature_trajectories_for_channel(
            features_dict,
            masks,
            carrier_amp=carrier_amp_tensor,
            skip_keys=skip_set,
            phase_mode=phase_mode_val,
            spatial_weight=spatial_weight_val,
            lock_in_smooth_frames=lock_in_smooth_val,
        )
        for feat_key, (means, stds) in extracted_ch.items():
            means_np = means.detach().cpu().numpy()
            stds_np = stds.detach().cpu().numpy()

            num_cells, num_banks, T_len = means_np.shape

            # Grid of coordinates
            cell_ids, bank_indices, frames = np.meshgrid(
                np.arange(num_cells),
                np.arange(num_banks),
                np.arange(T_len),
                indexing='ij'
            )

            df_part = pd.DataFrame({
                "cell_id": cell_ids.ravel(),
                "frame": frames.ravel(),
                "channel": ch_key,
                "feature": feat_key,
                "filter_bank": bank_indices.ravel(),
                "mean": means_np.ravel(),
                "std": stds_np.ravel(),
            })
            if image_filename is not None:
                df_part["image_filename"] = image_filename
            if masks_filename is not None:
                df_part["mask_filename"] = masks_filename

            dfs.append(df_part)

    _cleanup_temp_cwt_features(stft_features, temp_added, channel_names)
            
    if not dfs:
        df = pd.DataFrame()
    else:
        df = pd.concat(dfs, ignore_index=True)
        
    # --- Optional Saving / Cropping ---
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
        if hasattr(masks_2d, 'dim'):
            while masks_2d.dim() > 2:
                masks_2d = masks_2d.max(dim=0).values if hasattr(masks_2d.max(dim=0), 'values') else masks_2d.max(dim=0)[0] if isinstance(masks_2d.max(dim=0), tuple) else masks_2d.max(dim=0)
        elif hasattr(masks_2d, 'ndim'):
            while masks_2d.ndim > 2:
                masks_2d = masks_2d.max(axis=0)

        # Restructure features
        parent_key = "timeseries" if "timeseries" in stft_features else "raw_timeseries"
        features_dict = {
            "stft": {
                parent_key: {},
                "_attrs": stft_features.get("_attrs", {})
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
        
    # --- Save DataFrame ---
    if dataframe_output_path is not None:
        ext = os.path.splitext(dataframe_output_path)[1].lower()
        target_path = dataframe_output_path if ext in [".parquet", ".csv", ".txt", ".tsv"] else f"{dataframe_output_path}.csv"
        if ext not in [".parquet", ".csv", ".txt", ".tsv"]:
            logger.warning(f"Unsupported extension {ext} for dataframe_output_path. Defaulting to CSV.")
        save_dataframe_safely(df, target_path)
            
    if crop_zarrs:
        return (df, crop_root)
    return df

def process_folder_stft_cellstreams(images_directory, masks_directory, dataframe_output_path=None, **kwargs):
    """
    Batch process all images and masks in a folder using STFT feature extraction.
    """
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
                masks_filename = f"{name}_masks.tif"
                image_path = os.path.join(images_directory, image_filename)
                mask_path = os.path.join(masks_directory, masks_filename)
                
                # Check if mask exists, fallback to standard check
                if not os.path.exists(mask_path):
                    # Try .tiff or other extension variants
                    masks_filename_alt = f"{name}_masks.tiff"
                    mask_path_alt = os.path.join(masks_directory, masks_filename_alt)
                    if os.path.exists(mask_path_alt):
                        mask_path = mask_path_alt
                        masks_filename = masks_filename_alt
                        
                if not os.path.exists(mask_path):
                    logger.warning(f" Mask file not found: {mask_path}. Skipping.")
                    continue
                    
                z_policy = kwargs.get("z_policy", "max")
                ds_by = kwargs.get("downsample_by", None)
                image, acq_meta = load_image(
                    image_path,
                    downsample_by=ds_by,
                    z_policy=z_policy,
                    return_metadata=True,
                )
                masks = load_masks(mask_path, downsample_by=ds_by, z_policy=z_policy)
                stft_kw = dict(kwargs)
                stft_kw["downsample_by"] = None
                stft_kw["acquisition_metadata"] = acq_meta
                
                try:
                    pos_data_for_image = process_stft_image_cellstreams(
                        image,
                        masks,
                        image_filename=image_filename,
                        masks_filename=masks_filename,
                        **stft_kw,
                    )
                    if not pos_data_for_image.empty:
                        data.append(pos_data_for_image)
                except Exception as e:
                    logger.error(f"Error processing {image_filename}: {e}")
                    
                if RICH_AVAILABLE and progress_cb is None and show_progress:
                    progress.advance(task)
                
    if not data:
        return pd.DataFrame()
        
    df = pd.concat(data, ignore_index=True)
    if dataframe_output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(dataframe_output_path)), exist_ok=True)
        save_dataframe_safely(df, dataframe_output_path)

    return df
