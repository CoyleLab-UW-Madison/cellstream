"""
cellstream.preprocess.process

Image preprocessing routines for standardizing raw `(T, C, Y, X)` microscopy
stacks before spectral or phase-field analysis.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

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

from ..io import TorchZarrStore, create_zarr_array, load_image, load_masks, write_unified_zarr
from ..registration import register_and_transform_image_timeseries
from ..utils import downsample, normalize_dims, normalize_histogram

logger = logging.getLogger(__name__)


def preprocess_image(
    image: Any,
    downsample_by: float | None = None,
    norm_histogram: bool = False,
    register: bool = False,
    reg_channel: int = 0,
    mean_center: bool = False,
    z_policy: str = "max",
) -> torch.Tensor:
    """
    Standardize a raw microscopy stack into canonical 4D `(T, C, Y, X)` layout
    (projecting 5D Z-stacks via `z_policy`), optionally applying spatial area
    downsampling, per-frame intensity standardization (photobleaching/illumination
    normalization), stage-drift registration on `reg_channel`, and per-pixel
    temporal mean subtraction.

    Returns
    -------
    torch.Tensor
        Preprocessed `(T, C, Y, X)` tensor (preserving attached `AcquisitionMetadata`).
    """
    image = normalize_dims(image, 1, z_policy=z_policy)

    if downsample_by is not None:
        image = downsample(image, downsample_by)

    # Standardize each frame to zero mean and unit variance to compensate for global bleaching
    if norm_histogram:
        image = normalize_histogram(image)

    # Align lateral stage drift across frames using the reference channel
    if register:
        image = register_and_transform_image_timeseries(image, reg_channel=reg_channel)

    # Subtract each pixel's time-averaged baseline so oscillations fluctuate around zero
    if mean_center:
        image = image - image.mean(dim=0, keepdim=True)

    return image


def process_folder_preprocess(
    images_directory: str | os.PathLike[str],
    masks_directory: str | os.PathLike[str],
    downsample_by: float | None = None,
    normalize_histogram_flag: bool = False,
    register: bool = False,
    reg_channel: int = 0,
    mean_center: bool = False,
    crop_zarrs: bool = False,
    crop_output_dir: str | os.PathLike[str] | None = None,
    output: str | os.PathLike[str] | None = None,
    crop_output_path: str | os.PathLike[str] | None = None,
    z_policy: str = "max",
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Batch-preprocess all matching microscopy movies (`.nd2`, `.tif`, `.tiff`) and
    `<stem>_masks.tif` segmentation files in a directory, writing unified `.zarr`
    stores (with both `raw_timeseries` and `processed` arrays, plus optional per-cell
    crops) and returning a manifest `pandas.DataFrame`.
    """
    if "normalize_histogram" in kwargs:
        normalize_histogram_flag = kwargs.pop("normalize_histogram")

    images = sorted(os.listdir(images_directory))
    data = []

    target_dir = crop_output_dir or output or images_directory

    valid_images = []
    for image_filename in images:
        _, ext = os.path.splitext(image_filename)
        if ext.lower().lstrip(".") in ["nd2", "tif", "tiff"]:
            valid_images.append(image_filename)

    if RICH_AVAILABLE:
        console.print(f"Found {len(valid_images)} images to preprocess.")

    for idx, image_filename in enumerate(valid_images):
        name, _ = os.path.splitext(image_filename)

        masks_filename = f"{name}_masks.tif"
        image_path = os.path.join(images_directory, image_filename)
        mask_path = os.path.join(masks_directory, masks_filename)

        if not os.path.exists(mask_path):
            masks_filename_alt = f"{name}_masks.tiff"
            mask_path_alt = os.path.join(masks_directory, masks_filename_alt)
            if os.path.exists(mask_path_alt):
                mask_path = mask_path_alt
                masks_filename = masks_filename_alt

        if not os.path.exists(mask_path):
            logger.warning(f" Mask file not found: {mask_path}. Skipping.")
            continue

        if RICH_AVAILABLE:
            console.print(f"[bold cyan]Processing {idx + 1}/{len(valid_images)}:[/bold cyan] {image_filename}")
            status = console.status("[blue]Loading...")
            status.start()
        else:
            status = None

        try:
            raw_image, acq_meta = load_image(
                image_path,
                downsample_by=downsample_by,
                z_policy=z_policy,
                return_metadata=True,
            )
            masks = load_masks(mask_path, downsample_by=downsample_by, z_policy=z_policy)

            preprocessed_image = normalize_dims(raw_image, 1, z_policy=z_policy)

            # Retain a copy of the unnormalized (already downsampled/Z-projected) movie for raw_timeseries
            raw_image = preprocessed_image.clone()

            if normalize_histogram_flag:
                if status:
                    status.update("[blue]Normalizing histogram...")
                preprocessed_image = normalize_histogram(preprocessed_image)

            if register:
                if status:
                    status.update("[blue]Registering...")
                preprocessed_image = register_and_transform_image_timeseries(preprocessed_image, reg_channel=reg_channel)

            if mean_center:
                if status:
                    status.update("[blue]Mean centering...")
                preprocessed_image = preprocessed_image - preprocessed_image.mean(dim=0, keepdim=True)

            if crop_output_path:
                out_path = str(crop_output_path)
            else:
                out_path = os.path.join(str(target_dir), f"{name}.zarr")

            ckw = dict(kwargs.get("crop_kwargs", {}))
            for k in ["min_mask_size", "padding_fraction", "min_padding_px", "min_area"]:
                if k in kwargs:
                    ckw[k if k != "min_area" else "min_mask_size"] = kwargs[k]

            if status:
                status.update("[blue]Writing Zarr...")
                # Pause console spinner so it does not overlap with cropping progress output
                status.stop()

            crop_root = write_unified_zarr(
                output_path=out_path,
                raw_data=raw_image,
                processed_data=preprocessed_image,
                masks=masks,
                save_raw_timeseries=True,
                save_processed_timeseries=True,
                crop_zarrs=crop_zarrs,
                crop_kwargs=ckw,
                acquisition_metadata=acq_meta,
            )

            # Attach per-cell baseline raw fluorescence means to cropped cell groups when requested
            if crop_zarrs and crop_root is not None and "cells" in crop_root:
                if status:
                    status.update("[blue]Extracting cell stats...")
                    status.start()

                import scipy.ndimage as ndi

                img_np = raw_image.detach().cpu().numpy() if hasattr(raw_image, "detach") else np.asarray(raw_image)
                masks_np = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)

                cells_group = crop_root["cells"]
                cell_ids = []
                for k in cells_group.keys():
                    lbl = cells_group[k].attrs.get("label_id")
                    if lbl is not None:
                        cell_ids.append(lbl)

                if len(cell_ids) > 0:
                    raw_means: dict[Any, dict[str, float]] = {}
                    if img_np.ndim == 4:
                        time_avg = img_np.mean(axis=0)
                        for c in range(time_avg.shape[0]):
                            means_c = ndi.mean(time_avg[c], labels=masks_np, index=cell_ids)
                            for i, cid in enumerate(cell_ids):
                                raw_means.setdefault(cid, {})[f"raw_ch{c}_mean"] = float(means_c[i])
                    elif img_np.ndim == 3:
                        time_avg = img_np.mean(axis=0)
                        means_c = ndi.mean(time_avg, labels=masks_np, index=cell_ids)
                        for i, cid in enumerate(cell_ids):
                            raw_means.setdefault(cid, {})["raw_ch0_mean"] = float(means_c[i])

                    for cell_key in cells_group.keys():
                        cell_group = cells_group[cell_key]
                        label_id = cell_group.attrs.get("label_id")
                        if label_id in raw_means:
                            cell_group.attrs.update(raw_means[label_id])

            data.append({"image_filename": image_filename, "status": "preprocessed", "output": out_path})
        finally:
            if status:
                status.stop()

    df = pd.DataFrame(data) if data else pd.DataFrame()
    return df


def process_zarr_store(
    zarr_path: str | os.PathLike[str],
    downsample_by: float | None = None,
    normalize_histogram_flag: bool = False,
    register: bool = False,
    reg_channel: int = 0,
    mean_center: bool = False,
    **kwargs: Any,
) -> bool:
    """
    Preprocess the `'raw_timeseries'` `(T, C, Y, X)` movie inside an existing Zarr
    store and write the resulting stack back to `'processed'`, updating calibrated
    `voxel_um` (`µm`) metadata when `downsample_by` is applied.

    Returns
    -------
    bool
        `True` on success, or `False` if `'raw_timeseries'` is missing.
    """
    if "normalize_histogram" in kwargs:
        normalize_histogram_flag = kwargs.pop("normalize_histogram")

    logger.info(f"Opening Zarr store for preprocessing: {zarr_path}")
    from ..io import get_memory_zarr, open_pipeline_zarr

    mem_store = get_memory_zarr(zarr_path)
    if mem_store is not None:
        if "raw_timeseries" not in mem_store:
            logger.error(f"Store {zarr_path} does not contain 'raw_timeseries'. Cannot preprocess.")
            return False
        raw_image: Any = torch.from_numpy(np.ascontiguousarray(mem_store["raw_timeseries"][:]))
    else:
        store = TorchZarrStore(str(zarr_path))
        if "raw_timeseries" not in store:
            logger.error(f"Store {zarr_path} does not contain 'raw_timeseries'. Cannot preprocess.")
            return False
        raw_image = store["raw_timeseries"]

    preprocessed_image = preprocess_image(
        raw_image,
        downsample_by=downsample_by,
        norm_histogram=normalize_histogram_flag,
        register=register,
        reg_channel=reg_channel,
        mean_center=mean_center,
    )

    root = open_pipeline_zarr(zarr_path, mode="a")

    # Rescale stored pixel dimensions (µm) when spatial downsampling was applied
    if downsample_by is not None and "acquisition" in root.attrs:
        try:
            from ..metadata import AcquisitionMetadata

            acq = AcquisitionMetadata.from_dict(dict(root.attrs["acquisition"]))
            root.attrs["acquisition"] = acq.transformed(downsample_by=downsample_by).to_dict()
        except Exception:
            pass

    preprocessed_np = preprocessed_image.detach().cpu().numpy()

    if "processed" in root:
        del root["processed"]

    arr = create_zarr_array(
        root,
        name="processed",
        shape=preprocessed_np.shape,
        dtype=preprocessed_np.dtype,
        chunks=True,
        compressor="default",
        overwrite=True,
    )
    arr[:] = preprocessed_np

    return True
