"""
cellstream.spatial.crop

Crop full-field microscopy movies and spectral feature maps into padded
per-cell Zarr groups using a 2D `(Y, X)` integer segmentation mask.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping

import numpy as np
import torch
import zarr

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
    from rich.table import Table
    from rich.tree import Tree

    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from ..io import TorchZarrStore, _sanitize_metadata, create_zarr_array, resolve_zarr_compressor


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_numpy(x: Any) -> np.ndarray:
    """Convert a `torch.Tensor` or array-like input to a CPU `numpy.ndarray`."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _find_first_spatial_array(
    d: Mapping[str, Any],
    spatial_shape: tuple[int, int],
) -> np.ndarray | None:
    """Walk a nested feature dictionary to find the first array whose trailing axes match `(Y, X)`."""
    for k, v in d.items():
        if k == "_attrs":
            continue
        if isinstance(v, dict):
            res = _find_first_spatial_array(v, spatial_shape)
            if res is not None:
                return res
        else:
            arr = _to_numpy(v)
            if arr.ndim >= 2 and arr.shape[-2:] == spatial_shape:
                return arr
    return None


def _load_features_from_source(source: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Recursively load all arrays from a `TorchZarrStore` or `zarr.Group` into a
    nested Python dict of NumPy arrays, alongside any `'_attrs'` metadata dict.
    """
    data: dict[str, Any] = {}
    attrs: dict[str, Any] = {}

    for key in source.keys():
        if key == "_attrs":
            attrs = dict(source[key])
            continue

        value = source[key]

        # Recurse into nested Zarr groups or sub-dicts
        if isinstance(value, (TorchZarrStore, dict)) or hasattr(value, "keys"):
            sub_data, sub_attrs = _load_features_from_source(value)
            if sub_attrs:
                sub_data["_attrs"] = sub_attrs
            data[key] = sub_data
        else:
            data[key] = _to_numpy(value)

    return data, attrs


def _compute_padded_bbox(
    mask_2d: np.ndarray,
    padding_fraction: float,
    min_padding_px: int,
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int, int, int, int, int]:
    """
    Compute a clamped, padded `(y_min_p, y_max_p, x_min_p, x_max_p)` bounding box
    and unpadded `(y_min, y_max, x_min, x_max)` bounds (exclusive upper indices)
    around a single cell's 2D boolean mask.
    """
    ys, xs = np.where(mask_2d)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    height = y_max - y_min
    width = x_max - x_min

    # Add proportional context margin around cell borders while clamping to FOV edges
    pad_y = max(min_padding_px, int(np.ceil(height * padding_fraction)))
    pad_x = max(min_padding_px, int(np.ceil(width * padding_fraction)))

    y_min_p = max(0, y_min - pad_y)
    y_max_p = min(image_shape[0], y_max + pad_y)
    x_min_p = max(0, x_min - pad_x)
    x_max_p = min(image_shape[1], x_max + pad_x)

    return y_min_p, y_max_p, x_min_p, x_max_p, y_min, y_max, x_min, x_max


def _crop_and_write_recursive(
    source_dict: Mapping[str, Any],
    zarr_group: zarr.Group,
    y_slice: slice,
    x_slice: slice,
    spatial_shape: tuple[int, int],
    compressor: Any,
) -> None:
    """
    Recursively traverse `source_dict` and write arrays into `zarr_group`, slicing
    trailing `(..., Y, X)` spatial dimensions to `(y_slice, x_slice)` when they
    match `spatial_shape` and copying non-spatial arrays verbatim.
    """
    if "_attrs" in source_dict and isinstance(source_dict["_attrs"], dict):
        for meta_k, meta_v in source_dict["_attrs"].items():
            try:
                zarr_group.attrs[str(meta_k)] = _sanitize_metadata(meta_v)
            except Exception as e:
                logger.warning(f"Could not save attribute {meta_k} to Zarr: {e}")

    for key, value in source_dict.items():
        if key == "_attrs":
            continue

        str_key = str(key)

        if isinstance(value, dict):
            sub_group = zarr_group.require_group(str_key)
            _crop_and_write_recursive(
                value, sub_group, y_slice, x_slice, spatial_shape, compressor
            )
            continue

        arr = _to_numpy(value)

        if arr.ndim >= 2 and arr.shape[-2:] == spatial_shape:
            arr = arr[..., y_slice, x_slice]

        out = create_zarr_array(
            zarr_group,
            name=str_key,
            shape=arr.shape,
            dtype=arr.dtype,
            chunks=True,
            compressor=compressor,
            overwrite=True,
        )
        out[:] = arr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def crop_zarr_from_masks(
    features: Mapping[str, Any] | str | TorchZarrStore,
    label_image: np.ndarray | torch.Tensor,
    output_path: str | os.PathLike[str] | zarr.Group,
    padding_fraction: float = 0.1,
    min_padding_px: int = 2,
    background_label: int = 0,
    compressor: Any = "default",
    show_progress: bool = True,
    rich_progress: Any = None,
    min_mask_size: int | float | None = None,
) -> zarr.Group:
    """
    Crop full-field movies and spectral feature maps into individual `cell_<id>`
    Zarr sub-groups using a 2D `(Y, X)` integer cell segmentation `label_image`.

    Each foreground cell (excluding `background_label`) receives:
    - `mask`: cropped binary `uint8` mask for that cell
    - `thumbnail`: time-averaged spatial overview of the cropped region
    - all arrays in `features` cropped to the cell's padded bounding box
    - Zarr `.attrs` recording `label_id`, `centroid_yx` (pixels), `area_pixels`,
      `bbox_original`, and `bbox_padded`.

    Returns
    -------
    zarr.Group
        Root Zarr group containing the written `cell_<id>` sub-groups.
    """
    if isinstance(label_image, torch.Tensor):
        label_image = label_image.detach().cpu().numpy()
    label_image = np.asarray(label_image)
    if label_image.ndim != 2:
        raise ValueError(f"label_image must be 2-D, got shape {label_image.shape}")

    source_attrs: dict[str, Any] = {}

    if isinstance(features, str):
        logger.info("Opening zarr store at %s", features)
        store = TorchZarrStore(features)
        features_dict: Mapping[str, Any]
        features_dict, source_attrs = _load_features_from_source(store)
    elif isinstance(features, TorchZarrStore):
        features_dict, source_attrs = _load_features_from_source(features)
    elif isinstance(features, Mapping):
        features_dict = features
        source_attrs = dict(features.get("_attrs", {}))
    else:
        raise TypeError(
            f"Unsupported features type: {type(features)}. "
            "Expected dict, str (zarr path), or TorchZarrStore."
        )

    compressor = resolve_zarr_compressor(compressor)

    spatial_shape: tuple[int, int] = (int(label_image.shape[0]), int(label_image.shape[1]))
    unique_labels = np.unique(label_image)
    labels = unique_labels[unique_labels != background_label]
    logger.info(
        "Found %d unique cell labels in label image of shape %s",
        len(labels),
        spatial_shape,
    )

    # Create a fresh root Zarr store on disk or write directly into an existing Zarr group
    import shutil
    import time

    if isinstance(output_path, (str, os.PathLike)):
        if os.path.exists(str(output_path)):
            for attempt in range(5):
                try:
                    shutil.rmtree(str(output_path))
                    break
                except Exception as e:
                    if attempt == 4:
                        raise RuntimeError(
                            f"Could not delete existing zarr store at {output_path} due to file lock: {e}. "
                            "Please ensure no other process (like Napari or another IPython console) is holding it open."
                        ) from e
                    time.sleep(0.5)

        root = zarr.open_group(str(output_path), mode="w")
    else:
        root = output_path

    root_attrs = {
        "source_attrs": source_attrs,
        "num_cells": len(labels),
        "padding_fraction": padding_fraction,
        "min_padding_px": min_padding_px,
        "label_image_shape": list(label_image.shape),
        "background_label": background_label,
        "created_by": "cellstream.spatial.crop_zarr_from_masks",
    }
    for k, v in _sanitize_metadata(root_attrs).items():
        try:
            root.attrs[str(k)] = v
        except Exception as e:
            logger.warning(f"Could not save root attribute {k}: {e}")

    if rich_progress is not None:
        cell_task = rich_progress.add_task("[green]Cropping cells...", total=len(labels))
        loop_iterable: Any = labels
    elif show_progress:
        if RICH_AVAILABLE:
            from rich.progress import track

            loop_iterable = track(labels, description="[bold green]Cropping cells...", console=console)
        else:
            from tqdm.auto import tqdm

            loop_iterable = tqdm(labels, desc="Cropping cells", leave=False)
    else:
        loop_iterable = labels

    # Crop each segmented cell's mask, time-averaged thumbnail, and nested feature arrays
    for label_id in loop_iterable:
        cell_mask = label_image == label_id

        if min_mask_size is not None:
            area = int(cell_mask.sum())
            if area < min_mask_size:
                if rich_progress is not None:
                    rich_progress.advance(cell_task)
                continue

        (
            y_min_p,
            y_max_p,
            x_min_p,
            x_max_p,
            y_min,
            y_max,
            x_min,
            x_max,
        ) = _compute_padded_bbox(
            cell_mask,
            padding_fraction,
            min_padding_px,
            spatial_shape,
        )

        cropped_mask = cell_mask[y_min_p:y_max_p, x_min_p:x_max_p].astype(np.uint8)

        ys, xs = np.where(cell_mask)
        cy = float(ys.mean())
        cx = float(xs.mean())
        area = int(cell_mask.sum())

        cell_group = root.require_group(f"cell_{int(label_id)}")

        cell_attrs = {
            "label_id": int(label_id),
            "bbox_original": [int(y_min), int(y_max), int(x_min), int(x_max)],
            "bbox_padded": [int(y_min_p), int(y_max_p), int(x_min_p), int(x_max_p)],
            "centroid_yx": [float(cy), float(cx)],
            "area_pixels": int(area),
            "crop_shape": [int(y_max_p - y_min_p), int(x_max_p - x_min_p)],
            "padding_fraction": padding_fraction,
            "min_padding_px": min_padding_px,
        }
        try:
            cell_group.attrs.update(_sanitize_metadata(cell_attrs))
        except Exception as e:
            logger.warning(f"Could not save cell {label_id} attributes: {e}")

        mask_arr = create_zarr_array(
            cell_group,
            name="mask",
            shape=cropped_mask.shape,
            dtype=cropped_mask.dtype,
            chunks=True,
            compressor=compressor,
            overwrite=True,
        )
        mask_arr[:] = cropped_mask

        # Build a quick-look spatial thumbnail from the time-averaged fluorescence movie
        thumbnail = None
        y_slice = slice(y_min_p, y_max_p)
        x_slice = slice(x_min_p, x_max_p)

        if "timeseries" in features_dict:
            ts = _to_numpy(features_dict["timeseries"])
            if ts.ndim >= 2 and ts.shape[-2:] == spatial_shape:
                cropped_ts = ts[..., y_slice, x_slice]
                thumbnail = cropped_ts.mean(axis=0)
        else:
            fallback_arr = _find_first_spatial_array(features_dict, spatial_shape)
            if fallback_arr is not None:
                cropped_arr = fallback_arr[..., y_slice, x_slice]
                non_spatial_axes = tuple(range(cropped_arr.ndim - 2))
                thumbnail = cropped_arr.mean(axis=non_spatial_axes) if non_spatial_axes else cropped_arr

        if thumbnail is not None:
            thumb_arr = create_zarr_array(
                cell_group,
                name="thumbnail",
                shape=thumbnail.shape,
                dtype=thumbnail.dtype,
                chunks=True,
                compressor=compressor,
                overwrite=True,
            )
            thumb_arr[:] = thumbnail

        _crop_and_write_recursive(
            features_dict,
            cell_group,
            y_slice,
            x_slice,
            spatial_shape,
            compressor,
        )

        if rich_progress is not None:
            rich_progress.advance(cell_task)

    if rich_progress is not None:
        rich_progress.remove_task(cell_task)

    logger.info("Wrote %d cell crops to %s", len(labels), output_path)
    return root


def process_folder_to_crop_zarrs(
    images_dir: str | os.PathLike[str],
    masks_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    channel_name: str = "timeseries",
    **crop_kwargs: Any,
) -> None:
    """
    Batch-extract per-cell cropped `<stem>_crops.zarr` stores from a folder of raw
    microscopy movies (`.nd2`, `.tif`, `.tiff`) and matching `<stem>_masks.tif`
    segmentation files.

    Decouples raw movie cropping from downstream spectral analysis so large multi-field
    recordings can be partitioned into compact per-cell Zarr archives before running
    FFT, CWT, or phase modules independently.
    """
    import contextlib

    from ..io import load_image, load_masks

    try:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )

        rich_ok = True
    except ImportError:
        rich_ok = False
        from tqdm.auto import tqdm

    os.makedirs(output_dir, exist_ok=True)
    images = sorted(os.listdir(images_dir))
    valid_images = [
        img for img in images if os.path.splitext(img)[1].lower().lstrip(".") in ["nd2", "tif", "tiff"]
    ]

    if rich_ok:
        progress_ctx: Any = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
        )
    else:
        progress_ctx = contextlib.nullcontext()

    with progress_ctx as progress:
        if crop_kwargs.get("progress_callback") is not None:
            iterator: Any = valid_images
        elif crop_kwargs.get("show_progress", True):
            if rich_ok:
                task = progress.add_task("[cyan]Extracting Crop Zarrs...", total=len(valid_images))
                iterator = valid_images
            else:
                from tqdm.auto import tqdm

                iterator = tqdm(valid_images, desc="Extracting Crop Zarrs")
        else:
            iterator = valid_images

        for image_filename in iterator:
            if crop_kwargs.get("progress_callback") is not None:
                crop_kwargs["progress_callback"]()

            show_progress = crop_kwargs.get("show_progress", True)
            has_task = rich_ok and show_progress and not crop_kwargs.get("progress_callback")

            if has_task:
                progress.update(task, description=f"[cyan]Extracting {image_filename}...")

            name, _ = os.path.splitext(image_filename)

            masks_filename = f"{name}_masks.tif"
            image_path = os.path.join(images_dir, image_filename)
            mask_path = os.path.join(masks_dir, masks_filename)

            if not os.path.exists(mask_path):
                masks_filename_alt = f"{name}_masks.tiff"
                mask_path_alt = os.path.join(masks_dir, masks_filename_alt)
                if os.path.exists(mask_path_alt):
                    mask_path = mask_path_alt

            if not os.path.exists(mask_path):
                logger.warning(f"Mask file not found: {mask_path}. Skipping.")
                if has_task:
                    progress.advance(task)
                continue

            image_tensor = load_image(image_path)
            masks_tensor = load_masks(mask_path)

            # Collapse 3D/4D tracked masks across time/channels to a static 2D bounding-box union mask
            if masks_tensor.ndim > 2:
                from ..utils import normalize_dims

                masks_tensor = normalize_dims(masks_tensor, 1)
                masks_np = (
                    masks_tensor.detach().cpu().numpy()
                    if hasattr(masks_tensor, "detach")
                    else np.asarray(masks_tensor)
                )
                if masks_np.ndim == 4:
                    masks_np = masks_np.max(axis=(0, 1))
                elif masks_np.ndim == 3:
                    masks_np = masks_np.max(axis=0)
            else:
                masks_np = (
                    masks_tensor.detach().cpu().numpy()
                    if hasattr(masks_tensor, "detach")
                    else np.asarray(masks_tensor)
                )

            output_zarr = os.path.join(output_dir, f"{name}_crops.zarr")
            features_dict = {channel_name: image_tensor}

            kwargs: dict[str, Any] = {"show_progress": False, "rich_progress": progress if has_task else None}
            kwargs.update(crop_kwargs)
            crop_zarr_from_masks(features_dict, masks_np, output_path=output_zarr, **kwargs)

            del image_tensor, masks_tensor, features_dict
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if has_task:
                progress.advance(task)
