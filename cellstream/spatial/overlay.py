"""
cellstream.spatial.overlay

Utilities for painting single-cell scalar phenotypes back onto 2D/3D spatial
segmentation masks for in-situ visualization.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def paint_masks_with_property(
    label_image: Any,
    property_dict: Mapping[int | str, Any],
    background: float = np.nan,
    dtype: Any = np.float32,
) -> np.ndarray:
    """
    Fill each segmented cell region (`label > 0`) in `label_image` (`(Y, X)` or
    `(1, Y, X)`) with its corresponding scalar measurement from `property_dict`
    (keyed by integer `label_id` or `'cell_<id>'` strings).

    Parameters
    ----------
    label_image : array-like of shape `(Y, X)` or `(1, Y, X)`
        Integer segmentation mask where `0` is background and `> 0` are cell IDs.
    property_dict : Mapping[int | str, Any]
        Mapping of `label_id` (`int`) or `'cell_<id>'` (`str`) to scalar values.
    background : float, default `np.nan`
        Fill value for non-cell background pixels (`np.nan` renders transparent in napari).
    dtype : data-type, default `np.float32`
        Output NumPy dtype.

    Returns
    -------
    np.ndarray
        Spatial float array matching `label_image.shape` with each cell painted by its property.
    """
    if hasattr(label_image, "cpu"):
        label_image = label_image.cpu().numpy()
    label_image = np.asarray(label_image)

    # Normalize integer IDs and 'cell_<id>' string keys into a clean {int_id: float_value} lookup
    clean_prop_dict: dict[int, float] = {}
    for k, v in property_dict.items():
        if isinstance(k, str):
            if k.startswith("cell_"):
                try:
                    k_id = int(k.replace("cell_", ""))
                except ValueError:
                    continue
            else:
                try:
                    k_id = int(k)
                except ValueError:
                    continue
        else:
            k_id = int(k)

        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            try:
                clean_prop_dict[k_id] = float(v)
            except (ValueError, TypeError):
                continue

    painted = np.full(label_image.shape, background, dtype=dtype)

    # Assign each foreground cell's scalar measurement onto its corresponding mask pixels
    unique_labels = np.unique(label_image)
    for lbl in unique_labels:
        if lbl == 0:
            continue
        lbl_int = int(lbl)
        if lbl_int in clean_prop_dict:
            painted[label_image == lbl] = clean_prop_dict[lbl_int]

    return painted
