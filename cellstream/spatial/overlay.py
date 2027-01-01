"""
cellstream.spatial.overlay

Vectorized lookup-table (LUT) utilities for painting single-cell scalar phenotypes
back onto 2D/3D spatial segmentation masks for in-situ visualization.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _normalize_property_mapping(property_dict: Mapping[int | str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Parse integer or `'cell_<id>'` mapping keys into aligned `(ids_int64, values_float64)` arrays."""
    ids: list[int] = []
    vals: list[float] = []
    for k, v in property_dict.items():
        if isinstance(k, str):
            raw = k[5:] if k.startswith("cell_") else k
            try:
                k_id = int(raw)
            except ValueError:
                continue
        else:
            try:
                k_id = int(k)
            except (TypeError, ValueError):
                continue

        if k_id <= 0:
            continue
        if v is None:
            continue
        try:
            fv = float(v)
        except (ValueError, TypeError):
            continue
        if np.isnan(fv):
            continue
        ids.append(k_id)
        vals.append(fv)

    if not ids:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)
    return np.asarray(ids, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def paint_masks_with_property(
    label_image: Any,
    property_dict: Mapping[int | str, Any],
    background: float = np.nan,
    dtype: Any = np.float32,
) -> np.ndarray:
    """
    Fill each segmented cell region (`label > 0`) in `label_image` (`(Y, X)`,
    `(1, Y, X)`, or `(Z, Y, X)`) with its corresponding scalar measurement from
    `property_dict` via a single O(N_pixels) vectorized 1D lookup table (LUT).

    Parameters
    ----------
    label_image : array-like of integer labels
        Integer segmentation mask where `0` is background and `> 0` are cell IDs.
    property_dict : Mapping[int | str, Any]
        Mapping of `label_id` (`int`) or `'cell_<id>'` (`str`) to scalar values.
    background : float, default `np.nan`
        Fill value for background (`0`) and unmapped labels (`np.nan` renders
        transparent in napari and matplotlib).
    dtype : data-type, default `np.float32`
        Output NumPy dtype (automatically promoted to `np.float32` if `background`
        is `NaN` and an integer dtype was requested).

    Returns
    -------
    np.ndarray
        Spatial array matching `label_image.shape` with each cell painted by its property.
    """
    if hasattr(label_image, "detach"):
        lbl_np = label_image.detach().cpu().numpy()
    elif hasattr(label_image, "cpu"):
        lbl_np = label_image.cpu().numpy()
    else:
        lbl_np = np.asarray(label_image)

    out_dtype = np.dtype(dtype)
    if np.isnan(background) and not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.dtype(np.float32)

    if lbl_np.size == 0:
        return np.empty(lbl_np.shape, dtype=out_dtype)

    ids, vals = _normalize_property_mapping(property_dict)
    if ids.size == 0:
        return np.full(lbl_np.shape, background, dtype=out_dtype)

    lbl_int = lbl_np.astype(np.int64, copy=False)
    max_lbl = int(lbl_int.max()) if lbl_int.size > 0 else 0
    if max_lbl <= 0:
        return np.full(lbl_np.shape, background, dtype=out_dtype)

    # Vectorized O(H*W) LUT indexing: keep LUT sized to mask labels and map <=0 or >max_id to slot 0 (background)
    max_id = max(max_lbl, int(ids.max()))
    lut = np.full(max_id + 1, background, dtype=out_dtype)
    lut[ids] = vals.astype(out_dtype, copy=False)
    lut[0] = background

    safe_idx = np.where((lbl_int > 0) & (lbl_int <= max_id), lbl_int, 0)
    return lut[safe_idx]
