"""
cellstream.image.utils

Compatibility re-exports for spatial/temporal preprocessing (`cellstream.utils`)
and false-color visualization (`cellstream.viz`).
"""

from ..utils import convolve_along_timeseries, downsample, normalize_dims, normalize_histogram
from ..viz import color_by_axis, patch_napari_for_torch

__all__ = [
    "downsample",
    "normalize_histogram",
    "normalize_dims",
    "convolve_along_timeseries",
    "color_by_axis",
    "patch_napari_for_torch",
]
