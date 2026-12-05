"""
cellstream.image

Convenience re-exports for microscopy image loading, Zarr I/O, preprocessing,
and visualization helpers.
"""

from .loaders import load_image, load_masks, load_zarr, write_to_zarr
from .utils import (
    color_by_axis,
    convolve_along_timeseries,
    downsample,
    normalize_histogram,
    patch_napari_for_torch,
)

__all__ = [
    "load_image",
    "load_masks",
    "load_zarr",
    "write_to_zarr",
    "downsample",
    "normalize_histogram",
    "convolve_along_timeseries",
    "color_by_axis",
    "patch_napari_for_torch",
]
