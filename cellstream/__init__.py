"""
cellstream

Microscopy and single-cell signal processing analysis tools.
"""

from importlib.metadata import version, PackageNotFoundError
try:
    __version__ = version("cellstream")
except PackageNotFoundError:
    __version__ = "0.1.1"  # fallback for dev/editable installs

# Core foundation modules
from . import io
from . import metadata
from . import zstack
from . import utils
from . import analysis
from . import viz
from . import image

# Specialized transform/processing modules
from . import fft
from . import cwt
from . import stft
from . import hilbert
from . import filters
from . import registration
from . import phase
from .phase import phase_velocity
from . import pixels
from . import experimental
from . import spatial

# Convenience re-exports for common functions
from .io import (
    load_image,
    load_masks,
    load_zarr,
    write_to_zarr,
    write_unified_zarr,
    TorchZarrStore,
    MemoryPlan,
    MovieStream,
    open_stream,
    plan_memory_strategy,
)
from .metadata import (
    AcquisitionMetadata,
    EpochSpec,
    inspect_file_metadata,
    build_folder_manifest,
    rasterize_dmd_rois,
)
from .zstack import reduce_z_stack, project_spectral_across_z, compute_z_focus_weights
from .large_data import convert_to_t_chunked_zarr, process_t_chunked_zarr
from .utils import (
    normalize_dims,
    downsample,
    normalize_histogram,
    convolve_along_timeseries,
    corr_along_axis,
    hann_image_series,
    scatter_mean_std,
    traces_to_4d,
    traces_from_4d,
)
from .analysis import extract_single_cell_data, create_dataframe, reshape_to_longform
from .viz import color_by_axis, patch_napari_for_torch, map_data_onto_mask
from .phase import winding_number
from .spatial import crop_zarr_from_masks, paint_masks_with_property

__all__ = [
    "io",
    "metadata",
    "zstack",
    "utils",
    "analysis",
    "viz",
    "image",
    "fft",
    "cwt",
    "stft",
    "hilbert",
    "filters",
    "registration",
    "phase",
    "pixels",
    "experimental",
    "spatial",
    "load_image",
    "load_masks",
    "load_zarr",
    "write_to_zarr",
    "write_unified_zarr",
    "TorchZarrStore",
    "MemoryPlan",
    "MovieStream",
    "open_stream",
    "plan_memory_strategy",
    "AcquisitionMetadata",
    "EpochSpec",
    "inspect_file_metadata",
    "build_folder_manifest",
    "rasterize_dmd_rois",
    "reduce_z_stack",
    "project_spectral_across_z",
    "compute_z_focus_weights",
    "normalize_dims",
    "downsample",
    "normalize_histogram",
    "convolve_along_timeseries",
    "corr_along_axis",
    "hann_image_series",
    "scatter_mean_std",
    "traces_to_4d",
    "traces_from_4d",
    "extract_single_cell_data",
    "create_dataframe",
    "reshape_to_longform",
    "map_data_onto_mask",
    "color_by_axis",
    "patch_napari_for_torch",
    "winding_number",
    "crop_zarr_from_masks",
    "paint_masks_with_property",
]
