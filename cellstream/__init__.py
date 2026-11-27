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
from . import viz3d
from . import image

# Specialized transform/processing modules
from . import fft
from . import cwt
from . import stft
from . import hilbert
from . import filters
from . import registration
from . import spectral
from . import compartments
from . import manifolds
from . import workflows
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
    export_imagej_hyperstack,
    save_dataframe_safely,
    load_dataframe_safely,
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
from .registration import register_wave_safe, register_wave_safe_3d, warp_label_masks
from .spectral import generate_vocoder_features, compute_piecewise_coupled_cwt
from .runner import run_pipeline
from .workflows import list_workflow_templates, write_workflow_template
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
from .viz3d import render_optical_slice_fm, render_volumetric_raycast, save_volumetric_showcase_card
from .phase import winding_number
from .spatial import crop_zarr_from_masks, paint_masks_with_property

__all__ = [
    "io",
    "metadata",
    "zstack",
    "utils",
    "analysis",
    "viz",
    "viz3d",
    "image",
    "fft",
    "cwt",
    "stft",
    "hilbert",
    "filters",
    "registration",
    "spectral",
    "compartments",
    "manifolds",
    "workflows",
    "phase",
    "pixels",
    "experimental",
    "spatial",
    "load_image",
    "load_masks",
    "load_zarr",
    "write_to_zarr",
    "write_unified_zarr",
    "export_imagej_hyperstack",
    "save_dataframe_safely",
    "load_dataframe_safely",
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
    "register_wave_safe",
    "register_wave_safe_3d",
    "warp_label_masks",
    "generate_vocoder_features",
    "compute_piecewise_coupled_cwt",
    "run_pipeline",
    "list_workflow_templates",
    "write_workflow_template",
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
    "render_optical_slice_fm",
    "render_volumetric_raycast",
    "save_volumetric_showcase_card",
    "winding_number",
    "crop_zarr_from_masks",
    "paint_masks_with_property",
]
