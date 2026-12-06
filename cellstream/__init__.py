"""
cellstream

Microscopy and single-cell signal processing analysis tools.
"""

__version__ = "0.2.0"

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
from . import stages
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
    LazyMovieStream,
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
from .tensor import (
    CellStreamTensor,
    attach_metadata,
    extract_metadata,
    resolve_image_and_metadata,
)
from .registration import register_wave_safe, register_wave_safe_3d, warp_label_masks
from .spectral import (
    generate_vocoder_features,
    compute_piecewise_coupled_cwt,
    shift_channel_lag_fourier,
)
from .compartments import (
    extract_fm_maps_from_fft,
    segment_fm_barcodes,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
    segment_oscillatory_foreground,
    track_isofreq_domains_4d,
)
from .runner import run_pipeline
from .stages import list_pipeline_stages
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
from .viz3d import (
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
    save_volumetric_showcase_card,
    save_volumetric_wave_montage,
)
from .phase import winding_number
from .spatial import crop_zarr_from_masks, paint_masks_with_property

__all__ = [
    "__version__",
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
    "stages",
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
    "LazyMovieStream",
    "open_stream",
    "plan_memory_strategy",
    "AcquisitionMetadata",
    "EpochSpec",
    "inspect_file_metadata",
    "build_folder_manifest",
    "rasterize_dmd_rois",
    "CellStreamTensor",
    "attach_metadata",
    "extract_metadata",
    "resolve_image_and_metadata",
    "register_wave_safe",
    "register_wave_safe_3d",
    "warp_label_masks",
    "generate_vocoder_features",
    "compute_piecewise_coupled_cwt",
    "shift_channel_lag_fourier",
    "extract_fm_maps_from_fft",
    "segment_fm_barcodes",
    "segment_isofreq_objects",
    "segment_isofreq_objects_3d",
    "segment_oscillatory_foreground",
    "track_isofreq_domains_4d",
    "run_pipeline",
    "list_pipeline_stages",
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
    "render_volumetric_wave_movie",
    "save_volumetric_showcase_card",
    "save_volumetric_wave_montage",
    "winding_number",
    "crop_zarr_from_masks",
    "paint_masks_with_property",
]
