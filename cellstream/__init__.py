"""
cellstream

Microscopy and single-cell signal processing analysis tools.
"""

from __future__ import annotations

from typing import Any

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
from . import spatial

# Convenience re-exports for core functions
from .io import (
    load_image,
    load_masks,
    load_zarr,
    discover_image_and_mask_pairs,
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
    inspect_file_metadata,
    build_folder_manifest,
)
from .tensor import (
    CellStreamTensor,
    attach_metadata,
    extract_metadata,
    resolve_image_and_metadata,
)
from .registration import (
    compute_log_consensus_shifts,
    compute_shift_band_rms_px,
    register_wave_safe,
    register_wave_safe_3d,
    warp_label_masks,
)
from .spectral import (
    detect_perturbation_gap,
    detect_perturbation_seam,
    detect_pfs_zslew_gap,
    extract_cell_inspector_trace_bank,
    generate_vocoder_features,
    project_lock_in_phasor,
    shift_channel_lag_fourier,
    smooth_spatial_lock_in_xy,
    unmix_dual_phase,
)
from .compartments import (
    build_boundary_shells,
    build_erosion_cascade,
    build_nuclear_compartments,
    compute_boundary_profile,
    compute_compartment_qc_metrics,
    compute_mask_geometry,
    compute_signed_boundary_distance,
    extract_fm_maps_from_fft,
    segment_fm_barcodes,
    segment_fm_barcodes_timeseries,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
    segment_oscillatory_foreground,
    track_fm_barcodes,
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
    savgol_detrend_1d,
    savgol_smooth_1d,
    traces_to_4d,
    traces_from_4d,
)
from .analysis import (
    extract_single_cell_data,
    extract_roi_timeseries,
    create_dataframe,
    reshape_to_longform,
)
from .viz import (
    color_by_axis,
    patch_napari_for_torch,
    map_data_onto_mask,
    plot_fm_barcode,
    plot_trace_kymograph,
    plot_manifold_portrait,
)
from .viz3d import (
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
)
from .phase import winding_number
from .spatial import crop_zarr_from_masks, paint_masks_with_property

# Backwards-compatible lazy aliases for workflow/poster/legacy symbols moved out of top-level __all__
_COMPAT_EXPORTS = {
    "EpochSpec": (".metadata", "EpochSpec"),
    "rasterize_dmd_rois": (".workflows.opto_triage", "rasterize_dmd_rois"),
    "compute_piecewise_coupled_cwt": (".workflows.coupling", "compute_piecewise_coupled_cwt"),
    "save_volumetric_showcase_card": (".viz3d", "save_volumetric_showcase_card"),
    "save_volumetric_wave_montage": (".viz3d", "save_volumetric_wave_montage"),
    "experimental": (".experimental", None),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve backwards-compatible top-level symbol aliases on demand."""
    if name in _COMPAT_EXPORTS:
        import importlib

        mod_name, attr_name = _COMPAT_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return mod if attr_name is None else getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    "spatial",
    "load_image",
    "load_masks",
    "load_zarr",
    "discover_image_and_mask_pairs",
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
    "inspect_file_metadata",
    "build_folder_manifest",
    "CellStreamTensor",
    "attach_metadata",
    "extract_metadata",
    "resolve_image_and_metadata",
    "compute_log_consensus_shifts",
    "compute_shift_band_rms_px",
    "register_wave_safe",
    "register_wave_safe_3d",
    "warp_label_masks",
    "detect_perturbation_gap",
    "detect_perturbation_seam",
    "detect_pfs_zslew_gap",
    "generate_vocoder_features",
    "project_lock_in_phasor",
    "shift_channel_lag_fourier",
    "smooth_spatial_lock_in_xy",
    "extract_cell_inspector_trace_bank",
    "unmix_dual_phase",
    "build_boundary_shells",
    "build_erosion_cascade",
    "build_nuclear_compartments",
    "compute_boundary_profile",
    "compute_compartment_qc_metrics",
    "compute_mask_geometry",
    "compute_signed_boundary_distance",
    "extract_fm_maps_from_fft",
    "segment_fm_barcodes",
    "segment_fm_barcodes_timeseries",
    "segment_isofreq_objects",
    "segment_isofreq_objects_3d",
    "segment_oscillatory_foreground",
    "track_fm_barcodes",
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
    "savgol_detrend_1d",
    "savgol_smooth_1d",
    "traces_to_4d",
    "traces_from_4d",
    "extract_single_cell_data",
    "extract_roi_timeseries",
    "create_dataframe",
    "reshape_to_longform",
    "map_data_onto_mask",
    "plot_fm_barcode",
    "plot_trace_kymograph",
    "plot_manifold_portrait",
    "color_by_axis",
    "patch_napari_for_torch",
    "render_optical_slice_fm",
    "render_volumetric_raycast",
    "render_volumetric_wave_movie",
    "winding_number",
    "crop_zarr_from_masks",
    "paint_masks_with_property",
]
