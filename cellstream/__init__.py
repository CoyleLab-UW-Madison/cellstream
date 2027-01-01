"""
cellstream

Microscopy and single-cell signal processing analysis tools.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.3.0.dev0"

if TYPE_CHECKING:
    # Static imports for IDE autocomplete & type checkers (zero runtime import cost)
    from . import (
        analysis,
        compartments,
        configs,
        cwt,
        datasets,
        experimental,
        fft,
        filters,
        hilbert,
        image,
        io,
        manifolds,
        metadata,
        phase,
        pixels,
        qc_report,
        registration,
        spatial,
        spectral,
        stages,
        stft,
        utils,
        viz,
        viz3d,
        workflows,
        zstack,
    )
    from .analysis import (
        create_dataframe,
        extract_roi_timeseries,
        extract_single_cell_data,
        reshape_to_longform,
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
    from .configs import FMSegmentConfig, LockInConfig, VocoderConfig
    from .io import (
        LazyMovieStream,
        MemoryPlan,
        MovieStream,
        TorchZarrStore,
        canonicalize_cell_table,
        discover_image_and_mask_pairs,
        export_imagej_hyperstack,
        load_dataframe_safely,
        load_image,
        load_masks,
        load_zarr,
        memory_zarr_session,
        open_stream,
        plan_memory_strategy,
        read_cell_table,
        resolve_column_alias,
        save_dataframe_safely,
        should_persist_sidecars,
        to_legacy_columns,
        write_to_zarr,
        write_unified_zarr,
    )
    from .large_data import convert_to_t_chunked_zarr, process_t_chunked_zarr
    from .metadata import (
        AcquisitionMetadata,
        EpochSpec,
        build_folder_manifest,
        inspect_file_metadata,
    )
    from .phase import phase_velocity, winding_number
    from .qc_report import generate_qc_report
    from .registration import (
        compute_log_consensus_shifts,
        compute_shift_band_rms_px,
        register_wave_safe,
        register_wave_safe_3d,
        warp_label_masks,
    )
    from .runner import PipelineCancelledError, execute_stages_on_zarr, run_pipeline
    from .spatial import crop_zarr_from_masks, paint_masks_with_property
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
    from .stages import list_pipeline_stages
    from .tensor import (
        CellStreamTensor,
        attach_metadata,
        extract_metadata,
        resolve_image_and_metadata,
    )
    from .utils import (
        convolve_along_timeseries,
        corr_along_axis,
        downsample,
        hann_image_series,
        normalize_dims,
        normalize_histogram,
        savgol_detrend_1d,
        savgol_smooth_1d,
        scatter_mean_std,
        traces_from_4d,
        traces_to_4d,
    )
    from .viz import (
        color_by_axis,
        map_data_onto_mask,
        patch_napari_for_torch,
        plot_fm_barcode,
        plot_manifold_portrait,
        plot_trace_kymograph,
    )
    from .viz3d import (
        render_optical_slice_fm,
        render_volumetric_raycast,
        render_volumetric_wave_movie,
        save_volumetric_showcase_card,
        save_volumetric_wave_montage,
    )
    from .workflows import list_workflow_templates, write_workflow_template
    from .workflows.coupling import compute_piecewise_coupled_cwt
    from .workflows.opto_triage import rasterize_dmd_rois
    from .zstack import (
        compute_z_focus_weights,
        project_spectral_across_z,
        reduce_z_stack,
    )

# Submodules resolved lazily via PEP 562 `__getattr__`
_LAZY_SUBMODULES: set[str] = {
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
    "configs",
    "datasets",
    "manifolds",
    "workflows",
    "stages",
    "phase",
    "pixels",
    "qc_report",
    "spatial",
    "runner",
    "tensor",
    "large_data",
    "preprocess",
    "mcp_server",
    "experimental",
}

# Top-level function/class exports resolved lazily on first attribute access
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # io
    "load_image": (".io", "load_image"),
    "load_masks": (".io", "load_masks"),
    "load_zarr": (".io", "load_zarr"),
    "discover_image_and_mask_pairs": (".io", "discover_image_and_mask_pairs"),
    "write_to_zarr": (".io", "write_to_zarr"),
    "write_unified_zarr": (".io", "write_unified_zarr"),
    "export_imagej_hyperstack": (".io", "export_imagej_hyperstack"),
    "save_dataframe_safely": (".io", "save_dataframe_safely"),
    "load_dataframe_safely": (".io", "load_dataframe_safely"),
    "TorchZarrStore": (".io", "TorchZarrStore"),
    "MemoryPlan": (".io", "MemoryPlan"),
    "MovieStream": (".io", "MovieStream"),
    "LazyMovieStream": (".io", "LazyMovieStream"),
    "open_stream": (".io", "open_stream"),
    "plan_memory_strategy": (".io", "plan_memory_strategy"),
    "memory_zarr_session": (".io", "memory_zarr_session"),
    "should_persist_sidecars": (".io", "should_persist_sidecars"),
    "canonicalize_cell_table": (".io", "canonicalize_cell_table"),
    "read_cell_table": (".io", "read_cell_table"),
    "resolve_column_alias": (".io", "resolve_column_alias"),
    "to_legacy_columns": (".io", "to_legacy_columns"),
    # configs
    "VocoderConfig": (".configs", "VocoderConfig"),
    "LockInConfig": (".configs", "LockInConfig"),
    "FMSegmentConfig": (".configs", "FMSegmentConfig"),
    # metadata
    "AcquisitionMetadata": (".metadata", "AcquisitionMetadata"),
    "inspect_file_metadata": (".metadata", "inspect_file_metadata"),
    "build_folder_manifest": (".metadata", "build_folder_manifest"),
    # tensor
    "CellStreamTensor": (".tensor", "CellStreamTensor"),
    "attach_metadata": (".tensor", "attach_metadata"),
    "extract_metadata": (".tensor", "extract_metadata"),
    "resolve_image_and_metadata": (".tensor", "resolve_image_and_metadata"),
    # registration
    "compute_log_consensus_shifts": (".registration", "compute_log_consensus_shifts"),
    "compute_shift_band_rms_px": (".registration", "compute_shift_band_rms_px"),
    "register_wave_safe": (".registration", "register_wave_safe"),
    "register_wave_safe_3d": (".registration", "register_wave_safe_3d"),
    "warp_label_masks": (".registration", "warp_label_masks"),
    # spectral
    "detect_perturbation_gap": (".spectral", "detect_perturbation_gap"),
    "detect_perturbation_seam": (".spectral", "detect_perturbation_seam"),
    "detect_pfs_zslew_gap": (".spectral", "detect_pfs_zslew_gap"),
    "extract_cell_inspector_trace_bank": (".spectral", "extract_cell_inspector_trace_bank"),
    "generate_vocoder_features": (".spectral", "generate_vocoder_features"),
    "project_lock_in_phasor": (".spectral", "project_lock_in_phasor"),
    "shift_channel_lag_fourier": (".spectral", "shift_channel_lag_fourier"),
    "smooth_spatial_lock_in_xy": (".spectral", "smooth_spatial_lock_in_xy"),
    "unmix_dual_phase": (".spectral", "unmix_dual_phase"),
    # compartments
    "build_boundary_shells": (".compartments", "build_boundary_shells"),
    "build_erosion_cascade": (".compartments", "build_erosion_cascade"),
    "build_nuclear_compartments": (".compartments", "build_nuclear_compartments"),
    "compute_boundary_profile": (".compartments", "compute_boundary_profile"),
    "compute_compartment_qc_metrics": (".compartments", "compute_compartment_qc_metrics"),
    "compute_mask_geometry": (".compartments", "compute_mask_geometry"),
    "compute_signed_boundary_distance": (".compartments", "compute_signed_boundary_distance"),
    "extract_fm_maps_from_fft": (".compartments", "extract_fm_maps_from_fft"),
    "segment_fm_barcodes": (".compartments", "segment_fm_barcodes"),
    "segment_fm_barcodes_timeseries": (".compartments", "segment_fm_barcodes_timeseries"),
    "segment_isofreq_objects": (".compartments", "segment_isofreq_objects"),
    "segment_isofreq_objects_3d": (".compartments", "segment_isofreq_objects_3d"),
    "segment_oscillatory_foreground": (".compartments", "segment_oscillatory_foreground"),
    "track_fm_barcodes": (".compartments", "track_fm_barcodes"),
    "track_isofreq_domains_4d": (".compartments", "track_isofreq_domains_4d"),
    # runner, stages, workflows, zstack, large_data
    "run_pipeline": (".runner", "run_pipeline"),
    "execute_stages_on_zarr": (".runner", "execute_stages_on_zarr"),
    "PipelineCancelledError": (".runner", "PipelineCancelledError"),
    "list_pipeline_stages": (".stages", "list_pipeline_stages"),
    "list_workflow_templates": (".workflows", "list_workflow_templates"),
    "write_workflow_template": (".workflows", "write_workflow_template"),
    "reduce_z_stack": (".zstack", "reduce_z_stack"),
    "project_spectral_across_z": (".zstack", "project_spectral_across_z"),
    "compute_z_focus_weights": (".zstack", "compute_z_focus_weights"),
    "convert_to_t_chunked_zarr": (".large_data", "convert_to_t_chunked_zarr"),
    "process_t_chunked_zarr": (".large_data", "process_t_chunked_zarr"),
    # utils
    "normalize_dims": (".utils", "normalize_dims"),
    "downsample": (".utils", "downsample"),
    "normalize_histogram": (".utils", "normalize_histogram"),
    "convolve_along_timeseries": (".utils", "convolve_along_timeseries"),
    "corr_along_axis": (".utils", "corr_along_axis"),
    "hann_image_series": (".utils", "hann_image_series"),
    "scatter_mean_std": (".utils", "scatter_mean_std"),
    "savgol_detrend_1d": (".utils", "savgol_detrend_1d"),
    "savgol_smooth_1d": (".utils", "savgol_smooth_1d"),
    "traces_to_4d": (".utils", "traces_to_4d"),
    "traces_from_4d": (".utils", "traces_from_4d"),
    # analysis
    "extract_single_cell_data": (".analysis", "extract_single_cell_data"),
    "extract_roi_timeseries": (".analysis", "extract_roi_timeseries"),
    "create_dataframe": (".analysis", "create_dataframe"),
    "reshape_to_longform": (".analysis", "reshape_to_longform"),
    # viz & viz3d
    "color_by_axis": (".viz", "color_by_axis"),
    "patch_napari_for_torch": (".viz", "patch_napari_for_torch"),
    "map_data_onto_mask": (".viz", "map_data_onto_mask"),
    "plot_fm_barcode": (".viz", "plot_fm_barcode"),
    "plot_trace_kymograph": (".viz", "plot_trace_kymograph"),
    "plot_manifold_portrait": (".viz", "plot_manifold_portrait"),
    "render_optical_slice_fm": (".viz3d", "render_optical_slice_fm"),
    "render_volumetric_raycast": (".viz3d", "render_volumetric_raycast"),
    "render_volumetric_wave_movie": (".viz3d", "render_volumetric_wave_movie"),
    "generate_qc_report": (".qc_report", "generate_qc_report"),
    # phase & spatial
    "phase_velocity": (".phase", "phase_velocity"),
    "winding_number": (".phase", "winding_number"),
    "crop_zarr_from_masks": (".spatial", "crop_zarr_from_masks"),
    "paint_masks_with_property": (".spatial", "paint_masks_with_property"),
}

# Backwards-compatible lazy aliases for workflow/poster/legacy symbols moved out of top-level __all__
_COMPAT_EXPORTS: dict[str, tuple[str, str | None]] = {
    "EpochSpec": (".metadata", "EpochSpec"),
    "rasterize_dmd_rois": (".workflows.opto_triage", "rasterize_dmd_rois"),
    "compute_piecewise_coupled_cwt": (".workflows.coupling", "compute_piecewise_coupled_cwt"),
    "save_volumetric_showcase_card": (".viz3d", "save_volumetric_showcase_card"),
    "save_volumetric_wave_montage": (".viz3d", "save_volumetric_wave_montage"),
    "experimental": (".experimental", None),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level submodules, exports, and compatibility aliases (PEP 562)."""
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    spec = _LAZY_EXPORTS.get(name) or _COMPAT_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        mod = importlib.import_module(mod_name, __name__)
        val = mod if attr_name is None else getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose all lazy public exports for interactive tab completion and dir(cellstream)."""
    return sorted(set(globals().keys()) | set(__all__))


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
    "configs",
    "datasets",
    "manifolds",
    "workflows",
    "stages",
    "phase",
    "pixels",
    "qc_report",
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
    "canonicalize_cell_table",
    "read_cell_table",
    "resolve_column_alias",
    "to_legacy_columns",
    "VocoderConfig",
    "LockInConfig",
    "FMSegmentConfig",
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
    "generate_qc_report",
    "winding_number",
    "crop_zarr_from_masks",
    "paint_masks_with_property",
]
