"""
cellstream.stages

Composable Zarr-backed pipeline stages for declarative `.toml` workflows
and custom Python stage hooks (`type = "custom"`), unified under the
`@register_stage` single-source-of-truth registry.
"""

from __future__ import annotations

from .registry import (
    _AUTO_SEGMENT_KWARGS,
    ALL_REGISTERED_STAGE_KEYS,
    DATASET_ZARR_JOBS,
    JOB_DISPATCH,
    OPTIONAL_MASKS_JOBS,
    STAGE_CATALOG,
    STAGE_PARAM_SPECS,
    STAGE_REGISTRY,
    PipelineCancelledError,
    StageSpec,
    _build_and_save_domain_table,
    _clean_stem,
    _get_active_timeseries,
    _is_zarr_store_dir,
    _open_group_rw,
    _read_acq_meta,
    _read_zarr_np,
    _resolve_output_dir,
    _resolve_table_path,
    _write_acq_meta,
    _write_zarr_array,
    iter_zarr_stores,
    list_pipeline_stages,
    register_external_stage,
    register_stage,
)

# Register stages whose implementations live in sibling modules (preserving catalog order)
register_external_stage(
    "manifest",
    category="Ingest & Restore",
    folder_target=("cellstream.metadata", "build_folder_manifest"),
    reads=["raw files/folders (.nd2, .tif, .zarr, SPIM)"],
    writes=["manifest.parquet"],
    key_params=["images", "masks", "output"],
    description="Scan a microscopy folder into a metadata/timing/calibration manifest without loading pixel arrays.",
    params={"images_directory", "masks_directory", "recursive", "extensions", "output_path", "dataframe_output_path"},
    optional_masks=True,
)

from .ingest import run_ingest_stage, run_lag_align_stage, run_register_stage

register_external_stage(
    "preprocess",
    category="Ingest & Restore",
    folder_target=("cellstream.preprocess", "process_folder_preprocess"),
    zarr_target=("cellstream.preprocess", "process_zarr_store"),
    reads=["raw files or raw_timeseries"],
    writes=["<stem>.zarr/processed", "cells/ (optional)"],
    key_params=["downsample_by", "normalize_histogram", "register", "mean_center", "crop_zarrs"],
    description="Preprocess raw folders or existing Zarr stores (downsample, normalize histogram, register, mean center).",
    params={
        "images_directory", "masks_directory", "zarr_path", "downsample_by",
        "normalize_histogram", "normalize_histogram_flag", "register", "reg_channel",
        "mean_center", "crop_zarrs", "crop_output_dir", "output", "crop_output_path", "z_policy",
    },
)

from .segmentation import (
    run_coherence_stage,
    run_compartments_stage,
    run_crop_cells_stage,
    run_segment_domains_stage,
    run_track_4d_stage,
)
from .spectral import (
    _agg_2d_scalar,
    run_coupled_cwt_stage,
    run_dual_phase_unmix_stage,
    run_manifold_stage,
    run_stft_stage,
    run_vocoder_stage,
    run_windowed_vocoder_stage,
)

register_external_stage(
    "fft",
    category="Spectral & Coupling",
    folder_target=("cellstream.fft", "process_folder_cellstreams"),
    zarr_target=("cellstream.fft", "process_zarr_store"),
    reads=["raw files or processed/raw_timeseries"],
    writes=["fft features", "cells/ crops (optional)"],
    key_params=["carrier_channel", "cutoff_frequency_bin", "crop_zarrs"],
    description="Run pixel-wise or single-cell Fast Fourier Transform feature extraction.",
    params={
        "images_directory", "masks_directory", "zarr_path", "dataframe_output_path", "output",
        "force", "process_full_field", "min_area", "cutoff_frequency_bin", "max_bin", "batch_size",
        "device", "use_gpu", "carrier_channel", "channel_names", "threshold_cutoffs",
        "return_fft_features", "fft_features_to_process", "downsample_by", "normalize_histogram",
        "detrend_degree", "window", "window_mode", "vocoder", "peak_method", "sampling", "dt_s",
        "min_freq_mhz", "max_freq_mhz", "main_lobe_exclusion_bins", "subwindow_frac",
        "demodulate_envelope", "compensate_channel_delays", "lock_in", "return_lock_in_phase",
        "phase_mode", "phase_offset_deg", "phase_offset_rad", "phase_offset_sec", "spatial_weight",
        "lock_in_smooth_px", "crop_zarrs", "crop_output_path", "crop_output_dir", "crop_kwargs",
        "min_mask_size", "save_full_field", "save_full_spectra", "save_spectra", "save_cell_table",
        "save_cell_traces", "save_processed_timeseries", "save_raw_timeseries", "return_masks",
        "show_progress", "z_policy",
    } | _AUTO_SEGMENT_KWARGS,
    optional_masks=True,
)

register_external_stage(
    "cwt",
    category="Spectral & Coupling",
    folder_target=("cellstream.cwt", "process_folder_cwt_cellstreams"),
    zarr_target=("cellstream.cwt", "process_zarr_store"),
    reads=["raw files or processed/raw_timeseries"],
    writes=["cwt features", "cells/ crops (optional)"],
    key_params=["carrier_channel", "min_freq_mhz", "max_freq_mhz", "min_scale", "max_scale", "crop_zarrs"],
    description="Run pixel-wise or single-cell continuous wavelet transform feature extraction.",
    params={
        "images_directory", "masks_directory", "zarr_path", "dataframe_output_path", "output",
        "force", "process_full_field", "min_area", "min_scale", "max_scale", "scales",
        "min_freq_mhz", "max_freq_mhz", "num_filter_banks", "normalize_amplitudes", "blocks",
        "batch_chunk", "use_gpu", "device", "bank_method", "downsample_by", "normalize_histogram",
        "mean_center", "carrier_channel", "channel_names", "channel_outputs", "channel_delays_s",
        "compensate_channel_delays", "sampling", "dt_s", "temporal_stride", "detrend_window",
        "detrend", "detrend_window_s", "savgol_polyorder", "fg_only", "fg_stride", "freq_unit",
        "split_at", "segments", "wavelet", "nv", "l1_norm", "padtype", "lock_in",
        "return_lock_in_phase", "phase_mode", "phase_offset_deg", "phase_offset_rad",
        "phase_offset_sec", "spatial_weight", "lock_in_smooth_frames", "lock_in_smooth_px",
        "nan_for_missing", "crop_zarrs", "crop_output_path", "crop_output_dir", "crop_kwargs",
        "min_mask_size", "save_full_field", "save_cell_table", "save_processed_timeseries",
        "save_raw_timeseries", "return_masks", "show_progress", "z_policy",
    } | _AUTO_SEGMENT_KWARGS,
    optional_masks=True,
)

register_external_stage(
    "pixels",
    category="Spectral & Coupling",
    folder_target=("cellstream.pixels", "batch_profile_pixels"),
    reads=["raw files"],
    writes=["pixel_profiles.parquet"],
    key_params=["filter_channel", "min_freq_mhz", "max_freq_mhz"],
    description="Profile encoding landscapes and oscillatory spectral statistics across pixels.",
    params={
        "file_paths", "channel_names", "c_val", "min_bin", "max_bin", "filter_method",
        "carrier_channel", "peak_constraint", "register_images", "registration_kwargs",
        "device", "max_fft_bin", "fft_batch_size", "show_progress", "use_gpu", "dataframe_output_path",
    },
    optional_masks=True,
)

register_external_stage(
    "phase",
    category="Post-Analysis & Tracking",
    zarr_target=("cellstream.phase", "process_zarr_store"),
    reads=["cells/*/phase", "cells/*/mask"],
    writes=["cells/*/flow/*", "cells/*/defects/*", "<stem>_phase_features.parquet"],
    key_params=["ftle_integration_time", "smooth_sigma", "defect_window_size", "phase_features_to_process"],
    description="Compute topological phase defects, wave velocity, Forward/Backward FTLE, and streamlines on cell crops.",
    params={
        "zarr_path", "force", "device", "use_gpu", "ftle_integration_time", "smooth_sigma",
        "defect_window_size", "phase_features_to_process", "stream_particles", "stream_decay",
        "stream_inject_rate", "use_mask",
    },
)

register_external_stage(
    "coupling",
    category="Workflow",
    folder_target=("cellstream.workflows", "run_carrier_coupling_workflow"),
    params={
        "images_directory", "masks_directory", "output", "carrier_channel", "signal_channels",
        "channel_names", "channel_delays_s", "min_freq_mhz", "max_freq_mhz", "num_scales",
        "morlet_w", "coupling_mode", "phase_mode", "spatial_weight", "lock_in_smooth_frames",
        "register", "temporal_block_s", "auto_detect_perturbation", "split_window_s",
        "pre_end_frame", "post_start_frame", "control_pattern", "fp_alpha", "min_run_frames",
        "min_area_px", "downsample_by", "z_policy", "save_traces", "dataframe_output_path", "device",
    },
    optional_masks=True,
    in_catalog=False,
)

register_external_stage(
    "opto_triage",
    category="Workflow",
    folder_target=("cellstream.workflows", "run_opto_triage_workflow"),
    params={
        "images_directory", "masks_directory", "output", "carrier_channel", "cargo_channel",
        "min_freq_mhz", "max_freq_mhz", "register", "drift_threshold_px", "temporal_block_s",
        "target_stream_dt_s", "downsample_large_px", "guard_dilation_px", "epochs_override",
        "dmd_roi_override", "z_thresh", "min_area_px", "z_policy", "dataframe_output_path", "device",
    },
    optional_masks=True,
    in_catalog=False,
)

register_external_stage(
    "navigator",
    category="Workflow",
    folder_target=("cellstream.workflows", "run_wave_navigator_workflow"),
    params={
        "images_directory", "masks_directory", "whole_cell_masks_directory", "output",
        "carrier_channel", "secondary_channel", "window_s", "step_s", "min_freq_mhz",
        "max_freq_mhz", "demodulate_envelope", "window_mode", "z_thresh", "min_area_px",
        "z_policy", "downsample_by", "prefetch", "dataframe_output_path", "device",
    },
    optional_masks=True,
    in_catalog=False,
)

register_external_stage(
    "volumetric_3d",
    category="Workflow",
    folder_target=("cellstream.workflows", "run_volumetric_3d_workflow"),
    zarr_target=("cellstream.workflows", "run_volumetric_3d_workflow"),
    params={
        "images_directory", "masks_directory", "output", "carrier_channel", "responder_channel",
        "min_freq_mhz", "max_freq_mhz", "dark_offset_au", "auto_crop_tissue", "crop_margin_px",
        "pool_xy", "t_stride", "register", "temporal_block_s", "reg_upsample_factor",
        "align_channel_lag", "export_imagej_hyperstack", "export_imagej_hyperstack_tif",
        "write_ijm", "save_registered_zarr", "save_spectral_zarr", "segment_isofreq",
        "z_thresh", "freq_cliff_mhz", "node_bridge_um", "min_voxels", "max_domain_radius_um",
        "track_domains_4d", "window_s", "step_s", "quantify_coupling", "fdr_alpha",
        "min_burst_cycles", "render_showcase", "max_grid_size", "dataframe_output_path", "device",
    },
    optional_masks=True,
    dataset_zarr=True,
    in_catalog=False,
)

from .viz import run_export_hyperstack_stage, run_qc_report_stage, run_viz3d_stage
from .custom import _load_python_callable, run_custom_stage

__all__ = [
    "ALL_REGISTERED_STAGE_KEYS",
    "DATASET_ZARR_JOBS",
    "JOB_DISPATCH",
    "OPTIONAL_MASKS_JOBS",
    "PipelineCancelledError",
    "STAGE_CATALOG",
    "STAGE_PARAM_SPECS",
    "STAGE_REGISTRY",
    "StageSpec",
    "iter_zarr_stores",
    "list_pipeline_stages",
    "register_external_stage",
    "register_stage",
    "run_coherence_stage",
    "run_compartments_stage",
    "run_coupled_cwt_stage",
    "run_crop_cells_stage",
    "run_custom_stage",
    "run_dual_phase_unmix_stage",
    "run_export_hyperstack_stage",
    "run_ingest_stage",
    "run_lag_align_stage",
    "run_manifold_stage",
    "run_qc_report_stage",
    "run_register_stage",
    "run_segment_domains_stage",
    "run_stft_stage",
    "run_track_4d_stage",
    "run_viz3d_stage",
    "run_vocoder_stage",
    "run_windowed_vocoder_stage",
]
