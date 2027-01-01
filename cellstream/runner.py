"""
cellstream.runner

TOML job configuration loader, parser, and sequential pipeline execution engine.
"""

from __future__ import annotations

import difflib
import glob
import importlib
import inspect
import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # Handled with explicit error if called

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# Registry of supported job types and their underlying module functions
JOB_DISPATCH = {
    "manifest": {
        "folder": ("cellstream.metadata", "build_folder_manifest"),
        "zarr": None,
    },
    "ingest": {
        "folder": ("cellstream.stages", "run_ingest_stage"),
        "zarr": None,
    },
    "preprocess": {
        "folder": ("cellstream.preprocess", "process_folder_preprocess"),
        "zarr": ("cellstream.preprocess", "process_zarr_store"),
    },
    "lag_align": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_lag_align_stage"),
    },
    "register": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_register_stage"),
    },
    "register_3d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_register_stage"),
    },
    "compartments": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_compartments_stage"),
    },
    "segment_domains": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_segment_domains_stage"),
    },
    "fft": {
        "folder": ("cellstream.fft", "process_folder_cellstreams"),
        "zarr": ("cellstream.fft", "process_zarr_store"),
    },
    "cwt": {
        "folder": ("cellstream.cwt", "process_folder_cwt_cellstreams"),
        "zarr": ("cellstream.cwt", "process_zarr_store"),
    },
    "stft": {
        "folder": ("cellstream.stft", "process_folder_stft_cellstreams"),
        "zarr": ("cellstream.stages", "run_stft_stage"),
    },
    "dual_phase_unmix": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_dual_phase_unmix_stage"),
    },
    "phase": {
        "folder": None,
        "zarr": ("cellstream.phase", "process_zarr_store"),
    },
    "pixels": {
        "folder": ("cellstream.pixels", "batch_profile_pixels"),
        "zarr": None,
    },
    "coupling": {
        "folder": ("cellstream.workflows", "run_carrier_coupling_workflow"),
        "zarr": None,
    },
    "opto_triage": {
        "folder": ("cellstream.workflows", "run_opto_triage_workflow"),
        "zarr": None,
    },
    "vocoder": {
        "folder": ("cellstream.workflows", "run_vocoder_atlas_workflow"),
        "zarr": ("cellstream.stages", "run_vocoder_stage"),
    },
    "windowed_vocoder": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_windowed_vocoder_stage"),
    },
    "coupled_cwt": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_coupled_cwt_stage"),
    },
    "track_4d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_track_4d_stage"),
    },
    "manifold": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_manifold_stage"),
    },
    "coherence": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_coherence_stage"),
    },
    "crop_cells": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_crop_cells_stage"),
    },
    "viz3d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_viz3d_stage"),
    },
    "export_hyperstack": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_export_hyperstack_stage"),
    },
    "navigator": {
        "folder": ("cellstream.workflows", "run_wave_navigator_workflow"),
        "zarr": None,
    },
    "volumetric_3d": {
        "folder": ("cellstream.workflows", "run_volumetric_3d_workflow"),
        "zarr": ("cellstream.workflows", "run_volumetric_3d_workflow"),
    },
    "custom": {
        "folder": ("cellstream.stages", "run_custom_stage"),
        "zarr": ("cellstream.stages", "run_custom_stage"),
    },
}

OPTIONAL_MASKS_JOBS = {
    "manifest",
    "ingest",
    "fft",
    "cwt",
    "stft",
    "pixels",
    "coupling",
    "opto_triage",
    "vocoder",
    "navigator",
    "volumetric_3d",
    "custom",
}

DATASET_ZARR_JOBS = {"volumetric_3d", "manifold", "custom"}

# Runner-level keys accepted in [defaults] (and routed by the pipeline runner)
GLOBAL_RUNNER_KEYS: Set[str] = {
    "images",
    "masks",
    "whole_cell_masks",
    "whole_cell_masks_directory",
    "input",
    "output",
    "output_mode",
    "keep_raw_timeseries",
    "use_gpu",
    "device",
    "carrier_channel",
    "z_policy",
    "dt_s",
    "voxel_um",
    "channel_names",
    "include_glob",
    "exclude_glob",
    "recursive",
    "mask_pattern",
    "merge_tables",
    "sample_sheet",
    "split_positions",
    "preset",
}

# Meta/routing keys allowed directly on any [[jobs]] entry
JOB_META_KEYS: Set[str] = {
    "type",
    "name",
    "enabled",
    "images",
    "masks",
    "whole_cell_masks",
    "whole_cell_masks_directory",
    "input",
    "output",
    "_implicit",
}

# Deprecated legacy parameter aliases routed to canonical names with DeprecationWarning
LEGACY_PARAM_ALIASES: Dict[str, str] = {
    "carrier_index": "carrier_channel",
    "filter_channel": "carrier_channel",
    "d_channel": "carrier_channel",
    "return_lock_in": "lock_in",
    "carrier_lock_outputs": "lock_in",
}

# Common auto-segmentation kwargs accepted by fft/cwt/stft pipelines
_AUTO_SEGMENT_KWARGS: Set[str] = {
    "auto_segment",
    "save_auto_masks",
    "save_auto_masks_dir",
    "save_masks_path",
    "z_thresh",
    "freq_cliff_mhz",
    "node_bridge_px",
    "node_bridge_um",
    "min_area_px",
    "min_voxels",
    "max_domain_radius_px",
    "max_domain_radius_um",
    "min_object_radius_px",
    "fill_holes",
    "rag_merge",
    "merge_harmonics",
    "pixel_um",
    "voxel_um",
}

# Declarative allowlist of accepted parameter keys for every registered JOB_DISPATCH stage.
# Covers both strict-signature stages and the 12 **kwargs-accepting dispatch targets.
STAGE_PARAM_SPECS: Dict[str, Set[str]] = {
    "manifest": {
        "images_directory",
        "masks_directory",
        "recursive",
        "extensions",
        "output_path",
        "dataframe_output_path",
    },
    "ingest": {
        "images_directory",
        "masks_directory",
        "whole_cell_masks_directory",
        "output",
        "z_policy",
        "downsample_by",
        "t_stride",
        "channels",
        "auto_crop_tissue",
        "margin_xy_px",
        "dark_offset_percentile",
        "pool_xy",
        "normalize_histogram",
        "normalize_histogram_flag",
        "mean_center",
    },
    "preprocess": {
        "images_directory",
        "masks_directory",
        "zarr_path",
        "downsample_by",
        "normalize_histogram",
        "normalize_histogram_flag",
        "register",
        "reg_channel",
        "mean_center",
        "crop_zarrs",
        "crop_output_dir",
        "output",
        "crop_output_path",
        "z_policy",
    },
    "lag_align": {
        "zarr_path",
        "output",
        "channel_delays_s",
        "align_to_channel",
        "carrier_channel",
    },
    "register": {
        "zarr_path",
        "output",
        "reg_channel",
        "registration_mode",
        "temporal_block_s",
        "smooth_sigma_frames",
        "drift_threshold_px",
        "drift_threshold_vox",
        "max_shift_px",
        "suppress_col_fpn",
        "upsample_factor",
    },
    "register_3d": {
        "zarr_path",
        "output",
        "reg_channel",
        "registration_mode",
        "temporal_block_s",
        "smooth_sigma_frames",
        "drift_threshold_px",
        "drift_threshold_vox",
        "max_shift_px",
        "suppress_col_fpn",
        "upsample_factor",
    },
    "compartments": {
        "zarr_path",
        "output",
        "compartment_mode",
        "guard_dilation_px",
        "annulus_width_px",
        "core_erosion_px",
        "fallback_core_px",
        "erosions_px",
        "dmd_guard_dilation_px",
        "min_area_px",
    },
    "segment_domains": {
        "zarr_path",
        "output",
        "segment_method",
        "carrier_channel",
        "e_channel",
        "z_thresh",
        "freq_cliff_mhz",
        "min_area_px",
        "min_voxels",
        "node_bridge_px",
        "node_bridge_um",
        "max_domain_radius_px",
        "max_domain_radius_um",
        "min_object_radius_px",
        "fill_holes",
        "rag_merge",
        "save_masks_tif",
        "fallback_foreground",
        "save_cell_traces",
        "use_gpu",
    },
    "fft": {
        "images_directory",
        "masks_directory",
        "zarr_path",
        "dataframe_output_path",
        "output",
        "force",
        "process_full_field",
        "min_area",
        "cutoff_frequency_bin",
        "max_bin",
        "batch_size",
        "device",
        "use_gpu",
        "carrier_channel",
        "channel_names",
        "threshold_cutoffs",
        "return_fft_features",
        "fft_features_to_process",
        "downsample_by",
        "normalize_histogram",
        "detrend_degree",
        "window",
        "window_mode",
        "vocoder",
        "peak_method",
        "sampling",
        "dt_s",
        "min_freq_mhz",
        "max_freq_mhz",
        "main_lobe_exclusion_bins",
        "subwindow_frac",
        "demodulate_envelope",
        "compensate_channel_delays",
        "lock_in",
        "return_lock_in_phase",
        "phase_mode",
        "phase_offset_deg",
        "phase_offset_rad",
        "phase_offset_sec",
        "spatial_weight",
        "lock_in_smooth_px",
        "crop_zarrs",
        "crop_output_path",
        "crop_output_dir",
        "crop_kwargs",
        "min_mask_size",
        "save_full_field",
        "save_full_spectra",
        "save_spectra",
        "save_cell_table",
        "save_cell_traces",
        "save_processed_timeseries",
        "save_raw_timeseries",
        "return_masks",
        "show_progress",
        "z_policy",
    }
    | _AUTO_SEGMENT_KWARGS,
    "cwt": {
        "images_directory",
        "masks_directory",
        "zarr_path",
        "dataframe_output_path",
        "output",
        "force",
        "process_full_field",
        "min_area",
        "min_scale",
        "max_scale",
        "scales",
        "min_freq_mhz",
        "max_freq_mhz",
        "num_filter_banks",
        "normalize_amplitudes",
        "blocks",
        "batch_chunk",
        "use_gpu",
        "device",
        "bank_method",
        "downsample_by",
        "normalize_histogram",
        "mean_center",
        "carrier_channel",
        "channel_names",
        "channel_outputs",
        "channel_delays_s",
        "compensate_channel_delays",
        "sampling",
        "dt_s",
        "temporal_stride",
        "detrend_window",
        "detrend",
        "detrend_window_s",
        "savgol_polyorder",
        "fg_only",
        "fg_stride",
        "freq_unit",
        "split_at",
        "segments",
        "wavelet",
        "nv",
        "l1_norm",
        "padtype",
        "lock_in",
        "return_lock_in_phase",
        "phase_mode",
        "phase_offset_deg",
        "phase_offset_rad",
        "phase_offset_sec",
        "spatial_weight",
        "lock_in_smooth_frames",
        "lock_in_smooth_px",
        "nan_for_missing",
        "crop_zarrs",
        "crop_output_path",
        "crop_output_dir",
        "crop_kwargs",
        "min_mask_size",
        "save_full_field",
        "save_cell_table",
        "save_processed_timeseries",
        "save_raw_timeseries",
        "return_masks",
        "show_progress",
        "z_policy",
    }
    | _AUTO_SEGMENT_KWARGS,
    "stft": {
        "images_directory",
        "masks_directory",
        "zarr_path",
        "dataframe_output_path",
        "output",
        "carrier_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "min_bin",
        "max_bin",
        "n_fft",
        "win_length",
        "hop_length",
        "window",
        "detrend_window",
        "num_filter_banks",
        "normalize_amplitudes",
        "blocks",
        "bank_method",
        "use_gpu",
        "downsample_by",
        "mean_center",
        "normalize_histogram",
        "channel_names",
        "channel_outputs",
        "channel_delays_s",
        "compensate_channel_delays",
        "sampling",
        "dt_s",
        "freq_unit",
        "lock_in",
        "phase_mode",
        "phase_offset_deg",
        "phase_offset_rad",
        "phase_offset_sec",
        "spatial_weight",
        "lock_in_smooth_frames",
        "lock_in_smooth_px",
        "min_area",
        "crop_zarrs",
        "crop_output_path",
        "crop_output_dir",
        "crop_kwargs",
        "save_full_field",
        "save_processed_timeseries",
        "save_raw_timeseries",
        "return_masks",
        "show_progress",
        "z_policy",
    }
    | _AUTO_SEGMENT_KWARGS,
    "dual_phase_unmix": {
        "zarr_path",
        "output",
        "source",
        "readout_channel",
        "seat_1_angle_deg",
        "seat_2_source",
        "seat_2_angle_deg",
        "seat_2_channel",
        "seat_2_offset_deg",
        "min_sep_deg",
        "save_pixel_maps",
        "save_cell_traces",
        "use_gpu",
    },
    "phase": {
        "zarr_path",
        "force",
        "device",
        "use_gpu",
        "ftle_integration_time",
        "smooth_sigma",
        "defect_window_size",
        "phase_features_to_process",
        "stream_particles",
        "stream_decay",
        "stream_inject_rate",
        "use_mask",
    },
    "pixels": {
        "file_paths",
        "channel_names",
        "c_val",
        "min_bin",
        "max_bin",
        "filter_method",
        "carrier_channel",
        "peak_constraint",
        "register_images",
        "registration_kwargs",
        "device",
        "max_fft_bin",
        "fft_batch_size",
        "show_progress",
        "use_gpu",
        "dataframe_output_path",
    },
    "coupling": {
        "images_directory",
        "masks_directory",
        "output",
        "carrier_channel",
        "signal_channels",
        "channel_names",
        "channel_delays_s",
        "min_freq_mhz",
        "max_freq_mhz",
        "num_scales",
        "morlet_w",
        "coupling_mode",
        "phase_mode",
        "spatial_weight",
        "lock_in_smooth_frames",
        "register",
        "temporal_block_s",
        "auto_detect_perturbation",
        "split_window_s",
        "pre_end_frame",
        "post_start_frame",
        "control_pattern",
        "fp_alpha",
        "min_run_frames",
        "min_area_px",
        "downsample_by",
        "z_policy",
        "save_traces",
        "dataframe_output_path",
        "device",
    },
    "opto_triage": {
        "images_directory",
        "masks_directory",
        "output",
        "carrier_channel",
        "cargo_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "register",
        "drift_threshold_px",
        "temporal_block_s",
        "target_stream_dt_s",
        "downsample_large_px",
        "guard_dilation_px",
        "epochs_override",
        "dmd_roi_override",
        "z_thresh",
        "min_area_px",
        "z_policy",
        "dataframe_output_path",
        "device",
    },
    "vocoder": {
        "images_directory",
        "masks_directory",
        "zarr_path",
        "output",
        "carrier_channel",
        "e_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "demodulate_envelope",
        "window_mode",
        "register",
        "z_thresh",
        "e_z_thresh",
        "segment_isofreq",
        "freq_cliff_mhz",
        "min_area_px",
        "reference_pattern",
        "manifold_bins",
        "coherence_radius_um",
        "downsample_by",
        "z_policy",
        "save_pixel_table",
        "dataframe_output_path",
        "device",
        "lock_in",
        "phase_mode",
        "phase_offset_sec",
        "phase_offset_rad",
        "lock_in_smooth_px",
        "compact",
        "include_diagnostics",
    },
    "windowed_vocoder": {
        "zarr_path",
        "output",
        "carrier_channel",
        "secondary_channel",
        "window_s",
        "step_s",
        "min_freq_mhz",
        "max_freq_mhz",
        "demodulate_envelope",
        "window_mode",
        "z_thresh",
        "min_voxels",
        "freq_cliff_mhz",
        "device",
    },
    "coupled_cwt": {
        "zarr_path",
        "output",
        "coupling_mode",
        "mask_key",
        "carrier_channel",
        "responder_channel",
        "signal_channels",
        "min_freq_mhz",
        "max_freq_mhz",
        "num_scales",
        "morlet_w",
        "auto_detect_perturbation",
        "stim_frame",
        "fp_alpha",
        "fdr_alpha",
        "min_run_frames",
        "min_burst_cycles",
        "min_z_floor",
        "min_r_floor",
        "save_wave_channels",
        "device",
    },
    "track_4d": {
        "zarr_path",
        "output",
        "max_disp_um",
        "max_df_mhz",
        "max_gap_windows",
        "window_s",
        "step_s",
        "carrier_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "z_thresh",
        "min_voxels",
        "device",
    },
    "manifold": {
        "zarr_path",
        "output",
        "x_col",
        "y_col",
        "target_col",
        "reference_pattern",
        "manifold_bins",
        "smooth_sigma",
    },
    "coherence": {
        "zarr_path",
        "output",
        "coherence_radius_um",
        "freq_col",
        "stoich_col",
        "min_stoich_diff",
    },
    "crop_cells": {
        "zarr_path",
        "output",
        "include_analytic_phase",
        "carrier_channel",
        "min_mask_size",
        "padding_fraction",
        "min_padding_px",
    },
    "viz3d": {
        "zarr_path",
        "output",
        "modes",
        "mode",
        "azimuth_deg",
        "elevation_deg",
        "cutaway_deg",
        "z_min",
        "max_grid_size",
        "title",
        "carrier_channel",
        "responder_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "wave_cmap",
        "start_frame",
        "frame_stride",
    },
    "export_hyperstack": {
        "zarr_path",
        "output",
        "source_key",
        "write_ijm",
        "channel_luts",
    },
    "navigator": {
        "images_directory",
        "masks_directory",
        "whole_cell_masks_directory",
        "output",
        "carrier_channel",
        "secondary_channel",
        "window_s",
        "step_s",
        "min_freq_mhz",
        "max_freq_mhz",
        "demodulate_envelope",
        "window_mode",
        "z_thresh",
        "min_area_px",
        "z_policy",
        "downsample_by",
        "prefetch",
        "dataframe_output_path",
        "device",
    },
    "volumetric_3d": {
        "images_directory",
        "masks_directory",
        "output",
        "carrier_channel",
        "responder_channel",
        "min_freq_mhz",
        "max_freq_mhz",
        "dark_offset_au",
        "auto_crop_tissue",
        "crop_margin_px",
        "pool_xy",
        "t_stride",
        "register",
        "temporal_block_s",
        "reg_upsample_factor",
        "align_channel_lag",
        "export_imagej_hyperstack",
        "export_imagej_hyperstack_tif",
        "write_ijm",
        "save_registered_zarr",
        "save_spectral_zarr",
        "segment_isofreq",
        "z_thresh",
        "freq_cliff_mhz",
        "node_bridge_um",
        "min_voxels",
        "max_domain_radius_um",
        "track_domains_4d",
        "window_s",
        "step_s",
        "quantify_coupling",
        "fdr_alpha",
        "min_burst_cycles",
        "render_showcase",
        "max_grid_size",
        "dataframe_output_path",
        "device",
    },
    "custom": {
        "callable",
        "zarr_path",
        "images_directory",
        "masks_directory",
        "output",
        "table_name",
        "dataframe_output_path",
    },
}

ALL_REGISTERED_STAGE_KEYS: Set[str] = set().union(*STAGE_PARAM_SPECS.values())


def _inspect_custom_callable_params(callable_spec: Any) -> Optional[Set[str]]:
    """
    Inspect a `type = "custom"` callable's parameter names when loadable.

    Returns ``None`` if the callable accepts ``**kwargs`` or cannot be loaded yet
    (e.g., a script path that has not been created yet), or a ``set`` of explicit
    accepted parameter names otherwise.
    """
    if not isinstance(callable_spec, str) or not callable_spec.strip():
        return None
    try:
        from .stages import _load_python_callable

        fn = _load_python_callable(callable_spec)
        sig = inspect.signature(fn)
    except Exception:
        return None

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return set(sig.parameters.keys())


def get_stage_allowed_params(
    job_type: str,
    job_dict: Optional[Dict[str, Any]] = None,
) -> Optional[Set[str]]:
    """
    Return the set of accepted parameter keys for ``job_type`` (excluding routing meta-keys),
    or ``None`` when an open ``type = "custom"`` callable accepts arbitrary ``**kwargs``.
    """
    jtype = str(job_type).lower()
    base = set(STAGE_PARAM_SPECS.get(jtype, set()))

    if jtype == "custom":
        if job_dict is not None and job_dict.get("callable"):
            extra = _inspect_custom_callable_params(job_dict.get("callable"))
            if extra is None:
                return None
            return base | extra
        return None

    if not base and jtype in JOB_DISPATCH:
        for mode_target in JOB_DISPATCH[jtype].values():
            if mode_target is None:
                continue
            mod = importlib.import_module(mode_target[0])
            fn = getattr(mod, mode_target[1])
            sig = inspect.signature(fn)
            base.update(
                k for k, p in sig.parameters.items() if p.kind != inspect.Parameter.VAR_KEYWORD
            )
    return base


def _format_unknown_key_error(key: str, context: str, valid_keys: Set[str]) -> str:
    """Format an actionable unknown-parameter error message with difflib typo suggestions."""
    matches = difflib.get_close_matches(key, sorted(valid_keys), n=3, cutoff=0.6)
    msg = f"Unknown parameter '{key}' in {context}."
    if matches:
        sugg = ", ".join(f"'{m}'" for m in matches)
        msg += f" Did you mean {sugg}?"
    return msg


def validate_pipeline_config(
    config: Dict[str, Any],
    *,
    allow_unknown_keys: bool = False,
) -> List[str]:
    """
    Perform two-level schema validation on a parsed pipeline configuration dictionary.

    Level 1 (`[[jobs]]`):
        Every key explicitly written in a job entry must belong to
        ``STAGE_PARAM_SPECS[job_type] | JOB_META_KEYS`` (or be a recognized legacy alias).
        Unknown keys raise ``ValueError`` with ``difflib`` suggestions unless
        ``allow_unknown_keys=True``.
    Level 2 (`[defaults]`):
        Every key in ``[defaults]`` must belong to
        ``GLOBAL_RUNNER_KEYS | ALL_REGISTERED_STAGE_KEYS`` (or legacy aliases) —
        otherwise raise ``ValueError`` with suggestions. If a valid stage key in
        ``[defaults]`` is unused by any currently *enabled* ``[[jobs]]`` entry, emit
        a non-fatal warning (never an error) so toggling ``enabled = false`` while
        debugging never breaks a config.

    Returns
    -------
    list[str]
        Non-fatal warning messages collected during validation.
    """
    warning_msgs: List[str] = []
    defaults = config.get("defaults", {}) or {}
    if not isinstance(defaults, dict):
        raise ValueError("Top-level '[defaults]' must be a TOML table/dictionary.")

    jobs = config.get("jobs", [])
    if not isinstance(jobs, list) or len(jobs) == 0:
        raise ValueError("Configuration must contain a non-empty [[jobs]] array.")

    enabled_stage_keys: Set[str] = set()
    custom_extra_keys: Set[str] = set()
    has_open_custom = False

    # Level 1: Per-job validation
    for idx, job in enumerate(jobs, start=1):
        if not isinstance(job, dict):
            raise ValueError(f"Job entry #{idx} is invalid.")
        if "type" not in job:
            raise ValueError(f"Job entry #{idx} is missing the required 'type' field.")
        job_type = str(job["type"]).lower()
        if job_type not in JOB_DISPATCH:
            valid_types = ", ".join(sorted(JOB_DISPATCH.keys()))
            matches = difflib.get_close_matches(job_type, sorted(JOB_DISPATCH.keys()), n=3, cutoff=0.6)
            sugg = f" Did you mean {', '.join(repr(m) for m in matches)}?" if matches else ""
            raise ValueError(
                f"Unknown job type '{job['type']}' in job #{idx}.{sugg} Valid types: {valid_types}"
            )

        if "enabled" in job and not isinstance(job["enabled"], bool):
            raise ValueError(
                f"Parameter 'enabled' in job #{idx} (type='{job_type}') must be a boolean (true/false)."
            )
        is_enabled = bool(job.get("enabled", True))

        stage_allowed = get_stage_allowed_params(job_type, job)
        if stage_allowed is None:
            if is_enabled:
                has_open_custom = True
            allowed_job_keys: Optional[Set[str]] = None
        else:
            if job_type == "custom":
                custom_extra_keys.update(stage_allowed - STAGE_PARAM_SPECS["custom"])
            if is_enabled:
                enabled_stage_keys.update(stage_allowed)
            allowed_job_keys = stage_allowed | JOB_META_KEYS

        for key in job:
            if key in JOB_META_KEYS:
                continue
            if key in LEGACY_PARAM_ALIASES:
                canonical = LEGACY_PARAM_ALIASES[key]
                if allowed_job_keys is None or canonical in allowed_job_keys:
                    dep_msg = (
                        f"Parameter '{key}' in job #{idx} (type='{job_type}') is deprecated; "
                        f"use '{canonical}' instead."
                    )
                    warnings.warn(dep_msg, DeprecationWarning, stacklevel=3)
                    warning_msgs.append(dep_msg)
                    continue
            if allowed_job_keys is not None and key not in allowed_job_keys:
                # Include relevant legacy alias targets in suggestions only via canonical names
                err_msg = _format_unknown_key_error(
                    key, f"job #{idx} (type='{job_type}')", allowed_job_keys - {"_implicit"}
                )
                if allow_unknown_keys:
                    warnings.warn(err_msg, UserWarning, stacklevel=3)
                    warning_msgs.append(err_msg)
                else:
                    raise ValueError(err_msg)

    # Level 2: [defaults] validation
    all_valid_default_keys = GLOBAL_RUNNER_KEYS | ALL_REGISTERED_STAGE_KEYS | custom_extra_keys
    for key in defaults:
        if key in LEGACY_PARAM_ALIASES:
            canonical = LEGACY_PARAM_ALIASES[key]
            dep_msg = f"Parameter '{key}' in [defaults] is deprecated; use '{canonical}' instead."
            warnings.warn(dep_msg, DeprecationWarning, stacklevel=3)
            warning_msgs.append(dep_msg)
            if (
                not has_open_custom
                and canonical not in GLOBAL_RUNNER_KEYS
                and canonical not in enabled_stage_keys
            ):
                unused_msg = (
                    f"Parameter '{key}' (alias for '{canonical}') in [defaults] is not used "
                    "by any currently enabled [[jobs]] entry."
                )
                warnings.warn(unused_msg, UserWarning, stacklevel=3)
                warning_msgs.append(unused_msg)
            continue

        if key not in all_valid_default_keys and not has_open_custom:
            err_msg = _format_unknown_key_error(key, "[defaults]", all_valid_default_keys)
            if allow_unknown_keys:
                warnings.warn(err_msg, UserWarning, stacklevel=3)
                warning_msgs.append(err_msg)
            else:
                raise ValueError(err_msg)
        elif key not in GLOBAL_RUNNER_KEYS and not has_open_custom and key not in enabled_stage_keys:
            unused_msg = (
                f"Parameter '{key}' in [defaults] is valid for other stages but unused by any "
                "currently enabled [[jobs]] entry."
            )
            warnings.warn(unused_msg, UserWarning, stacklevel=3)
            warning_msgs.append(unused_msg)

    return warning_msgs


def load_job_config(
    config_path: str | Path,
    *,
    validate: bool = True,
    allow_unknown_keys: bool = False,
) -> Dict[str, Any]:
    """
    Load and validate a TOML job configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the .toml file.
    validate : bool, default True
        Run two-level parameter schema validation across `[defaults]` and `[[jobs]]`.
    allow_unknown_keys : bool, default False
        If True, downgrade unknown parameter `ValueError`s to warnings.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Job configuration file not found: {config_path}")

    if tomllib is None:
        raise ImportError(
            "TOML parser not available. Please install 'tomli' (for Python < 3.11) "
            "or run on Python >= 3.11."
        )

    with open(config_path, "rb") as f:
        try:
            config = tomllib.load(f)
        except Exception as e:
            raise ValueError(f"Error parsing TOML file '{config_path}': {e}")

    if "preset" in config or (isinstance(config.get("defaults"), dict) and "preset" in config["defaults"]):
        from .workflows.templates import expand_preset_config

        config = expand_preset_config(config)

    if "jobs" not in config or not isinstance(config["jobs"], list) or len(config["jobs"]) == 0:
        raise ValueError(f"Configuration file '{config_path}' must contain a non-empty [[jobs]] array.")

    base_dir = config_path.resolve().parent
    path_keys = {
        "images",
        "masks",
        "whole_cell_masks",
        "whole_cell_masks_directory",
        "output",
        "input",
        "crop_output_path",
        "dataframe_output_path",
        "output_path",
    }

    def resolve_paths(d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if k in path_keys and isinstance(v, str):
                p = Path(v)
                if not p.is_absolute():
                    d[k] = str((base_dir / p).resolve())
            elif k == "callable" and isinstance(v, str):
                py_m = re.match(r"^(.+?\.py)(:[A-Za-z_][A-Za-z0-9_]*)?$", v.strip())
                if py_m:
                    py_p = Path(py_m.group(1))
                    if not py_p.is_absolute():
                        suffix = py_m.group(2) or ""
                        d[k] = f"{(base_dir / py_p).resolve()}{suffix}"

    if "defaults" in config and isinstance(config["defaults"], dict):
        resolve_paths(config["defaults"])

    for idx, job in enumerate(config["jobs"]):
        if not isinstance(job, dict):
            raise ValueError(f"Job entry #{idx + 1} is invalid.")
        if "type" not in job:
            raise ValueError(f"Job entry #{idx + 1} is missing the required 'type' field.")
        job_type = str(job["type"]).lower()
        if job_type not in JOB_DISPATCH:
            valid_types = ", ".join(sorted(JOB_DISPATCH.keys()))
            raise ValueError(f"Unknown job type '{job['type']}' in job #{idx + 1}. Valid types: {valid_types}")

        resolve_paths(job)

    if validate:
        validate_pipeline_config(config, allow_unknown_keys=allow_unknown_keys)

    return config


def resolve_job_params(
    job_dict: Dict[str, Any],
    defaults: Dict[str, Any],
    previous_output: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Merge global defaults with job-specific parameters and resolve execution mode.

    Parameters
    ----------
    job_dict : dict
        Job parameters from TOML.
    defaults : dict
        Global defaults dictionary from TOML.
    previous_output : str, optional
        Output path from previous job in chain (if available).

    Returns
    -------
    tuple (job_type, mode, resolved_params)
        job_type: str
        mode: str ('folder' or 'zarr')
        resolved_params: dict containing merged parameters
    """
    # Start with global defaults, then override with job-specific settings
    merged = dict(defaults)
    merged.update(job_dict)

    job_type = str(merged.pop("type")).lower()
    merged.pop("enabled", None)

    # Normalize deprecated legacy aliases while preserving stage-level precedence (job over defaults)
    carrier_aliases = ("carrier_index", "filter_channel", "d_channel")
    lock_in_aliases = ("return_lock_in", "carrier_lock_outputs")

    job_has_canonical_carrier = "carrier_channel" in job_dict
    for alias in carrier_aliases:
        if alias in job_dict and not job_has_canonical_carrier:
            merged["carrier_channel"] = job_dict[alias]
    if "carrier_channel" not in merged:
        for alias in carrier_aliases:
            if alias in merged:
                merged["carrier_channel"] = merged[alias]
                break

    job_has_canonical_lock_in = "lock_in" in job_dict
    for alias in lock_in_aliases:
        if alias in job_dict and not job_has_canonical_lock_in:
            merged["lock_in"] = job_dict[alias]
    if "lock_in" not in merged:
        for alias in lock_in_aliases:
            if alias in merged:
                merged["lock_in"] = merged[alias]
                break

    # Propagate canonical carrier_channel / lock_in to job-specific parameter names
    if "carrier_channel" in merged:
        if job_type == "fft" and "carrier_index" not in merged:
            merged["carrier_index"] = merged["carrier_channel"]
        if job_type == "pixels" and "filter_channel" not in merged:
            merged["filter_channel"] = merged["carrier_channel"]
        if job_type in ("vocoder", "segment_domains") and "d_channel" not in merged:
            merged["d_channel"] = merged["carrier_channel"]

    # Parse channel_outputs to ensure dictionary with integer keys
    if "channel_outputs" in merged:
        co = merged["channel_outputs"]
        if isinstance(co, list):
            carrier = merged.get("carrier_channel", 0)
            merged["channel_outputs"] = {int(carrier): co}
        elif isinstance(co, dict):
            merged["channel_outputs"] = {
                int(k) if str(k).isdigit() else k: v
                for k, v in co.items()
            }

    # Check explicit job_dict keys first
    job_has_images = "images" in job_dict and job_dict["images"]
    job_has_masks = "masks" in job_dict and job_dict["masks"]
    job_has_input = "input" in job_dict and job_dict["input"]

    if job_has_input:
        mode = "zarr"
    elif job_has_images and job_has_masks:
        mode = "folder"
    elif job_has_images and job_type in OPTIONAL_MASKS_JOBS:
        mode = "folder"
    elif previous_output is not None and JOB_DISPATCH[job_type]["zarr"] is not None:
        # Chained step: use previous output Zarr store if supported
        mode = "zarr"
        merged["input"] = previous_output
    elif job_type in OPTIONAL_MASKS_JOBS and ("images" in merged and merged["images"]):
        mode = "folder"
    elif "images" in merged and "masks" in merged and merged["images"] and merged["masks"]:
        mode = "folder"
    elif "input" in merged and merged["input"]:
        mode = "zarr"
    elif job_type == "custom":
        mode = "folder"
    else:
        if JOB_DISPATCH[job_type]["folder"] is None:
            raise ValueError(
                f"Job type '{job_type}' operates on Zarr stores. It requires 'input' or must be chained "
                "after a job that produces Zarr stores (e.g., 'ingest', 'preprocess', or crop_zarrs=true)."
            )
        raise ValueError(
            f"Job type '{job_type}' requires both 'images' and 'masks' parameters (folder mode), "
            "or an 'input' Zarr path (zarr mode), or must be chained after a Zarr-producing job."
        )

    # Check if job type supports the resolved mode
    dispatch_info = JOB_DISPATCH[job_type][mode]
    if dispatch_info is None:
        if mode == "folder" and JOB_DISPATCH[job_type]["folder"] is None:
            raise ValueError(
                f"Job type '{job_type}' operates on Zarr stores and does not support raw folder mode. "
                "Use Zarr store input or chain after 'ingest' / 'preprocess'."
            )
        raise ValueError(f"Job type '{job_type}' does not support '{mode}' mode.")

    return job_type, mode, merged


def run_job(
    job_type: str,
    mode: str,
    params: Dict[str, Any],
    dry_run: bool = False,
) -> Optional[str]:
    """
    Execute or dry-run a single job step.

    Parameters
    ----------
    job_type : str
        The type of job ('ingest', 'cwt', 'fft', 'vocoder', etc.).
    mode : str
        Execution mode ('folder' or 'zarr').
    params : dict
        Resolved parameter dictionary.
    dry_run : bool, default False
        If True, validate parameters and print plan without calling compute function.

    Returns
    -------
    str or None
        The output path produced by this job (for pipeline chaining), or None.
    """
    module_path, fn_name = JOB_DISPATCH[job_type][mode]

    # Prepare function arguments copy
    fn_kwargs = dict(params)

    # Determine chaining output path
    output_dir = fn_kwargs.get("output", None)
    crop_zarrs = fn_kwargs.get("crop_zarrs", False)

    chain_output_path: Optional[str] = None
    if mode == "zarr":
        chain_output_path = str(fn_kwargs.get("input", ""))
    elif mode == "folder" and (crop_zarrs or job_type in ("preprocess", "ingest")):
        if "crop_output_path" in fn_kwargs and fn_kwargs["crop_output_path"]:
            chain_output_path = str(fn_kwargs["crop_output_path"])
        elif output_dir:
            chain_output_path = str(output_dir)
        elif "images" in fn_kwargs and fn_kwargs["images"]:
            if job_type == "ingest":
                img_p = Path(fn_kwargs["images"])
                base_p = img_p if img_p.is_dir() else img_p.parent
                chain_output_path = str(base_p / "ingest_zarr")
            else:
                chain_output_path = str(Path(fn_kwargs["images"]).parent)

    if dry_run:
        console.print(f"[bold cyan]DRY-RUN:[/] Job type='[bold yellow]{job_type}[/]' mode='[bold yellow]{mode}[/]'")
        console.print(f"  Target function: [dim]{module_path}.{fn_name}[/]")
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("Parameter")
        table.add_column("Value")
        for k, v in fn_kwargs.items():
            table.add_row(str(k), str(v))
        console.print(table)
        if chain_output_path:
            console.print(f"  [dim]Expected chain output -> {chain_output_path}[/]")
        console.print("")
        return chain_output_path

    # Lazy-import target module and function
    mod = importlib.import_module(module_path)
    fn = getattr(mod, fn_name)

    def _filter_kwargs(
        target_fn: Callable[..., Any], kwargs_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
        sig = inspect.signature(target_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return kwargs_dict
        return {k: v for k, v in kwargs_dict.items() if k in sig.parameters}

    # Always pop routing/configuration keys that shouldn't be passed to inner compute functions
    images_dir = fn_kwargs.pop("images", None)
    masks_dir = fn_kwargs.pop("masks", None)
    wc_masks_dir = fn_kwargs.pop("whole_cell_masks", None) or fn_kwargs.pop("whole_cell_masks_directory", None)
    out_dir = fn_kwargs.pop("output", None)
    fn_kwargs.pop("input", None)
    fn_kwargs.pop("name", None)
    fn_kwargs.pop("keep_raw_timeseries", None)
    fn_kwargs.pop("output_mode", None)
    if job_type == "fft" and "use_gpu" in fn_kwargs:
        use_gpu_flag = bool(fn_kwargs.pop("use_gpu"))
        if "device" not in fn_kwargs:
            from .utils import get_compute_device

            fn_kwargs["device"] = str(get_compute_device(use_gpu=use_gpu_flag))

    if mode == "folder":
        if images_dir and not Path(images_dir).exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        if masks_dir and not Path(masks_dir).exists():
            raise FileNotFoundError(f"Masks directory not found: {masks_dir}")
        if wc_masks_dir and not Path(wc_masks_dir).exists():
            raise FileNotFoundError(f"Whole-cell masks directory not found: {wc_masks_dir}")

        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)

        if job_type == "manifest":
            if out_dir and "output_path" not in fn_kwargs and "dataframe_output_path" not in fn_kwargs:
                fn_kwargs["output_path"] = str(Path(out_dir) / "manifest.parquet")
            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)
        elif job_type in ("coupling", "opto_triage", "vocoder", "navigator", "volumetric_3d", "ingest", "custom"):
            if job_type in ("navigator", "ingest") and wc_masks_dir:
                fn_kwargs["whole_cell_masks_directory"] = wc_masks_dir
            if out_dir:
                fn_kwargs["output"] = out_dir
            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            res = fn(**call_kw)
            if job_type == "ingest" and isinstance(res, dict) and res.get("output_dir"):
                chain_output_path = str(res["output_dir"])
            elif job_type == "custom" and isinstance(res, (str, Path)):
                chain_output_path = str(res)
        elif job_type == "pixels":
            img_p = Path(images_dir)
            if img_p.is_file():
                file_paths = [str(img_p)]
            else:
                search_pattern_tif = os.path.join(images_dir, "*.tif")
                search_pattern_nd2 = os.path.join(images_dir, "*.nd2")
                file_paths = sorted(glob.glob(search_pattern_tif) + glob.glob(search_pattern_nd2))
            if not file_paths:
                raise FileNotFoundError(f"No .tif or .nd2 files found in images directory: {images_dir}")
            fn_kwargs["file_paths"] = file_paths
            df_out = fn_kwargs.pop("dataframe_output_path", None)
            if out_dir and not df_out:
                df_out = str(Path(out_dir) / "pixel_profiles.parquet")
            result = fn(**_filter_kwargs(fn, fn_kwargs))
            if df_out is not None and hasattr(result, "to_csv"):
                from .io import save_dataframe_safely

                save_dataframe_safely(result, df_out, fallback_csv=True)
        else:
            if out_dir:
                if "dataframe_output_path" not in fn_kwargs:
                    fn_kwargs["dataframe_output_path"] = str(Path(out_dir) / f"{job_type}_summary.parquet")
                if crop_zarrs and "crop_output_path" not in fn_kwargs:
                    fn_kwargs["crop_output_dir"] = out_dir
                fn_kwargs["output"] = out_dir

            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)

    elif mode == "zarr":
        from .io import get_memory_zarr

        input_zarr = params.get("input", None)
        is_mem_store = bool(input_zarr and get_memory_zarr(input_zarr) is not None)
        if not input_zarr or (not is_mem_store and not Path(input_zarr).exists()):
            raise FileNotFoundError(f"Zarr store input not found: {input_zarr}")

        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if ("output" in sig.parameters or (has_var_kw and job_type in ("fft", "cwt", "stft", "custom"))) and out_dir is not None:
            fn_kwargs["output"] = out_dir

        if job_type == "volumetric_3d":
            call_kw = _filter_kwargs(fn, {"images_directory": input_zarr, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)
            return chain_output_path

        if job_type in DATASET_ZARR_JOBS:
            call_kw = _filter_kwargs(fn, {"zarr_path": input_zarr, **fn_kwargs})
            res = fn(**call_kw)
            if job_type == "custom" and isinstance(res, (str, Path)):
                return str(res)
            return chain_output_path

        input_path = Path(input_zarr)
        is_store = (
            is_mem_store
            or str(input_path).endswith(".zarr")
            or any((input_path / marker).exists() for marker in (".zgroup", ".zarray", "zarr.json"))
        )
        if not is_mem_store and input_path.is_dir() and not is_store:
            zarr_stores = sorted(input_path.glob("*.zarr"))
            if not zarr_stores:
                raise FileNotFoundError(f"No .zarr stores found in directory: {input_zarr}")

            console.print(f"\n[bold cyan]Found {len(zarr_stores)} Zarr stores to process.[/]")
            for idx, zs in enumerate(zarr_stores, 1):
                console.print(f"[bold blue]──▶ Processing {idx}/{len(zarr_stores)}: {zs.name}[/]")
                call_kw = _filter_kwargs(fn, {"zarr_path": str(zs), **fn_kwargs})
                fn(**call_kw)
        else:
            call_kw = _filter_kwargs(fn, {"zarr_path": input_zarr, **fn_kwargs})
            fn(**call_kw)

    return chain_output_path


def resolve_output_mode(
    defaults: Dict[str, Any],
    cli_override: Optional[str] = None,
) -> str:
    """
    Resolve pipeline output persistence mode:
      - `'compact'`: stream per-movie in RAM; write flat tables/masks + compact `.zarr` (NO raw/processed timeseries).
      - `'tables'`:  stream per-movie in RAM; write ONLY flat tables/masks (NO `.zarr` store at all).
      - `'full'`:    archival disk-backed `.zarr` including `raw_timeseries` and `processed`.
    """
    raw = cli_override if (cli_override is not None and str(cli_override).strip()) else defaults.get("output_mode")
    if raw is not None and str(raw).strip():
        m = str(raw).strip().lower()
        if m in ("compact", "tables", "full"):
            return m
        if m in ("tables_only", "flat", "minimal", "none"):
            return "tables"
        raise ValueError(f"Unknown output_mode '{raw}'. Expected 'compact', 'tables', or 'full'.")
    if "keep_raw_timeseries" in defaults:
        return "full" if bool(defaults["keep_raw_timeseries"]) else "compact"
    return "full"


def _dir_size_mb(path: Path) -> float:
    total = 0
    if path.is_file():
        return float(path.stat().st_size) / (1024.0 * 1024.0)
    for root_d, _dirs, files in os.walk(str(path)):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root_d, fn))
            except OSError:
                pass
    return float(total) / (1024.0 * 1024.0)


def _maybe_prepend_implicit_ingest(
    jobs: List[Dict[str, Any]],
    defaults: Dict[str, Any],
    eff_output_mode: str,
) -> List[Dict[str, Any]]:
    """
    Prepend an implicit `ingest` stage when `[defaults].images` is provided and the
    pipeline omits boilerplate `[[jobs]] type = "ingest"` while running Zarr-chained
    or compact/tables-streamed stages.
    """
    if not jobs or not defaults.get("images"):
        return list(jobs)

    first = jobs[0]
    first_type = str(first.get("type", "")).lower()
    if first.get("input") or first.get("images"):
        return list(jobs)
    if first_type in {
        "ingest",
        "preprocess",
        "manifest",
        "coupling",
        "opto_triage",
        "navigator",
        "volumetric_3d",
        "pixels",
        "custom",
    }:
        return list(jobs)

    first_dispatch = JOB_DISPATCH.get(first_type, {})
    needs_zarr_first = first_dispatch.get("folder") is None and first_dispatch.get("zarr") is not None
    compact_streamable = eff_output_mode in ("compact", "tables") and first_dispatch.get("zarr") is not None
    chained_zarr_downstream = (
        len(jobs) >= 2
        and first_dispatch.get("zarr") is not None
        and any(
            JOB_DISPATCH.get(str(j.get("type", "")).lower(), {}).get("folder") is None
            and JOB_DISPATCH.get(str(j.get("type", "")).lower(), {}).get("zarr") is not None
            for j in jobs[1:]
        )
    )
    if not (needs_zarr_first or compact_streamable or chained_zarr_downstream):
        return list(jobs)

    implicit_ingest: Dict[str, Any] = {
        "type": "ingest",
        "name": "ingest_movie",
        "z_policy": str(defaults.get("z_policy", "max")),
        "normalize_histogram": False,
        "_implicit": True,
    }
    return [implicit_ingest] + list(jobs)


def _split_streamable_ingest_prefix(jobs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    If `jobs` starts with `ingest`, return `(per_movie_stages_after_ingest, trailing_jobs)`.
    Otherwise return `([], jobs)` to indicate standard stage-by-stage execution.
    """
    if not jobs or str(jobs[0].get("type", "")).lower() != "ingest":
        return [], list(jobs)

    per_movie: List[Dict[str, Any]] = []
    split_idx = 1
    for idx in range(1, len(jobs)):
        je = jobs[idx]
        jtype = str(je.get("type", "")).lower()
        if jtype in DATASET_ZARR_JOBS:
            break
        if JOB_DISPATCH.get(jtype, {}).get("zarr") is None:
            break
        if je.get("images") or je.get("input"):
            break
        per_movie.append(je)
        split_idx = idx + 1
    return per_movie, list(jobs[split_idx:])


def _run_dry_run_preflight(
    jobs: List[Dict[str, Any]],
    defaults: Dict[str, Any],
    eff_output_mode: str,
    check_inputs: bool = True,
) -> None:
    """
    Validate resolved job chaining and perform real input preflight checks during ``--dry-run``:
    path existence, `(image, mask)` pair discovery (flagging unmatched movies), header metadata
    inspection (`axes`, `shape`, `dt_s`, `channels`, `P`), and per-file `MemoryPlan` budgets.
    """
    from .io import discover_image_and_mask_pairs, plan_memory_strategy
    from .metadata import inspect_file_metadata

    resolved_plan: List[Tuple[int, Dict[str, Any], str, str, Dict[str, Any]]] = []
    previous_output: Optional[str] = None
    seen_image_inputs: List[Tuple[str, Optional[str], str, Optional[float]]] = []
    seen_image_keys: Set[Tuple[str, Optional[str]]] = set()

    for idx, job_entry in enumerate(jobs, start=1):
        clean_entry = {k: v for k, v in job_entry.items() if k != "_implicit"}
        job_type, mode, resolved_params = resolve_job_params(clean_entry, defaults, previous_output)
        resolved_plan.append((idx, job_entry, job_type, mode, resolved_params))

        if check_inputs:
            if mode == "folder":
                images_dir = resolved_params.get("images")
                masks_dir = resolved_params.get("masks")
                wc_masks_dir = resolved_params.get("whole_cell_masks") or resolved_params.get(
                    "whole_cell_masks_directory"
                )
                if images_dir and not Path(images_dir).exists():
                    raise FileNotFoundError(f"Images path not found: {images_dir}")
                if masks_dir and not Path(masks_dir).exists():
                    raise FileNotFoundError(f"Masks path not found: {masks_dir}")
                if wc_masks_dir and not Path(wc_masks_dir).exists():
                    raise FileNotFoundError(f"Whole-cell masks path not found: {wc_masks_dir}")
                if images_dir:
                    key = (str(images_dir), str(masks_dir) if masks_dir else None)
                    if key not in seen_image_keys:
                        seen_image_keys.add(key)
                        z_pol = str(resolved_params.get("z_policy", defaults.get("z_policy", "max")))
                        ds_by = resolved_params.get("downsample_by", defaults.get("downsample_by"))
                        seen_image_inputs.append((key[0], key[1], z_pol, ds_by))
            elif mode == "zarr":
                input_zarr = resolved_params.get("input")
                is_chained = previous_output is not None and str(input_zarr) == str(previous_output)
                if input_zarr and (not is_chained) and (not Path(input_zarr).exists()):
                    raise FileNotFoundError(f"Zarr store input not found: {input_zarr}")

        # Track expected chaining output path without executing compute
        if mode == "zarr":
            previous_output = str(resolved_params.get("input", ""))
        elif mode == "folder" and (
            resolved_params.get("crop_zarrs", False) or job_type in ("preprocess", "ingest")
        ):
            if resolved_params.get("crop_output_path"):
                previous_output = str(resolved_params["crop_output_path"])
            elif resolved_params.get("output"):
                previous_output = str(resolved_params["output"])
            elif resolved_params.get("images"):
                img_p = Path(resolved_params["images"])
                base_p = img_p if img_p.is_dir() else img_p.parent
                previous_output = str(base_p / "ingest_zarr") if job_type == "ingest" else str(img_p.parent)

    if check_inputs and seen_image_inputs:
        for images_src, masks_src, z_pol, ds_by in seen_image_inputs:
            try:
                pairs = discover_image_and_mask_pairs(images_src, masks_directory=masks_src)
            except FileNotFoundError:
                pairs = []

            if not pairs:
                console.print(f"[yellow]Preflight warning: no microscopy files discovered in {images_src}[/]")
                continue

            unmatched = [img_p.name for img_p, msk_p in pairs if masks_src and msk_p is None]
            preflight_tbl = Table(
                title=f"Preflight Input Inspection ({len(pairs)} movie(s))",
                show_header=True,
                header_style="bold cyan",
            )
            preflight_tbl.add_column("Movie")
            preflight_tbl.add_column("Mask")
            preflight_tbl.add_column("Axes / Shape")
            preflight_tbl.add_column("dt_s")
            preflight_tbl.add_column("Channels")
            preflight_tbl.add_column("P")
            preflight_tbl.add_column("MemoryPlan")

            max_show = 50
            for img_p, msk_p in pairs[:max_show]:
                mask_label = msk_p.name if msk_p is not None else ("[yellow]UNMATCHED[/]" if masks_src else "—")
                try:
                    meta = inspect_file_metadata(img_p)
                    plan = plan_memory_strategy(meta, downsample_by=ds_by, z_policy=z_pol)
                    axes_shape = f"{meta.raw_axes} {meta.raw_shape}"
                    dt_str = f"{meta.dt_s:.4g}s" if meta.dt_s is not None else "?"
                    ch_str = ", ".join(meta.channel_names) if meta.channel_names else str(meta.sizes.get("C", "?"))
                    p_cnt = int(meta.sizes.get("P", 1))
                    p_str = f"[bold yellow]{p_cnt}[/]" if p_cnt > 1 else "1"
                    mem_str = f"{plan.output_float32_bytes / (1024**2):.1f} MB ({plan.recommended_mode})"
                except Exception as exc:
                    axes_shape = f"[red]inspect error: {exc}[/]"
                    dt_str = "?"
                    ch_str = "?"
                    p_str = "?"
                    mem_str = "—"
                preflight_tbl.add_row(img_p.name, mask_label, axes_shape, dt_str, ch_str, p_str, mem_str)

            console.print(preflight_tbl)
            if len(pairs) > max_show:
                console.print(f"[dim]... and {len(pairs) - max_show} more movie(s) omitted from preflight table.[/]")
            if unmatched:
                console.print(
                    f"[bold yellow]Warning: {len(unmatched)} movie(s) have no matching mask in {masks_src}: "
                    f"{', '.join(unmatched[:10])}{'...' if len(unmatched) > 10 else ''}[/]"
                )

    total_jobs = len(resolved_plan)
    for idx, job_entry, job_type, mode, resolved_params in resolved_plan:
        is_implicit = bool(job_entry.get("_implicit", False))
        suffix = " (implicit from [defaults].images)" if is_implicit else ""
        console.print(
            f"[bold blue]Step [{idx}/{total_jobs}]:[/] Processing job type='[yellow]{job_type}[/]'{suffix}..."
        )
        run_job(job_type, mode, resolved_params, dry_run=True)

    if eff_output_mode in ("compact", "tables"):
        console.print(
            f"[dim]Note: output_mode='{eff_output_mode}' — pipeline will stream per-movie in RAM without writing timeseries to disk.[/]"
        )


def run_pipeline(
    config_path: str | Path,
    dry_run: bool = False,
    output_mode: Optional[str] = None,
    allow_unknown_keys: bool = False,
    check_inputs: bool = True,
) -> None:
    """
    Parse and execute a multi-step job pipeline from a TOML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the TOML job configuration file.
    dry_run : bool, default False
        If True, validates config, inspects inputs/memory budgets, and prints execution plan
        without executing compute jobs.
    output_mode : {'compact', 'tables', 'full'}, optional
        Optional override for `[defaults].output_mode`.
        - `'compact'`: per-movie in-memory streaming; saves flat tables/masks + compact `.zarr` (no timeseries).
        - `'tables'`:  per-movie in-memory streaming; saves ONLY flat tables/masks (no `.zarr` folder).
        - `'full'`:    disk-backed archival `.zarr` keeping `raw_timeseries` and `processed`.
    allow_unknown_keys : bool, default False
        If True, downgrade unknown TOML parameter `ValueError`s to warnings.
    check_inputs : bool, default True
        During `dry_run=True`, check input path existence, pair discovery, metadata headers,
        and memory budgets. Set `False` only when validating schema/chaining of configs
        referencing external archives not present on disk.
    """
    import gc

    config = load_job_config(config_path, validate=True, allow_unknown_keys=allow_unknown_keys)
    defaults = dict(config.get("defaults", {}))
    eff_output_mode = resolve_output_mode(defaults, cli_override=output_mode)
    defaults.pop("keep_raw_timeseries", None)
    defaults.pop("output_mode", None)
    raw_jobs = config.get("jobs", [])

    # Filter disabled jobs (`enabled = false`), logging each skipped entry clearly
    enabled_raw_jobs: List[Dict[str, Any]] = []
    skipped_jobs: List[Tuple[int, str, str]] = []
    for raw_idx, je in enumerate(raw_jobs, start=1):
        if bool(je.get("enabled", True)):
            enabled_raw_jobs.append(je)
        else:
            jtype_s = str(je.get("type", "")).lower()
            jname_s = str(je.get("name") or jtype_s)
            skipped_jobs.append((raw_idx, jtype_s, jname_s))

    mode_desc = {
        "compact": "compact (in-memory per-movie streaming -> tables/masks + compact .zarr without timeseries)",
        "tables": "tables (in-memory per-movie streaming -> flat tables/masks only, no .zarr)",
        "full": "full (archival disk-backed .zarr including raw_timeseries & processed)",
    }[eff_output_mode]
    header = f"cellstream Pipeline {'[DRY-RUN]' if dry_run else ''}"
    console.print(
        Panel(
            f"[bold green]{header}[/]\nConfig: [dim]{config_path}[/]\nOutput mode: [cyan]{mode_desc}[/]",
            expand=False,
        )
    )

    for raw_idx, jtype_s, jname_s in skipped_jobs:
        console.print(
            f"[dim]Skipping disabled job #{raw_idx} (type='{jtype_s}', name='{jname_s}', enabled=false).[/]"
        )

    if not enabled_raw_jobs:
        console.print("[yellow]No enabled jobs to execute.[/]")
        return

    jobs = _maybe_prepend_implicit_ingest(enabled_raw_jobs, defaults, eff_output_mode)

    if dry_run:
        _run_dry_run_preflight(jobs, defaults, eff_output_mode, check_inputs=check_inputs)
        console.print(f"[bold green][OK] Dry-run preflight finished ({len(jobs)} enabled job(s)).[/]")
        return

    total_jobs = len(jobs)
    executed_log: List[Dict[str, Any]] = [
        {
            "type": str(je.get("type", "")).lower(),
            "name": str(je.get("name") or je.get("type", "")),
            "params": {k: v for k, v in je.items() if k not in ("type", "name", "enabled", "_implicit")},
        }
        for je in jobs
    ]

    # Fast zero-disk-thrashing path: stream 1 movie at a time in RAM when `output_mode` is 'compact' or 'tables'.
    # When `output_mode == 'tables'` has trailing dataset-level stages (e.g. `manifold` or `custom`),
    # transient Zarr stores are staged in a TemporaryDirectory and automatically deleted once final tables export.
    per_movie_jobs, trailing_jobs = _split_streamable_ingest_prefix(jobs)
    can_stream_in_memory = (
        eff_output_mode in ("compact", "tables")
        and len(jobs) >= 1
        and str(jobs[0].get("type", "")).lower() == "ingest"
    )

    if can_stream_in_memory:
        from .io import (
            _sanitize_metadata,
            flush_memory_zarr_to_disk,
            register_memory_zarr,
            unregister_memory_zarr,
        )
        from .stages import _clean_stem, discover_image_and_mask_pairs

        ingest_entry = {k: v for k, v in jobs[0].items() if k != "_implicit"}
        _, _, ingest_resolved = resolve_job_params(ingest_entry, defaults, None)
        images_src = ingest_resolved.get("images")
        masks_src = ingest_resolved.get("masks")
        wc_masks_src = ingest_resolved.get("whole_cell_masks") or ingest_resolved.get("whole_cell_masks_directory")
        if not images_src or not Path(images_src).exists():
            raise FileNotFoundError(f"Images path not found: {images_src}")

        pairs = discover_image_and_mask_pairs(images_src, masks_directory=masks_src)
        wc_map = (
            dict(
                zip(
                    [p[0] for p in pairs],
                    [p[1] for p in discover_image_and_mask_pairs(images_src, masks_directory=wc_masks_src)],
                )
            )
            if wc_masks_src
            else {}
        )

        base_parent = Path(images_src) if Path(images_src).is_dir() else Path(images_src).parent
        out_dir = Path(ingest_resolved.get("output") or (base_parent / "ingest_zarr"))
        out_dir.mkdir(parents=True, exist_ok=True)
        need_raw_after_processed = any(str(je.get("type", "")).lower() == "crop_cells" for je in per_movie_jobs)
        need_temp_zarr_for_tables = eff_output_mode == "tables" and len(trailing_jobs) > 0
        temp_zarr_ctx = (
            tempfile.TemporaryDirectory(prefix="cellstream_tables_zarr_")
            if need_temp_zarr_for_tables
            else None
        )

        console.print(
            f"[bold cyan]Streaming {len(pairs)} movie(s) in-memory ({1 + len(per_movie_jobs)} stage(s)/movie, output_mode='{eff_output_mode}')...[/]"
        )

        try:
            zarr_stage_dir = Path(temp_zarr_ctx.name) if temp_zarr_ctx is not None else out_dir

            for mov_i, (img_fp, mask_fp) in enumerate(pairs, start=1):
                stem = _clean_stem(img_fp)
                virtual_store = zarr_stage_dir / f"{stem}.zarr"
                console.print(f"\n[bold magenta]━━ Movie [{mov_i}/{len(pairs)}]: {img_fp.name} ━━[/]")
                mem_root = register_memory_zarr(virtual_store)
                try:
                    # Step 1: Ingest this single movie straight into RAM (`mem_root`)
                    single_ingest = dict(ingest_entry)
                    single_ingest["images"] = str(img_fp)
                    single_ingest["output"] = str(zarr_stage_dir)
                    if mask_fp is not None:
                        single_ingest["masks"] = str(mask_fp)
                    else:
                        single_ingest.pop("masks", None)
                    wc_fp = wc_map.get(img_fp)
                    if wc_fp is not None:
                        single_ingest["whole_cell_masks"] = str(wc_fp)
                    else:
                        single_ingest.pop("whole_cell_masks", None)
                        single_ingest.pop("whole_cell_masks_directory", None)

                    console.print(
                        f"[bold blue]Step [1/{total_jobs}]:[/] Processing job type='[yellow]ingest[/]' (in-memory)..."
                    )
                    jtype0, mode0, params0 = resolve_job_params(single_ingest, defaults, None)
                    run_job(jtype0, mode0, params0, dry_run=False)
                    console.print(f"[bold green][OK] Step [1/{total_jobs}] completed in RAM.[/]")

                    # Steps 2..K: Run all per-movie chained stages zero-copy against `mem_root`
                    prev_out = str(virtual_store)
                    for s_off, job_entry in enumerate(per_movie_jobs, start=2):
                        j_lbl = job_entry.get("type")
                        console.print(
                            f"[bold blue]Step [{s_off}/{total_jobs}]:[/] Processing job type='[yellow]{j_lbl}[/]'..."
                        )
                        j_step = dict(job_entry)
                        if need_temp_zarr_for_tables and not j_step.get("output"):
                            j_step["output"] = str(out_dir)
                        jtype, mode, resolved_params = resolve_job_params(j_step, defaults, prev_out)
                        run_job(jtype, mode, resolved_params, dry_run=False)
                        # Free raw_timeseries immediately once `processed` replaces it to cut peak RAM in half
                        if (not need_raw_after_processed) and ("processed" in mem_root) and ("raw_timeseries" in mem_root):
                            del mem_root["raw_timeseries"]
                        console.print(f"[bold green][OK] Step [{s_off}/{total_jobs}] completed.[/]")

                    mem_root.attrs["cellstream_pipeline_log"] = _sanitize_metadata(executed_log)
                    mem_root.attrs["output_mode"] = eff_output_mode
                    mem_root.attrs["raw_timeseries_pruned"] = True

                    if eff_output_mode == "compact":
                        flush_memory_zarr_to_disk(
                            mem_root,
                            virtual_store,
                            exclude_keys=("raw_timeseries", "processed"),
                        )
                        mb = _dir_size_mb(virtual_store)
                        console.print(
                            f"[bold green][OK] Saved compact Zarr:[/] {virtual_store.name} ({mb:.1f} MB, timeseries omitted)"
                        )
                    elif need_temp_zarr_for_tables:
                        flush_memory_zarr_to_disk(
                            mem_root,
                            virtual_store,
                            exclude_keys=("raw_timeseries", "processed"),
                        )
                    else:
                        console.print(
                            f"[bold green][OK] output_mode='tables':[/] flat tables/masks saved to {out_dir} (no .zarr written)"
                        )
                finally:
                    unregister_memory_zarr(virtual_store)
                    mem_root.clear()
                    del mem_root
                    gc.collect()

            # Run any trailing dataset-level stages (e.g., `manifold`, `custom`) over the flushed stores
            if trailing_jobs:
                prev_out = str(zarr_stage_dir)
                base_idx = 1 + len(per_movie_jobs)
                for t_off, job_entry in enumerate(trailing_jobs, start=1):
                    s_idx = base_idx + t_off
                    console.print(
                        f"\n[bold blue]Step [{s_idx}/{total_jobs}]:[/] Processing job type='[yellow]{job_entry.get('type')}[/]'..."
                    )
                    j_step = dict(job_entry)
                    if need_temp_zarr_for_tables and not j_step.get("output"):
                        j_step["output"] = str(out_dir)
                    jtype, mode, resolved_params = resolve_job_params(j_step, defaults, prev_out)
                    step_out = run_job(jtype, mode, resolved_params, dry_run=False)
                    if step_out is not None:
                        prev_out = step_out
                    console.print(f"[bold green][OK] Step [{s_idx}/{total_jobs}] completed successfully.[/]")
        finally:
            if temp_zarr_ctx is not None:
                # Rescue any flat sidecar tables/masks written next to staged Zarrs before cleanup
                for item in Path(temp_zarr_ctx.name).iterdir():
                    if item.is_file() and not item.name.endswith(".zarr"):
                        dest = out_dir / item.name
                        if not dest.exists():
                            shutil.move(str(item), str(dest))
                temp_zarr_ctx.cleanup()
                console.print(
                    f"[dim]Cleaned up transient Zarr staging directory (output_mode='tables'; flat tables remain in {out_dir}).[/]"
                )

        console.print(f"\n[bold green][OK] All {total_jobs} job(s) finished (output_mode='{eff_output_mode}').[/]")
        return

    # Standard stage-by-stage path (used for `output_mode='full'`, or pipelines starting from an existing disk Zarr / non-ingest job)
    previous_output: Optional[str] = None
    touched_zarr_roots: List[str] = []
    preexisting_zarr_stores: Set[str] = set()
    if eff_output_mode == "tables" and defaults.get("output"):
        out_p = Path(defaults["output"])
        if out_p.exists():
            preexisting_zarr_stores.update(str(p.resolve()) for p in out_p.glob("*.zarr"))

    for idx, job_entry in enumerate(jobs, start=1):
        is_implicit = bool(job_entry.get("_implicit", False))
        clean_entry = {k: v for k, v in job_entry.items() if k != "_implicit"}
        suffix = " (implicit from [defaults].images)" if is_implicit else ""
        console.print(
            f"[bold blue]Step [{idx}/{total_jobs}]:[/] Processing job type='[yellow]{clean_entry.get('type')}[/]'{suffix}..."
        )

        job_type, mode, resolved_params = resolve_job_params(clean_entry, defaults, previous_output)
        step_output = run_job(job_type, mode, resolved_params, dry_run=False)
        if step_output is not None:
            previous_output = step_output
            if step_output not in touched_zarr_roots:
                touched_zarr_roots.append(step_output)

        console.print(f"[bold green][OK] Step [{idx}/{total_jobs}] completed successfully.[/]\n")

    if touched_zarr_roots:
        from .io import _sanitize_metadata
        from .stages import _open_group_rw, iter_zarr_stores

        seen_stores = set()
        for zr in touched_zarr_roots:
            zr_p = Path(zr)
            if not zr_p.exists():
                continue
            try:
                stores = iter_zarr_stores(zr_p)
            except Exception:
                continue
            for sp in stores:
                sp_s = str(sp.resolve())
                if sp_s in seen_stores:
                    continue
                seen_stores.add(sp_s)
                if eff_output_mode == "tables":
                    # Clean up transient Zarr stores created during this run so only flat tables/masks remain
                    if sp_s not in preexisting_zarr_stores and sp.exists():
                        try:
                            shutil.rmtree(sp)
                            console.print(
                                f"[dim]Removed transient Zarr store {sp.name} (output_mode='tables').[/]"
                            )
                        except Exception as exc:
                            console.print(f"[yellow]Warning: could not remove transient Zarr store {sp}: {exc}[/]")
                    continue
                try:
                    root = _open_group_rw(sp)
                    root.attrs["cellstream_pipeline_log"] = _sanitize_metadata(executed_log)
                    root.attrs["output_mode"] = eff_output_mode
                    if eff_output_mode == "compact":
                        pruned = []
                        for ts_key in ("raw_timeseries", "processed"):
                            if ts_key in root:
                                del root[ts_key]
                                pruned.append(ts_key)
                        if pruned:
                            root.attrs["raw_timeseries_pruned"] = True
                            console.print(
                                f"[dim]Pruned {', '.join(pruned)} from {sp.name} (output_mode='compact').[/]"
                            )
                except Exception as exc:
                    console.print(f"[yellow]Warning: could not finalize Zarr metadata for {sp}: {exc}[/]")

    console.print(f"[bold green][OK] All {total_jobs} job(s) finished.[/]")
