"""
cellstream.runner

TOML job configuration loader, parser, and sequential pipeline execution engine.
"""

from __future__ import annotations

import copy
import difflib
import glob
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import tempfile
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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
        "position",
        "output_stem",
        "dt_s",
        "voxel_um",
        "channel_names",
        "mask_pattern",
        "include_glob",
        "exclude_glob",
        "recursive",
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
        "min_freq_mhz",
        "max_freq_mhz",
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
        "sample_sheet",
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
    fn_kwargs.pop("enabled", None)
    fn_kwargs.pop("keep_raw_timeseries", None)
    fn_kwargs.pop("output_mode", None)
    fn_kwargs.pop("merge_tables", None)
    fn_kwargs.pop("sample_sheet", None)
    fn_kwargs.pop("split_positions", None)
    fn_kwargs.pop("preset", None)
    if job_type not in ("ingest", "manifest"):
        fn_kwargs.pop("recursive", None)
    if job_type != "ingest":
        fn_kwargs.pop("mask_pattern", None)
        fn_kwargs.pop("include_glob", None)
        fn_kwargs.pop("exclude_glob", None)
    if job_type in ("fft", "vocoder", "windowed_vocoder", "track_4d", "coupled_cwt") and "use_gpu" in fn_kwargs:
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


from .stages import PipelineCancelledError


class BatchPipelineError(RuntimeError):
    """Raised at the end of a `--continue-on-error` batch run when one or more movies failed."""


def check_cancelled(cancel_check: Optional[Callable[[], bool]]) -> None:
    """Raise `PipelineCancelledError` if a cooperative cancellation callback returns True."""
    if cancel_check is not None and bool(cancel_check()):
        raise PipelineCancelledError("Pipeline execution cancelled.")


def execute_stages_on_zarr(
    zarr_path: Union[str, Path],
    stages: Sequence[Dict[str, Any]],
    defaults: Optional[Dict[str, Any]] = None,
    *,
    progress_cb: Optional[Callable[[int, int, str, float, str], Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    output: Optional[Union[str, Path]] = None,
    on_stage_done: Optional[Callable[[int, int, str, str, Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """
    Execute an ordered sequence of Zarr-backed pipeline stage dicts against an existing
    disk or in-memory Zarr store (`memory_zarr_session`) using the exact same `JOB_DISPATCH`
    and stage implementations as `cellstream run`.

    Parameters
    ----------
    zarr_path : str or Path
        Path (or virtual `memory_zarr_session` path) to the hydrated Zarr store.
    stages : sequence of dict
        Ordered stage dicts, each with `'type'`, optional `'name'`, optional `'enabled'`,
        and either flat parameter keys or a nested `'params'` dict.
    defaults : dict, optional
        Shared default parameters inherited by each stage unless overridden.
    progress_cb : callable, optional
        Framework-agnostic callback `(stage_idx, total_stages, stage_name, fraction, message)`.
    cancel_check : callable, optional
        Cooperative cancellation predicate returning `True` to abort with `PipelineCancelledError`.
    output : str or Path, optional
        Optional output directory passed to stages when sidecar persistence is enabled.

    Returns
    -------
    dict
        `{"executed": list[dict], "skipped": list[str]}` describing each stage run.
    """
    base_defaults = dict(defaults or {})
    if output is not None:
        base_defaults.setdefault("output", str(output))

    active_stages: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for idx, raw_st in enumerate(stages, start=1):
        if not isinstance(raw_st, dict):
            continue
        if not bool(raw_st.get("enabled", True)):
            st_name = str(raw_st.get("name") or raw_st.get("type") or f"stage_{idx}")
            skipped.append(f"Skipped disabled stage '{st_name}' (enabled=false).")
            continue
        active_stages.append(raw_st)

    total = len(active_stages)
    executed: List[Dict[str, Any]] = []
    prev_out = str(zarr_path)

    for idx, raw_st in enumerate(active_stages):
        check_cancelled(cancel_check)
        stype = str(raw_st.get("type") or "").strip().lower()
        sname = str(raw_st.get("name") or stype or f"stage_{idx + 1}")
        if stype in ("ingest", "manifest"):
            skipped.append(f"Skipped '{sname}' (type='{stype}'; store already hydrated).")
            continue
        if stype not in JOB_DISPATCH or JOB_DISPATCH[stype].get("zarr") is None:
            skipped.append(f"Skipped unsupported Zarr stage '{sname}' (type='{stype}').")
            continue

        # Normalize either flat job dict or `{"type": ..., "name": ..., "params": {...}}`
        if isinstance(raw_st.get("params"), dict):
            job_entry = dict(raw_st["params"])
            job_entry["type"] = stype
            job_entry["name"] = sname
        else:
            job_entry = dict(raw_st)
            job_entry["type"] = stype
            job_entry["name"] = sname
        job_entry.setdefault("input", prev_out)
        if output is not None and "output" not in job_entry:
            job_entry["output"] = str(output)

        if progress_cb is not None:
            progress_cb(idx, max(1, total), sname, float(idx) / max(1, total), f"Stage {idx + 1}/{total}: {sname} ({stype})")

        jtype, mode, resolved_params = resolve_job_params(job_entry, base_defaults, prev_out)
        check_cancelled(cancel_check)
        step_out = run_job(jtype, mode, resolved_params, dry_run=False)
        check_cancelled(cancel_check)

        if step_out is not None and str(step_out):
            prev_out = str(step_out)
        clean_p = {k: v for k, v in resolved_params.items() if k not in ("input", "output", "images", "masks")}
        executed.append(
            {
                "type": jtype,
                "name": sname,
                "mode": mode,
                "params": clean_p,
            }
        )
        if on_stage_done is not None:
            on_stage_done(idx, total, jtype, sname, clean_p)
        if progress_cb is not None:
            progress_cb(idx + 1, max(1, total), sname, float(idx + 1) / max(1, total), f"Finished {idx + 1}/{total}: {sname}")

    return {"executed": executed, "skipped": skipped}


@dataclass
class _BatchWorkItem:
    """Single movie (or multipoint `.nd2` XY stage position) work item in a batch run."""

    image_path: Path
    mask_path: Optional[Path]
    wc_mask_path: Optional[Path]
    stem: str
    position: Optional[int] = None


def parse_set_override(expr: str) -> Tuple[str, Any]:
    """
    Parse a repeatable CLI `--set KEY=VALUE` override string.

    Values are typed via TOML parsing (`tomllib.loads(f"v = {raw}")["v"]`), falling
    back cleanly to the raw string when unquoted text (e.g., `in_phase`) is supplied.
    """
    if "=" not in expr:
        raise ValueError(f"Invalid --set override '{expr}': expected KEY=VALUE format.")
    key, raw_val = expr.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Invalid --set override '{expr}': empty key before '='.")
    val_str = raw_val.strip()
    if tomllib is not None and val_str:
        try:
            parsed = tomllib.loads(f"v = {val_str}")["v"]
            return key, parsed
        except Exception:
            pass
    return key, val_str


def parse_shard_spec(shard: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse `--shard INDEX/TOTAL` into `(index, total)` with strict bounds checking."""
    if shard is None or not str(shard).strip():
        return None
    s = str(shard).strip()
    if "/" not in s:
        raise ValueError(f"Invalid --shard '{shard}': expected 'INDEX/TOTAL' (e.g. '0/4').")
    idx_s, tot_s = s.split("/", 1)
    try:
        idx = int(idx_s.strip())
        tot = int(tot_s.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid --shard '{shard}': INDEX and TOTAL must be integers.") from exc
    if tot < 1:
        raise ValueError(f"Invalid --shard '{shard}': TOTAL must be >= 1.")
    if idx < 0 or idx >= tot:
        raise ValueError(f"Invalid --shard '{shard}': INDEX must satisfy 0 <= INDEX < TOTAL ({tot}).")
    return idx, tot


def apply_cli_overrides(
    config: Dict[str, Any],
    *,
    images: Optional[str | Path] = None,
    masks: Optional[str | Path] = None,
    output: Optional[str | Path] = None,
    set_overrides: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Return a copy of `config` with `--images`, `--masks`, `--output`, and repeatable
    `--set KEY=VALUE` / `--set stage.KEY=VALUE` CLI overrides applied before validation.
    """
    out = copy.deepcopy(config)
    defaults = out.setdefault("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("Top-level '[defaults]' must be a TOML table/dictionary.")
    jobs = out.get("jobs", [])

    def _resolve_cwd_path(p_val: str | Path) -> str:
        p = Path(p_val)
        return str(p.resolve()) if not p.is_absolute() else str(p)

    if images is not None:
        resolved_img = _resolve_cwd_path(images)
        defaults["images"] = resolved_img
        for j in jobs:
            if isinstance(j, dict) and "images" in j:
                j["images"] = resolved_img
    if masks is not None:
        resolved_msk = _resolve_cwd_path(masks)
        defaults["masks"] = resolved_msk
        for j in jobs:
            if isinstance(j, dict) and "masks" in j:
                j["masks"] = resolved_msk
    if output is not None:
        resolved_out = _resolve_cwd_path(output)
        defaults["output"] = resolved_out
        for j in jobs:
            if isinstance(j, dict) and "output" in j:
                j["output"] = resolved_out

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
        "sample_sheet",
    }

    for expr in set_overrides or []:
        key, val = parse_set_override(expr)
        if "." not in key:
            if key in path_keys and isinstance(val, str):
                val = _resolve_cwd_path(val)
            defaults[key] = val
        else:
            prefix, subkey = key.split(".", 1)
            prefix_low = prefix.strip().lower()
            subkey = subkey.strip()
            if not subkey:
                raise ValueError(f"Invalid --set override '{expr}': empty key after '.'.")
            if subkey in path_keys and isinstance(val, str):
                val = _resolve_cwd_path(val)
            if prefix_low == "defaults":
                defaults[subkey] = val
            else:
                matched = [
                    j
                    for j in jobs
                    if isinstance(j, dict)
                    and (
                        str(j.get("type", "")).strip().lower() == prefix_low
                        or str(j.get("name", "")).strip().lower() == prefix_low
                    )
                ]
                if not matched:
                    avail = sorted(
                        {str(j.get("type", "")).lower() for j in jobs if isinstance(j, dict) and j.get("type")}
                        | {str(j.get("name", "")).lower() for j in jobs if isinstance(j, dict) and j.get("name")}
                    )
                    raise ValueError(
                        f"--set override '{expr}' targets unknown stage '{prefix}'. "
                        f"Available stage targets in config: {', '.join(avail) or '(none)'}"
                    )
                for j in matched:
                    j[subkey] = val

    return out


def _compute_pipeline_config_hash(
    defaults: Dict[str, Any],
    enabled_jobs: List[Dict[str, Any]],
    eff_output_mode: str,
) -> str:
    """Compute a deterministic SHA256 fingerprint of the effective pipeline configuration."""
    transient_default_keys = {
        "images",
        "masks",
        "whole_cell_masks",
        "whole_cell_masks_directory",
        "output",
        "input",
        "include_glob",
        "exclude_glob",
        "recursive",
        "merge_tables",
        "sample_sheet",
        "split_positions",
    }
    transient_job_keys = {"images", "masks", "whole_cell_masks", "whole_cell_masks_directory", "output", "input", "_implicit", "enabled"}
    norm_defaults = {k: v for k, v in sorted(defaults.items()) if k not in transient_default_keys}
    norm_jobs = [
        {k: v for k, v in sorted(j.items()) if k not in transient_job_keys}
        for j in enabled_jobs
    ]
    payload = {
        "output_mode": eff_output_mode,
        "defaults": norm_defaults,
        "jobs": norm_jobs,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _discover_batch_work_items(
    images_src: Union[str, Path],
    masks_src: Optional[Union[str, Path]] = None,
    wc_masks_src: Optional[Union[str, Path]] = None,
    *,
    mask_pattern: Optional[str] = None,
    include_glob: Optional[str] = None,
    exclude_glob: Optional[str] = None,
    recursive: bool = False,
    split_positions: bool = True,
    shard: Optional[Tuple[int, int]] = None,
) -> List[_BatchWorkItem]:
    """
    Discover movies, optionally fan out multipoint `.nd2` (`P > 1`) files into per-position
    virtual work items (`{stem}_pos{p:03d}`), sort deterministically, and apply `--shard`.
    """
    from .io import _find_mask_for_stem, discover_image_and_mask_pairs
    from .metadata import inspect_file_metadata
    from .stages import _clean_stem

    pairs = discover_image_and_mask_pairs(
        images_src,
        masks_directory=masks_src,
        mask_pattern=mask_pattern,
        include_glob=include_glob,
        exclude_glob=exclude_glob,
        recursive=recursive,
    )
    wc_map = (
        dict(
            zip(
                [p[0] for p in pairs],
                [
                    p[1]
                    for p in discover_image_and_mask_pairs(
                        images_src,
                        masks_directory=wc_masks_src,
                        mask_pattern=mask_pattern,
                        include_glob=include_glob,
                        exclude_glob=exclude_glob,
                        recursive=recursive,
                    )
                ],
            )
        )
        if wc_masks_src
        else {}
    )

    img_root = Path(images_src)
    mask_root = Path(masks_src) if masks_src else None
    wc_root = Path(wc_masks_src) if wc_masks_src else None

    # Disambiguate colliding stems when recursive=True discovers identical filenames in subfolders
    raw_stems = [_clean_stem(fp) for fp, _ in pairs]
    stem_counts: Dict[str, int] = {}
    for st in raw_stems:
        stem_counts[st] = stem_counts.get(st, 0) + 1

    items: List[_BatchWorkItem] = []
    for img_fp, mask_fp in pairs:
        base_stem = _clean_stem(img_fp)
        rel_sub = img_fp.parent.relative_to(img_root) if (img_root.is_dir() and img_fp != img_root) else None
        if stem_counts.get(base_stem, 0) > 1 and rel_sub is not None and str(rel_sub) not in ("", "."):
            prefix = "_".join(rel_sub.parts)
            eff_stem = f"{prefix}_{base_stem}"
        else:
            eff_stem = base_stem

        wc_fp = wc_map.get(img_fp)

        if split_positions and img_fp.is_file() and img_fp.suffix.lower() == ".nd2":
            try:
                meta = inspect_file_metadata(img_fp)
                n_pos = int(meta.sizes.get("P", 1))
            except Exception:
                n_pos = 1
            if n_pos > 1:
                for p_idx in range(n_pos):
                    pos_stem = f"{eff_stem}_pos{p_idx:03d}"
                    pos_mask = mask_fp
                    if mask_root is not None and mask_root.is_dir():
                        specific = _find_mask_for_stem(
                            mask_root,
                            pos_stem,
                            pos_stem,
                            mask_pattern=mask_pattern,
                            rel_subdir=rel_sub,
                        )
                        if specific is not None:
                            pos_mask = specific
                    pos_wc = wc_fp
                    if wc_root is not None and wc_root.is_dir():
                        specific_wc = _find_mask_for_stem(
                            wc_root,
                            pos_stem,
                            pos_stem,
                            mask_pattern=mask_pattern,
                            rel_subdir=rel_sub,
                        )
                        if specific_wc is not None:
                            pos_wc = specific_wc
                    items.append(
                        _BatchWorkItem(
                            image_path=img_fp,
                            mask_path=pos_mask,
                            wc_mask_path=pos_wc,
                            stem=pos_stem,
                            position=p_idx,
                        )
                    )
                continue

        items.append(
            _BatchWorkItem(
                image_path=img_fp,
                mask_path=mask_fp,
                wc_mask_path=wc_fp,
                stem=eff_stem,
                position=None,
            )
        )

    items.sort(key=lambda it: (it.stem, str(it.image_path), -1 if it.position is None else it.position))
    if shard is not None:
        shard_idx, shard_total = shard
        items = [it for i, it in enumerate(items) if i % shard_total == shard_idx]
    return items


def _find_primary_cell_table(out_dir: Path, stem: str) -> Optional[Path]:
    """Locate the primary single-cell table written for `stem` inside `out_dir`."""
    candidates = [
        f"{stem}_fft_cells.parquet",
        f"{stem}_fft_cells.csv",
        f"{stem}_cwt_cells.parquet",
        f"{stem}_cwt_cells.csv",
        f"{stem}_stft_cells.parquet",
        f"{stem}_stft_cells.csv",
        f"{stem}_cells.parquet",
        f"{stem}_cells.csv",
    ]
    for cname in candidates:
        p = out_dir / cname
        if p.exists() and p.is_file():
            return p
    return None


def _collect_item_artifacts(out_dir: Path, stem: str, eff_output_mode: str) -> List[str]:
    """Collect expected primary output artifact paths produced for `stem` in `out_dir`."""
    arts: List[str] = []
    if eff_output_mode in ("compact", "full"):
        zp = out_dir / f"{stem}.zarr"
        if zp.exists():
            arts.append(str(zp.resolve()))
    for p in sorted(out_dir.glob(f"{stem}_*")):
        if p.is_file() and p.suffix.lower() in (".parquet", ".csv", ".tsv", ".tif", ".tiff"):
            arts.append(str(p.resolve()))
    return arts


def _count_cells_for_stem(out_dir: Path, stem: str) -> int:
    """Count unique cells (preferring `cell_id > 0`) from the primary table for `stem`."""
    tbl_p = _find_primary_cell_table(out_dir, stem)
    if tbl_p is None:
        return 0
    try:
        from .io import load_dataframe_safely

        df = load_dataframe_safely(tbl_p)
        if df is None or len(df) == 0:
            return 0
        if "cell_id" in df.columns:
            cids = df["cell_id"].dropna()
            fg = cids[cids > 0]
            return int(fg.nunique()) if len(fg) > 0 else int(cids.nunique())
        return int(len(df))
    except Exception:
        return 0


def _check_done_state(state_path: Path, config_sha256: str) -> Optional[Dict[str, Any]]:
    """
    Return parsed `.done.json` state dict if valid, config SHA256 matches, AND every
    recorded primary output artifact still exists on disk; otherwise return `None`.
    """
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("config_sha256") != config_sha256:
        return None
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) == 0:
        return None
    for art in artifacts:
        if not art or not Path(str(art)).exists():
            return None
    return data


def _write_done_state(
    state_path: Path,
    *,
    config_sha256: str,
    item: _BatchWorkItem,
    n_cells: int,
    artifacts: List[str],
) -> None:
    """Atomically persist `<output>/.cellstream_state/<stem>.done.json`."""
    from . import __version__

    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_sha256": config_sha256,
        "cellstream_version": str(__version__),
        "movie_stem": item.stem,
        "source_file": item.image_path.name,
        "position": item.position,
        "n_cells": int(n_cells),
        "artifacts": list(artifacts),
    }
    tmp_p = state_path.with_suffix(".done.json.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_p.replace(state_path)


def _write_batch_summary(out_dir: Path, rows: List[Dict[str, Any]]) -> Path:
    """Write `batch_summary.csv` and print a concise Rich batch summary table."""
    import pandas as pd

    cols = [
        "movie_stem",
        "source_file",
        "position",
        "mask_file",
        "status",
        "n_cells",
        "elapsed_s",
        "peak_ram_mb",
        "error",
    ]
    df = pd.DataFrame(rows, columns=cols)
    out_csv = out_dir / "batch_summary.csv"
    df.to_csv(out_csv, index=False)

    tbl = Table(title="Batch Execution Summary", show_header=True, header_style="bold cyan")
    tbl.add_column("Movie Stem")
    tbl.add_column("Pos")
    tbl.add_column("Status")
    tbl.add_column("Cells", justify="right")
    tbl.add_column("Elapsed", justify="right")
    tbl.add_column("Peak RAM", justify="right")
    tbl.add_column("Error")
    for r in rows:
        st = str(r.get("status", ""))
        st_fmt = (
            f"[bold green]{st}[/]"
            if st == "ok"
            else (f"[yellow]{st}[/]" if st == "skipped" else f"[bold red]{st}[/]")
        )
        pos_val = "" if r.get("position") is None or r.get("position") == "" else str(r.get("position"))
        err_s = str(r.get("error") or "")
        tbl.add_row(
            str(r.get("movie_stem", "")),
            pos_val,
            st_fmt,
            str(r.get("n_cells", 0)),
            f"{float(r.get('elapsed_s', 0.0)):.2f}s",
            f"{float(r.get('peak_ram_mb', 0.0)):.0f} MB",
            err_s[:80] + ("..." if len(err_s) > 80 else ""),
        )
    console.print(tbl)
    console.print(f"[dim]Batch summary written to {out_csv}[/]")
    return out_csv


def _merge_cohort_tables(
    out_dir: Path,
    items: List[_BatchWorkItem],
    summary_rows: List[Dict[str, Any]],
    sample_sheet: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Merge per-movie single-cell tables into `cohort_cells.parquet` with `movie_stem`,
    `source_file`, and `position` columns, optionally left-joining `sample_sheet` metadata.
    """
    import pandas as pd
    from .io import load_dataframe_safely, save_dataframe_safely

    status_by_stem = {str(r["movie_stem"]): str(r["status"]) for r in summary_rows}
    frames: List[pd.DataFrame] = []
    for item in items:
        if status_by_stem.get(item.stem) not in ("ok", "skipped"):
            continue
        tbl_p = _find_primary_cell_table(out_dir, item.stem)
        if tbl_p is None:
            continue
        df = load_dataframe_safely(tbl_p)
        if df is None or len(df) == 0:
            continue
        df = df.copy()
        for col_name, col_val in (
            ("position", item.position),
            ("source_file", item.image_path.name),
            ("movie_stem", item.stem),
        ):
            if col_name in df.columns:
                df[col_name] = col_val
            else:
                df.insert(0, col_name, col_val)
        frames.append(df)

    if not frames:
        console.print("[yellow]Warning: merge_tables=true requested, but no single-cell tables were found to merge.[/]")
        return None

    cohort = pd.concat(frames, ignore_index=True)

    if sample_sheet is not None:
        sheet_p = Path(sample_sheet)
        if not sheet_p.exists():
            raise FileNotFoundError(f"sample_sheet file not found: {sheet_p}")
        sheet = load_dataframe_safely(sheet_p)
        if sheet is not None and len(sheet) > 0:
            sheet = sheet.copy()
            # Choose join key cleanly: prefer `movie_stem`, then `source_file`, then `filename`
            if "movie_stem" in sheet.columns:
                sheet["_join_key"] = sheet["movie_stem"].astype(str).str.strip()
                cohort["_join_key"] = cohort["movie_stem"].astype(str).str.strip()
                drop_cols = ["movie_stem"]
            elif "source_file" in sheet.columns:
                sheet["_join_key"] = sheet["source_file"].astype(str).str.strip()
                cohort["_join_key"] = cohort["source_file"].astype(str).str.strip()
                drop_cols = ["source_file"]
            elif "filename" in sheet.columns:
                raw_fn = sheet["filename"].astype(str).str.strip()
                # Support matching exact filename OR stem against movie_stem/source_file
                source_set = set(cohort["source_file"].astype(str))
                stem_set = set(cohort["movie_stem"].astype(str))
                if any(v in source_set for v in raw_fn):
                    sheet["_join_key"] = raw_fn
                    cohort["_join_key"] = cohort["source_file"].astype(str).str.strip()
                elif any(v in stem_set for v in raw_fn):
                    sheet["_join_key"] = raw_fn
                    cohort["_join_key"] = cohort["movie_stem"].astype(str).str.strip()
                else:
                    sheet["_join_key"] = raw_fn.map(lambda s: Path(s).stem)
                    cohort["_join_key"] = cohort["movie_stem"].astype(str).str.strip()
                drop_cols = ["filename"]
            else:
                raise ValueError(
                    f"sample_sheet '{sheet_p.name}' must contain a 'movie_stem', 'source_file', or 'filename' column "
                    f"(found columns: {list(sheet.columns)})."
                )

            meta_cols = [c for c in sheet.columns if c not in drop_cols and c != "_join_key" and c not in cohort.columns]
            sheet_dedup = sheet[["_join_key"] + meta_cols].drop_duplicates(subset=["_join_key"], keep="first")
            cohort = cohort.merge(sheet_dedup, on="_join_key", how="left").drop(columns=["_join_key"])

    saved = save_dataframe_safely(cohort, out_dir / "cohort_cells.parquet")
    console.print(f"[bold green][OK] Merged {len(frames)} table(s) ({len(cohort)} rows) -> {saved}[/]")
    return saved


def _run_dry_run_preflight(
    jobs: List[Dict[str, Any]],
    defaults: Dict[str, Any],
    eff_output_mode: str,
    check_inputs: bool = True,
    shard: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Validate resolved job chaining and perform real input preflight checks during ``--dry-run``:
    path existence, `(image, mask)` pair discovery (including multipoint fan-out & sharding,
    flagging unmatched movies), header metadata inspection (`axes`, `shape`, `dt_s`, `channels`, `P`),
    and per-file `MemoryPlan` budgets.
    """
    from .io import plan_memory_strategy
    from .metadata import apply_metadata_overrides, inspect_file_metadata

    resolved_plan: List[Tuple[int, Dict[str, Any], str, str, Dict[str, Any]]] = []
    previous_output: Optional[str] = None
    seen_image_inputs: List[Tuple[str, Optional[str], str, Optional[float], Dict[str, Any]]] = []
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
                        seen_image_inputs.append((key[0], key[1], z_pol, ds_by, resolved_params))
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
        for images_src, masks_src, z_pol, ds_by, rparams in seen_image_inputs:
            try:
                work_items = _discover_batch_work_items(
                    images_src,
                    masks_src=masks_src,
                    mask_pattern=rparams.get("mask_pattern", defaults.get("mask_pattern")),
                    include_glob=rparams.get("include_glob", defaults.get("include_glob")),
                    exclude_glob=rparams.get("exclude_glob", defaults.get("exclude_glob")),
                    recursive=bool(rparams.get("recursive", defaults.get("recursive", False))),
                    split_positions=bool(defaults.get("split_positions", True)),
                    shard=shard,
                )
            except FileNotFoundError:
                work_items = []

            if not work_items:
                console.print(f"[yellow]Preflight warning: no microscopy files discovered in {images_src}[/]")
                continue

            unmatched = [it.stem for it in work_items if masks_src and it.mask_path is None]
            shard_note = f", shard {shard[0]}/{shard[1]}" if shard is not None else ""
            preflight_tbl = Table(
                title=f"Preflight Input Inspection ({len(work_items)} item(s){shard_note})",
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

            dt_ov = defaults.get("dt_s")
            vx_ov = defaults.get("voxel_um")
            ch_ov = defaults.get("channel_names")

            max_show = 50
            for it in work_items[:max_show]:
                label_name = (
                    f"{it.image_path.name} [pos {it.position}]"
                    if it.position is not None
                    else it.image_path.name
                )
                mask_label = (
                    it.mask_path.name
                    if it.mask_path is not None
                    else ("[yellow]UNMATCHED[/]" if masks_src else "—")
                )
                try:
                    meta = inspect_file_metadata(it.image_path)
                    if dt_ov is not None or vx_ov is not None or ch_ov is not None:
                        meta = apply_metadata_overrides(
                            meta,
                            dt_s=dt_ov,
                            voxel_um=vx_ov,
                            channel_names=ch_ov,
                        )
                    plan = plan_memory_strategy(meta, downsample_by=ds_by, z_policy=z_pol)
                    axes_shape = f"{meta.raw_axes} {meta.raw_shape}"
                    dt_str = f"{meta.dt_s:.4g}s" if meta.dt_s is not None else "?"
                    ch_str = ", ".join(meta.channel_names) if meta.channel_names else str(meta.sizes.get("C", "?"))
                    p_cnt = int(meta.sizes.get("P", 1))
                    p_str = (
                        f"[bold yellow]{it.position}/{p_cnt}[/]"
                        if it.position is not None
                        else (f"[bold yellow]{p_cnt}[/]" if p_cnt > 1 else "1")
                    )
                    mem_str = f"{plan.output_float32_bytes / (1024**2):.1f} MB ({plan.recommended_mode})"
                except PipelineCancelledError:
                    raise
                except Exception as exc:
                    axes_shape = f"[red]inspect error: {exc}[/]"
                    dt_str = "?"
                    ch_str = "?"
                    p_str = "?"
                    mem_str = "—"
                preflight_tbl.add_row(label_name, mask_label, axes_shape, dt_str, ch_str, p_str, mem_str)

            console.print(preflight_tbl)
            if len(work_items) > max_show:
                console.print(f"[dim]... and {len(work_items) - max_show} more item(s) omitted from preflight table.[/]")
            if unmatched:
                console.print(
                    f"[bold yellow]Warning: {len(unmatched)} item(s) have no matching mask in {masks_src}: "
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
    images: Optional[str | Path] = None,
    masks: Optional[str | Path] = None,
    output: Optional[str | Path] = None,
    set_overrides: Optional[Sequence[str]] = None,
    shard: Optional[str] = None,
    skip_existing: bool = False,
    continue_on_error: bool = False,
    progress_cb: Optional[Callable[[int, int, str, float, str], Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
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
    images, masks, output : str or Path, optional
        CLI path overrides allowing one shared `.toml` protocol to run across folders.
    set_overrides : sequence of str, optional
        Repeatable `KEY=VALUE` or `stage.KEY=VALUE` overrides parsed with TOML value typing.
    shard : str, optional
        Deterministic job-array sharding spec `INDEX/TOTAL` (`0 <= INDEX < TOTAL`).
    skip_existing : bool, default False
        Skip work items whose `.cellstream_state/<stem>.done.json` matches the effective
        config SHA256 AND whose recorded primary output artifacts still exist on disk.
    continue_on_error : bool, default False
        Isolate per-movie exceptions, record failures in `batch_summary.csv`, process remaining
        movies, and raise `BatchPipelineError` (non-zero CLI exit) at the end if any failed.
    """
    import gc
    import psutil

    shard_tuple = parse_shard_spec(shard)

    # Load raw config, apply CLI overrides BEFORE validation so override typos are caught too
    config = load_job_config(config_path, validate=False)
    if images is not None or masks is not None or output is not None or set_overrides:
        config = apply_cli_overrides(
            config,
            images=images,
            masks=masks,
            output=output,
            set_overrides=set_overrides,
        )
    validate_pipeline_config(config, allow_unknown_keys=allow_unknown_keys)

    defaults = dict(config.get("defaults", {}))
    eff_output_mode = resolve_output_mode(defaults, cli_override=output_mode)
    defaults.pop("keep_raw_timeseries", None)
    defaults.pop("output_mode", None)
    merge_tables_flag = bool(defaults.get("merge_tables", False))
    sample_sheet_path = defaults.get("sample_sheet")
    split_positions_flag = bool(defaults.get("split_positions", True))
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
        _run_dry_run_preflight(jobs, defaults, eff_output_mode, check_inputs=check_inputs, shard=shard_tuple)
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

    # Per-movie batch orchestrator: handles `compact`, `tables`, and `full` modes uniformly
    # whenever the pipeline begins with `ingest` (explicit or implicit), providing:
    #   - multipoint `.nd2` fan-out (`split_positions`)
    #   - deterministic `--shard INDEX/TOTAL`
    #   - config-hashed + artifact-verified `--skip-existing`
    #   - per-movie fault isolation (`--continue-on-error`)
    #   - `batch_summary.csv` + optional `merge_tables` & `sample_sheet` cohort merging
    per_movie_jobs, trailing_jobs = _split_streamable_ingest_prefix(jobs)
    use_per_movie_batch = len(jobs) >= 1 and str(jobs[0].get("type", "")).lower() == "ingest"

    if use_per_movie_batch:
        from .io import (
            _sanitize_metadata,
            flush_memory_zarr_to_disk,
            register_memory_zarr,
            unregister_memory_zarr,
        )
        from .stages import _open_group_rw

        ingest_entry = {k: v for k, v in jobs[0].items() if k != "_implicit"}
        _, _, ingest_resolved = resolve_job_params(ingest_entry, defaults, None)
        images_src = ingest_resolved.get("images")
        masks_src = ingest_resolved.get("masks")
        wc_masks_src = ingest_resolved.get("whole_cell_masks") or ingest_resolved.get("whole_cell_masks_directory")
        if not images_src or not Path(images_src).exists():
            raise FileNotFoundError(f"Images path not found: {images_src}")

        work_items = _discover_batch_work_items(
            images_src,
            masks_src=masks_src,
            wc_masks_src=wc_masks_src,
            mask_pattern=ingest_resolved.get("mask_pattern", defaults.get("mask_pattern")),
            include_glob=ingest_resolved.get("include_glob", defaults.get("include_glob")),
            exclude_glob=ingest_resolved.get("exclude_glob", defaults.get("exclude_glob")),
            recursive=bool(ingest_resolved.get("recursive", defaults.get("recursive", False))),
            split_positions=split_positions_flag,
            shard=shard_tuple,
        )

        base_parent = Path(images_src) if Path(images_src).is_dir() else Path(images_src).parent
        out_dir = Path(ingest_resolved.get("output") or (base_parent / "ingest_zarr"))
        out_dir.mkdir(parents=True, exist_ok=True)
        state_dir = out_dir / ".cellstream_state"
        config_sha256 = _compute_pipeline_config_hash(defaults, jobs, eff_output_mode)

        use_mem_stream = eff_output_mode in ("compact", "tables")
        need_raw_after_processed = any(str(je.get("type", "")).lower() == "crop_cells" for je in per_movie_jobs)
        need_temp_zarr_for_tables = eff_output_mode == "tables" and len(trailing_jobs) > 0
        temp_zarr_ctx = (
            tempfile.TemporaryDirectory(prefix="cellstream_tables_zarr_")
            if need_temp_zarr_for_tables
            else None
        )

        shard_msg = f" [shard {shard_tuple[0]}/{shard_tuple[1]}]" if shard_tuple is not None else ""
        exec_kind = "in-memory" if use_mem_stream else "disk-backed"
        console.print(
            f"[bold cyan]Processing {len(work_items)} item(s) ({exec_kind}, {1 + len(per_movie_jobs)} stage(s)/item, output_mode='{eff_output_mode}'{shard_msg})...[/]"
        )

        summary_rows: List[Dict[str, Any]] = []
        failed_items: List[Tuple[str, str]] = []
        proc = psutil.Process(os.getpid())

        try:
            zarr_stage_dir = Path(temp_zarr_ctx.name) if temp_zarr_ctx is not None else out_dir

            for mov_i, item in enumerate(work_items, start=1):
                check_cancelled(cancel_check)
                state_path = state_dir / f"{item.stem}.done.json"
                pos_lbl = f" [pos {item.position}]" if item.position is not None else ""
                console.print(f"\n[bold magenta]━━ Item [{mov_i}/{len(work_items)}]: {item.image_path.name}{pos_lbl} ({item.stem}) ━━[/]")

                if skip_existing:
                    prev_state = _check_done_state(state_path, config_sha256)
                    if prev_state is not None:
                        n_cells_prev = int(prev_state.get("n_cells", 0))
                        console.print(
                            f"[yellow][SKIP][/] {item.stem} already completed (config hash & outputs verified)."
                        )
                        summary_rows.append(
                            {
                                "movie_stem": item.stem,
                                "source_file": item.image_path.name,
                                "position": "" if item.position is None else item.position,
                                "mask_file": item.mask_path.name if item.mask_path is not None else "",
                                "status": "skipped",
                                "n_cells": n_cells_prev,
                                "elapsed_s": 0.0,
                                "peak_ram_mb": round(proc.memory_info().rss / (1024**2), 1),
                                "error": "",
                            }
                        )
                        continue

                t0_item = time.perf_counter()
                ram_peak = proc.memory_info().rss / (1024**2)
                virtual_store = zarr_stage_dir / f"{item.stem}.zarr"
                mem_root = register_memory_zarr(virtual_store) if use_mem_stream else None

                try:
                    # Step 1: Ingest single item
                    single_ingest = dict(ingest_entry)
                    single_ingest["images"] = str(item.image_path)
                    single_ingest["output"] = str(zarr_stage_dir)
                    single_ingest["output_stem"] = item.stem
                    if item.position is not None:
                        single_ingest["position"] = item.position
                    else:
                        single_ingest.pop("position", None)
                    if item.mask_path is not None:
                        single_ingest["masks"] = str(item.mask_path)
                    else:
                        single_ingest.pop("masks", None)
                    if item.wc_mask_path is not None:
                        single_ingest["whole_cell_masks"] = str(item.wc_mask_path)
                    else:
                        single_ingest.pop("whole_cell_masks", None)
                        single_ingest.pop("whole_cell_masks_directory", None)

                    console.print(
                        f"[bold blue]Step [1/{total_jobs}]:[/] Processing job type='[yellow]ingest[/]' ({exec_kind})..."
                    )
                    jtype0, mode0, params0 = resolve_job_params(single_ingest, defaults, None)
                    run_job(jtype0, mode0, params0, dry_run=False)
                    ram_peak = max(ram_peak, proc.memory_info().rss / (1024**2))
                    console.print(f"[bold green][OK] Step [1/{total_jobs}] completed.[/]")

                    # Steps 2..K: Run all per-movie chained stages against `virtual_store`
                    prev_out = str(virtual_store)
                    for s_off, job_entry in enumerate(per_movie_jobs, start=2):
                        check_cancelled(cancel_check)
                        j_lbl = str(job_entry.get("type") or "")
                        if progress_cb is not None:
                            progress_cb(
                                s_off - 1,
                                total_jobs,
                                j_lbl,
                                float(s_off - 1) / max(1, total_jobs),
                                f"{item.stem}: stage {s_off}/{total_jobs} ({j_lbl})",
                            )
                        console.print(
                            f"[bold blue]Step [{s_off}/{total_jobs}]:[/] Processing job type='[yellow]{j_lbl}[/]'..."
                        )
                        j_step = dict(job_entry)
                        if need_temp_zarr_for_tables and not j_step.get("output"):
                            j_step["output"] = str(out_dir)
                        jtype, mode, resolved_params = resolve_job_params(j_step, defaults, prev_out)
                        run_job(jtype, mode, resolved_params, dry_run=False)
                        check_cancelled(cancel_check)
                        ram_peak = max(ram_peak, proc.memory_info().rss / (1024**2))
                        # Free raw_timeseries immediately once `processed` replaces it to cut peak RAM in half
                        if (
                            mem_root is not None
                            and (not need_raw_after_processed)
                            and ("processed" in mem_root)
                            and ("raw_timeseries" in mem_root)
                        ):
                            del mem_root["raw_timeseries"]
                        console.print(f"[bold green][OK] Step [{s_off}/{total_jobs}] completed.[/]")

                    if mem_root is not None:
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
                    else:
                        # Disk-backed `output_mode='full'`: stamp pipeline metadata onto the written Zarr
                        if virtual_store.exists():
                            try:
                                disk_root = _open_group_rw(virtual_store)
                                disk_root.attrs["cellstream_pipeline_log"] = _sanitize_metadata(executed_log)
                                disk_root.attrs["output_mode"] = eff_output_mode
                            except Exception:
                                pass

                    # Rescue any per-item sidecar files written to temp staging dir so artifact check sees them
                    if need_temp_zarr_for_tables and temp_zarr_ctx is not None:
                        for f_item in Path(temp_zarr_ctx.name).glob(f"{item.stem}_*"):
                            if f_item.is_file() and not f_item.name.endswith(".zarr"):
                                dest = out_dir / f_item.name
                                if not dest.exists():
                                    shutil.copy2(str(f_item), str(dest))

                    elapsed = time.perf_counter() - t0_item
                    ram_peak = max(ram_peak, proc.memory_info().rss / (1024**2))
                    n_cells = _count_cells_for_stem(out_dir, item.stem)
                    artifacts = _collect_item_artifacts(out_dir, item.stem, eff_output_mode)
                    if artifacts:
                        _write_done_state(
                            state_path,
                            config_sha256=config_sha256,
                            item=item,
                            n_cells=n_cells,
                            artifacts=artifacts,
                        )
                    summary_rows.append(
                        {
                            "movie_stem": item.stem,
                            "source_file": item.image_path.name,
                            "position": "" if item.position is None else item.position,
                            "mask_file": item.mask_path.name if item.mask_path is not None else "",
                            "status": "ok",
                            "n_cells": n_cells,
                            "elapsed_s": round(elapsed, 3),
                            "peak_ram_mb": round(ram_peak, 1),
                            "error": "",
                        }
                    )
                except PipelineCancelledError:
                    raise
                except Exception as exc:
                    elapsed = time.perf_counter() - t0_item
                    ram_peak = max(ram_peak, proc.memory_info().rss / (1024**2))
                    err_str = f"{type(exc).__name__}: {exc}"
                    summary_rows.append(
                        {
                            "movie_stem": item.stem,
                            "source_file": item.image_path.name,
                            "position": "" if item.position is None else item.position,
                            "mask_file": item.mask_path.name if item.mask_path is not None else "",
                            "status": "failed",
                            "n_cells": 0,
                            "elapsed_s": round(elapsed, 3),
                            "peak_ram_mb": round(ram_peak, 1),
                            "error": err_str,
                        }
                    )
                    failed_items.append((item.stem, err_str))
                    if continue_on_error:
                        console.print(f"[bold red][ERROR] Item '{item.stem}' failed: {err_str}[/]")
                        traceback.print_exc()
                    else:
                        _write_batch_summary(out_dir, summary_rows)
                        raise
                finally:
                    if mem_root is not None:
                        unregister_memory_zarr(virtual_store)
                        mem_root.clear()
                        del mem_root
                    gc.collect()

            # Run any trailing dataset-level stages (e.g., `manifold`, `custom`) over the flushed stores
            if trailing_jobs and any(r["status"] in ("ok", "skipped") for r in summary_rows):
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
                for f_item in Path(temp_zarr_ctx.name).iterdir():
                    if f_item.is_file() and not f_item.name.endswith(".zarr"):
                        dest = out_dir / f_item.name
                        if not dest.exists():
                            shutil.move(str(f_item), str(dest))
                temp_zarr_ctx.cleanup()
                console.print(
                    f"[dim]Cleaned up transient Zarr staging directory (output_mode='tables'; flat tables remain in {out_dir}).[/]"
                )

        summary_csv = _write_batch_summary(out_dir, summary_rows)

        if merge_tables_flag or sample_sheet_path:
            _merge_cohort_tables(out_dir, work_items, summary_rows, sample_sheet=sample_sheet_path)

        if failed_items:
            raise BatchPipelineError(
                f"Batch finished with {len(failed_items)}/{len(work_items)} failed item(s): "
                + ", ".join(f"{st} ({err})" for st, err in failed_items[:5])
                + f". See {summary_csv}."
            )

        console.print(f"\n[bold green][OK] All {total_jobs} job(s) finished (output_mode='{eff_output_mode}').[/]")
        return

    # Standard stage-by-stage path (pipelines starting from an existing disk Zarr or non-ingest macro job)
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
                        except PipelineCancelledError:
                            raise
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
                except PipelineCancelledError:
                    raise
                except Exception as exc:
                    console.print(f"[yellow]Warning: could not finalize Zarr metadata for {sp}: {exc}[/]")

    console.print(f"[bold green][OK] All {total_jobs} job(s) finished.[/]")
