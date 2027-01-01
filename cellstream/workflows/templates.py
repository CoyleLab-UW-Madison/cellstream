"""
cellstream.workflows.templates

Single canonical preset registry shared by the CLI (`cellstream init`),
declarative TOML pipelines (`cellstream run`), and the `napari-cellstream`
`Load / Apply .toml` dropdown.

Presets fall into two tiers:
  1. `BASE_WORKFLOW_PRESETS`: minimal, physically calibrated (mHz) starter
     workflows that map 1-to-1 to `TUTORIALS/base_cases/` and the Napari GUI.
  2. Extended application presets (`glp1r_coupling`, `opto_dmd_triage`,
     `stemcell_vocoder`, `nls_wave_navigator`, `volumetric_3d`, `fm_segment`,
     `zstack_3d_waves`) preserved for CLI workflows and backwards compatibility.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BASE_WORKFLOW_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "fm_barcodes_vocoder",
        "label": "01 - Mask-Free FM Barcodes + Phase Vocoder",
        "description": "Phase Vocoder + Spatial Lock-In -> mask-free iso-frequency FM domain segmentation -> single-cell table.",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {
                "type": "fft",
                "min_freq_mhz": 8.0,
                "max_freq_mhz": 65.0,
                "vocoder": True,
                "lock_in": True,
            },
            {
                "type": "segment_domains",
            },
        ],
    },
    {
        "id": "biosensor_lock_in",
        "label": "02 - Biosensor Lock-In (Attached Masks)",
        "description": "Auto channel lag-align -> Phase Vocoder + Carrier-Weighted Spatial Lock-In on external or Cellpose masks.",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {"type": "lag_align"},
            {
                "type": "fft",
                "min_freq_mhz": 8.0,
                "max_freq_mhz": 65.0,
                "vocoder": True,
                "lock_in": True,
            },
        ],
    },
    {
        "id": "dual_phase_unmix",
        "label": "03 - Dual-Phase 2x2 Unmix (Fixed -34 deg)",
        "description": "Auto lag-align -> Phase Vocoder + Lock-In -> closed-form 2x2 front/back-seat unmixing (0 deg & -34 deg).",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {"type": "lag_align"},
            {
                "type": "fft",
                "min_freq_mhz": 8.0,
                "max_freq_mhz": 65.0,
                "vocoder": True,
                "lock_in": True,
            },
            {
                "type": "dual_phase_unmix",
                "readout_channel": 1,
                "seat_2_angle_deg": -34.0,
            },
        ],
    },
    {
        "id": "dual_phase_unmix_live_3ch",
        "label": "03b - Dual-Phase 2x2 Unmix (Live 2nd Carrier Ch2)",
        "description": "Auto lag-align -> Phase Vocoder + Lock-In -> live per-cell 2x2 unmixing using Ch2 (e.g. EBFP-MinE).",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {"type": "lag_align"},
            {
                "type": "fft",
                "min_freq_mhz": 8.0,
                "max_freq_mhz": 65.0,
                "vocoder": True,
                "lock_in": True,
            },
            {
                "type": "dual_phase_unmix",
                "readout_channel": 1,
                "seat_2_source": "carrier_channel",
                "seat_2_channel": 2,
            },
        ],
    },
    {
        "id": "dynamic_cwt_lock_in",
        "label": "04 - Dynamic Stimulus CWT + Lock-In",
        "description": "Auto lag-align -> seam-safe time-resolved CWT frequency & Spatial Lock-In trajectories.",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {"type": "lag_align"},
            {
                "type": "cwt",
                "min_freq_mhz": 12.0,
                "max_freq_mhz": 65.0,
                "lock_in": True,
            },
        ],
    },
    {
        "id": "long_movie_stft_fm",
        "label": "05 - Long Movie STFT + Lock-In",
        "description": "Auto lag-align -> high-pass sliding-window STFT frequency & dual-phase Lock-In for multi-hour movies.",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 0,
        },
        "jobs": [
            {"type": "lag_align"},
            {
                "type": "stft",
                "min_freq_mhz": 8.0,
                "max_freq_mhz": 65.0,
                "n_fft": 128,
                "hop_length": 4,
                "detrend_window": 15,
                "lock_in": True,
            },
        ],
    },
    {
        "id": "volumetric_3d_waves",
        "label": "06 - 3D Volumetric Spheroid Waves",
        "description": "5D SPIM ingest -> 3D wave-safe register -> Fourier lag-align -> 3D Vocoder -> 3D anisotropic FM domains.",
        "defaults": {
            "output_mode": "compact",
            "carrier_channel": 1,
        },
        "jobs": [
            {
                "type": "ingest",
                "z_policy": "keep",
                "auto_crop_tissue": True,
            },
            {
                "type": "register",
                "reg_channel": 0,
                "temporal_block_s": 30.0,
            },
            {
                "type": "lag_align",
                "align_to_channel": 0,
            },
            {
                "type": "vocoder",
                "z_policy": "keep",
                "min_freq_mhz": 12.0,
                "max_freq_mhz": 48.0,
            },
            {
                "type": "segment_domains",
                "z_thresh": 4.5,
                "freq_cliff_mhz": 2.0,
            },
        ],
    },
]

# Extended / case-study presets plus legacy CLI names
WORKFLOW_PRESETS: Dict[str, Dict[str, Any]] = {
    **{
        p["id"]: {
            "description": p["description"],
            "defaults": copy.deepcopy(p["defaults"]),
            "jobs": copy.deepcopy(p["jobs"]),
        }
        for p in BASE_WORKFLOW_PRESETS
    },
    "fm_segment": {
        "description": "Mask-free 2D/3D FM-barcode auto-segmentation and single-cell FFT/Vocoder profiling (no Cellpose required).",
        "defaults": {
            "carrier_channel": 0,
            "auto_segment": "isofreq",
            "z_thresh": "auto",
            "freq_cliff_mhz": "auto",
            "min_area_px": "auto",
            "fill_holes": True,
            "save_auto_masks": True,
            "z_policy": "max",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "fft"},
        ],
    },
    "glp1r_coupling": {
        "description": "Carrier-coupled split Morlet CWT responder pipeline for multi-channel signaling assays.",
        "defaults": {
            "carrier_channel": 0,
            "min_freq_mhz": 8.0,
            "max_freq_mhz": 60.0,
            "register": True,
            "auto_detect_perturbation": True,
            "fp_alpha": 0.02,
            "min_run_frames": 4,
            "z_policy": "max",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "coupling"},
        ],
    },
    "opto_dmd_triage": {
        "description": "Optogenetic DMD ROI partitioning, drift-checked PRE/ON/POST Vocoder & phenotype triage.",
        "defaults": {
            "carrier_channel": 0,
            "min_freq_mhz": 5.0,
            "max_freq_mhz": 80.0,
            "register": True,
            "drift_threshold_px": 2.5,
            "temporal_block_s": 60.0,
            "target_stream_dt_s": 1.5,
            "guard_dilation_px": 8,
            "z_policy": "max",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "opto_triage"},
        ],
    },
    "stemcell_vocoder": {
        "description": "Dual-channel (MinD, MinE) Phase Vocoder, iso-frequency segmentation, 2D manifold & aclonal coherence.",
        "defaults": {
            "d_channel": 0,
            "e_channel": 1,
            "min_freq_mhz": 8.0,
            "max_freq_mhz": 65.0,
            "register": True,
            "segment_isofreq": True,
            "z_thresh": 5.0,
            "coherence_radius_um": 45.0,
            "z_policy": "max",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "vocoder"},
        ],
    },
    "nls_wave_navigator": {
        "description": "Single-pass windowed streaming navigator, N/C compartment split, Otsu cleaning & limit-cycle isochrons.",
        "defaults": {
            "carrier_channel": 0,
            "window_s": 720.0,
            "step_s": 360.0,
            "min_freq_mhz": 5.0,
            "max_freq_mhz": 60.0,
            "demodulate_envelope": True,
            "window_mode": "hann2",
            "prefetch": True,
            "z_policy": "max",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "navigator"},
        ],
    },
    "zstack_3d_waves": {
        "description": "5D (T, Z, C, Y, X) post-spectral Z-stack wave projection preserving out-of-phase 3D oscillations.",
        "defaults": {
            "d_channel": 0,
            "e_channel": 1,
            "min_freq_mhz": 8.0,
            "max_freq_mhz": 65.0,
            "register": False,
            "segment_isofreq": True,
            "z_thresh": 5.0,
            "z_policy": "spectral_3d",
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "vocoder"},
        ],
    },
    "volumetric_3d": {
        "description": "Full 3D volumetric/lightsheet pipeline: SPIM ingestion, 3D (dZ,dY,dX) reg, lag-restored waves, 3D FM barcodes, 4D tracking & viz3d.",
        "defaults": {
            "carrier_channel": 0,
            "responder_channel": 1,
            "min_freq_mhz": 12.0,
            "max_freq_mhz": 48.0,
            "auto_crop_tissue": True,
            "register": True,
            "temporal_block_s": 30.0,
            "align_channel_lag": True,
            "segment_isofreq": True,
            "z_thresh": 4.5,
            "track_domains_4d": True,
            "quantify_coupling": True,
            "render_showcase": True,
        },
        "jobs": [
            {"type": "manifest"},
            {"type": "volumetric_3d"},
        ],
    },
}

PRESET_ALIASES: Dict[str, str] = {
    "fm_vocoder_autoseg": "fm_barcodes_vocoder",
    "fft_auto_segment": "fm_segment",
    "auto_fm": "fm_segment",
    "fm_barcodes": "fm_barcodes_vocoder",
    "lock_in_masks": "biosensor_lock_in",
    "dual_phase_unmix_fixed": "dual_phase_unmix",
    "dual_phase": "dual_phase_unmix",
    "dynamic_cwt": "dynamic_cwt_lock_in",
    "stimulus_cwt": "dynamic_cwt_lock_in",
    "dynamic_stft_waves": "long_movie_stft_fm",
    "stft_waves": "long_movie_stft_fm",
    "spheroid_3d": "volumetric_3d",
    "lightsheet_3d": "volumetric_3d",
}

COMPOSABLE_PRESET_JOBS: Dict[str, List[Dict[str, Any]]] = {
    "fm_segment": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "vocoder"},
        {"type": "segment_domains", "save_masks_tif": True},
    ],
    "glp1r_coupling": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "register", "reg_channel": 0},
        {"type": "coupled_cwt", "coupling_mode": "morlet"},
    ],
    "opto_dmd_triage": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "register", "reg_channel": 0},
        {"type": "compartments", "compartment_mode": "dmd"},
        {"type": "vocoder"},
    ],
    "stemcell_vocoder": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "register", "reg_channel": 0},
        {"type": "vocoder"},
        {"type": "segment_domains"},
        {"type": "manifold"},
        {"type": "coherence"},
    ],
    "nls_wave_navigator": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "compartments", "compartment_mode": "nuclear_cyto"},
        {"type": "windowed_vocoder"},
    ],
    "zstack_3d_waves": [
        {"type": "manifest"},
        {"type": "ingest"},
        {"type": "vocoder"},
        {"type": "segment_domains"},
        {"type": "manifold"},
        {"type": "coherence"},
    ],
    "volumetric_3d": [
        {"type": "manifest"},
        {"type": "ingest", "z_policy": "keep", "auto_crop_tissue": True},
        {"type": "lag_align"},
        {"type": "register", "reg_channel": 0},
        {"type": "vocoder", "z_policy": "keep"},
        {"type": "segment_domains"},
        {"type": "track_4d"},
        {"type": "coupled_cwt", "coupling_mode": "burst_null", "save_wave_channels": True},
        {"type": "viz3d", "modes": ["showcase"]},
    ],
}


def list_workflow_templates() -> List[Dict[str, str]]:
    """Return a summary list of built-in workflow presets."""
    return [
        {"name": name, "description": spec["description"]}
        for name, spec in WORKFLOW_PRESETS.items()
    ]


def format_toml_value(val: Any) -> str:
    """Serialize a Python/NumPy scalar or sequence cleanly as a TOML literal."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int) or type(val).__name__ in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        return str(int(val))
    if isinstance(val, float) or type(val).__name__ in ("float16", "float32", "float64"):
        f = float(val)
        return "0.0" if not math.isfinite(f) else repr(f)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(format_toml_value(v) for v in val) + "]"
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


_format_toml_value = format_toml_value


# Implicit canonical stage defaults pruned from minimal `.toml` exports unless overridden
CANONICAL_STAGE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "ingest": {
        "z_policy": "max",
        "t_stride": 1,
        "pool_xy": 1,
        "auto_crop_tissue": False,
        "normalize_histogram": False,
        "mean_center": False,
    },
    "lag_align": {
        "channel_delays_s": "auto",
    },
    "register": {
        "registration_mode": "WAVE_SAFE",
        "upsample_factor": 8,
        "suppress_col_fpn": True,
        "smooth_sigma_frames": 2.0,
        "drift_threshold_px": 0.0,
        "drift_threshold_vox": 0.0,
    },
    "fft": {
        "process_full_field": True,
        "save_full_spectra": False,
        "save_cell_table": True,
        "channel_names": "auto",
        "phase_mode": "dual_phase",
        "spatial_weight": "carrier",
        "phase_offset_deg": 0.0,
        "lock_in_smooth_px": 0.0,
    },
    "cwt": {
        "process_full_field": True,
        "save_cell_table": True,
        "num_filter_banks": 1,
        "blocks": "auto",
        "bank_method": "max_pool",
        "temporal_stride": 1,
        "phase_mode": "dual_phase",
        "spatial_weight": "carrier",
        "compensate_channel_delays": True,
        "lock_in_smooth_frames": 5,
        "lock_in_smooth_px": 0.0,
    },
    "stft": {
        "num_filter_banks": 1,
        "blocks": "auto",
        "mean_center": True,
        "normalize_histogram": False,
        "phase_mode": "dual_phase",
        "phase_offset_deg": 0.0,
        "compensate_channel_delays": True,
        "lock_in_smooth_frames": 3,
        "lock_in_smooth_px": 0.0,
    },
    "segment_domains": {
        "segment_method": "isofreq",
        "z_thresh": "auto",
        "freq_cliff_mhz": "auto",
        "min_area_px": "auto",
        "fill_holes": True,
        "rag_merge": True,
        "save_masks_tif": True,
        "min_object_radius_px": 0.0,
    },
    "dual_phase_unmix": {
        "source": "fft",
        "seat_1_angle_deg": 0.0,
        "seat_2_source": "fixed",
        "seat_2_offset_deg": 0.0,
        "min_sep_deg": 10.0,
    },
}


def _resolve_export_output_mode(
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
) -> str:
    """Normalize export verbosity flags into canonical `'compact'`, `'tables'`, or `'full'` modes."""
    if output_mode is not None and str(output_mode).strip():
        m = str(output_mode).strip().lower()
        if m in ("compact", "tables", "full"):
            return m
        if m in ("tables_only", "flat", "minimal", "none"):
            return "tables"
    if keep_raw_timeseries is not None:
        return "full" if bool(keep_raw_timeseries) else "compact"
    return "compact"


def _is_default_val(val: Any, default_val: Any) -> bool:
    """Compare a TOML parameter value against its canonical implicit default."""
    if isinstance(default_val, bool):
        return isinstance(val, bool) and val is default_val
    if isinstance(default_val, (int, float)) and isinstance(val, (int, float)) and not isinstance(val, bool):
        return abs(float(val) - float(default_val)) <= 1e-9
    if isinstance(default_val, str) and isinstance(val, str):
        return val.strip().lower() == default_val.strip().lower()
    return val == default_val


def prune_stage_params(
    stype: str,
    params: Dict[str, Any],
    *,
    carrier_ch: int = 0,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Remove redundant default-valued knobs and uncalibrated raw bin/scale indices
    (when physical mHz bounds are present) so exported `.toml` files stay concise.
    """
    cleaned: Dict[str, Any] = {}
    raw_p = dict(params)

    if stype in ("fft", "cwt", "stft") and "return_lock_in" in raw_p and "lock_in" not in raw_p:
        raw_p["lock_in"] = bool(raw_p.pop("return_lock_in"))
    elif stype in ("fft", "cwt", "stft") and "return_lock_in" in raw_p:
        raw_p.pop("return_lock_in", None)

    if verbose:
        for pk, pv in raw_p.items():
            if pv is None or pk in ("name", "type", "output", "use_gpu", "keep_raw_timeseries", "output_mode"):
                continue
            if pk == "carrier_channel" and int(pv) == carrier_ch and stype != "ingest":
                continue
            cleaned[pk] = pv
        return cleaned

    defaults_map = dict(CANONICAL_STAGE_DEFAULTS.get(stype, {}))
    has_mhz_band = (raw_p.get("min_freq_mhz") is not None) or (raw_p.get("max_freq_mhz") is not None)

    if stype == "fft" and bool(raw_p.get("vocoder", False)):
        defaults_map.update({"normalize_histogram": False, "detrend_degree": 1, "window": "hann"})
    if stype == "cwt" and bool(raw_p.get("lock_in", False)):
        defaults_map.update({"normalize_histogram": False, "mean_center": True})

    for pk, pv in raw_p.items():
        if pv is None or pk in ("name", "type", "output", "use_gpu", "keep_raw_timeseries", "output_mode"):
            continue
        if stype == "ingest" and pk in ("images", "masks"):
            continue
        if pk in ("carrier_channel", "carrier_index") and int(pv) == carrier_ch and stype != "ingest":
            continue
        if stype == "lag_align" and pk == "align_to_channel" and int(pv) == carrier_ch:
            continue
        if stype == "segment_domains" and pk == "segment_method" and str(pv).strip().lower() in ("isofreq", "auto"):
            continue
        if stype == "dual_phase_unmix" and pk == "source" and str(pv).strip().lower() in ("fft", "auto"):
            continue
        if stype == "fft" and has_mhz_band and pk in ("cutoff_frequency_bin", "max_bin"):
            continue
        if stype == "cwt" and has_mhz_band and pk in ("min_scale", "max_scale", "freq_unit"):
            continue
        if stype == "cwt" and pk == "split_at" and (int(pv) == 0 if isinstance(pv, (int, float)) else False):
            continue
        if pk in defaults_map and _is_default_val(pv, defaults_map[pk]):
            continue
        cleaned[pk] = pv

    return cleaned


def serialize_workspace_pipeline_toml(
    ws: Dict[str, Any],
    *,
    root_name: str = "Workspace",
    batch_folder_mode: bool = False,
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
    output_dir: str = "./outputs/cellstream_pipeline",
    fallback_source_path: Optional[str] = None,
    verbose: bool = False,
) -> str:
    """
    Canonical TOML serializer for Workspace Session `_pipeline_log` dicts (shared by
    `napari-cellstream` and CLI tools).
    """
    eff_output_mode = _resolve_export_output_mode(output_mode=output_mode, keep_raw_timeseries=keep_raw_timeseries)
    attrs = ws.get("_attrs", {}) if isinstance(ws.get("_attrs"), dict) else {}
    acq = attrs.get("acquisition", {}) if isinstance(attrs.get("acquisition"), dict) else {}
    log = list(ws.get("_pipeline_log") or attrs.get("cellstream_pipeline_log") or [])

    src_path = str(acq.get("source_path") or attrs.get("source_path") or fallback_source_path or "input_movie.tif")
    masks_path: Optional[str] = str(attrs["masks_source_path"]) if attrs.get("masks_source_path") else None
    carrier_ch = 0
    use_gpu = True
    for st in log:
        if not isinstance(st, dict):
            continue
        p = st.get("params") or {}
        if st.get("type") == "ingest":
            if p.get("images"):
                src_path = str(p["images"])
            if p.get("masks"):
                masks_path = str(p["masks"])
        if "carrier_channel" in p:
            try:
                carrier_ch = int(p["carrier_channel"])
            except Exception:
                pass
        elif "carrier_index" in p:
            try:
                carrier_ch = int(p["carrier_index"])
            except Exception:
                pass
        if "use_gpu" in p:
            use_gpu = bool(p["use_gpu"])

    if batch_folder_mode and src_path:
        sp_p = Path(src_path)
        if sp_p.suffix:
            src_path = str(sp_p.parent)
    if batch_folder_mode and masks_path:
        mp_p = Path(masks_path)
        if mp_p.suffix:
            masks_path = str(mp_p.parent)

    raw_stage_steps = [s for s in log if isinstance(s, dict) and s.get("kind", "stage") == "stage"]
    non_ingest_stages = [s for s in raw_stage_steps if str(s.get("type", "")).lower() != "ingest"]
    chain_display = [str(s.get("type", "?")) for s in (non_ingest_stages or raw_stage_steps)]
    chain_summary = " -> ".join(chain_display) if chain_display else "ingest"

    lines: List[str] = [
        f"# Exported from napari-cellstream Workspace: {root_name}",
        f"# Pipeline chain: {chain_summary}",
        "# Run: cellstream run <file>.toml",
    ]
    if not batch_folder_mode:
        lines.append("# Tip: To batch-run an entire experiment folder, replace `images` with your folder path.")
    dt_s = acq.get("dt_s")
    if dt_s:
        try:
            dt_f = float(dt_s)
            if dt_f > 0:
                lines.append(f"# Acquisition: dt_s = {dt_f:.4f} s (fs_hz = {1.0 / dt_f:.6f} Hz)")
        except Exception:
            pass

    lines.extend(
        [
            "",
            "[defaults]",
            f"images = {format_toml_value(src_path)}",
        ]
    )
    if masks_path:
        lines.append(f"masks = {format_toml_value(masks_path)}")
    lines.extend(
        [
            f"output = {format_toml_value(output_dir)}",
            f"output_mode = {format_toml_value(eff_output_mode)}  # compact | tables | full",
            f"carrier_channel = {carrier_ch}",
        ]
    )
    if not use_gpu or verbose:
        lines.append(f"use_gpu = {format_toml_value(use_gpu)}")
    lines.append("")

    type_counts: Dict[str, int] = {}
    for st in raw_stage_steps:
        t = str(st.get("type") or "").strip().lower()
        type_counts[t] = type_counts.get(t, 0) + 1

    emitted_any_job = False
    used_names: Dict[str, int] = {}
    for st in log:
        if not isinstance(st, dict):
            continue
        kind = str(st.get("kind") or "stage").lower()
        stype = str(st.get("type") or "").strip().lower()
        sname = str(st.get("name") or stype or "step").strip()
        params = dict(st.get("params") or {})

        if kind != "stage" or stype in ("gui_viz", "gui_filter", "note"):
            note_params = ", ".join(f"{k}={v}" for k, v in params.items()) if params else ""
            lines.append(f"# [GUI-only note] {sname} ({note_params})" if note_params else f"# [GUI-only note] {sname}")
            continue

        pruned = prune_stage_params(stype, params, carrier_ch=carrier_ch, verbose=verbose)
        if stype == "ingest" and (not verbose) and len(non_ingest_stages) > 0 and len(pruned) == 0:
            continue

        cnt = used_names.get(sname, 0) + 1
        used_names[sname] = cnt
        emit_name = sname if cnt == 1 else f"{sname}_{cnt}"

        lines.append("[[jobs]]")
        if verbose or type_counts.get(stype, 0) > 1:
            lines.append(f"name = {format_toml_value(emit_name)}")
        lines.append(f"type = {format_toml_value(stype)}")
        for pk, pv in pruned.items():
            lines.append(f"{pk} = {format_toml_value(pv)}")
        lines.append("")
        emitted_any_job = True

    if not emitted_any_job:
        lines.extend(["[[jobs]]", 'type = "ingest"', ""])

    return "\n".join(lines).rstrip() + "\n"


def serialize_result_pipeline_toml(
    root_name: str,
    data: Any,
    fallback_source_path: Optional[str] = None,
    *,
    batch_folder_mode: bool = False,
    output_mode: Optional[str] = None,
    keep_raw_timeseries: Optional[bool] = None,
    output_dir: str = "./outputs/cellstream_pipeline",
) -> str:
    """
    Canonical TOML serializer for either a Workspace Session dict or a standalone
    Results History entry dict (single source of truth shared with `napari-cellstream`).
    """
    if isinstance(data, dict) and (
        (isinstance(data.get("_attrs"), dict) and data["_attrs"].get("is_workspace"))
        or isinstance(data.get("_pipeline_log"), list)
    ):
        return serialize_workspace_pipeline_toml(
            data,
            root_name=root_name,
            batch_folder_mode=batch_folder_mode,
            output_mode=output_mode,
            keep_raw_timeseries=keep_raw_timeseries,
            output_dir=output_dir,
            fallback_source_path=fallback_source_path,
        )

    eff_output_mode = _resolve_export_output_mode(output_mode=output_mode, keep_raw_timeseries=keep_raw_timeseries)
    attrs = data.get("_attrs", {}) if isinstance(data, dict) else {}
    if not isinstance(attrs, dict):
        attrs = {}
    acq = attrs.get("acquisition", {}) if isinstance(attrs.get("acquisition"), dict) else {}
    src_path = str(acq.get("source_path") or fallback_source_path or "input_movie.tif")
    if batch_folder_mode and src_path:
        sp_p = Path(src_path)
        if sp_p.suffix:
            src_path = str(sp_p.parent)

    job_type = str(attrs.get("job_type", "")).lower().strip()
    rn_low = str(root_name).lower()
    if not job_type:
        if rn_low.startswith("stft_result"):
            job_type = "stft"
        elif rn_low.startswith("cwt_result"):
            job_type = "cwt"
        elif rn_low.startswith("fft_result"):
            job_type = "fft"
        elif rn_low.startswith("fm_auto_segment"):
            job_type = "fm_segment"
        elif rn_low.startswith("scout_result"):
            job_type = "windowed_vocoder"
        elif rn_low.startswith("vocoder_3d") or rn_low.startswith("reg3d"):
            job_type = "volumetric_3d"
        else:
            job_type = "fft"

    is_3d = job_type == "volumetric_3d" or int((acq.get("sizes") or {}).get("Z", 1) or 1) > 1
    dt_s = acq.get("dt_s")
    carrier_ch = int(attrs.get("carrier_channel", 0) or 0)
    use_gpu = bool(attrs.get("use_gpu", True))

    lines: List[str] = [
        f"# Exported from napari-cellstream Results History: {root_name}",
        "# Run dry-run: cellstream run <file>.toml --dry-run",
        "# Run job:     cellstream run <file>.toml",
    ]
    if dt_s:
        lines.append(f"# Acquisition: dt_s = {float(dt_s):.4f} s (fs_hz = {1.0 / float(dt_s):.6f} Hz)")
    lines.extend(
        [
            "",
            "[defaults]",
            f"images = {format_toml_value(src_path)}",
            f"output = {format_toml_value(output_dir)}",
            f"output_mode = {format_toml_value(eff_output_mode)}  # compact | tables | full",
            f"carrier_channel = {carrier_ch}",
            f"use_gpu = {format_toml_value(use_gpu)}",
            "",
        ]
    )

    jobs: List[Dict[str, Any]] = []
    if job_type == "fm_segment":
        j: Dict[str, Any] = {
            "name": "fm_auto_segment_fft",
            "type": "fft",
            "auto_segment": "isofreq",
            "save_auto_masks": True,
            "z_thresh": attrs.get("z_thresh", "auto"),
            "freq_cliff_mhz": attrs.get("freq_cliff_mhz", "auto"),
            "min_area_px": attrs.get("min_area_px", "auto"),
            "fill_holes": bool(attrs.get("fill_holes", True)),
        }
        if attrs.get("min_freq_mhz") is not None and float(attrs["min_freq_mhz"]) > 0:
            j["min_freq_mhz"] = float(attrs["min_freq_mhz"])
        if attrs.get("max_freq_mhz") is not None and float(attrs["max_freq_mhz"]) > 0:
            j["max_freq_mhz"] = float(attrs["max_freq_mhz"])
        if float(attrs.get("min_object_radius_px", 0.0) or 0.0) > 0:
            j["min_object_radius_px"] = float(attrs["min_object_radius_px"])
        jobs.append(j)
    elif job_type == "volumetric_3d":
        jobs.append(
            {
                "name": "volumetric_3d_vocoder",
                "type": "volumetric_3d",
                "min_freq_mhz": float(attrs.get("min_freq_mhz", 15.0)),
                "max_freq_mhz": float(attrs.get("max_freq_mhz", 52.0)),
                "z_thresh": float(attrs.get("z_thresh", 4.5)),
            }
        )
    else:
        jobs.append(
            {
                "name": "ingest_movie",
                "type": "ingest",
                "z_policy": "keep" if is_3d else "max",
                "normalize_histogram": False,
            }
        )
        if job_type in ("fft", "fft_vocoder"):
            j = {
                "name": "fft_features",
                "type": "fft",
                "process_full_field": True,
                "save_full_spectra": bool(attrs.get("save_full_spectra", False)),
                "cutoff_frequency_bin": max(1, int(attrs.get("min_bin", 1))),
                "max_bin": int(attrs.get("max_bin", 128)),
                "normalize_histogram": bool(attrs.get("normalize_histogram", True)),
            }
            if float(attrs.get("min_freq_mhz", 0.0) or 0.0) > 0.0:
                j["min_freq_mhz"] = float(attrs["min_freq_mhz"])
            if float(attrs.get("max_freq_mhz", 0.0) or 0.0) > 0.0:
                j["max_freq_mhz"] = float(attrs["max_freq_mhz"])
            if attrs.get("detrend_degree") is not None:
                j["detrend_degree"] = int(attrs["detrend_degree"])
            if attrs.get("window"):
                j["window"] = str(attrs["window"])
            if attrs.get("vocoder"):
                j["vocoder"] = True
            if attrs.get("return_lock_in") or attrs.get("lock_in"):
                j["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                j["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    j["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
                if sm_px > 0.0:
                    j["lock_in_smooth_px"] = sm_px
            jobs.append(j)
        elif job_type == "cwt":
            w_choice = str(attrs.get("wavelet_choice", "gmw"))
            w_params = attrs.get("wavelet_parameters")
            w_str = f"('{w_choice}', {repr(w_params)})" if w_params is not None else w_choice
            j = {
                "name": "cwt_features",
                "type": "cwt",
                "process_full_field": True,
                "min_scale": int(attrs.get("min_scale", 80)),
                "max_scale": int(attrs.get("max_scale", 180)),
                "num_filter_banks": int(attrs.get("num_filter_banks", 1)),
                "freq_unit": str(attrs.get("freq_unit", "hz")),
                "normalize_histogram": bool(attrs.get("normalize_histogram", True)),
                "mean_center": bool(attrs.get("mean_center", False)),
                "wavelet": w_str,
                "nv": int(attrs.get("nv", 32) or 32),
            }
            if bool(attrs.get("use_mhz_band", False)):
                j["min_freq_mhz"] = float(attrs.get("min_freq_mhz", 12.0))
                j["max_freq_mhz"] = float(attrs.get("max_freq_mhz", 65.0))
            if max(1, int(attrs.get("temporal_stride", 1) or 1)) > 1:
                j["temporal_stride"] = int(attrs["temporal_stride"])
            if int(attrs.get("detrend_window", 0) or 0) >= 3:
                j["detrend_window"] = int(attrs["detrend_window"])
            if int(attrs.get("split_at_frame", 0) or 0) > 0:
                j["split_at"] = int(attrs["split_at_frame"])
            if attrs.get("return_lock_in") or attrs.get("lock_in"):
                j["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                j["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    j["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                sm_f = int(attrs.get("lock_in_smooth_frames", 5) or 5)
                if sm_f != 5:
                    j["lock_in_smooth_frames"] = sm_f
                sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
                if sm_px > 0.0:
                    j["lock_in_smooth_px"] = sm_px
            jobs.append(j)
        elif job_type == "stft":
            j = {
                "name": "stft_features",
                "type": "stft",
                "n_fft": int(attrs.get("n_fft", 256)),
                "hop_length": int(attrs.get("hop_length", 4)),
                "detrend_window": int(attrs.get("detrend_window", 15) or 0),
                "min_freq_mhz": float(attrs.get("min_freq_mhz", 8.0)),
                "max_freq_mhz": float(attrs.get("max_freq_mhz", 65.0)),
                "normalize_histogram": bool(attrs.get("normalize_histogram", False)),
                "mean_center": bool(attrs.get("mean_center", True)),
            }
            if attrs.get("return_lock_in") or attrs.get("lock_in"):
                j["lock_in"] = True
                pm = str(attrs.get("phase_mode", "dual_phase"))
                j["phase_mode"] = pm
                if pm in ("custom_angle", "seat_angle"):
                    j["phase_offset_deg"] = float(attrs.get("phase_offset_deg", 0.0))
                sm_f = int(attrs.get("lock_in_smooth_frames", 3) or 3)
                if sm_f != 3:
                    j["lock_in_smooth_frames"] = sm_f
                sm_px = float(attrs.get("lock_in_smooth_px", 0.0) or 0.0)
                if sm_px > 0.0:
                    j["lock_in_smooth_px"] = sm_px
            jobs.append(j)
        elif job_type == "windowed_vocoder":
            jobs.append(
                {
                    "name": "wave_navigator_scout",
                    "type": "windowed_vocoder",
                    "window_s": float(attrs.get("window_s", 360.0)),
                    "step_s": float(attrs.get("step_s", 180.0)),
                    "min_freq_mhz": float(attrs.get("min_freq_mhz", 10.0)),
                    "max_freq_mhz": float(attrs.get("max_freq_mhz", 70.0)),
                }
            )
        else:
            jobs.append({"name": "fft_features", "type": "fft", "process_full_field": True})

    for job in jobs:
        lines.append("[[jobs]]")
        for jk, jv in job.items():
            if jv is not None:
                lines.append(f"{jk} = {format_toml_value(jv)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_preset_toml(
    title: str,
    description: str,
    defaults: Dict[str, Any],
    jobs: List[Dict[str, Any]],
) -> str:
    """Serialize a preset's header, `[defaults]`, and `[[jobs]]` into clean canonical TOML."""
    lines = [
        f"# CellStream Preset: {title}",
        f"# {description}",
        "",
        "[defaults]",
    ]
    for k, v in defaults.items():
        if v is not None:
            lines.append(f"{k} = {_format_toml_value(v)}")
    lines.append("")
    for job in jobs:
        lines.append("[[jobs]]")
        for jk, jv in job.items():
            if jv is not None:
                lines.append(f"{jk} = {_format_toml_value(jv)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def get_gui_starter_presets() -> List[Dict[str, str]]:
    """
    Return the canonical ordered starter workflow presets for `napari-cellstream`'s
    `Load / Apply .toml` dropdown. Every preset is serialized from the same
    single-source-of-truth definitions used by `cellstream init` and `TUTORIALS/base_cases/`.
    """
    out: List[Dict[str, str]] = []
    for p in BASE_WORKFLOW_PRESETS:
        defaults = dict(p["defaults"])
        defaults.setdefault("use_gpu", True)
        toml_str = _render_preset_toml(
            title=p["label"],
            description=p["description"],
            defaults=defaults,
            jobs=p["jobs"],
        )
        out.append(
            {
                "id": p["id"],
                "label": p["label"],
                "description": p["description"],
                "toml": toml_str,
            }
        )
    return out


def get_workflow_template(
    name: str,
    images: str = "./images",
    masks: Optional[str] = None,
    output: str = "./results",
    overrides: Optional[Dict[str, Any]] = None,
    composable: bool = False,
) -> str:
    """Render a commented, ready-to-run TOML configuration string for `name`."""
    key = PRESET_ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if key not in WORKFLOW_PRESETS:
        valid = ", ".join(sorted(WORKFLOW_PRESETS.keys()))
        raise ValueError(f"Unknown workflow preset '{name}'. Valid presets: {valid}")

    spec = WORKFLOW_PRESETS[key]
    defaults: Dict[str, Any] = {"images": images}
    if masks:
        defaults["masks"] = masks
    defaults["output"] = output
    defaults.update(spec["defaults"])
    if overrides:
        defaults.update(overrides)

    mode_tag = " (composable stages)" if composable else ""
    jobs = COMPOSABLE_PRESET_JOBS.get(key, spec["jobs"]) if composable else spec["jobs"]
    return _render_preset_toml(
        title=f"{key}{mode_tag}",
        description=spec["description"],
        defaults=defaults,
        jobs=jobs,
    )


def write_workflow_template(
    name: str,
    output_path: str | Path,
    images: str = "./images",
    masks: Optional[str] = None,
    output: str = "./results",
    overrides: Optional[Dict[str, Any]] = None,
    composable: bool = False,
) -> Path:
    """Write a preset TOML template to disk."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        get_workflow_template(
            name=name,
            images=images,
            masks=masks,
            output=output,
            overrides=overrides,
            composable=composable,
        ),
        encoding="utf-8",
    )
    return out_p


def expand_preset_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Expand top-level `preset = "<name>"` (or `defaults.preset`) in a loaded TOML dict
    into standard `[defaults]` + `[[jobs]]` entries.
    """
    out = copy.deepcopy(config)
    user_defaults = dict(out.get("defaults", {})) if isinstance(out.get("defaults"), dict) else {}
    preset_name = out.pop("preset", None) or user_defaults.pop("preset", None)
    if not preset_name:
        return out

    key = PRESET_ALIASES.get(str(preset_name).strip().lower(), str(preset_name).strip().lower())
    if key not in WORKFLOW_PRESETS:
        valid = ", ".join(sorted(WORKFLOW_PRESETS.keys()))
        raise ValueError(f"Unknown workflow preset '{preset_name}'. Valid presets: {valid}")

    spec = WORKFLOW_PRESETS[key]
    merged_defaults = copy.deepcopy(spec["defaults"])
    merged_defaults.update(user_defaults)
    out["defaults"] = merged_defaults

    if "jobs" not in out or not out["jobs"]:
        out["jobs"] = copy.deepcopy(spec["jobs"])
    return out
