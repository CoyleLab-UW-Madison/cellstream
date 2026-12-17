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
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return "[" + ", ".join(_format_toml_value(v) for v in val) + "]"
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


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
