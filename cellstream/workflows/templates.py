"""
cellstream.workflows.templates

Declarative TOML presets mapping multi-channel and volumetric live-cell
oscillation assays directly to concise pipeline configurations.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKFLOW_PRESETS: Dict[str, Dict[str, Any]] = {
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

PRESET_ALIASES = {
    "fft_auto_segment": "fm_segment",
    "auto_fm": "fm_segment",
    "fm_barcodes": "fm_segment",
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
    return f'"{val}"'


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
    defaults = {"images": images, "output": output}
    if masks:
        defaults["masks"] = masks
    defaults.update(spec["defaults"])
    if overrides:
        defaults.update(overrides)

    mode_tag = " (composable stages)" if composable else ""
    lines = [
        f"# cellstream workflow preset: {key}{mode_tag}",
        f"# {spec['description']}",
        "",
        "[defaults]",
    ]
    for k, v in defaults.items():
        if v is not None:
            lines.append(f"{k} = {_format_toml_value(v)}")
    lines.append("")
    jobs = COMPOSABLE_PRESET_JOBS.get(key, spec["jobs"]) if composable else spec["jobs"]
    for job in jobs:
        lines.append("[[jobs]]")
        for jk, jv in job.items():
            if jv is not None:
                lines.append(f"{jk} = {_format_toml_value(jv)}")
        lines.append("")
    return "\n".join(lines)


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
