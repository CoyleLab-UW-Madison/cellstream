"""
cellstream.workflows

High-level turnkey pipeline orchestrators & declarative TOML presets unifying
all Coyle Lab single-cell & multicellular dynamical analysis workflows.
"""

from .coupling import run_carrier_coupling_workflow
from .opto_triage import run_opto_triage_workflow
from .templates import (
    WORKFLOW_PRESETS,
    expand_preset_config,
    get_workflow_template,
    list_workflow_templates,
    write_workflow_template,
)
from .vocoder_atlas import run_vocoder_atlas_workflow
from .volumetric_3d import run_volumetric_3d_workflow
from .wave_navigator import run_wave_navigator_workflow

__all__ = [
    "run_carrier_coupling_workflow",
    "run_opto_triage_workflow",
    "run_vocoder_atlas_workflow",
    "run_volumetric_3d_workflow",
    "run_wave_navigator_workflow",
    "WORKFLOW_PRESETS",
    "list_workflow_templates",
    "get_workflow_template",
    "write_workflow_template",
    "expand_preset_config",
]
