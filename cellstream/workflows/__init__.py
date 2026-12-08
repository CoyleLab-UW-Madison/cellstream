"""
cellstream.workflows

End-to-end pipeline orchestrators and declarative TOML presets for single-cell
and multicellular oscillatory microscopy analysis.
"""

from .coupling import (
    compute_piecewise_coupled_cwt,
    compute_spatial_lock_in_coupling,
    quantify_net_coupling_and_responders,
    run_carrier_coupling_workflow,
)
from .opto_triage import (
    partition_dmd_zones,
    rasterize_dmd_rois,
    run_opto_triage_workflow,
)
from .stemcell_manifold import (
    compute_spatial_coherence_and_geometry,
    run_stemcell_manifold_workflow,
)
from .templates import (
    WORKFLOW_PRESETS,
    expand_preset_config,
    get_workflow_template,
    list_workflow_templates,
    write_workflow_template,
)
from .vocoder_atlas import run_vocoder_atlas_workflow
from .volumetric_3d import run_volumetric_3d_workflow
from .wave_navigator import (
    classify_fm_states_and_slow_mod,
    compute_coupled_limit_cycle_isochrons,
    run_wave_navigator_workflow,
)

__all__ = [
    "run_carrier_coupling_workflow",
    "compute_piecewise_coupled_cwt",
    "compute_spatial_lock_in_coupling",
    "quantify_net_coupling_and_responders",
    "run_opto_triage_workflow",
    "rasterize_dmd_rois",
    "partition_dmd_zones",
    "run_stemcell_manifold_workflow",
    "compute_spatial_coherence_and_geometry",
    "run_vocoder_atlas_workflow",
    "run_volumetric_3d_workflow",
    "run_wave_navigator_workflow",
    "compute_coupled_limit_cycle_isochrons",
    "classify_fm_states_and_slow_mod",
    "WORKFLOW_PRESETS",
    "list_workflow_templates",
    "get_workflow_template",
    "write_workflow_template",
    "expand_preset_config",
]
