"""
cellstream.phase

Phase-field kinematics for intracellular and tissue-scale signaling waves:
topological spiral defect detection (winding number), branch-cut-free phase
velocity, Finite-Time Lyapunov Exponent (FTLE) pacemaker/sink ridges, and
advected particle streamlines.
"""

from __future__ import annotations

from .utils import winding_number, generate_phase_features, PHASE_FEATURES
from .analytic import (
    phase_velocity,
    compute_ftle,
    generate_streamlines,
    generate_instantaneous_streamlines,
    generate_phase_colored_streamlines,
)
from .process import process_cell, process_zarr_store

__all__ = [
    # Low-level math
    "winding_number",
    "phase_velocity",
    "compute_ftle",
    "generate_streamlines",
    "generate_instantaneous_streamlines",
    "generate_phase_colored_streamlines",
    # Feature generation
    "PHASE_FEATURES",
    "generate_phase_features",
    # Batch processing
    "process_cell",
    "process_zarr_store",
]
