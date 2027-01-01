"""
cellstream.spectral

High-resolution spectral estimators, 2-subwindow Hann phase vocoder,
perturbation gap detection, carrier-locked phasor projection / dual-phase unmixing,
and vectorized single-cell inspector trace bank extraction.
"""

from __future__ import annotations

from tqdm.auto import tqdm

from ..configs import LockInConfig, VocoderConfig
from .lag_and_seams import (
    _smooth_rms_envelope,
    detect_perturbation_gap,
    detect_perturbation_seam,
    detect_pfs_zslew_gap,
    orthonormal_poly_detrend,
    shift_channel_lag_fourier,
)
from .lock_in import (
    project_lock_in_phasor,
    smooth_spatial_lock_in_xy,
    unmix_dual_phase,
)
from .trace_bank import extract_cell_inspector_trace_bank
from .vocoder import (
    VOCODER_DIAGNOSTIC_KEYS,
    _analytic_bandpass_and_noise,
    _smooth_time_avg,
    compute_piecewise_coupled_cwt,
    compute_wave_enhanced_channels_3d,
    generate_vocoder_features,
    quantify_net_coupling_and_responders,
    verify_coupled_bursts_with_null,
)

__all__ = [
    "LockInConfig",
    "VOCODER_DIAGNOSTIC_KEYS",
    "VocoderConfig",
    "compute_piecewise_coupled_cwt",
    "compute_wave_enhanced_channels_3d",
    "detect_perturbation_gap",
    "detect_perturbation_seam",
    "detect_pfs_zslew_gap",
    "extract_cell_inspector_trace_bank",
    "generate_vocoder_features",
    "orthonormal_poly_detrend",
    "project_lock_in_phasor",
    "quantify_net_coupling_and_responders",
    "shift_channel_lag_fourier",
    "smooth_spatial_lock_in_xy",
    "unmix_dual_phase",
    "verify_coupled_bursts_with_null",
]
