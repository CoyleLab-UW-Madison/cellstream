"""
cellstream.cwt

Continuous Wavelet Transform (CWT) time-frequency decomposition, carrier-locked
multi-channel block streaming, and single-cell trajectory extraction for live-cell
and volumetric microscopy movies.
"""

from __future__ import annotations

from .engine import (
    CellStreamCWT,
    cwt,
    cwt_scalebounds,
    cwt_subband_and_stats,
    freq_to_scale,
    p2up,
    parse_wavelet_spec,
    process_scales,
    scale_to_freq,
)
from .utils import (
    query_cwt_block,
    generate_cwt_image_cellstreams,
    extract_cwt_cellstreams,
    extract_lock_in_cellstreams,
)
from .process import (
    process_cwt_image_cellstreams,
    process_folder_cwt_cellstreams,
    process_cell,
    process_zarr_store,
)

__all__ = [
    "CellStreamCWT",
    "cwt",
    "cwt_scalebounds",
    "cwt_subband_and_stats",
    "freq_to_scale",
    "p2up",
    "parse_wavelet_spec",
    "process_scales",
    "scale_to_freq",
    "query_cwt_block",
    "generate_cwt_image_cellstreams",
    "extract_cwt_cellstreams",
    "extract_lock_in_cellstreams",
    "process_cwt_image_cellstreams",
    "process_folder_cwt_cellstreams",
    "process_cell",
    "process_zarr_store",
]
