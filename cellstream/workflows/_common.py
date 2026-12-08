"""
cellstream.workflows._common

Backwards-compatible re-exports of shared I/O pairing and ROI trace aggregation
helpers (now promoted to first-class core utilities in `cellstream.io` and
`cellstream.analysis`).
"""

from __future__ import annotations

from ..analysis import extract_cell_traces_from_stack, extract_cell_traces_from_volume
from ..io import VALID_IMAGE_EXTS as VALID_IMG_EXTS
from ..io import discover_image_and_mask_pairs, load_masks_optional

__all__ = [
    "VALID_IMG_EXTS",
    "discover_image_and_mask_pairs",
    "load_masks_optional",
    "extract_cell_traces_from_stack",
    "extract_cell_traces_from_volume",
]
