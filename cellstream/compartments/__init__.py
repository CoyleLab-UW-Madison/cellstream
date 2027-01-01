"""
cellstream.compartments

Multi-compartment segmentation, 2D/3D FM barcode domain segmentation,
4D domain tracking, and Crofton geometry / aclonal coherence metrics.
"""

from __future__ import annotations

from ..configs import FMSegmentConfig
from .fm_segment import (
    _FM_AUTO_SEG_KEYS,
    _rag_merge_isofreq_2d,
    _rayleigh_cfar_z,
    _resolve_auto_z_thresh,
    extract_fm_maps_from_fft,
    pop_auto_segment_kwargs,
    resolve_or_auto_segment_masks,
    segment_fm_barcodes,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
)
from .subcellular import (
    _annulus_2d,
    _crofton_perimeter_px,
    _filter_labels_min_pixels,
    _robust_z,
    build_boundary_shells,
    build_erosion_cascade,
    build_nuclear_compartments,
    compute_boundary_profile,
    compute_compartment_qc_metrics,
    compute_mask_geometry,
    compute_signed_boundary_distance,
    compute_spatial_coherence_and_geometry,
    partition_dmd_zones,
    partition_nuclear_cytoplasmic_masks,
    segment_oscillatory_foreground,
)
from .tracking import (
    _bbox_and_crop_2d,
    _bbox_and_crop_3d,
    _crop_iou,
    _crops_within_margin,
    segment_fm_barcodes_timeseries,
    track_fm_barcodes,
    track_isofreq_domains_4d,
)

__all__ = [
    "FMSegmentConfig",
    "build_boundary_shells",
    "build_erosion_cascade",
    "build_nuclear_compartments",
    "compute_boundary_profile",
    "compute_compartment_qc_metrics",
    "compute_mask_geometry",
    "compute_signed_boundary_distance",
    "compute_spatial_coherence_and_geometry",
    "extract_fm_maps_from_fft",
    "partition_dmd_zones",
    "partition_nuclear_cytoplasmic_masks",
    "pop_auto_segment_kwargs",
    "resolve_or_auto_segment_masks",
    "segment_fm_barcodes",
    "segment_fm_barcodes_timeseries",
    "segment_isofreq_objects",
    "segment_isofreq_objects_3d",
    "segment_oscillatory_foreground",
    "track_fm_barcodes",
    "track_isofreq_domains_4d",
]
