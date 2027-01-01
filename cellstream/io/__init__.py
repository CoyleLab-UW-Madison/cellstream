"""
cellstream.io

Memory-bounded microscopy I/O for live-cell and volumetric time-series datasets
(`.nd2`, `.tif`/`.tiff`, light-sheet SPIM sequences, and Zarr v2/v3 stores),
preserving physical timing (`dt_s`, `fs_hz`), voxel calibration (`µm`), channel
names, and sequential exposure delays (`s`).
"""

from __future__ import annotations

from .discovery import (
    VALID_IMAGE_EXTS,
    _find_mask_for_stem,
    _is_mask_filename,
    discover_image_and_mask_pairs,
    load_masks_optional,
)
from .streams import (
    LazyMovieStream,
    MemoryPlan,
    MovieStream,
    _axes_to_tzcyx_np,
    _get_memory_stats,
    _load_mask_array_np,
    load_image,
    load_masks,
    open_stream,
    plan_memory_strategy,
)
from .zarr_io import (
    _ACTIVE_MEMORY_STORES,
    _MEMORY_STORES_LOCK,
    InMemoryZarrArray,
    InMemoryZarrGroup,
    RICH_AVAILABLE,
    TorchZarrStore,
    _has_parquet_engine,
    _norm_store_key,
    _safe_torch_from_numpy,
    _sanitize_metadata,
    _write_dict_to_zarr_group,
    create_zarr_array,
    export_imagej_hyperstack,
    flush_memory_zarr_to_disk,
    get_memory_zarr,
    load_dataframe_safely,
    load_zarr,
    memory_zarr_session,
    open_pipeline_zarr,
    read_dataframe_from_zarr_group,
    register_memory_zarr,
    resolve_zarr_compressor,
    save_dataframe_safely,
    should_persist_sidecars,
    unregister_memory_zarr,
    write_dataframe_to_zarr_group,
    write_to_zarr,
    write_unified_zarr,
)

__all__ = [
    "InMemoryZarrArray",
    "InMemoryZarrGroup",
    "LazyMovieStream",
    "MemoryPlan",
    "MovieStream",
    "TorchZarrStore",
    "VALID_IMAGE_EXTS",
    "create_zarr_array",
    "discover_image_and_mask_pairs",
    "export_imagej_hyperstack",
    "flush_memory_zarr_to_disk",
    "get_memory_zarr",
    "load_dataframe_safely",
    "load_image",
    "load_masks",
    "load_masks_optional",
    "load_zarr",
    "memory_zarr_session",
    "open_pipeline_zarr",
    "open_stream",
    "plan_memory_strategy",
    "read_dataframe_from_zarr_group",
    "register_memory_zarr",
    "resolve_zarr_compressor",
    "save_dataframe_safely",
    "should_persist_sidecars",
    "unregister_memory_zarr",
    "write_dataframe_to_zarr_group",
    "write_to_zarr",
    "write_unified_zarr",
]
