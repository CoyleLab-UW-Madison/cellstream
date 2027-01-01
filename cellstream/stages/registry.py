"""
cellstream.stages.registry

Single-source-of-truth stage registration (`@register_stage` / `register_external_stage`)
unifying `JOB_DISPATCH`, `STAGE_CATALOG`, `STAGE_PARAM_SPECS`, `ALL_REGISTERED_STAGE_KEYS`,
`OPTIONAL_MASKS_JOBS`, and `DATASET_ZARR_JOBS`, plus shared Zarr/table stage helpers.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..io import (
    create_zarr_array,
    get_memory_zarr,
    open_pipeline_zarr,
    save_dataframe_safely,
    should_persist_sidecars,
    write_dataframe_to_zarr_group,
)
from ..metadata import AcquisitionMetadata

logger = logging.getLogger(__name__)


class PipelineCancelledError(RuntimeError):
    """Raised when a cooperative `cancel_check()` callback signals pipeline cancellation."""


_INTERNAL_SKIP_PARAMS: Set[str] = {"progress_callback", "progress_cb", "rich_progress"}
_DEPRECATED_ALIAS_PARAMS: Set[str] = {
    "carrier_index",
    "filter_channel",
    "d_channel",
    "return_lock_in",
    "carrier_lock_outputs",
}

_AUTO_SEGMENT_KWARGS: Set[str] = {
    "auto_segment",
    "save_auto_masks",
    "save_auto_masks_dir",
    "save_masks_path",
    "z_thresh",
    "freq_cliff_mhz",
    "node_bridge_px",
    "node_bridge_um",
    "min_area_px",
    "min_voxels",
    "max_domain_radius_px",
    "max_domain_radius_um",
    "min_object_radius_px",
    "fill_holes",
    "rag_merge",
    "merge_harmonics",
    "pixel_um",
    "voxel_um",
}


@dataclass
class StageSpec:
    """Unified metadata, dispatch targets, and validated parameter spec for a pipeline stage."""

    name: str
    category: str
    modes: List[str]
    folder_target: Optional[Tuple[str, str]] = None
    zarr_target: Optional[Tuple[str, str]] = None
    reads: List[str] = field(default_factory=list)
    writes: List[str] = field(default_factory=list)
    key_params: List[str] = field(default_factory=list)
    description: str = ""
    params: Set[str] = field(default_factory=set)
    optional_masks: bool = False
    dataset_zarr: bool = False
    in_catalog: bool = True


STAGE_REGISTRY: Dict[str, StageSpec] = {}
JOB_DISPATCH: Dict[str, Dict[str, Optional[Tuple[str, str]]]] = {}
STAGE_CATALOG: List[Dict[str, Any]] = []
STAGE_PARAM_SPECS: Dict[str, Set[str]] = {}
ALL_REGISTERED_STAGE_KEYS: Set[str] = set()
OPTIONAL_MASKS_JOBS: Set[str] = set()
DATASET_ZARR_JOBS: Set[str] = set()


def _harvest_fn_params(fn: Callable[..., Any]) -> Set[str]:
    sig = inspect.signature(fn)
    out: Set[str] = set()
    for pname, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if pname in _INTERNAL_SKIP_PARAMS or pname in _DEPRECATED_ALIAS_PARAMS:
            continue
        out.add(pname)
    return out


def _record_spec(spec: StageSpec) -> None:
    STAGE_REGISTRY[spec.name] = spec
    JOB_DISPATCH[spec.name] = {"folder": spec.folder_target, "zarr": spec.zarr_target}
    STAGE_PARAM_SPECS[spec.name] = set(spec.params)
    ALL_REGISTERED_STAGE_KEYS.update(spec.params)
    if spec.optional_masks:
        OPTIONAL_MASKS_JOBS.add(spec.name)
    if spec.dataset_zarr:
        DATASET_ZARR_JOBS.add(spec.name)
    if spec.in_catalog:
        entry = {
            "name": spec.name,
            "category": spec.category,
            "modes": list(spec.modes),
            "reads": list(spec.reads),
            "writes": list(spec.writes),
            "key_params": list(spec.key_params),
            "description": spec.description,
        }
        for i, existing in enumerate(STAGE_CATALOG):
            if existing["name"] == spec.name:
                STAGE_CATALOG[i] = entry
                break
        else:
            STAGE_CATALOG.append(entry)


def register_external_stage(
    name: str,
    *,
    category: str = "Workflow",
    folder_target: Optional[Tuple[str, str]] = None,
    zarr_target: Optional[Tuple[str, str]] = None,
    reads: Sequence[str] = (),
    writes: Sequence[str] = (),
    key_params: Sequence[str] = (),
    description: str = "",
    params: Iterable[str] = (),
    optional_masks: bool = False,
    dataset_zarr: bool = False,
    in_catalog: bool = True,
) -> StageSpec:
    """Register a pipeline stage whose implementation lives outside `cellstream.stages`."""
    modes: List[str] = []
    if folder_target is not None:
        modes.append("folder")
    if zarr_target is not None:
        modes.append("zarr")
    spec = StageSpec(
        name=name,
        category=category,
        modes=modes,
        folder_target=folder_target,
        zarr_target=zarr_target,
        reads=list(reads),
        writes=list(writes),
        key_params=list(key_params),
        description=description,
        params=set(params),
        optional_masks=optional_masks,
        dataset_zarr=dataset_zarr,
        in_catalog=in_catalog,
    )
    _record_spec(spec)
    return spec


def register_stage(
    name: str,
    *,
    category: str,
    modes: Sequence[str] = ("zarr",),
    folder_target: Optional[Tuple[str, str]] = None,
    reads: Sequence[str] = (),
    writes: Sequence[str] = (),
    key_params: Sequence[str] = (),
    description: str = "",
    extra_params: Iterable[str] = (),
    optional_masks: bool = False,
    dataset_zarr: bool = False,
    aliases: Sequence[str] = (),
    in_catalog: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator registering a composable stage function into `JOB_DISPATCH`, `STAGE_CATALOG`, and `STAGE_PARAM_SPECS`."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        target = ("cellstream.stages", fn.__name__)
        mode_list = [str(m).lower() for m in modes]
        eff_folder = folder_target if folder_target is not None else (target if "folder" in mode_list else None)
        eff_zarr = target if "zarr" in mode_list else None
        all_params = _harvest_fn_params(fn) | set(extra_params)
        spec = StageSpec(
            name=name,
            category=category,
            modes=mode_list,
            folder_target=eff_folder,
            zarr_target=eff_zarr,
            reads=list(reads),
            writes=list(writes),
            key_params=list(key_params),
            description=description,
            params=all_params,
            optional_masks=optional_masks,
            dataset_zarr=dataset_zarr,
            in_catalog=in_catalog,
        )
        _record_spec(spec)
        for alias in aliases:
            alias_spec = StageSpec(
                name=alias,
                category=category,
                modes=mode_list,
                folder_target=eff_folder,
                zarr_target=eff_zarr,
                reads=list(reads),
                writes=list(writes),
                key_params=list(key_params),
                description=description,
                params=set(all_params),
                optional_masks=optional_masks,
                dataset_zarr=dataset_zarr,
                in_catalog=False,
            )
            _record_spec(alias_spec)
        return fn

    return _decorator


def list_pipeline_stages() -> List[Dict[str, Any]]:
    """Return a copy of all available composable pipeline stages."""
    return [dict(item) for item in STAGE_CATALOG]


def _clean_stem(fp: Path) -> str:
    low = fp.name.lower()
    if low.endswith(".ome.tif"):
        return fp.name[:-8]
    if low.endswith(".ome.tiff"):
        return fp.name[:-9]
    if low.endswith(".zarr"):
        return fp.name[:-5]
    return fp.stem


def _is_zarr_store_dir(path: Path) -> bool:
    if not path.exists():
        return False
    if path.suffix.lower() == ".zarr":
        return True
    if path.is_dir():
        return any((path / marker).exists() for marker in (".zgroup", ".zarray", "zarr.json"))
    return False


def iter_zarr_stores(zarr_path: Union[str, Path]) -> List[Path]:
    """Resolve `zarr_path` to a sorted list of one or more `.zarr` store Paths (disk or in-memory)."""
    p = Path(zarr_path)
    if get_memory_zarr(p) is not None:
        return [p]
    if not p.exists():
        raise FileNotFoundError(f"Zarr path not found: {p}")
    if _is_zarr_store_dir(p):
        return [p]
    if p.is_dir():
        stores = sorted(child for child in p.iterdir() if child.is_dir() and _is_zarr_store_dir(child))
        if not stores:
            raise FileNotFoundError(f"No .zarr stores found under {p}")
        return stores
    raise ValueError(f"Expected a .zarr store or directory containing .zarr stores, got {p}")


def _open_group_rw(store_path: Path) -> Any:
    return open_pipeline_zarr(store_path, mode="a")


def _write_zarr_array(
    group: Any, name: str, data: Union[torch.Tensor, np.ndarray, Sequence[Any]]
) -> Any:
    parts = [p for p in str(name).split("/") if p]
    target = group
    for sub in parts[:-1]:
        target = target.require_group(sub)
    leaf = parts[-1]
    if leaf in target:
        del target[leaf]
    arr = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
    return create_zarr_array(target, name=leaf, data=arr, chunks=True, compressor="default", overwrite=True)


def _read_zarr_np(arr_obj: Any) -> np.ndarray:
    arr = np.asarray(arr_obj[:])
    if arr.dtype.byteorder not in ("=", "|"):
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return arr


def _get_active_timeseries(root: Any) -> Tuple[torch.Tensor, str]:
    if "processed" in root:
        arr = _read_zarr_np(root["processed"])
        key = "processed"
    elif "raw_timeseries" in root:
        arr = _read_zarr_np(root["raw_timeseries"])
        key = "raw_timeseries"
    else:
        raise KeyError("Zarr store contains neither 'processed' nor 'raw_timeseries'.")
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), key


def _read_acq_meta(root: Any, fallback_path: Optional[Path] = None) -> AcquisitionMetadata:
    acq_raw = root.attrs.get("acquisition", None)
    if isinstance(acq_raw, dict):
        return AcquisitionMetadata.from_dict(dict(acq_raw))
    name = str(fallback_path) if fallback_path else "unknown.zarr"
    return AcquisitionMetadata(
        source_path=name,
        format="zarr",
        raw_axes="",
        raw_shape=(),
        sizes={},
        dtype="float32",
    )


def _write_acq_meta(root: Any, meta: AcquisitionMetadata) -> None:
    root.attrs["acquisition"] = meta.to_dict()


def _resolve_output_dir(
    store_path: Path,
    output: Optional[Union[str, Path]],
    root: Any = None,
) -> Path:
    out_dir = Path(output) if output else store_path.parent
    if should_persist_sidecars(root if root is not None else store_path):
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _resolve_table_path(
    store_path: Path,
    root: Any,
    attr_key: str,
    default_filename: str,
    output: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    candidates: List[Path] = []
    if output:
        candidates.append(Path(output) / default_filename)
    attr_val = root.attrs.get(attr_key)
    if attr_val:
        candidates.append(Path(str(attr_val)))
    candidates.append(store_path.parent / default_filename)
    for c in candidates:
        if c.exists() or c.with_suffix(".csv").exists():
            return c
    return None


def _build_and_save_domain_table(
    store_path: Path,
    root: Any,
    ts: torch.Tensor,
    masks: np.ndarray,
    meta: AcquisitionMetadata,
    output: Optional[Union[str, Path]] = None,
    d_channel: int = 0,
    e_channel: Optional[int] = 1,
) -> pd.DataFrame:
    out_dir = _resolve_output_dir(store_path, output)
    stem = _clean_stem(store_path)
    src_name = Path(meta.source_path).name if meta.source_path else f"{stem}.zarr"

    if ts.dim() == 5:
        ts_mean = ts.float().mean(dim=0)  # (Z, C, H, W)
        C = ts_mean.shape[1]
        mean_by_c = [ts_mean[:, c].numpy() for c in range(C)]  # each (Z, H, W)
    else:
        ts_mean = ts.float().mean(dim=0)  # (C, H, W)
        C = ts_mean.shape[0]
        mean_by_c = [ts_mean[c].numpy() for c in range(C)]  # each (H, W)

    lbl = masks[0] if (ts.dim() == 4 and masks.ndim == 3) or (ts.dim() == 5 and masks.ndim == 4) else masks
    d_ch = min(max(0, int(d_channel)), C - 1)
    has_e = e_channel is not None and 0 <= int(e_channel) < C and int(e_channel) != d_ch
    e_ch = int(e_channel) if has_e else None

    has_voc = "vocoder" in root and "freq_mhz" in root["vocoder"]
    if has_voc:
        voc_g = root["vocoder"]
        f_d = _read_zarr_np(voc_g["freq_mhz"])[d_ch]
        z_d = _read_zarr_np(voc_g["z_score"])[d_ch]
        a_d = _read_zarr_np(voc_g["amp_phys"])[d_ch]
        dphi_e = _read_zarr_np(voc_g["dphi_deg"])[e_ch] if (e_ch is not None and "dphi_deg" in voc_g) else None
    elif "freq_mhz" in root and "z_score" in root:
        has_voc = True
        f_d = _read_zarr_np(root["freq_mhz"])
        z_d = _read_zarr_np(root["z_score"])
        a_d = _read_zarr_np(root["amp_phys"]) if "amp_phys" in root else np.zeros_like(f_d)
        dphi_e = None
    else:
        f_d = z_d = a_d = dphi_e = None

    # Align spectral arrays if 2D spectral projection vs 3D mask or vice versa
    if has_voc and f_d is not None and lbl.ndim == 2 and f_d.ndim == 3:
        best_z = np.argmax(np.nan_to_num(z_d, nan=0.0), axis=0)
        yy_g, xx_g = np.indices(f_d.shape[1:])
        f_d = f_d[best_z, yy_g, xx_g]
        z_d = z_d[best_z, yy_g, xx_g]
        a_d = a_d[best_z, yy_g, xx_g]
        if dphi_e is not None:
            dphi_e = dphi_e[best_z, yy_g, xx_g]
    elif has_voc and f_d is not None and lbl.ndim == 3 and f_d.ndim == 2:
        lbl = lbl.max(axis=0)
        mean_by_c = [arr.max(axis=0) if arr.ndim == 3 else arr for arr in mean_by_c]

    rows: List[Dict[str, Any]] = []
    for cid in sorted(int(x) for x in np.unique(lbl) if int(x) > 0):
        m = lbl == cid
        n_vox = int(m.sum())
        if n_vox == 0:
            continue
        coords = np.where(m)
        row: Dict[str, Any] = {
            "filename": src_name,
            "store_stem": stem,
            "cell_id": int(cid),
        }
        if lbl.ndim == 3:
            row["n_voxels"] = n_vox
            row["centroid_z"] = float(coords[0].mean())
            row["centroid_y"] = float(coords[1].mean())
            row["centroid_x"] = float(coords[2].mean())
        else:
            row["area_px"] = n_vox
            row["centroid_y"] = float(coords[0].mean())
            row["centroid_x"] = float(coords[1].mean())

        for c in range(C):
            c_arr = mean_by_c[c]
            row[f"ch{c}_mean"] = float(np.nanmean(c_arr[m]))
        row["D_mean"] = float(np.nanmean(mean_by_c[d_ch][m]))
        row["E_mean"] = float(np.nanmean(mean_by_c[e_ch][m])) if e_ch is not None else float(row["D_mean"])

        if has_voc and f_d is not None:
            f_vals = f_d[m]
            z_vals = z_d[m]
            a_vals = a_d[m]
            row["freq_mhz_mean"] = float(np.nanmedian(f_vals)) if np.any(np.isfinite(f_vals)) else np.nan
            row["z_score_mean"] = float(np.nanmedian(z_vals)) if np.any(np.isfinite(z_vals)) else np.nan
            row["amp_phys_mean"] = float(np.nanmedian(a_vals)) if np.any(np.isfinite(a_vals)) else np.nan
            if dphi_e is not None:
                dp_vals = dphi_e[m]
                row["dphi_deg_mean"] = float(np.nanmedian(dp_vals)) if np.any(np.isfinite(dp_vals)) else np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    if should_persist_sidecars(root):
        saved = save_dataframe_safely(df, out_dir / f"{stem}_cells.parquet")
        root.attrs["cells_table"] = str(saved)
    write_dataframe_to_zarr_group(root, "cells", df)
    return df

