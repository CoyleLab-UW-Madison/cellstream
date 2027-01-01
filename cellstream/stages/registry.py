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
    config_cls: Optional[Union[type, Sequence[type]]] = None,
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
        cfg_params: Set[str] = set()
        if config_cls is not None:
            cls_seq = (config_cls,) if isinstance(config_cls, type) else tuple(config_cls)
            for c_cls in cls_seq:
                if hasattr(c_cls, "schema_fields"):
                    cfg_params |= set(c_cls.schema_fields())
        all_params = _harvest_fn_params(fn) | set(extra_params) | cfg_params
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
    carrier_channel: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build and persist the canonical v0.3.0 single-cell domain table (`/tables/cells`
    and `<stem>_cells.parquet`) from persisted Phase Vocoder maps and integer masks.

    Computes true arithmetic means (`np.nanmean`) for scalar spectral features,
    unit-circle circular means (`circular_mean_rad`) for phase angles, and coherent
    Cartesian `(X, Y)` spatial pooling before polar projection when lock-in maps exist.
    """
    from ..io import (
        CANONICAL_SCHEMA_VERSION,
        circular_mean_rad,
        sanitize_channel_names,
    )

    out_dir = _resolve_output_dir(store_path, output, root=root)
    stem = _clean_stem(store_path)
    src_name = Path(meta.source_path).name if meta.source_path else f"{stem}.zarr"
    pos_idx = getattr(meta, "position_index", None)

    if ts.dim() == 5:
        ts_mean = ts.float().mean(dim=0)  # (Z, C, H, W)
        C = int(ts_mean.shape[1])
        mean_by_c = [ts_mean[:, c].numpy() for c in range(C)]  # each (Z, H, W)
    else:
        ts_mean = ts.float().mean(dim=0)  # (C, H, W)
        C = int(ts_mean.shape[0])
        mean_by_c = [ts_mean[c].numpy() for c in range(C)]  # each (H, W)

    ch_names = sanitize_channel_names(meta.channel_names, C)

    lbl = masks[0] if (ts.dim() == 4 and masks.ndim == 3) or (ts.dim() == 5 and masks.ndim == 4) else masks
    eff_car = int(carrier_channel if carrier_channel is not None else d_channel)
    d_ch = min(max(0, eff_car), C - 1)
    has_e = e_channel is not None and 0 <= int(e_channel) < C and int(e_channel) != d_ch
    e_ch = int(e_channel) if has_e else None

    f_all = z_all = a_all = ph_all = dphi_all = None
    lx_all = ly_all = sig_all = None
    has_voc = "vocoder" in root and "freq_mhz" in root["vocoder"]
    if has_voc:
        voc_g = root["vocoder"]
        f_all = _read_zarr_np(voc_g["freq_mhz"])
        z_all = _read_zarr_np(voc_g["z_score"])
        a_all = _read_zarr_np(voc_g["amp_phys"]) if "amp_phys" in voc_g else np.zeros_like(f_all)
        if "phase" in voc_g:
            ph_all = _read_zarr_np(voc_g["phase"])
        if "dphi_deg" in voc_g:
            dphi_all = _read_zarr_np(voc_g["dphi_deg"])
        if "lock_in_x" in voc_g and "lock_in_y" in voc_g:
            lx_all = _read_zarr_np(voc_g["lock_in_x"])
            ly_all = _read_zarr_np(voc_g["lock_in_y"])
            if "lock_in_null_sigma" in voc_g:
                sig_all = _read_zarr_np(voc_g["lock_in_null_sigma"])
        f_d = f_all[d_ch]
        z_d = z_all[d_ch]
        a_d = a_all[d_ch]
    elif "freq_mhz" in root and "z_score" in root:
        has_voc = True
        f_d = _read_zarr_np(root["freq_mhz"])
        z_d = _read_zarr_np(root["z_score"])
        a_d = _read_zarr_np(root["amp_phys"]) if "amp_phys" in root else np.zeros_like(f_d)
        if "phase" in root:
            ph_d = _read_zarr_np(root["phase"])
        else:
            ph_d = None
    else:
        f_d = z_d = a_d = None
        ph_d = None

    def _project_3d_to_2d(arr: Optional[np.ndarray], best_z: np.ndarray, yy_g: np.ndarray, xx_g: np.ndarray) -> Optional[np.ndarray]:
        if arr is None:
            return None
        if arr.ndim == 4:
            return np.stack([arr[c][best_z, yy_g, xx_g] for c in range(arr.shape[0])], axis=0)
        if arr.ndim == 3:
            return arr[best_z, yy_g, xx_g]
        return arr

    # Align spectral arrays if 2D spectral projection vs 3D mask or vice versa
    if has_voc and f_d is not None and lbl.ndim == 2 and f_d.ndim == 3:
        best_z = np.argmax(np.nan_to_num(z_d, nan=0.0), axis=0)
        yy_g, xx_g = np.indices(f_d.shape[1:])
        f_d = _project_3d_to_2d(f_d, best_z, yy_g, xx_g)
        z_d = _project_3d_to_2d(z_d, best_z, yy_g, xx_g)
        a_d = _project_3d_to_2d(a_d, best_z, yy_g, xx_g)
        f_all = _project_3d_to_2d(f_all, best_z, yy_g, xx_g)
        z_all = _project_3d_to_2d(z_all, best_z, yy_g, xx_g)
        a_all = _project_3d_to_2d(a_all, best_z, yy_g, xx_g)
        ph_all = _project_3d_to_2d(ph_all, best_z, yy_g, xx_g)
        dphi_all = _project_3d_to_2d(dphi_all, best_z, yy_g, xx_g)
        lx_all = _project_3d_to_2d(lx_all, best_z, yy_g, xx_g)
        ly_all = _project_3d_to_2d(ly_all, best_z, yy_g, xx_g)
        sig_all = _project_3d_to_2d(sig_all, best_z, yy_g, xx_g)
        if f_all is None:
            ph_d = _project_3d_to_2d(ph_d, best_z, yy_g, xx_g)
    elif has_voc and f_d is not None and lbl.ndim == 3 and f_d.ndim == 2:
        lbl = lbl.max(axis=0)
        mean_by_c = [arr.max(axis=0) if arr.ndim == 3 else arr for arr in mean_by_c]

    if lbl.ndim == 2:
        mean_by_c = [arr.max(axis=0) if arr.ndim == 3 else arr for arr in mean_by_c]

    rows: List[Dict[str, Any]] = []
    for cid in sorted(int(x) for x in np.unique(lbl) if int(x) > 0):
        m = lbl == cid
        n_vox = int(m.sum())
        if n_vox == 0:
            continue
        coords = np.where(m)
        row: Dict[str, Any] = {
            "movie_stem": stem,
            "source_file": src_name,
        }
        if pos_idx is not None:
            row["position"] = int(pos_idx)
        row["cell_id"] = int(cid)
        if lbl.ndim == 3:
            row["n_voxels"] = n_vox
            row["centroid_z"] = float(coords[0].mean())
            row["centroid_y"] = float(coords[1].mean())
            row["centroid_x"] = float(coords[2].mean())
        else:
            row["area_px"] = n_vox
            row["centroid_y"] = float(coords[0].mean())
            row["centroid_x"] = float(coords[1].mean())

        row["carrier_channel"] = int(d_ch)
        if has_voc and f_d is not None:
            f_vals = f_d[m]
            z_vals = z_d[m]
            a_vals = a_d[m]
            row["carrier_freq_mhz"] = float(np.nanmean(f_vals)) if np.any(np.isfinite(f_vals)) else float("nan")
            row["carrier_z_score"] = float(np.nanmean(z_vals)) if np.any(np.isfinite(z_vals)) else float("nan")
            row["carrier_amp"] = float(np.nanmean(a_vals)) if np.any(np.isfinite(a_vals)) else float("nan")

        # Per-channel baseline expression + spectral + circular phase + coherent Cartesian lock-in
        w_car = None
        if a_d is not None:
            wc_raw = np.clip(np.nan_to_num(a_d[m], nan=0.0), 0.0, None).astype(np.float64)
            if float(wc_raw.sum()) > 1e-12:
                w_car = wc_raw

        for c in range(C):
            ch_nm = ch_names[c]
            c_arr = mean_by_c[c]
            row[f"{ch_nm}_mean_adu"] = float(np.nanmean(c_arr[m]))
            if f_all is not None and c < f_all.shape[0]:
                fc = f_all[c][m]
                zc = z_all[c][m]
                ac = a_all[c][m]
                row[f"{ch_nm}_freq_mhz"] = float(np.nanmean(fc)) if np.any(np.isfinite(fc)) else float("nan")
                row[f"{ch_nm}_z_score"] = float(np.nanmean(zc)) if np.any(np.isfinite(zc)) else float("nan")
                row[f"{ch_nm}_amp"] = float(np.nanmean(ac)) if np.any(np.isfinite(ac)) else float("nan")
                if dphi_all is not None and c < dphi_all.shape[0]:
                    row[f"{ch_nm}_phase_rad"] = circular_mean_rad(np.deg2rad(dphi_all[c][m]))
                elif ph_all is not None and c < ph_all.shape[0]:
                    row[f"{ch_nm}_phase_rad"] = circular_mean_rad(ph_all[c][m])
            elif c == d_ch and has_voc and f_d is not None:
                row[f"{ch_nm}_freq_mhz"] = row["carrier_freq_mhz"]
                row[f"{ch_nm}_z_score"] = row["carrier_z_score"]
                row[f"{ch_nm}_amp"] = row["carrier_amp"]
                if ph_d is not None:
                    row[f"{ch_nm}_phase_rad"] = circular_mean_rad(ph_d[m])

            if lx_all is not None and ly_all is not None and c < lx_all.shape[0]:
                xv = np.asarray(lx_all[c][m], dtype=np.float64)
                yv = np.asarray(ly_all[c][m], dtype=np.float64)
                fin = np.isfinite(xv) & np.isfinite(yv)
                if np.any(fin):
                    if w_car is not None and float(w_car[fin].sum()) > 1e-12:
                        w_use = w_car[fin]
                        w_s = float(w_use.sum())
                        xm = float(np.sum(w_use * xv[fin]) / w_s)
                        ym = float(np.sum(w_use * yv[fin]) / w_s)
                    else:
                        xm = float(np.mean(xv[fin]))
                        ym = float(np.mean(yv[fin]))
                    li_mag = float(np.hypot(xm, ym))
                    li_ph = float(np.arctan2(ym, xm))
                    row[f"{ch_nm}_lock_in"] = li_mag
                    row[f"{ch_nm}_lock_in_x"] = xm
                    row[f"{ch_nm}_lock_in_y"] = ym
                    row[f"{ch_nm}_lock_in_phase_rad"] = li_ph
                    if sig_all is not None and c < sig_all.shape[0]:
                        sv = np.asarray(sig_all[c][m], dtype=np.float64)[fin]
                        if w_car is not None and float(w_car[fin].sum()) > 1e-12:
                            w_use = w_car[fin]
                            sig_cell = float(np.sqrt(np.sum((w_use * sv) ** 2)) / max(float(w_use.sum()), 1e-12))
                        else:
                            sig_cell = float(np.sqrt(np.sum(sv ** 2)) / max(len(sv), 1))
                        row[f"{ch_nm}_lock_in_z"] = (
                            float(li_mag / (np.sqrt(2.0) * max(sig_cell, 1e-8))) if sig_cell > 1e-11 else 0.0
                        )
                    car_amp_ref = row.get("carrier_amp")
                    if car_amp_ref is not None and np.isfinite(car_amp_ref) and car_amp_ref > 1e-6:
                        row[f"{ch_nm}_lock_in_coupling_pct"] = float(100.0 * li_mag / car_amp_ref)

        # Opt-in stoichiometry columns when dual-channel (d_channel + e_channel) are configured
        d_mean_val = float(row[f"{ch_names[d_ch]}_mean_adu"])
        if e_ch is not None:
            e_mean_val = float(row[f"{ch_names[e_ch]}_mean_adu"])
            row["D_mean"] = d_mean_val
            row["E_mean"] = e_mean_val
            if d_mean_val > 1e-6 and e_mean_val > 1e-6:
                row["log2_ED"] = float(np.log2(e_mean_val / d_mean_val))
            else:
                row["log2_ED"] = float("nan")

        rows.append(row)

    df = pd.DataFrame(rows)
    df.attrs["schema_version"] = CANONICAL_SCHEMA_VERSION
    df.attrs["carrier_channel"] = int(d_ch)
    df.attrs["channel_names"] = list(ch_names)
    if should_persist_sidecars(root):
        saved = save_dataframe_safely(df, out_dir / f"{stem}_cells.parquet")
        root.attrs["cells_table"] = str(saved)
    write_dataframe_to_zarr_group(root, "cells", df)
    return df

