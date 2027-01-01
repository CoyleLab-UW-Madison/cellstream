"""
cellstream.stages

Composable Zarr-backed pipeline stages for declarative `.toml` workflows
and custom Python stage hooks (`type = "custom"`). Every underlying module in
`cellstream` stays unchanged for interactive Python/IPython use; this module
provides thin Zarr v2/v3 + Parquet adapters so bricks can be mixed and matched
in any `.toml` file or MCP call.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import torch
import zarr

from .compartments import (
    compute_spatial_coherence_and_geometry,
    partition_dmd_zones,
    partition_nuclear_cytoplasmic_masks,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
    segment_oscillatory_foreground,
    track_isofreq_domains_4d,
)
from .hilbert import hilbert_transform
from .io import (
    create_zarr_array,
    export_imagej_hyperstack,
    get_memory_zarr,
    load_dataframe_safely,
    load_image,
    load_masks,
    open_pipeline_zarr,
    read_dataframe_from_zarr_group,
    save_dataframe_safely,
    should_persist_sidecars,
    write_dataframe_to_zarr_group,
    write_unified_zarr,
)
from .manifolds import (
    apply_manifold_demodulation,
    classify_fm_states_and_slow_mod,
    clean_frequency_series_otsu,
    compute_coupled_limit_cycle_isochrons,
    fit_reference_manifold,
)
from .metadata import AcquisitionMetadata, rasterize_dmd_rois
from .registration import (
    build_shifts_3d_dataframe,
    register_and_transform_image_timeseries,
    register_wave_safe,
    register_wave_safe_3d,
)
from .spatial.crop import crop_zarr_from_masks
from .spectral import (
    compute_piecewise_coupled_cwt,
    compute_wave_enhanced_channels_3d,
    detect_perturbation_gap,
    generate_vocoder_features,
    quantify_net_coupling_and_responders,
    shift_channel_lag_fourier,
    verify_coupled_bursts_with_null,
)
from .utils import downsample, normalize_histogram
from .viz3d import (
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
    save_volumetric_showcase_card,
    save_volumetric_wave_montage,
)
from .workflows._common import (
    discover_image_and_mask_pairs,
    extract_cell_traces_from_stack,
    extract_cell_traces_from_volume,
)
from .zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy

logger = logging.getLogger(__name__)


class PipelineCancelledError(RuntimeError):
    """Raised when a cooperative `cancel_check()` callback signals pipeline cancellation."""


STAGE_CATALOG: List[Dict[str, Any]] = [
    {
        "name": "manifest",
        "category": "Ingest & Restore",
        "modes": ["folder"],
        "reads": ["raw files/folders (.nd2, .tif, .zarr, SPIM)"],
        "writes": ["manifest.parquet"],
        "key_params": ["images", "masks", "output"],
        "description": "Scan a microscopy folder into a metadata/timing/calibration manifest without loading pixel arrays.",
    },
    {
        "name": "ingest",
        "category": "Ingest & Restore",
        "modes": ["folder"],
        "reads": ["raw files/folders (.nd2, .tif, .zarr, SPIM)", "optional masks / whole_cell_masks"],
        "writes": ["<stem>.zarr/raw_timeseries", "processed (optional)", "masks", "attrs.acquisition"],
        "key_params": ["z_policy", "downsample_by", "t_stride", "auto_crop_tissue", "pool_xy", "dark_offset_percentile"],
        "description": "Load raw 2D/3D/5D acquisitions with metadata, optional crop/pool/normalization, into shared .zarr workspaces.",
    },
    {
        "name": "preprocess",
        "category": "Ingest & Restore",
        "modes": ["folder", "zarr"],
        "reads": ["raw files or raw_timeseries"],
        "writes": ["<stem>.zarr/processed", "cells/ (optional)"],
        "key_params": ["downsample_by", "normalize_histogram", "register", "mean_center", "crop_zarrs"],
        "description": "Preprocess raw folders or existing Zarr stores (downsample, normalize histogram, register, mean center).",
    },
    {
        "name": "lag_align",
        "category": "Ingest & Restore",
        "modes": ["zarr"],
        "reads": ["processed or raw_timeseries", "attrs.acquisition.channel_delays_s"],
        "writes": ["processed", "updated attrs.acquisition"],
        "key_params": ["carrier_channel", "align_to_channel", "channel_delays_s"],
        "description": "Align sequential inter-channel acquisition delays in Fourier space.",
    },
    {
        "name": "register",
        "category": "Ingest & Restore",
        "modes": ["zarr"],
        "reads": ["processed or raw_timeseries", "optional masks"],
        "writes": ["processed", "registration/shifts_*", "<stem>_shifts_*.parquet"],
        "key_params": ["reg_channel", "registration_mode", "temporal_block_s", "drift_threshold_px", "drift_threshold_vox"],
        "description": "Wave-safe 2D (dY,dX) or 3D (dZ,dY,dX) drift registration with nearest-neighbor label mask warping.",
    },
    {
        "name": "compartments",
        "category": "Geometry & Compartments",
        "modes": ["zarr"],
        "reads": ["masks", "whole_cell_masks", "attrs.acquisition.dmd_rois"],
        "writes": ["nuclear_masks", "cyto_masks", "dmd_in_roi", "dmd_out_roi", "dmd_dark_control"],
        "key_params": ["compartment_mode", "guard_dilation_px", "annulus_width_px", "dmd_guard_dilation_px"],
        "description": "Split nuclear/cytoplasmic masks and/or partition DMD optical stimulation vs. dark-control zones.",
    },
    {
        "name": "segment_domains",
        "category": "Geometry & Compartments",
        "modes": ["zarr"],
        "reads": ["freq_mhz", "z_score", "processed or raw_timeseries"],
        "writes": ["masks", "masks_3d (for 3D)", "<stem>_cells.parquet"],
        "key_params": ["segment_method", "z_thresh", "freq_cliff_mhz", "min_area_px", "min_voxels"],
        "description": "Segment 2D or anisotropic 3D iso-frequency oscillatory domains (or oscillatory foreground fallback).",
    },
    {
        "name": "vocoder",
        "category": "Spectral & Coupling",
        "modes": ["folder", "zarr"],
        "reads": ["processed or raw_timeseries (or folder in standalone mode)"],
        "writes": ["vocoder/*", "freq_mhz", "z_score", "amp_phys", "phase", "structural", "<stem>_cells.parquet"],
        "key_params": ["carrier_channel", "d_channel", "e_channel", "min_freq_mhz", "max_freq_mhz", "z_policy"],
        "description": "Compute high-resolution Phase Vocoder FM barcode, amplitude, SNR, and cross-channel phase maps.",
    },
    {
        "name": "windowed_vocoder",
        "category": "Spectral & Coupling",
        "modes": ["zarr"],
        "reads": ["processed or raw_timeseries", "optional nuclear_masks/cyto_masks/masks"],
        "writes": ["window_masks_3d", "window_freqs_3d", "<stem>_windows.parquet", "<stem>_navigator_cells.parquet"],
        "key_params": ["window_s", "step_s", "min_freq_mhz", "max_freq_mhz", "demodulate_envelope", "z_thresh"],
        "description": "Run sliding-window spectral analysis, N/C trace cleaning, Markov FM states, and limit-cycle isochrons.",
    },
    {
        "name": "coupled_cwt",
        "category": "Spectral & Coupling",
        "modes": ["zarr"],
        "reads": ["processed or raw_timeseries", "masks"],
        "writes": ["coupled_cwt/*", "<stem>_coupling_cells.parquet or <stem>_burst_*.parquet", "wave_enhanced_4ch"],
        "key_params": ["coupling_mode", "carrier_channel", "responder_channel", "min_freq_mhz", "max_freq_mhz", "save_wave_channels"],
        "description": "Quantify carrier-coupled responder dynamics (split Morlet CWT or empirical-null 3D burst verification).",
    },
    {
        "name": "cwt",
        "category": "Spectral & Coupling",
        "modes": ["folder", "zarr"],
        "reads": ["raw files or processed/raw_timeseries"],
        "writes": ["cwt features", "cells/ crops (optional)"],
        "key_params": ["carrier_channel", "min_freq_mhz", "max_freq_mhz", "min_scale", "max_scale", "crop_zarrs"],
        "description": "Run pixel-wise or single-cell continuous wavelet transform feature extraction.",
    },
    {
        "name": "fft",
        "category": "Spectral & Coupling",
        "modes": ["folder", "zarr"],
        "reads": ["raw files or processed/raw_timeseries"],
        "writes": ["fft features", "cells/ crops (optional)"],
        "key_params": ["carrier_channel", "cutoff_frequency_bin", "crop_zarrs"],
        "description": "Run pixel-wise or single-cell Fast Fourier Transform feature extraction.",
    },
    {
        "name": "stft",
        "category": "Spectral & Coupling",
        "modes": ["folder", "zarr"],
        "reads": ["raw files or processed/raw_timeseries"],
        "writes": ["stft/{amp,freq_mhz,phase,z_score} or stft summary tables"],
        "key_params": ["carrier_channel", "n_fft", "hop_length", "detrend_window", "min_freq_mhz", "max_freq_mhz", "lock_in", "phase_mode"],
        "description": "Compute GPU-accelerated Short-Time Fourier Transform spectrograms and peak ridges across movies or Zarr stores.",
    },
    {
        "name": "dual_phase_unmix",
        "category": "Spectral & Coupling",
        "modes": ["zarr"],
        "reads": ["fft/* or cwt/* or stft/* lock_in_x, lock_in_y maps and /tables/*_cells"],
        "writes": ["dual_phase/{seat_1,seat_2,vif}", "updated /tables/*_cells and *_cells.parquet"],
        "key_params": ["source", "readout_channel", "seat_1_angle_deg", "seat_2_source", "seat_2_angle_deg", "seat_2_channel", "seat_2_offset_deg", "min_sep_deg"],
        "description": "Closed-form 2x2 oblique phase-division unmixing separating front-seat (MinD) and back-seat (MinE) payloads in one readout fluorophore.",
    },
    {
        "name": "pixels",
        "category": "Spectral & Coupling",
        "modes": ["folder"],
        "reads": ["raw files"],
        "writes": ["pixel_profiles.parquet"],
        "key_params": ["filter_channel", "min_freq_mhz", "max_freq_mhz"],
        "description": "Profile encoding landscapes and oscillatory spectral statistics across pixels.",
    },
    {
        "name": "phase",
        "category": "Post-Analysis & Tracking",
        "modes": ["zarr"],
        "reads": ["cells/*/phase", "cells/*/mask"],
        "writes": ["cells/*/flow/*", "cells/*/defects/*", "<stem>_phase_features.parquet"],
        "key_params": ["ftle_integration_time", "smooth_sigma", "defect_window_size", "phase_features_to_process"],
        "description": "Compute topological phase defects, wave velocity, Forward/Backward FTLE, and streamlines on cell crops.",
    },
    {
        "name": "track_4d",
        "category": "Post-Analysis & Tracking",
        "modes": ["zarr"],
        "reads": ["window_masks_3d", "window_freqs_3d", "window_times_s"],
        "writes": ["tracked_masks_4d", "<stem>_tracks_4d.parquet"],
        "key_params": ["max_disp_um", "max_df_mhz", "max_gap_windows", "window_s", "step_s"],
        "description": "Track 3D iso-frequency oscillatory domains across temporal windows in 4D (z, y, x, f*) space.",
    },
    {
        "name": "manifold",
        "category": "Post-Analysis & Tracking",
        "modes": ["zarr"],
        "reads": ["<stem>_cells.parquet across store(s)"],
        "writes": ["updated <stem>_cells.parquet", "cells_manifold.parquet", "manifold/grid"],
        "key_params": ["x_col", "y_col", "target_col", "reference_pattern", "manifold_bins"],
        "description": "Fit an empirical 2D reference manifold (e.g., stoichiometry -> frequency) and demodulate deviations.",
    },
    {
        "name": "coherence",
        "category": "Post-Analysis & Tracking",
        "modes": ["zarr"],
        "reads": ["<stem>_cells.parquet", "masks"],
        "writes": ["updated <stem>_cells.parquet"],
        "key_params": ["coherence_radius_um", "freq_col", "stoich_col", "min_stoich_diff"],
        "description": "Attach Crofton morphology and neighborhood spectral synchronization coherence metrics.",
    },
    {
        "name": "crop_cells",
        "category": "Export & Visualization",
        "modes": ["zarr"],
        "reads": ["raw_timeseries", "processed", "masks"],
        "writes": ["cells/cell_<id>/* (optionally phase via Hilbert transform)"],
        "key_params": ["include_analytic_phase", "carrier_channel", "min_mask_size", "padding_fraction"],
        "description": "Crop per-cell Zarr sub-stores (optionally computing Hilbert analytic phase for downstream FTLE/phase).",
    },
    {
        "name": "viz3d",
        "category": "Export & Visualization",
        "modes": ["zarr"],
        "reads": ["freq_mhz", "z_score", "structural", "optional masks_3d / coupled_cwt"],
        "writes": ["<stem>_<mode>.png"],
        "key_params": ["modes", "azimuth_deg", "elevation_deg", "cutaway_deg", "z_min", "max_grid_size"],
        "description": "Render offscreen 3D raycast, cutaway wedge, smoked-glass shell, optical slice, or 2x2 showcase PNG cards.",
    },
    {
        "name": "export_hyperstack",
        "category": "Export & Visualization",
        "modes": ["zarr"],
        "reads": ["wave_enhanced_4ch or processed or raw_timeseries"],
        "writes": ["<stem>_hyperstack.tif", "<stem>_hyperstack_open_in_fiji.ijm"],
        "key_params": ["source_key", "write_ijm", "channel_luts"],
        "description": "Export 4D/5D volumes as ImageJ/BigTIFF hyperstacks with optional 1-click Fiji launch macro.",
    },
    {
        "name": "custom",
        "category": "Custom Hook",
        "modes": ["folder", "zarr"],
        "reads": ["user-defined Python callable"],
        "writes": ["user-defined Zarr arrays / Parquet table"],
        "key_params": ["callable", "table_name", "dataframe_output_path"],
        "description": "Execute a user-defined Python function (`path/to/script.py:func` or `module:func`) inside a pipeline.",
    },
]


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


# =========================================================================
# Stage 1-3: Ingest, Lag Align, Register
# =========================================================================


def run_ingest_stage(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    whole_cell_masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    z_policy: str = "max",
    downsample_by: Optional[float] = None,
    t_stride: int = 1,
    channels: Optional[Sequence[int]] = None,
    auto_crop_tissue: bool = False,
    margin_xy_px: int = 16,
    dark_offset_percentile: Optional[float] = None,
    pool_xy: int = 1,
    normalize_histogram_flag: bool = False,
    mean_center: bool = False,
    position: Optional[int] = None,
    output_stem: Optional[str] = None,
    dt_s: Optional[float] = None,
    voxel_um: Optional[Any] = None,
    channel_names: Optional[Sequence[str]] = None,
    mask_pattern: Optional[str] = None,
    include_glob: Optional[str] = None,
    exclude_glob: Optional[str] = None,
    recursive: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Ingest raw microscopy datasets into shared `.zarr` workspaces with metadata and optional masks."""
    if "normalize_histogram" in kwargs:
        normalize_histogram_flag = bool(kwargs.pop("normalize_histogram"))

    pairs = discover_image_and_mask_pairs(
        images_directory,
        masks_directory=masks_directory,
        mask_pattern=mask_pattern,
        include_glob=include_glob,
        exclude_glob=exclude_glob,
        recursive=recursive,
    )
    wc_pairs = (
        dict(
            zip(
                [p[0] for p in pairs],
                [
                    p[1]
                    for p in discover_image_and_mask_pairs(
                        images_directory,
                        masks_directory=whole_cell_masks_directory,
                        mask_pattern=mask_pattern,
                        include_glob=include_glob,
                        exclude_glob=exclude_glob,
                        recursive=recursive,
                    )
                ],
            )
        )
        if whole_cell_masks_directory
        else {}
    )

    base_parent = Path(images_directory) if Path(images_directory).is_dir() else Path(images_directory).parent
    out_dir = Path(output) if output else (base_parent / "ingest_zarr")
    out_dir.mkdir(parents=True, exist_ok=True)

    req_z = str(z_policy).lower()
    load_z = "keep" if req_z == "spectral_3d" else str(z_policy)
    pf = max(1, int(pool_xy or 1))
    stride_t = max(1, int(t_stride or 1))

    written_stores: List[str] = []
    for img_fp, mask_fp in pairs:
        img_t, meta_raw = load_image(
            str(img_fp),
            downsample_by=downsample_by,
            t_stride=stride_t,
            channels=channels,
            z_policy=load_z,
            return_metadata=True,
            position=position,
            dt_s=dt_s,
            voxel_um=voxel_um,
            channel_names=channel_names,
        )
        meta = meta_raw if isinstance(meta_raw, AcquisitionMetadata) else AcquisitionMetadata.from_dict(meta_raw)

        crop_box: Optional[Tuple[int, int, int, int]] = None
        dark_off = 0.0
        if dark_offset_percentile is not None:
            dark_off = estimate_dark_offset(img_t, percentile=float(dark_offset_percentile))
        if auto_crop_tissue:
            crop_box = find_tissue_bbox_3d(
                img_t,
                dark_offset=dark_off if dark_offset_percentile is not None else None,
                margin_xy_px=int(margin_xy_px),
                multiple_of=max(4, pf),
            )

        spatial_changed = (crop_box is not None) or (pf > 1) or (dark_off > 0.0)
        if spatial_changed:
            img_t = pool_volume_xy(img_t, pool_factor=pf, dark_offset=dark_off, crop_box_yx=crop_box)
            if pf > 1:
                if meta.voxel_um.get("y") is not None:
                    meta.voxel_um["y"] = float(meta.voxel_um["y"]) * pf
                if meta.voxel_um.get("x") is not None:
                    meta.voxel_um["x"] = float(meta.voxel_um["x"]) * pf

        if img_t.dim() == 5:
            meta.sizes.update(
                {"T": int(img_t.shape[0]), "Z": int(img_t.shape[1]), "C": int(img_t.shape[2]), "Y": int(img_t.shape[3]), "X": int(img_t.shape[4])}
            )
        elif img_t.dim() == 4:
            meta.sizes.update(
                {"T": int(img_t.shape[0]), "Z": 1, "C": int(img_t.shape[1]), "Y": int(img_t.shape[2]), "X": int(img_t.shape[3])}
            )

        proc_t: Optional[torch.Tensor] = None
        if normalize_histogram_flag or mean_center:
            proc_t = img_t.float().clone()
            if normalize_histogram_flag:
                if proc_t.dim() == 5:
                    T5, Z5, C5, H5, W5 = proc_t.shape
                    proc_t = normalize_histogram(proc_t.reshape(T5 * Z5, C5, H5, W5)).reshape(T5, Z5, C5, H5, W5)
                else:
                    proc_t = normalize_histogram(proc_t)
            if mean_center:
                proc_t = proc_t - proc_t.mean(dim=0, keepdim=True)

        def _prepare_mask(fp: Optional[Path]) -> Optional[torch.Tensor]:
            if fp is None:
                return None
            m_t = load_masks(str(fp), downsample_by=downsample_by, t_stride=stride_t, z_policy=load_z)
            if crop_box is not None:
                y0, y1, x0, x1 = crop_box
                m_t = m_t[..., y0:y1, x0:x1]
            if pf > 1:
                m_t = m_t[..., ::pf, ::pf]
            return m_t

        m_t = _prepare_mask(mask_fp)
        wc_t = _prepare_mask(wc_pairs.get(img_fp))

        stem = str(output_stem) if (output_stem and len(pairs) == 1) else _clean_stem(img_fp)
        store_path = out_dir / f"{stem}.zarr"
        root = write_unified_zarr(
            output_path=str(store_path),
            raw_data=img_t,
            processed_data=proc_t,
            masks=m_t,
            save_raw_timeseries=True,
            save_processed_timeseries=(proc_t is not None),
            crop_zarrs=False,
            acquisition_metadata=meta,
        )
        if req_z == "spectral_3d":
            root.attrs["requested_z_policy"] = "spectral_3d"
        if m_t is not None and img_t.dim() == 5 and m_t.dim() == 3:
            _write_zarr_array(root, "masks_3d", m_t)
        if wc_t is not None:
            _write_zarr_array(root, "whole_cell_masks", wc_t)

        written_stores.append(str(store_path))

    return {"output_dir": str(out_dir), "stores": written_stores}


def run_lag_align_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    channel_delays_s: Optional[Union[str, Sequence[float]]] = None,
    align_to_channel: Optional[int] = None,
    carrier_channel: int = 0,
) -> Dict[str, Any]:
    """Compensate sequential multi-channel acquisition lag in Fourier space on Zarr store(s)."""
    processed: List[str] = []
    applied_any = False
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        is_auto = channel_delays_s is None or (
            isinstance(channel_delays_s, str) and channel_delays_s.strip().lower() in ("", "auto")
        )
        delays = list(meta.channel_delays_s or []) if is_auto else [float(x) for x in channel_delays_s]
        ref_ch = min(max(0, int(align_to_channel if align_to_channel is not None else carrier_channel)), C - 1)

        did_shift = bool(
            delays
            and any(abs(float(d) - float(delays[ref_ch] if ref_ch < len(delays) else 0.0)) > 1e-6 for d in delays[:C])
        )
        if did_shift:
            eff_delays = [float(d) for d in delays[:C]] + [0.0] * max(0, C - len(delays))
            aligned = shift_channel_lag_fourier(
                ts,
                dt_s=float(meta.dt_s or 1.0),
                channel_delays_s=eff_delays,
                align_to_channel=ref_ch,
            )
            _write_zarr_array(root, "processed", aligned)
            meta.channel_delays_s = [0.0] * C
            _write_acq_meta(root, meta)
            root.attrs["lag_align_compensated_delays_s"] = eff_delays
            applied_any = True
        root.attrs["lag_align_applied"] = did_shift
        processed.append(str(sp))

    return {"stores": processed, "applied": applied_any}


def run_register_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    reg_channel: int = 0,
    registration_mode: str = "WAVE_SAFE",
    temporal_block_s: Optional[float] = None,
    smooth_sigma_frames: float = 2.0,
    drift_threshold_px: float = 0.0,
    drift_threshold_vox: float = 0.0,
    max_shift_px: Optional[float] = None,
    suppress_col_fpn: bool = True,
    upsample_factor: int = 8,
) -> Dict[str, Any]:
    """Run wave-safe 2D or 3D `(dZ, dY, dX)` registration and label-mask warping on Zarr store(s)."""
    telemetry_paths: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)
        dt_s = float(meta.dt_s or 1.0)
        ext_masks = _read_zarr_np(root["masks"]) if "masks" in root else None

        if ts.dim() == 5:
            C = int(ts.shape[2])
            rch = min(max(0, int(reg_channel)), C - 1)
            blk_s = 30.0 if temporal_block_s is None else float(temporal_block_s)
            if ext_masks is not None:
                reg_vol, reg_masks, shifts = register_wave_safe_3d(
                    ts,
                    masks=ext_masks,
                    reg_channel=rch,
                    dt_s=dt_s,
                    temporal_block_s=blk_s,
                    smooth_sigma_frames=smooth_sigma_frames,
                    suppress_col_fpn=suppress_col_fpn,
                    upsample_factor=upsample_factor,
                    drift_threshold_vox=drift_threshold_vox,
                    return_shifts=True,
                )
                _write_zarr_array(root, "masks", reg_masks)
            else:
                reg_vol, shifts = register_wave_safe_3d(
                    ts,
                    reg_channel=rch,
                    dt_s=dt_s,
                    temporal_block_s=blk_s,
                    smooth_sigma_frames=smooth_sigma_frames,
                    suppress_col_fpn=suppress_col_fpn,
                    upsample_factor=upsample_factor,
                    drift_threshold_vox=drift_threshold_vox,
                    return_shifts=True,
                )
            _write_zarr_array(root, "processed", reg_vol)
            _write_zarr_array(root, "registration/shifts_zyx", shifts)
            df_s = build_shifts_3d_dataframe(shifts, dt_s=dt_s, voxel_um=meta.voxel_um, pool_xy=1)
            write_dataframe_to_zarr_group(root, "shifts_3d", df_s)
            if should_persist_sidecars(root):
                saved = save_dataframe_safely(df_s, out_dir / f"{stem}_shifts_3d.parquet")
                telemetry_paths.append(str(saved))
        elif ts.dim() == 4:
            C = int(ts.shape[1])
            rch = min(max(0, int(reg_channel)), C - 1)
            rmode = str(registration_mode).upper()
            if rmode in ("WAVE_SAFE", "PHASE", "PHASE_CORR"):
                if ext_masks is not None:
                    reg_img, reg_masks, shifts = register_wave_safe(
                        ts,
                        masks=ext_masks,
                        reg_channel=rch,
                        dt_s=dt_s,
                        temporal_block_s=temporal_block_s,
                        suppress_col_fpn=suppress_col_fpn,
                        upsample_factor=upsample_factor,
                        max_shift_px=max_shift_px,
                        drift_threshold_px=drift_threshold_px,
                        return_shifts=True,
                    )
                    _write_zarr_array(root, "masks", reg_masks)
                else:
                    reg_img, shifts = register_wave_safe(
                        ts,
                        reg_channel=rch,
                        dt_s=dt_s,
                        temporal_block_s=temporal_block_s,
                        suppress_col_fpn=suppress_col_fpn,
                        upsample_factor=upsample_factor,
                        max_shift_px=max_shift_px,
                        drift_threshold_px=drift_threshold_px,
                        return_shifts=True,
                    )
                _write_zarr_array(root, "processed", reg_img)
                _write_zarr_array(root, "registration/shifts_yx", shifts)
                s_np = shifts.detach().cpu().numpy() if isinstance(shifts, torch.Tensor) else np.asarray(shifts)
                df_s = pd.DataFrame(
                    {
                        "t_idx": np.arange(len(s_np), dtype=np.int64),
                        "time_min": np.arange(len(s_np), dtype=np.float64) * dt_s / 60.0,
                        "dy_px": s_np[:, 0],
                        "dx_px": s_np[:, 1],
                    }
                )
                write_dataframe_to_zarr_group(root, "shifts_2d", df_s)
                if should_persist_sidecars(root):
                    saved = save_dataframe_safely(df_s, out_dir / f"{stem}_shifts_2d.parquet")
                    telemetry_paths.append(str(saved))
            else:
                reg_img, tmats = register_and_transform_image_timeseries(
                    ts,
                    reg_channel=rch,
                    registration_mode=registration_mode,
                    return_tmats=True,
                )
                _write_zarr_array(root, "processed", reg_img)
                _write_zarr_array(root, "registration/tmats", tmats)
        else:
            raise ValueError(f"Expected 4D or 5D timeseries in {sp}, got {tuple(ts.shape)}")

    return {"telemetry_paths": telemetry_paths}


# =========================================================================
# Stage 4-6: Compartments, Vocoder, Domain Segmentation
# =========================================================================


def run_compartments_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    compartment_mode: str = "nuclear_cyto",
    guard_dilation_px: int = 1,
    annulus_width_px: int = 5,
    core_erosion_px: int = 8,
    fallback_core_px: Optional[int] = 5,
    erosions_px: Sequence[float] = (0, 3, 6, 9),
    dmd_guard_dilation_px: int = 8,
    min_area_px: int = 16,
) -> Dict[str, Any]:
    """Partition nuclear/cytoplasmic masks, concentric shells, erosion cascades, or DMD zones in Zarr store(s)."""
    from .compartments import build_erosion_cascade, build_nuclear_compartments

    mode_l = str(compartment_mode).lower()
    valid_modes = ("nuclear_cyto", "nuclear_concentric", "erosion_cascade", "dmd", "both")
    if mode_l not in valid_modes:
        raise ValueError(
            f"Unsupported compartment_mode '{compartment_mode}'. Use one of {valid_modes}."
        )

    updated: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)

        if "masks" in root:
            masks_np = _read_zarr_np(root["masks"])
        else:
            ts_seg = ts.max(dim=1).values if ts.dim() == 5 else ts
            masks_np = segment_oscillatory_foreground(ts_seg, dt_s=float(meta.dt_s or 1.0), min_area_px=min_area_px)
            _write_zarr_array(root, "masks", masks_np)

        if mode_l in ("nuclear_cyto", "both"):
            wc_np = _read_zarr_np(root["whole_cell_masks"]) if "whole_cell_masks" in root else None
            m_23d = masks_np.max(axis=0) if (ts.dim() == 5 and masks_np.ndim == 3) else masks_np
            nuc_m, cyto_m = partition_nuclear_cytoplasmic_masks(
                m_23d,
                whole_cell_masks=wc_np,
                guard_dilation_px=int(guard_dilation_px),
                annulus_width_px=int(annulus_width_px),
            )
            _write_zarr_array(root, "nuclear_masks", nuc_m)
            _write_zarr_array(root, "cyto_masks", cyto_m)

        if mode_l == "nuclear_concentric":
            lbl_2d = masks_np[masks_np.shape[0] // 2] if masks_np.ndim >= 3 else masks_np
            shells = build_nuclear_compartments(
                lbl_2d,
                core_erosion_px=int(core_erosion_px),
                fallback_core_px=int(fallback_core_px) if fallback_core_px is not None else None,
                cyto_guard_px=max(1, int(guard_dilation_px)),
                cyto_width_px=max(2, int(annulus_width_px)),
                min_nuc_area_px=max(16, int(min_area_px)),
                border_margin_px=0,
            )
            for sk, sv in shells.items():
                _write_zarr_array(root, f"compartments/{sk}", sv)
            _write_zarr_array(root, "nuclear_masks", shells["nuc_core"])
            _write_zarr_array(root, "cyto_masks", shells["cyto_annulus"])

        if mode_l == "erosion_cascade":
            lbl_2d = masks_np[masks_np.shape[0] // 2] if masks_np.ndim >= 3 else masks_np
            cascade = build_erosion_cascade(lbl_2d, erosions_px=erosions_px, min_area_px=max(4, int(min_area_px)))
            for ck, cv in cascade.items():
                _write_zarr_array(root, f"compartments/{ck}", cv)

        if mode_l in ("dmd", "both"):
            H, W = int(ts.shape[-2]), int(ts.shape[-1])
            if "dmd_roi_mask" in root:
                roi_mask = _read_zarr_np(root["dmd_roi_mask"]).astype(bool)
            elif meta.dmd_rois:
                roi_mask = rasterize_dmd_rois(meta.dmd_rois, H, W)
                _write_zarr_array(root, "dmd_roi_mask", roi_mask.astype(np.uint8))
            else:
                roi_mask = np.zeros((H, W), dtype=bool)

            lbl_2d = masks_np[0] if masks_np.ndim >= 3 else masks_np
            parts = partition_dmd_zones(lbl_2d, roi_mask, guard_dilation_px=int(dmd_guard_dilation_px))
            _write_zarr_array(root, "dmd_in_roi", parts["in_roi"].astype(np.uint8))
            _write_zarr_array(root, "dmd_out_roi", parts["out_roi"].astype(np.uint8))
            _write_zarr_array(root, "dmd_dark_control", parts["dark_control"].astype(np.uint8))
            root.attrs["dmd_partition"] = {
                "stim_cell_ids": [int(x) for x in parts["stim_cell_ids"]],
                "dark_cell_ids": [int(x) for x in parts["dark_cell_ids"]],
            }

        updated.append(str(sp))

    return {"stores": updated}


def run_vocoder_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    d_channel: Optional[int] = None,
    e_channel: Optional[int] = 1,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    z_policy: Optional[str] = None,
    device: Optional[str] = None,
    lock_in: bool = False,
    carrier_lock_outputs: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_sec: float = 0.0,
    phase_offset_rad: float = 0.0,
    lock_in_smooth_px: float = 0.0,
    compact: bool = False,
    include_diagnostics: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute Phase Vocoder spectral maps into shared Zarr store(s) and update cell tables if masks exist."""
    tables: List[str] = []
    want_lock = bool(lock_in or carrier_lock_outputs or str(phase_mode).strip().lower() != "dual_phase")
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)

        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(d_channel if d_channel is not None else carrier_channel)), C - 1)
        if z_policy is not None:
            eff_z = str(z_policy)
        elif str(root.attrs.get("requested_z_policy", "")).lower() == "spectral_3d":
            eff_z = "spectral_3d"
        else:
            eff_z = "keep" if ts.dim() == 5 else "max"

        voc = generate_vocoder_features(
            ts,
            dt_s=float(meta.dt_s or 1.0),
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            demodulate_envelope=demodulate_envelope,
            window_mode=window_mode,
            channel_delays_s=meta.channel_delays_s,
            carrier_channel=car_ch,
            z_policy=eff_z,
            device=device,
            carrier_lock_outputs=want_lock,
            phase_mode=phase_mode,
            phase_offset_sec=phase_offset_sec,
            phase_offset_rad=phase_offset_rad,
            lock_in_smooth_px=float(lock_in_smooth_px or 0.0),
            compact=compact,
            include_diagnostics=include_diagnostics,
        )

        if ts.dim() == 5:
            if str(eff_z).lower() == "keep":
                struct = ts[:, :, 0].float().mean(dim=0)
            else:
                struct = ts[:, :, 0].float().mean(dim=0).max(dim=0).values
        else:
            struct = ts[:, car_ch].float().mean(dim=0)

        if ts.dim() == 5 and str(eff_z).lower() == "keep" and "z_score" in voc:
            st_np = struct.detach().cpu().numpy() if isinstance(struct, torch.Tensor) else np.asarray(struct, dtype=np.float32)
            p20, p95 = np.percentile(st_np, [20.0, 95.0])
            if p95 > 4.0 * max(p20, 1.0):
                tmask = st_np > max(p20 * 2.0 + 1.5, p20 + 0.03 * (p95 - p20))
                voc["z_score"][:, ~tmask] = 0.0

        voc_grp = root.require_group("vocoder")
        if isinstance(voc.get("_attrs"), dict):
            from .io import _sanitize_metadata
            for ak, av in voc["_attrs"].items():
                try:
                    voc_grp.attrs[str(ak)] = _sanitize_metadata(av)
                except Exception:
                    pass
            if not voc["_attrs"].get("include_diagnostics", True):
                from .spectral import VOCODER_DIAGNOSTIC_KEYS
                for dk in VOCODER_DIAGNOSTIC_KEYS:
                    if dk in voc_grp:
                        del voc_grp[dk]

        for k, v in voc.items():
            if k == "_attrs":
                continue
            _write_zarr_array(root, f"vocoder/{k}", v)

        _write_zarr_array(root, "freq_mhz", voc["freq_mhz"][car_ch])
        _write_zarr_array(root, "z_score", voc["z_score"][car_ch])
        _write_zarr_array(root, "amp_phys", voc["amp_phys"][car_ch])
        _write_zarr_array(root, "phase", voc["phase"][car_ch])
        _write_zarr_array(root, "structural", struct)
        root.attrs["carrier_channel"] = int(car_ch)
        if e_channel is not None:
            root.attrs["responder_channel"] = int(e_channel)
        root.attrs["min_freq_mhz"] = float(min_freq_mhz)
        root.attrs["max_freq_mhz"] = float(max_freq_mhz)

        if "masks" in root:
            masks_np = _read_zarr_np(root["masks"])
            _build_and_save_domain_table(
                sp,
                root,
                ts,
                masks_np,
                meta,
                output=output,
                d_channel=car_ch,
                e_channel=e_channel,
            )
            tables.append(str(root.attrs.get("cells_table", "")))

    return {"cells_tables": tables}


def run_segment_domains_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    segment_method: str = "auto",
    carrier_channel: int = 0,
    d_channel: Optional[int] = None,
    e_channel: Optional[int] = 1,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    z_thresh: Union[float, str] = "auto",
    freq_cliff_mhz: Union[float, str] = "auto",
    min_area_px: Union[int, str] = "auto",
    min_voxels: Union[int, str] = 20,
    node_bridge_px: Union[int, str] = "auto",
    node_bridge_um: Union[float, str] = 1.8,
    max_domain_radius_px: Optional[float] = None,
    max_domain_radius_um: Optional[float] = 16.0,
    min_object_radius_px: float = 0.0,
    fill_holes: bool = True,
    rag_merge: bool = True,
    save_masks_tif: bool = True,
    fallback_foreground: bool = True,
    save_cell_traces: bool = True,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """Segment 2D or 3D iso-frequency oscillatory domains (or foreground) in Zarr store(s)."""
    tables: List[str] = []
    meth = str(segment_method).lower()
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        dt_s = float(meta.dt_s or 1.0)
        vx = meta.voxel_um or {}
        voxel_zyx = (float(vx.get("z") or 2.5), float(vx.get("y") or 0.8), float(vx.get("x") or 0.8))
        px_um_opt = float(vx["x"]) if vx.get("x") else None
        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(d_channel if d_channel is not None else carrier_channel)), C - 1)
        voc_attrs = dict(root["vocoder"].attrs) if "vocoder" in root else {}
        df_step_mhz = voc_attrs.get("df_mhz") or (1000.0 / (float(max(int(ts.shape[0]), 1)) * dt_s))
        n_band_bins = int(voc_attrs.get("n_band_bins") or 80)

        has_voc = "freq_mhz" in root and "z_score" in root
        fft_f_arr = fft_z_arr = None
        if not has_voc and "fft" in root:
            for fk in ("processed", "raw_timeseries"):
                if fk in root["fft"]:
                    fg = root["fft"][fk]
                    if "frequencies_mhz" in fg and "queried_z_score" in fg:
                        fa = np.squeeze(_read_zarr_np(fg["frequencies_mhz"]))
                        za = np.squeeze(_read_zarr_np(fg["queried_z_score"]))
                        if fa.ndim == 3 and za.ndim == 3:
                            c_pick = min(car_ch, fa.shape[0] - 1)
                            fft_f_arr, fft_z_arr = fa[c_pick], za[c_pick]
                            break
                        if fa.ndim == 2 and za.ndim == 2:
                            fft_f_arr, fft_z_arr = fa, za
                            break
        lbl: np.ndarray
        if meth in ("auto", "isofreq") and (has_voc or fft_f_arr is not None):
            f_arr = _read_zarr_np(root["freq_mhz"]) if has_voc else fft_f_arr
            z_arr = _read_zarr_np(root["z_score"]) if has_voc else fft_z_arr
            if f_arr.ndim == 3:
                lbl = segment_isofreq_objects_3d(
                    f_arr,
                    z_arr,
                    voxel_um=voxel_zyx,
                    z_thresh=z_thresh,
                    freq_cliff_mhz=freq_cliff_mhz,
                    node_bridge_um=node_bridge_um,
                    min_voxels=min_voxels,
                    max_domain_radius_um=max_domain_radius_um,
                    df_step_mhz=float(df_step_mhz),
                    n_band_bins=n_band_bins,
                )
            else:
                ts_2d = ts.max(dim=1).values if ts.dim() == 5 else ts
                int_proj = ts_2d[:, car_ch].float().mean(dim=0).detach().cpu().numpy()
                lbl = segment_isofreq_objects(
                    f_arr,
                    z_arr,
                    intensity_proj=int_proj,
                    z_thresh=z_thresh,
                    freq_cliff_mhz=freq_cliff_mhz,
                    node_bridge_px=node_bridge_px,
                    min_area_px=min_area_px,
                    df_step_mhz=float(df_step_mhz),
                    n_band_bins=n_band_bins,
                    pixel_um=px_um_opt,
                    max_domain_radius_px=max_domain_radius_px,
                    min_object_radius_px=min_object_radius_px,
                    fill_holes=fill_holes,
                    rag_merge=rag_merge,
                )
                if not np.any(lbl > 0) and fallback_foreground:
                    min_a_fb = 16 if isinstance(min_area_px, str) else int(min_area_px)
                    lbl = segment_oscillatory_foreground(ts_2d, dt_s=dt_s, min_area_px=min_a_fb)
        elif meth in ("auto", "isofreq"):
            from .compartments import segment_fm_barcodes

            ts_seg = ts.max(dim=1).values if ts.dim() == 5 else ts
            lbl_fm = segment_fm_barcodes(
                ts_seg,
                carrier_channel=car_ch,
                dt_s=dt_s,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                z_thresh=z_thresh,
                freq_cliff_mhz=freq_cliff_mhz,
                min_area_px=min_area_px,
                min_object_radius_px=min_object_radius_px,
                fill_holes=fill_holes,
                rag_merge=rag_merge,
                metadata=meta,
            )
            lbl = lbl_fm.detach().cpu().numpy() if isinstance(lbl_fm, torch.Tensor) else np.asarray(lbl_fm)
            if not np.any(lbl > 0) and fallback_foreground:
                min_a_fb = 16 if isinstance(min_area_px, str) else int(min_area_px)
                lbl = segment_oscillatory_foreground(ts_seg, dt_s=dt_s, min_area_px=min_a_fb)
        else:
            ts_seg = ts.max(dim=1).values if ts.dim() == 5 else ts
            min_a_fb = 16 if isinstance(min_area_px, str) else int(min_area_px)
            lbl = segment_oscillatory_foreground(ts_seg, dt_s=dt_s, min_area_px=min_a_fb)

        _write_zarr_array(root, "masks", lbl)
        if lbl.ndim == 3:
            _write_zarr_array(root, "masks_3d", lbl)

        if save_masks_tif and should_persist_sidecars(root):
            import tifffile

            out_dir = _resolve_output_dir(sp, output, root=root)
            stem = _clean_stem(sp)
            tif_p = out_dir / f"{stem}_fm_masks.tif"
            tifffile.imwrite(str(tif_p), lbl.astype(np.uint16 if int(lbl.max()) < 65535 else np.int32))
            root.attrs["masks_tif"] = str(tif_p)

        _build_and_save_domain_table(
            sp,
            root,
            ts,
            lbl,
            meta,
            output=output,
            d_channel=car_ch,
            e_channel=e_channel,
        )
        # If `fft` ran before `segment_domains`, automatically populate `fft_cells` table using the newly created masks.
        if "fft" in root:
            try:
                from .fft.process import extract_fft_cell_table_from_store
                from .utils import get_compute_device

                extract_fft_cell_table_from_store(
                    root,
                    sp,
                    output=output,
                    acq_meta=meta.to_dict(),
                    carrier_index=car_ch,
                    image_tensor=ts,
                    device=str(get_compute_device(use_gpu=bool(use_gpu))),
                    save_cell_traces=bool(save_cell_traces),
                )
            except Exception as exc:
                logger.warning(f"Could not extract deferred fft_cells table after segment_domains for {sp}: {exc}")
        tables.append(str(root.attrs.get("fft_cells_table") or root.attrs.get("cells_table", "")))

    return {"cells_tables": tables}


# =========================================================================
# Stage 7-9: Windowed Vocoder, Track 4D, Coupled CWT / Bursts
# =========================================================================


def _agg_2d_scalar(arr_2d: np.ndarray, lbl_2d: np.ndarray, cid: int, z_mask: Optional[np.ndarray] = None) -> float:
    m = lbl_2d == cid
    if z_mask is not None and np.any(m & z_mask):
        m = m & z_mask
    if not np.any(m):
        return np.nan
    return float(np.nanmedian(arr_2d[m]))


def run_windowed_vocoder_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    secondary_channel: Optional[int] = None,
    window_s: float = 180.0,
    step_s: float = 90.0,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    demodulate_envelope: bool = False,
    window_mode: str = "hann",
    z_thresh: float = 4.0,
    min_voxels: int = 20,
    freq_cliff_mhz: float = 2.25,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run rolling-window spectral decomposition, 3D domain snapshots, and optional N/C FM navigation."""
    out_tables: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)

        dt_s = float(meta.dt_s or 1.0)
        T = int(ts.shape[0])
        w_frames = min(T, max(8, int(round(float(window_s) / dt_s))))
        s_frames = max(2, min(w_frames, int(round(float(step_s) / dt_s))))
        starts = list(range(0, max(1, T - w_frames + 1), s_frames))
        if not starts:
            starts = [0]

        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        has_sec = secondary_channel is not None and 0 <= int(secondary_channel) < C and int(secondary_channel) != car_ch

        if ts.dim() == 5:
            vx = meta.voxel_um or {}
            voxel_zyx = (float(vx.get("z") or 2.5), float(vx.get("y") or 0.8), float(vx.get("x") or 0.8))
            win_masks: List[np.ndarray] = []
            win_freqs: List[np.ndarray] = []
            win_times: List[float] = []
            for s0 in starts:
                s1 = min(T, s0 + w_frames)
                w_vol = ts[s0:s1]
                voc_w = generate_vocoder_features(
                    w_vol,
                    dt_s=dt_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    demodulate_envelope=demodulate_envelope,
                    window_mode=window_mode,
                    channel_delays_s=meta.channel_delays_s,
                    carrier_channel=car_ch,
                    z_policy="keep",
                    device=device,
                    compact=True,
                )
                fw = voc_w["freq_mhz"][car_ch].numpy()
                zw = voc_w["z_score"][car_ch].numpy()
                mw = segment_isofreq_objects_3d(
                    fw,
                    zw,
                    voxel_um=voxel_zyx,
                    z_thresh=z_thresh,
                    freq_cliff_mhz=freq_cliff_mhz,
                    min_voxels=min_voxels,
                )
                win_masks.append(mw)
                win_freqs.append(fw)
                win_times.append(0.5 * (s0 + s1) * dt_s)

            _write_zarr_array(root, "window_masks_3d", np.stack(win_masks, axis=0))
            _write_zarr_array(root, "window_freqs_3d", np.stack(win_freqs, axis=0))
            _write_zarr_array(root, "window_times_s", np.asarray(win_times, dtype=np.float32))

        has_nc = "nuclear_masks" in root and "cyto_masks" in root
        has_2d_masks = "masks" in root
        if has_nc or has_2d_masks:
            ts4 = ts.max(dim=1).values if ts.dim() == 5 else ts
            nuc_comp = _read_zarr_np(root["nuclear_masks"]) if has_nc else _read_zarr_np(root["masks"])
            cyto_comp = _read_zarr_np(root["cyto_masks"]) if has_nc else None
            if nuc_comp.ndim == 3 and ts.dim() == 5 and nuc_comp.shape[0] != T:
                nuc_comp = nuc_comp.max(axis=0)
            if cyto_comp is not None and cyto_comp.ndim == 3 and ts.dim() == 5 and cyto_comp.shape[0] != T:
                cyto_comp = cyto_comp.max(axis=0)

            win_rows: List[Dict[str, Any]] = []
            for w_idx, s0 in enumerate(starts):
                s1 = min(T, s0 + w_frames)
                w_seg = ts4[s0:s1]
                w_mean = w_seg.float().mean(dim=0).numpy()
                voc_w = generate_vocoder_features(
                    w_seg,
                    dt_s=dt_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    demodulate_envelope=demodulate_envelope,
                    window_mode=window_mode,
                    channel_delays_s=meta.channel_delays_s,
                    carrier_channel=car_ch,
                    z_policy="max",
                    device=device,
                    compact=True,
                )
                f_map = voc_w["freq_mhz"][car_ch].numpy()
                a_map = voc_w["amp_phys"][car_ch].numpy()
                z_map = voc_w["z_score"][car_ch].numpy()
                z_ok = z_map >= float(z_thresh)
                t_mid_min = (0.5 * (s0 + s1) * dt_s) / 60.0

                n_2d = nuc_comp[s0] if nuc_comp.ndim == 3 else nuc_comp
                c_2d = (cyto_comp[s0] if cyto_comp.ndim == 3 else cyto_comp) if cyto_comp is not None else None
                for cid in sorted(int(x) for x in np.unique(n_2d) if int(x) > 0):
                    row: Dict[str, Any] = {
                        "store_stem": stem,
                        "cell_id": cid,
                        "cell_uid": f"{stem}__cell_{cid}",
                        "window_idx": w_idx,
                        "i0": s0,
                        "i1": s1,
                        "t_mid_min": t_mid_min,
                        "freq_mhz": _agg_2d_scalar(f_map, n_2d, cid, z_mask=z_ok),
                        "amp_phys": _agg_2d_scalar(a_map, n_2d, cid),
                        "z_score": _agg_2d_scalar(z_map, n_2d, cid),
                    }
                    if c_2d is not None:
                        n_int = _agg_2d_scalar(w_mean[car_ch], n_2d, cid)
                        c_int = _agg_2d_scalar(w_mean[car_ch], c_2d, cid)
                        nc_ratio = (n_int / max(c_int, 1e-6)) if np.isfinite(c_int) else np.nan
                        ed_asym = np.nan
                        if has_sec:
                            sn = _agg_2d_scalar(w_mean[int(secondary_channel)], n_2d, cid)
                            sc = _agg_2d_scalar(w_mean[int(secondary_channel)], c_2d, cid)
                            if np.isfinite(sc) and np.isfinite(nc_ratio) and nc_ratio > 1e-6:
                                ed_asym = (sn / max(sc, 1e-6)) / nc_ratio
                        row.update(
                            {
                                "nuc_amp": row["amp_phys"],
                                "nuc_freq_mhz": row["freq_mhz"],
                                "nuc_z": row["z_score"],
                                "cyto_amp": _agg_2d_scalar(a_map, c_2d, cid),
                                "cyto_freq_mhz": _agg_2d_scalar(f_map, c_2d, cid, z_mask=z_ok),
                                "cyto_z": _agg_2d_scalar(z_map, c_2d, cid),
                                "nuc_intensity": n_int,
                                "cyto_intensity": c_int,
                                "nc_ratio": nc_ratio,
                                "ed_nc_asymmetry": ed_asym,
                            }
                        )
                    win_rows.append(row)

            win_df = pd.DataFrame(win_rows)
            if has_nc and not win_df.empty:
                dt_min = max(1e-3, (s_frames * dt_s) / 60.0)
                cell_rows: List[Dict[str, Any]] = []
                trans_mats: List[np.ndarray] = []
                for uid, grp in win_df.groupby("cell_uid", sort=False):
                    grp_s = grp.sort_values("window_idx")
                    c_nf = clean_frequency_series_otsu(grp_s["nuc_freq_mhz"].to_numpy(), grp_s["nuc_z"].to_numpy(), z_min=z_thresh)
                    c_cf = clean_frequency_series_otsu(grp_s["cyto_freq_mhz"].to_numpy(), grp_s["cyto_z"].to_numpy(), z_min=z_thresh)
                    fm_res = classify_fm_states_and_slow_mod(
                        c_nf,
                        grp_s["nuc_amp"].to_numpy(),
                        cyto_amp=grp_s["cyto_amp"].to_numpy(),
                        dt_min=dt_min,
                    )
                    trans_mats.append(fm_res["transition_matrix"])
                    win_df.loc[grp_s.index, "nuc_freq_clean_mhz"] = c_nf
                    win_df.loc[grp_s.index, "cyto_freq_clean_mhz"] = c_cf
                    win_df.loc[grp_s.index, "fm_state"] = fm_res["states"]
                    cell_rows.append(
                        {
                            "store_stem": stem,
                            "cell_uid": uid,
                            "n_windows": int(len(grp_s)),
                            "nuc_freq_med_mhz": float(np.nanmedian(c_nf)) if np.any(np.isfinite(c_nf)) else np.nan,
                            "cyto_freq_med_mhz": float(np.nanmedian(c_cf)) if np.any(np.isfinite(c_cf)) else np.nan,
                            "nc_ratio_med": float(np.nanmedian(grp_s["nc_ratio"])) if grp_s["nc_ratio"].notna().any() else np.nan,
                            "slow_period_min": fm_res["slow_period_min"],
                            "slow_power_frac": fm_res["slow_power_frac"],
                            "slow_peak_snr": fm_res["slow_peak_snr"],
                        }
                    )
                iso = compute_coupled_limit_cycle_isochrons(
                    win_df["nuc_amp"].to_numpy(),
                    win_df["nuc_freq_clean_mhz"].to_numpy(),
                    win_df["cyto_amp"].to_numpy(),
                    win_df["cyto_freq_clean_mhz"].to_numpy(),
                )
                mean_trans = np.mean(trans_mats, axis=0) if trans_mats else np.zeros((5, 5), dtype=np.float64)
                _write_zarr_array(root, "navigator/transition_matrix", mean_trans)
                if iso:
                    _write_zarr_array(root, "navigator/isochrons_struts", iso["struts"])
                    _write_zarr_array(root, "navigator/isochrons_fulcrum_amp", iso["fulcrum_amp"])
                nav_df = pd.DataFrame(cell_rows)
                write_dataframe_to_zarr_group(root, "navigator_cells", nav_df)
                if should_persist_sidecars(root):
                    nav_saved = save_dataframe_safely(nav_df, out_dir / f"{stem}_navigator_cells.parquet")
                    out_tables.append(str(nav_saved))

            write_dataframe_to_zarr_group(root, "windows", win_df)
            if should_persist_sidecars(root):
                w_saved = save_dataframe_safely(win_df, out_dir / f"{stem}_windows.parquet")
                out_tables.append(str(w_saved))

    return {"window_tables": out_tables}


def run_track_4d_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    max_disp_um: float = 12.0,
    max_df_mhz: float = 3.5,
    max_gap_windows: int = 2,
    window_s: float = 120.0,
    step_s: float = 60.0,
    carrier_channel: int = 0,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 48.0,
    z_thresh: float = 4.5,
    min_voxels: int = 20,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Track 3D iso-frequency oscillatory domains across temporal windows in 4D `(z, y, x, f*)` space."""
    track_tables: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        if "window_masks_3d" not in root:
            run_windowed_vocoder_stage(
                str(sp),
                output=output,
                carrier_channel=carrier_channel,
                window_s=window_s,
                step_s=step_s,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                z_thresh=z_thresh,
                min_voxels=min_voxels,
                device=device,
            )
            root = _open_group_rw(sp)

        if "window_masks_3d" not in root:
            logger.warning(f"Skipping track_4d on {sp}: no 3D temporal window masks found.")
            continue

        meta = _read_acq_meta(root, sp)
        vx = meta.voxel_um or {}
        voxel_zyx = (float(vx.get("z") or 2.5), float(vx.get("y") or 0.8), float(vx.get("x") or 0.8))
        wm = _read_zarr_np(root["window_masks_3d"])
        wf = _read_zarr_np(root["window_freqs_3d"])
        wt = _read_zarr_np(root["window_times_s"])

        relabeled, tracks_df = track_isofreq_domains_4d(
            list(wm),
            list(wf),
            list(wt),
            voxel_um=voxel_zyx,
            max_disp_um=max_disp_um,
            max_df_mhz=max_df_mhz,
            max_gap_windows=max_gap_windows,
        )
        if relabeled:
            _write_zarr_array(root, "tracked_masks_4d", np.stack(relabeled, axis=0))

        write_dataframe_to_zarr_group(root, "tracks_4d", tracks_df)
        if should_persist_sidecars(root):
            out_dir = _resolve_output_dir(sp, output, root=root)
            saved = save_dataframe_safely(tracks_df, out_dir / f"{_clean_stem(sp)}_tracks_4d.parquet")
            track_tables.append(str(saved))

    return {"track_tables": track_tables}


def run_coupled_cwt_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    coupling_mode: str = "auto",
    mask_key: str = "masks",
    carrier_channel: int = 0,
    responder_channel: int = 1,
    signal_channels: Optional[Sequence[int]] = None,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 60.0,
    num_scales: int = 24,
    morlet_w: float = 6.0,
    auto_detect_perturbation: bool = True,
    stim_frame: Optional[int] = None,
    fp_alpha: float = 0.02,
    fdr_alpha: float = 0.05,
    min_run_frames: int = 4,
    min_burst_cycles: float = 4.0,
    min_z_floor: float = 3.5,
    min_r_floor: float = 0.35,
    save_wave_channels: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Quantify carrier-coupled responder bursts or Morlet lock-in traces in Zarr store(s)."""
    out_tables: List[str] = []
    cmode_req = str(coupling_mode).lower()
    if cmode_req not in ("auto", "morlet", "burst_null", "both"):
        raise ValueError(f"Unsupported coupling_mode '{coupling_mode}'. Use 'auto', 'morlet', 'burst_null', or 'both'.")

    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)
        dt_s = float(meta.dt_s or 1.0)
        T = int(ts.shape[0])
        C = int(ts.shape[2] if ts.dim() == 5 else ts.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        resp_ch = min(max(0, int(responder_channel)), C - 1)
        delays = list(meta.channel_delays_s) if meta.channel_delays_s else [0.0] * C

        if mask_key in root:
            masks_np = _read_zarr_np(root[mask_key])
        elif "masks" in root:
            masks_np = _read_zarr_np(root["masks"])
        else:
            ts_seg = ts.max(dim=1).values if ts.dim() == 5 else ts
            masks_np = segment_oscillatory_foreground(ts_seg, dt_s=dt_s)
            _write_zarr_array(root, "masks", masks_np)

        if ts.dim() == 5:
            if masks_np.ndim in (3, 4):
                cids, traces, _, _ = extract_cell_traces_from_volume(ts, masks_np)
            else:
                cids, traces, _, _ = extract_cell_traces_from_stack(ts.max(dim=1).values, masks_np)
        else:
            cids, traces, _, _ = extract_cell_traces_from_stack(ts, masks_np)

        cmode = ("burst_null" if ts.dim() == 5 else "morlet") if cmode_req == "auto" else cmode_req

        if cmode in ("morlet", "both") and len(cids) > 0:
            segments: Optional[List[Tuple[int, int]]] = None
            pre_slc: Optional[slice] = None
            post_slc: Optional[slice] = None
            if stim_frame is not None and 4 <= int(stim_frame) <= T - 4:
                sf = int(stim_frame)
                segments = [(0, sf), (sf, T)]
                pre_slc, post_slc = slice(0, sf), slice(sf, T)
            elif auto_detect_perturbation:
                gap = detect_perturbation_gap(ts.max(dim=1).values if ts.dim() == 5 else ts)
                if gap is not None:
                    g0, g1 = gap
                    segments = [(0, g0), (g1, T)]
                    pre_slc, post_slc = slice(0, g0), slice(g1, T)
            if pre_slc is None:
                mid = max(4, T // 2)
                segments = [(0, T)]
                pre_slc, post_slc = slice(0, mid), slice(mid, T)

            sigs = list(signal_channels) if signal_channels is not None else ([c for c in range(C) if c != car_ch] or [car_ch])
            cwt_out = compute_piecewise_coupled_cwt(
                traces,
                dt_s=dt_s,
                segments=segments,
                carrier_channel=car_ch,
                signal_channels=sigs,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                num_scales=num_scales,
                morlet_w=morlet_w,
                device=device,
            )
            cdf, _ = quantify_net_coupling_and_responders(
                cwt_out,
                pre_slice=pre_slc,
                post_slice=post_slc,
                dt_s=dt_s,
                fp_alpha=fp_alpha,
                min_run_frames=min_run_frames,
            )
            cdf.insert(0, "cell_id", [int(c) for c in cids])
            cdf.insert(0, "store_stem", stem)
            write_dataframe_to_zarr_group(root, "coupling_cells", cdf)
            if should_persist_sidecars(root):
                saved = save_dataframe_safely(cdf, out_dir / f"{stem}_coupling_cells.parquet")
                out_tables.append(str(saved))
            _write_zarr_array(root, "coupled_cwt/carrier_amp", cwt_out["carrier_amp"])
            _write_zarr_array(root, "coupled_cwt/carrier_freq_mhz", cwt_out["carrier_freq_mhz"])

        if cmode in ("burst_null", "both") and len(cids) > 0:
            ev_df, sum_df, _ = verify_coupled_bursts_with_null(
                cell_ids=cids,
                traces=traces,
                dt_s=dt_s,
                carrier_channel=car_ch,
                responder_channel=resp_ch,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                min_burst_cycles=min_burst_cycles,
                fdr_alpha=fdr_alpha,
                min_z_floor=min_z_floor,
                min_r_floor=min_r_floor,
            )
            write_dataframe_to_zarr_group(root, "burst_events", ev_df)
            write_dataframe_to_zarr_group(root, "burst_summary", sum_df)
            if should_persist_sidecars(root):
                s_ev = save_dataframe_safely(ev_df, out_dir / f"{stem}_burst_events.parquet")
                s_sm = save_dataframe_safely(sum_df, out_dir / f"{stem}_burst_summary.parquet")
                out_tables.extend([str(s_ev), str(s_sm)])
            if not sum_df.empty:
                _write_zarr_array(root, "coupled_cwt/cell_ids", sum_df["cell_id"].to_numpy(np.int64))
                _write_zarr_array(root, "coupled_cwt/peak_score", sum_df["peak_score"].to_numpy(np.float32))

        if save_wave_channels:
            enh = compute_wave_enhanced_channels_3d(
                ts,
                dt_s=dt_s,
                carrier_channel=car_ch,
                responder_channel=resp_ch,
                channel_delays_s=delays,
                min_freq_mhz=min_freq_mhz,
                max_freq_mhz=max_freq_mhz,
                align_lag=True,
                device=device,
            )
            _write_zarr_array(root, "wave_enhanced_4ch", enh["hyperstack_4ch"])
            _write_zarr_array(root, "wave_channels/in_phase_score", enh["in_phase_score"])

    return {"coupling_tables": out_tables}


# =========================================================================
# Stage 10-15: Manifold, Coherence, Crop Cells, Viz3D, Export, Custom Hook
# =========================================================================


def run_manifold_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    x_col: str = "D_mean",
    y_col: str = "E_mean",
    target_col: str = "freq_mhz_mean",
    reference_pattern: Optional[str] = None,
    manifold_bins: int = 20,
    smooth_sigma: float = 1.0,
) -> Dict[str, Any]:
    """Fit an empirical 2D stoichiometry-to-frequency reference manifold across store(s) and demodulate."""
    stores = iter_zarr_stores(zarr_path)
    out_hint = Path(output) if output else None
    per_store_dfs: List[Tuple[Path, Any, pd.DataFrame]] = []

    for sp in stores:
        root = _open_group_rw(sp)
        df = None
        tbl_p = _resolve_table_path(sp, root, "cells_table", f"{_clean_stem(sp)}_cells.parquet", out_hint)
        if tbl_p is not None:
            df = load_dataframe_safely(tbl_p)
        elif "tables" in root and "cells" in root["tables"]:
            df = read_dataframe_from_zarr_group(root["tables"]["cells"])
        if df is not None and not df.empty:
            per_store_dfs.append((sp, root, df))

    if not per_store_dfs:
        return {"manifold_table": None}

    combined = pd.concat([df for _, _, df in per_store_dfs], ignore_index=True)
    if reference_pattern and "filename" in combined.columns:
        ref_mask = combined["filename"].astype(str).str.contains(str(reference_pattern), regex=True, na=False)
        ref_df = combined[ref_mask] if bool(ref_mask.any()) else combined
    else:
        ref_df = combined

    manifold = fit_reference_manifold(
        ref_df,
        x_col=x_col,
        y_col=y_col,
        target_col=target_col,
        bins=manifold_bins,
        smooth_sigma=smooth_sigma,
    )

    updated_dfs: List[pd.DataFrame] = []
    any_persist = False
    for sp, root, df in per_store_dfs:
        demod = apply_manifold_demodulation(df, manifold)
        write_dataframe_to_zarr_group(root, "cells", demod)
        if should_persist_sidecars(root):
            any_persist = True
            out_dir = _resolve_output_dir(sp, output, root=root)
            saved = save_dataframe_safely(demod, out_dir / f"{_clean_stem(sp)}_cells.parquet")
            root.attrs["cells_table"] = str(saved)
        _write_zarr_array(root, "manifold/grid", np.asarray(manifold["grid"], dtype=np.float32))
        root.attrs["manifold_f_eq"] = float(manifold["f_eq"])
        updated_dfs.append(demod)

    combined_demod = pd.concat(updated_dfs, ignore_index=True)
    if any_persist and should_persist_sidecars(zarr_path):
        top_out_dir = Path(output) if output else (Path(zarr_path) if Path(zarr_path).is_dir() and not _is_zarr_store_dir(Path(zarr_path)) else Path(zarr_path).parent)
        saved_all = save_dataframe_safely(combined_demod, top_out_dir / "cells_manifold.parquet")
        return {"manifold_table": str(saved_all), "f_eq": float(manifold["f_eq"])}
    return {"manifold_table": None, "f_eq": float(manifold["f_eq"])}


def run_coherence_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    coherence_radius_um: float = 45.0,
    freq_col: str = "freq_mhz_mean",
    stoich_col: str = "log2_ED",
    min_stoich_diff: float = 0.38,
) -> Dict[str, Any]:
    """Attach Crofton geometry and neighborhood spectral synchronization metrics to store cell tables."""
    out_hint = Path(output) if output else None
    updated_paths: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        df = None
        tbl_p = _resolve_table_path(sp, root, "cells_table", f"{_clean_stem(sp)}_cells.parquet", out_hint)
        if tbl_p is not None:
            df = load_dataframe_safely(tbl_p)
        elif "tables" in root and "cells" in root["tables"]:
            df = read_dataframe_from_zarr_group(root["tables"]["cells"])
        if df is None or df.empty or "masks" not in root:
            continue
        meta = _read_acq_meta(root, sp)
        px_um = float((meta.voxel_um or {}).get("x") or 1.0)
        masks_np = _read_zarr_np(root["masks"])
        lbl = masks_np.max(axis=0) if masks_np.ndim == 3 and "area_px" in df.columns else masks_np
        coh_df = compute_spatial_coherence_and_geometry(
            df,
            masks=lbl if lbl.ndim == 2 else None,
            pixel_um=px_um,
            radius_um=coherence_radius_um,
            freq_col=freq_col,
            stoich_col=stoich_col,
            min_stoich_diff=min_stoich_diff,
        )
        write_dataframe_to_zarr_group(root, "cells", coh_df)
        if should_persist_sidecars(root):
            out_dir = _resolve_output_dir(sp, output, root=root)
            saved = save_dataframe_safely(coh_df, out_dir / f"{_clean_stem(sp)}_cells.parquet")
            root.attrs["cells_table"] = str(saved)
            updated_paths.append(str(saved))

    return {"cells_tables": updated_paths}


def run_crop_cells_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    include_analytic_phase: bool = False,
    carrier_channel: int = 0,
    min_mask_size: int = 16,
    padding_fraction: float = 0.1,
    min_padding_px: int = 4,
) -> Dict[str, Any]:
    """Crop per-cell sub-stores into `cells/cell_<id>` (optionally computing Hilbert analytic phase)."""
    cropped_stores: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        if "masks" not in root:
            logger.warning(f"Skipping crop_cells on {sp}: no 'masks' array present.")
            continue
        ts, _ = _get_active_timeseries(root)
        masks_np = _read_zarr_np(root["masks"])
        ts4 = ts.max(dim=1).values if ts.dim() == 5 else ts
        lbl2d = masks_np[0] if masks_np.ndim >= 3 else masks_np
        _, C, H, W = ts4.shape

        crop_features: Dict[str, Any] = {}
        if "raw_timeseries" in root:
            raw_np = _read_zarr_np(root["raw_timeseries"])
            crop_features["raw_timeseries"] = raw_np.max(axis=1) if raw_np.ndim == 5 else raw_np
        if "processed" in root:
            crop_features["processed"] = ts4.detach().cpu().numpy()

        if include_analytic_phase:
            car_ch = min(max(0, int(carrier_channel)), C - 1)
            bs = None if (H * W <= 32768) else "auto"
            ht = hilbert_transform(ts4[:, car_ch : car_ch + 1], normalize_histogram=True, batch_size=bs, return_type="amp_phase")
            crop_features["phase"] = ht["phase"].detach().cpu().numpy().astype(np.float32)

        for opt_k in ("freq_mhz", "z_score", "amp_phys"):
            if opt_k in root:
                arr_opt = _read_zarr_np(root[opt_k])
                if arr_opt.shape[-2:] == (H, W) and arr_opt.ndim == 2:
                    crop_features[opt_k] = arr_opt

        if "cells" in root:
            del root["cells"]
        cells_grp = root.create_group("cells")
        crop_zarr_from_masks(
            features=crop_features,
            label_image=lbl2d,
            output_path=cells_grp,
            padding_fraction=float(padding_fraction),
            min_padding_px=int(min_padding_px),
            min_mask_size=int(min_mask_size),
        )
        cropped_stores.append(str(sp))

    return {"stores": cropped_stores}


def run_viz3d_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    modes: Union[str, Sequence[str]] = ("showcase",),
    mode: Optional[str] = None,
    azimuth_deg: float = -24.0,
    elevation_deg: float = 22.0,
    cutaway_deg: float = 90.0,
    z_min: float = 3.5,
    max_grid_size: int = 160,
    title: Optional[str] = None,
    carrier_channel: Optional[int] = None,
    responder_channel: Optional[int] = None,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    wave_cmap: str = "coolwarm_heated",
    start_frame: int = -1,
    frame_stride: int = -1,
) -> Dict[str, Any]:
    """Render offscreen 3D raycasts, cutaways, smoked-glass shells, wave strips, slices, or 2x2 showcase cards."""
    req_modes = [mode] if mode is not None else ([modes] if isinstance(modes, str) else list(modes))
    rendered: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        if "freq_mhz" not in root or "z_score" not in root:
            logger.warning(f"Skipping viz3d on {sp}: requires 'freq_mhz' and 'z_score' arrays.")
            continue
        meta = _read_acq_meta(root, sp)
        vx = meta.voxel_um or {}
        voxel_zyx = (float(vx.get("z") or 2.5), float(vx.get("y") or 0.8), float(vx.get("x") or 0.8))

        car_ch = int(carrier_channel if carrier_channel is not None else root.attrs.get("carrier_channel", 0))
        freq = _read_zarr_np(root["freq_mhz"])
        z_sc = _read_zarr_np(root["z_score"])
        if freq.ndim == 4:
            freq = freq[min(max(0, car_ch), freq.shape[0] - 1)]
        if z_sc.ndim == 4:
            z_sc = z_sc[min(max(0, car_ch), z_sc.shape[0] - 1)]
        if freq.ndim == 2:
            freq = freq[np.newaxis, :, :]
            z_sc = z_sc[np.newaxis, :, :]
        struct = _read_zarr_np(root["structural"]) if "structural" in root else None
        if struct is not None and struct.ndim == 4:
            struct = struct[0]
        if struct is not None and struct.ndim == 2:
            struct = struct[np.newaxis, :, :]
        lbl3d = None
        if "masks_3d" in root:
            lbl3d = _read_zarr_np(root["masks_3d"])
        elif "masks" in root:
            cand = _read_zarr_np(root["masks"])
            if cand.ndim == 3 and cand.shape == freq.shape:
                lbl3d = cand

        resp_vals: Optional[Dict[int, float]] = None
        if "coupled_cwt" in root and "cell_ids" in root["coupled_cwt"] and "peak_score" in root["coupled_cwt"]:
            cids = _read_zarr_np(root["coupled_cwt"]["cell_ids"])
            scs = _read_zarr_np(root["coupled_cwt"]["peak_score"])
            resp_vals = {int(c): float(s) for c, s in zip(cids, scs)}

        if not should_persist_sidecars(root):
            logger.debug("Skipping viz3d disk PNG export because persist_sidecars=False for %s.", sp)
            continue
        out_dir = _resolve_output_dir(sp, output, root=root)
        stem = _clean_stem(sp)
        ts_5d = None
        for m_name in req_modes:
            ml = str(m_name).lower()
            out_png = out_dir / f"{stem}_{ml}.png"
            if ml == "showcase":
                save_volumetric_showcase_card(
                    out_png,
                    freq_zyx=freq,
                    z_score_zyx=z_sc,
                    structural_zyx=struct,
                    domain_labels_zyx=lbl3d,
                    responder_values=resp_vals,
                    voxel_um=voxel_zyx,
                    title=title or f"cellstream 3D Showcase: {stem}",
                    z_min=z_min,
                    max_grid_size=max_grid_size,
                )
            elif ml == "slice":
                rgb = render_optical_slice_fm(
                    freq_zyx=freq,
                    z_score_zyx=z_sc,
                    structural_zyx=struct,
                    domain_labels_zyx=lbl3d,
                    domain_values=resp_vals,
                    z_min=z_min,
                )
                mpimg.imsave(str(out_png), rgb)
            elif ml in ("fm_wave_cutaway", "responder_wave_cutaway"):
                if ts_5d is None and ("processed" in root or "raw_timeseries" in root):
                    ts_5d, _ = _get_active_timeseries(root)
                if ts_5d is None or ts_5d.dim() not in (4, 5):
                    logger.warning(f"Skipping '{ml}' on {sp}: requires 4D/5D timeseries in Zarr.")
                    continue
                n_ch = int(ts_5d.shape[2]) if ts_5d.dim() == 5 else 1
                resp_ch = int(responder_channel if responder_channel is not None else root.attrs.get("responder_channel", 0 if n_ch > 1 else 0))
                f0 = float(min_freq_mhz if min_freq_mhz is not None else root.attrs.get("min_freq_mhz", 8.0))
                f1 = float(max_freq_mhz if max_freq_mhz is not None else root.attrs.get("max_freq_mhz", 65.0))
                eff_stride = int(frame_stride) if int(frame_stride) > 0 else (1 if ml == "fm_wave_cutaway" else 4)
                mov = render_volumetric_wave_movie(
                    vol=ts_5d,
                    freq_zyx=freq,
                    z_score_zyx=z_sc,
                    structural_zyx=struct,
                    domain_labels_zyx=lbl3d,
                    mode=ml,
                    wave_channel=car_ch if ml == "fm_wave_cutaway" else resp_ch,
                    dt_s=float(meta.dt_s or 1.0),
                    min_freq_mhz=f0,
                    max_freq_mhz=f1,
                    voxel_um=voxel_zyx,
                    start_frame=int(start_frame),
                    num_frames=4,
                    frame_stride=eff_stride,
                    subframe_interp=1,
                    wave_cmap=wave_cmap,
                    azimuth_deg=azimuth_deg,
                    elevation_deg=elevation_deg,
                    cutaway_deg=cutaway_deg,
                    cutaway_azimuth_deg=azimuth_deg,
                    vmin_freq=f0,
                    vmax_freq=f1,
                    z_min=z_min,
                    max_grid_size=min(144, int(max_grid_size)),
                )
                save_volumetric_wave_montage(
                    out_png,
                    fm_wave_movie=mov if ml == "fm_wave_cutaway" else None,
                    responder_wave_movie=mov if ml == "responder_wave_cutaway" else None,
                    title=title or f"cellstream 3D Cutaway Waves ({ml}): {stem}",
                )
            else:
                rgb = render_volumetric_raycast(
                    scalar_zyx=z_sc if ml == "smoked_glass" else freq,
                    weight_zyx=z_sc,
                    structural_zyx=struct,
                    domain_labels_zyx=lbl3d,
                    domain_values=resp_vals if ml == "smoked_glass" else None,
                    voxel_um=voxel_zyx,
                    azimuth_deg=azimuth_deg,
                    elevation_deg=elevation_deg,
                    mode=ml,
                    cutaway_deg=cutaway_deg,
                    cmap="afmhot" if ml == "smoked_glass" else "turbo",
                    weight_thresh=z_min,
                    max_grid_size=max_grid_size,
                )
                mpimg.imsave(str(out_png), rgb)
            rendered.append(str(out_png))

    return {"rendered_pngs": rendered}


def run_export_hyperstack_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    source_key: str = "auto",
    write_ijm: bool = True,
    channel_luts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Export processed, wave-enhanced, or raw volumes from Zarr store(s) as ImageJ/BigTIFF hyperstacks."""
    exported: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        meta = _read_acq_meta(root, sp)
        if str(source_key).lower() == "auto":
            if "wave_enhanced_4ch" in root:
                arr = _read_zarr_np(root["wave_enhanced_4ch"])
            elif "processed" in root:
                arr = _read_zarr_np(root["processed"])
            elif "raw_timeseries" in root:
                arr = _read_zarr_np(root["raw_timeseries"])
            else:
                raise KeyError(f"No timeseries array found to export in {sp}")
        else:
            if source_key not in root:
                raise KeyError(f"Requested source_key '{source_key}' not found in {sp}")
            arr = _read_zarr_np(root[source_key])

        if not should_persist_sidecars(root):
            logger.debug("Skipping export_hyperstack disk TIFF export because persist_sidecars=False for %s.", sp)
            continue
        out_dir = _resolve_output_dir(sp, output, root=root)
        out_tif = out_dir / f"{_clean_stem(sp)}_hyperstack.tif"
        luts = list(channel_luts) if channel_luts is not None else ["Magenta", "Green", "Cyan", "Fire"]
        export_imagej_hyperstack(
            arr,
            out_tif,
            dt_s=float(meta.dt_s or 1.0),
            voxel_um=meta.voxel_um,
            channel_luts=luts,
            write_ijm=write_ijm,
        )
        exported.append(str(out_tif))

    return {"hyperstacks": exported}


def _load_python_callable(callable_spec: str) -> Callable[..., Any]:
    spec = str(callable_spec).strip()
    if not spec:
        raise ValueError("Custom stage requires non-empty `callable` (e.g. 'my_script.py:my_func' or 'pkg.mod:fn').")

    # Handle `script.py:func` or `C:\path\script.py:func` cleanly via `.py:` split or rsplit
    py_match = re.match(r"^(.+?\.py)(?::([A-Za-z_][A-Za-z0-9_]*))?$", spec)
    if py_match:
        py_path = Path(py_match.group(1))
        fn_name = py_match.group(2) or "run"
        if not py_path.exists():
            raise FileNotFoundError(f"Custom stage Python file not found: {py_path}")
        mod_spec = importlib.util.spec_from_file_location(f"_cellstream_custom_{py_path.stem}", str(py_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module spec from {py_path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    elif ":" in spec:
        mod_path, fn_name = spec.rsplit(":", 1)
        mod = importlib.import_module(mod_path)
    else:
        raise ValueError(
            f"Invalid callable specification '{spec}'. Use 'path/to/script.py:func' or 'package.module:func'."
        )

    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Callable '{fn_name}' not found in '{spec}'.")
    return fn


def run_custom_stage(
    callable: str,
    zarr_path: Optional[Union[str, Path]] = None,
    images_directory: Optional[Union[str, Path]] = None,
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    table_name: Optional[str] = None,
    dataframe_output_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> Any:
    """Execute a user-defined Python function cleanly as a composable pipeline stage."""
    fn = _load_python_callable(callable)
    stores: Optional[List[Path]] = iter_zarr_stores(zarr_path) if zarr_path else None

    ctx: Dict[str, Any] = {
        "zarr_path": str(zarr_path) if zarr_path is not None else None,
        "stores": stores,
        "images_directory": str(images_directory) if images_directory is not None else None,
        "masks_directory": str(masks_directory) if masks_directory is not None else None,
        "output": str(output) if output is not None else None,
    }
    ctx.update(kwargs)

    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        call_kw = {k: v for k, v in ctx.items() if v is not None or k in sig.parameters}
    else:
        call_kw = {k: v for k, v in ctx.items() if k in sig.parameters}

    result = fn(**call_kw)

    if isinstance(result, pd.DataFrame):
        if zarr_path and not should_persist_sidecars(zarr_path):
            root_c = _open_group_rw(zarr_path)
            tkey = str(table_name or "custom_table")
            for ext_s in (".parquet", ".csv", ".tsv"):
                if tkey.endswith(ext_s):
                    tkey = tkey[: -len(ext_s)]
            write_dataframe_to_zarr_group(root_c, tkey, result)
        else:
            if dataframe_output_path:
                out_tbl = Path(dataframe_output_path)
            else:
                out_dir = Path(output) if output else (Path(zarr_path).parent if zarr_path else Path.cwd())
                out_dir.mkdir(parents=True, exist_ok=True)
                tname = table_name or (f"{_clean_stem(Path(zarr_path))}_custom" if zarr_path and _is_zarr_store_dir(Path(zarr_path)) else "custom_table")
                fname = tname if tname.endswith((".parquet", ".csv", ".tsv")) else f"{tname}.parquet"
                out_tbl = out_dir / fname
            save_dataframe_safely(result, out_tbl)

    if isinstance(result, (str, Path)):
        return str(result)
    return result


def run_stft_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    n_fft: int = 256,
    win_length: Optional[int] = None,
    hop_length: int = 4,
    detrend_window: Optional[int] = 15,
    num_filter_banks: int = 1,
    blocks: Union[int, str] = "auto",
    use_gpu: bool = True,
    mean_center: bool = True,
    normalize_histogram: bool = False,
    lock_in: bool = False,
    return_lock_in: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    lock_in_smooth_frames: int = 3,
    lock_in_smooth_px: float = 0.0,
    compensate_channel_delays: bool = True,
) -> Dict[str, Any]:
    """Compute GPU STFT ridges, amplitude maps, and optional carrier lock-in into shared Zarr store(s)."""
    from .metadata import freq_mhz_to_fft_bins
    from .stft.utils import generate_stft_image_cellstreams

    want_li = bool(lock_in or return_lock_in)
    stft_stores: List[str] = []
    last_dt = None
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ts, _ = _get_active_timeseries(root)
        meta = _read_acq_meta(root, sp)

        if ts.dim() == 5:
            ts_4d = ts.max(dim=1).values
        else:
            ts_4d = ts
        T = int(ts_4d.shape[0])
        C = int(ts_4d.shape[1])
        car_ch = min(max(0, int(carrier_channel)), C - 1)
        dt_s = float(meta.dt_s or (1.0 / float(meta.fs_hz) if meta.fs_hz else 1.0))
        fs_hz = 1.0 / max(dt_s, 1e-12)

        lo_bin, hi_bin = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=fs_hz,
            n_frames=int(n_fft),
        )
        max_nyq = int(n_fft) // 2 + 1
        hi_bin_eff = max_nyq if hi_bin is None else min(max_nyq, max(lo_bin + 1, int(hi_bin)))

        base_feats = ["amp", "freq", "phase", "z_score"]
        if want_li:
            base_feats.extend(["lock_in", "lock_in_x", "lock_in_y", "lock_in_phase"])
        ch_outputs = {c: list(base_feats) for c in range(C)}
        res = generate_stft_image_cellstreams(
            ts_4d,
            n_fft=int(n_fft),
            win_length=int(win_length) if win_length is not None else None,
            hop_length=int(hop_length),
            detrend_window=detrend_window,
            freq_unit="mhz",
            min_bin=int(lo_bin),
            max_bin=int(hi_bin_eff),
            num_filter_banks=int(num_filter_banks),
            blocks=blocks,
            use_gpu=bool(use_gpu),
            normalize_histogram=bool(normalize_histogram),
            mean_center=bool(mean_center),
            carrier_channel=car_ch,
            channel_outputs=ch_outputs,
            sampling={"fs": fs_hz, "N": T},
            metadata=meta,
            compensate_channel_delays=bool(compensate_channel_delays),
            phase_mode=str(phase_mode),
            phase_offset_deg=float(phase_offset_deg),
            lock_in_smooth_frames=int(lock_in_smooth_frames),
            lock_in_smooth_px=float(lock_in_smooth_px or 0.0),
        )

        for c in range(C):
            ch_dict = res[c]
            for k, v in ch_dict.items():
                out_k = "freq_mhz" if k == "freq" else k
                _write_zarr_array(root, f"stft/ch{c}/{out_k}", v)
        car_dict = res[car_ch]
        _write_zarr_array(root, "stft/amp", car_dict["amp"])
        _write_zarr_array(root, "stft/freq_mhz", car_dict["freq"])
        _write_zarr_array(root, "stft/phase", car_dict["phase"])
        _write_zarr_array(root, "stft/z_score", car_dict["z_score"])

        eff_dt = float(res.get("_attrs", {}).get("effective_dt_s", dt_s * max(1, int(hop_length))))
        last_dt = eff_dt
        root.attrs["stft_dt_s"] = eff_dt
        root.attrs["stft_hop_length"] = int(hop_length)
        root.attrs["stft_n_fft"] = int(n_fft)
        root.attrs["stft_detrend_window"] = int(detrend_window) if detrend_window is not None else 0
        root.attrs["stft_min_freq_mhz"] = float(min_freq_mhz)
        root.attrs["stft_max_freq_mhz"] = float(max_freq_mhz)
        root.attrs["stft_carrier_channel"] = int(car_ch)
        stft_stores.append(str(sp))

    return {"stft_stores": stft_stores, "stft_dt_s": last_dt}


def run_dual_phase_unmix_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    source: str = "auto",
    readout_channel: int = 1,
    seat_1_angle_deg: float = 0.0,
    seat_2_source: str = "fixed",
    seat_2_angle_deg: float = -34.0,
    seat_2_channel: int = 2,
    seat_2_offset_deg: float = 0.0,
    min_sep_deg: float = 10.0,
    save_pixel_maps: bool = True,
    save_cell_traces: bool = True,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """
    Apply closed-form 2x2 oblique phase-division unmixing (`cellstream.unmix_dual_phase`)
    to pixel lock-in maps and single-cell tables inside Zarr store(s).
    """
    from .io import read_dataframe_from_zarr_group, write_dataframe_to_zarr_group
    from .spectral import unmix_dual_phase

    src_pref = str(source or "auto").strip().lower()
    s2_mode = str(seat_2_source or "fixed").strip().lower()
    use_live_s2 = s2_mode in ("carrier_channel", "live", "live 2nd carrier channel", "live_channel")
    out_tables: List[str] = []

    def _squeeze_3d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 4 and a.shape[0] == 1:
            return a[0]
        return a

    def _find_ch_prefix(df: pd.DataFrame, ch_idx: int, ch_names: Sequence[str], suffix: str) -> Optional[str]:
        cands = []
        if 0 <= ch_idx < len(ch_names):
            cands.append(f"{ch_names[ch_idx]}_{suffix}")
        cands.extend(
            [
                f"ch{ch_idx}_{suffix}",
                f"channel_{ch_idx}_{suffix}",
                f"Channel {ch_idx}_{suffix}",
            ]
        )
        for c in cands:
            if c in df.columns:
                return c
        # Fallback: scan ordered columns ending with _{suffix}
        matches = [c for c in df.columns if c.endswith(f"_{suffix}")]
        if 0 <= ch_idx < len(matches):
            return matches[ch_idx]
        return None

    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        meta = _read_acq_meta(root, sp)
        out_dir = _resolve_output_dir(sp, output)
        stem = _clean_stem(sp)
        ch_names = list(meta.channel_names or [])

        # 1. Pixel-level 2x2 unmixing from FFT (or CWT / STFT) lock_in_x / lock_in_y maps
        lx_px = ly_px = ph_px = None
        used_src = None
        if src_pref in ("auto", "fft") and "fft" in root:
            for fk in ("processed", "raw_timeseries"):
                if fk in root["fft"]:
                    fg = root["fft"][fk]
                    if "lock_in_x" in fg and "lock_in_y" in fg:
                        # Prefer spatially smoothed (X, Y) for pixel-level unmixed maps when available
                        kx = "lock_in_x_smooth" if "lock_in_x_smooth" in fg else "lock_in_x"
                        ky = "lock_in_y_smooth" if "lock_in_y_smooth" in fg else "lock_in_y"
                        lx_px = _squeeze_3d(_read_zarr_np(fg[kx]))
                        ly_px = _squeeze_3d(_read_zarr_np(fg[ky]))
                        if "lock_in_phase" in fg:
                            ph_px = _squeeze_3d(_read_zarr_np(fg["lock_in_phase"]))
                        used_src = "fft"
                        break
        if lx_px is None and src_pref in ("auto", "cwt") and "cwt" in root:
            for fk in ("processed", "raw_timeseries"):
                if fk in root["cwt"]:
                    cg = root["cwt"][fk]
                    rk = f"ch_{int(readout_channel)}"
                    if rk in cg and "lock_in_x" in cg[rk] and "lock_in_y" in cg[rk]:
                        lx_px = np.asarray(_read_zarr_np(cg[rk]["lock_in_x"]), dtype=np.float32)
                        ly_px = np.asarray(_read_zarr_np(cg[rk]["lock_in_y"]), dtype=np.float32)
                        s2k = f"ch_{int(seat_2_channel)}"
                        if s2k in cg and "lock_in_phase" in cg[s2k]:
                            ph_px = np.asarray(_read_zarr_np(cg[s2k]["lock_in_phase"]), dtype=np.float32)
                        used_src = "cwt"
                        break
        if lx_px is None and src_pref in ("auto", "stft") and "stft" in root:
            rk = f"ch{int(readout_channel)}"
            if rk in root["stft"] and "lock_in_x" in root["stft"][rk] and "lock_in_y" in root["stft"][rk]:
                lx_px = np.asarray(_read_zarr_np(root["stft"][rk]["lock_in_x"]), dtype=np.float32)
                ly_px = np.asarray(_read_zarr_np(root["stft"][rk]["lock_in_y"]), dtype=np.float32)
                s2k = f"ch{int(seat_2_channel)}"
                if s2k in root["stft"] and "lock_in_phase" in root["stft"][s2k]:
                    ph_px = np.asarray(_read_zarr_np(root["stft"][s2k]["lock_in_phase"]), dtype=np.float32)
                used_src = "stft"

        if save_pixel_maps and lx_px is not None and ly_px is not None:
            if used_src == "fft" and lx_px.ndim == 3:
                rc = min(max(0, int(readout_channel)), lx_px.shape[0] - 1)
                lx_r, ly_r = lx_px[rc], ly_px[rc]
                if use_live_s2 and int(seat_2_channel) < lx_px.shape[0]:
                    s2c = int(seat_2_channel)
                    if ph_px is not None and ph_px.shape[0] > s2c:
                        t2_px = np.rad2deg(ph_px[s2c]) + float(seat_2_offset_deg)
                    else:
                        t2_px = np.rad2deg(np.arctan2(ly_px[s2c], lx_px[s2c])) + float(seat_2_offset_deg)
                else:
                    t2_px = float(seat_2_angle_deg)
            else:
                lx_r, ly_r = lx_px, ly_px
                t2_px = (np.rad2deg(ph_px) + float(seat_2_offset_deg)) if (use_live_s2 and ph_px is not None) else float(seat_2_angle_deg)

            um_px = unmix_dual_phase(
                lx_r,
                ly_r,
                theta_1_deg=float(seat_1_angle_deg),
                theta_2_deg=t2_px,
                min_sep_deg=float(min_sep_deg),
            )
            _write_zarr_array(root, "dual_phase/seat_1", um_px["seat_1"])
            _write_zarr_array(root, "dual_phase/seat_2", um_px["seat_2"])
            _write_zarr_array(root, "dual_phase/vif", um_px["vif"])
            root["dual_phase"].attrs.update(
                {
                    "source": str(used_src or src_pref),
                    "readout_channel": int(readout_channel),
                    "seat_1_angle_deg": float(seat_1_angle_deg),
                    "seat_2_source": "carrier_channel" if use_live_s2 else "fixed",
                    "seat_2_angle_deg": float(seat_2_angle_deg),
                    "seat_2_channel": int(seat_2_channel),
                    "seat_2_offset_deg": float(seat_2_offset_deg),
                }
            )

        # 2. Enrich single-cell table(s) inside `/tables/*` + companion Parquet with exact cell-level 2x2 unmixing.
        # If `fft` ran before `masks` existed and `fft_cells` was not extracted yet, build it on the fly.
        if "fft" in root and "masks" in root and ("tables" not in root or "fft_cells" not in root["tables"]):
            try:
                from .fft.process import extract_fft_cell_table_from_store
                from .utils import get_compute_device

                extract_fft_cell_table_from_store(
                    root,
                    sp,
                    output=output,
                    acq_meta=meta.to_dict(),
                    device=str(get_compute_device(use_gpu=bool(use_gpu))),
                    save_cell_traces=bool(save_cell_traces),
                )
            except Exception as exc:
                logger.warning(f"Could not build fft_cells table before dual_phase_unmix for {sp}: {exc}")

        table_candidates = []
        if "tables" in root:
            for tk in ("fft_cells", "cwt_cells", "cells"):
                if tk in root["tables"]:
                    df_t = read_dataframe_from_zarr_group(root["tables"][tk])
                    if df_t is not None and len(df_t) > 0:
                        table_candidates.append((tk, df_t))
        if not table_candidates:
            for attr_k, tk in (("fft_cells_table", "fft_cells"), ("cwt_cells_table", "cwt_cells"), ("cells_table", "cells")):
                p_attr = root.attrs.get(attr_k)
                if p_attr and Path(str(p_attr)).exists():
                    df_t = load_dataframe_safely(str(p_attr))
                    if df_t is not None and len(df_t) > 0:
                        table_candidates.append((tk, df_t))

        for tk, df_t in table_candidates:
            rc = int(readout_channel)
            lx_col = _find_ch_prefix(df_t, rc, ch_names, "lock_in_x_mean") or _find_ch_prefix(df_t, rc, ch_names, "lock_in_x")
            ly_col = _find_ch_prefix(df_t, rc, ch_names, "lock_in_y_mean") or _find_ch_prefix(df_t, rc, ch_names, "lock_in_y")
            if lx_col is None or ly_col is None:
                continue

            lx_vec = df_t[lx_col].to_numpy(dtype=np.float32)
            ly_vec = df_t[ly_col].to_numpy(dtype=np.float32)

            t2_vec: Union[float, np.ndarray] = float(seat_2_angle_deg)
            if use_live_s2:
                s2c = int(seat_2_channel)
                ph_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_phase_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_phase")
                lx2_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_x_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_x")
                ly2_col = _find_ch_prefix(df_t, s2c, ch_names, "lock_in_y_mean") or _find_ch_prefix(df_t, s2c, ch_names, "lock_in_y")
                if ph_col is not None:
                    t2_vec = np.rad2deg(df_t[ph_col].to_numpy(dtype=np.float32)) + float(seat_2_offset_deg)
                elif lx2_col is not None and ly2_col is not None:
                    t2_vec = np.rad2deg(
                        np.arctan2(
                            df_t[ly2_col].to_numpy(dtype=np.float32),
                            df_t[lx2_col].to_numpy(dtype=np.float32),
                        )
                    ) + float(seat_2_offset_deg)

            um_c = unmix_dual_phase(
                lx_vec,
                ly_vec,
                theta_1_deg=float(seat_1_angle_deg),
                theta_2_deg=t2_vec,
                min_sep_deg=float(min_sep_deg),
            )
            df_out = df_t.copy()
            df_out["seat_1_amp"] = np.asarray(um_c["seat_1"], dtype=np.float32)
            df_out["seat_2_amp"] = np.asarray(um_c["seat_2"], dtype=np.float32)
            lvl_col = _find_ch_prefix(df_out, rc, ch_names, "levels_mean") or _find_ch_prefix(df_out, rc, ch_names, "mean_adu")
            if lvl_col is not None:
                denom_lvl = np.maximum(np.abs(df_out[lvl_col].to_numpy(dtype=np.float32)), 1e-6)
                df_out["seat_1_dff_pct"] = (100.0 * df_out["seat_1_amp"].to_numpy(dtype=np.float32) / denom_lvl).astype(np.float32)
                df_out["seat_2_dff_pct"] = (100.0 * df_out["seat_2_amp"].to_numpy(dtype=np.float32) / denom_lvl).astype(np.float32)
            t2_arr = np.broadcast_to(np.asarray(um_c["theta_2_deg"], dtype=np.float32), (len(df_out),))
            vif_arr = np.broadcast_to(np.asarray(um_c["vif"], dtype=np.float32), (len(df_out),))
            df_out["seat_2_theta_deg"] = t2_arr.astype(np.float32, copy=False)
            df_out["vif"] = vif_arr.astype(np.float32, copy=False)

            write_dataframe_to_zarr_group(root, tk, df_out)
            if should_persist_sidecars(root):
                tbl_p = out_dir / f"{stem}_{tk}.parquet"
                saved_p = save_dataframe_safely(df_out, tbl_p)
                root.attrs[f"{tk}_table"] = str(saved_p)
                out_tables.append(str(saved_p))

    return {"unmixed_tables": out_tables}
