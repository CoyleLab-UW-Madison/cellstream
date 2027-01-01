"""
cellstream.stages.ingest

Ingest, Fourier inter-channel lag alignment, and wave-safe 2D/3D drift registration stages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..io import (
    discover_image_and_mask_pairs,
    load_image,
    load_masks,
    save_dataframe_safely,
    should_persist_sidecars,
    write_dataframe_to_zarr_group,
    write_unified_zarr,
)
from ..metadata import AcquisitionMetadata
from ..registration import (
    build_shifts_3d_dataframe,
    register_and_transform_image_timeseries,
    register_wave_safe,
    register_wave_safe_3d,
)
from ..spectral import shift_channel_lag_fourier
from ..utils import normalize_histogram
from ..zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy
from .registry import (
    _clean_stem,
    _get_active_timeseries,
    _open_group_rw,
    _read_acq_meta,
    _read_zarr_np,
    _resolve_output_dir,
    _write_acq_meta,
    _write_zarr_array,
    iter_zarr_stores,
    register_stage,
)

logger = logging.getLogger(__name__)


@register_stage(
    "ingest",
    category="Ingest & Restore",
    modes=("folder",),
    reads=["raw files/folders (.nd2, .tif, .zarr, SPIM)", "optional masks / whole_cell_masks"],
    writes=["<stem>.zarr/raw_timeseries", "processed (optional)", "masks", "attrs.acquisition"],
    key_params=["z_policy", "downsample_by", "t_stride", "auto_crop_tissue", "pool_xy", "dark_offset_percentile"],
    description="Load raw 2D/3D/5D acquisitions with metadata, optional crop/pool/normalization, into shared .zarr workspaces.",
    extra_params={"normalize_histogram"},
    optional_masks=True,
)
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


@register_stage(
    "lag_align",
    category="Ingest & Restore",
    modes=("zarr",),
    reads=["processed or raw_timeseries", "attrs.acquisition.channel_delays_s"],
    writes=["processed", "updated attrs.acquisition"],
    key_params=["carrier_channel", "align_to_channel", "channel_delays_s"],
    description="Align sequential inter-channel acquisition delays in Fourier space.",
)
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


@register_stage(
    "register",
    category="Ingest & Restore",
    modes=("zarr",),
    reads=["processed or raw_timeseries", "optional masks"],
    writes=["processed", "registration/shifts_*", "<stem>_shifts_*.parquet"],
    key_params=["reg_channel", "registration_mode", "temporal_block_s", "drift_threshold_px", "drift_threshold_vox"],
    description="Wave-safe 2D (dY,dX) or 3D (dZ,dY,dX) drift registration with nearest-neighbor label mask warping.",
    aliases=("register_3d",),
)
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

