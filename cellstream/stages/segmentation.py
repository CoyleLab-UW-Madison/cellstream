"""
cellstream.stages.segmentation

Compartment partitioning, 2D/3D iso-frequency domain segmentation, 4D tracking,
Crofton geometry / spatial coherence, and per-cell Zarr cropping stages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch

from ..compartments import (
    compute_spatial_coherence_and_geometry,
    partition_dmd_zones,
    partition_nuclear_cytoplasmic_masks,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
    segment_oscillatory_foreground,
    track_isofreq_domains_4d,
)
from ..configs import FMSegmentConfig
from ..hilbert import hilbert_transform
from ..io import (
    load_dataframe_safely,
    read_dataframe_from_zarr_group,
    save_dataframe_safely,
    should_persist_sidecars,
    write_dataframe_to_zarr_group,
)
from ..metadata import rasterize_dmd_rois
from ..spatial.crop import crop_zarr_from_masks
from .registry import (
    _build_and_save_domain_table,
    _clean_stem,
    _get_active_timeseries,
    _open_group_rw,
    _read_acq_meta,
    _read_zarr_np,
    _resolve_output_dir,
    _resolve_table_path,
    _write_zarr_array,
    iter_zarr_stores,
    register_stage,
)

logger = logging.getLogger(__name__)


@register_stage(
    "compartments",
    category="Geometry & Compartments",
    modes=("zarr",),
    reads=["masks", "whole_cell_masks", "attrs.acquisition.dmd_rois"],
    writes=["nuclear_masks", "cyto_masks", "dmd_in_roi", "dmd_out_roi", "dmd_dark_control"],
    key_params=["compartment_mode", "guard_dilation_px", "annulus_width_px", "dmd_guard_dilation_px"],
    description="Split nuclear/cytoplasmic masks and/or partition DMD optical stimulation vs. dark-control zones.",
)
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
    from ..compartments import build_erosion_cascade, build_nuclear_compartments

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


@register_stage(
    "segment_domains",
    category="Geometry & Compartments",
    modes=("zarr",),
    reads=["freq_mhz", "z_score", "processed or raw_timeseries"],
    writes=["masks", "masks_3d (for 3D)", "<stem>_cells.parquet"],
    key_params=["segment_method", "z_thresh", "freq_cliff_mhz", "min_area_px", "min_voxels"],
    description="Segment 2D or anisotropic 3D iso-frequency oscillatory domains (or oscillatory foreground fallback).",
    config_cls=FMSegmentConfig,
)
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
        voc_f_arr = voc_z_arr = None
        if not has_voc and "vocoder" in root and "freq_mhz" in root["vocoder"] and "z_score" in root["vocoder"]:
            fa = _read_zarr_np(root["vocoder"]["freq_mhz"])
            za = _read_zarr_np(root["vocoder"]["z_score"])
            c_pick = min(car_ch, fa.shape[0] - 1) if fa.ndim >= 3 else 0
            voc_f_arr = fa[c_pick] if fa.ndim >= 3 else fa
            voc_z_arr = za[c_pick] if za.ndim >= 3 else za
        fft_f_arr = fft_z_arr = None
        if not has_voc and voc_f_arr is None and "fft" in root:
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
        if meth in ("auto", "isofreq") and (has_voc or voc_f_arr is not None or fft_f_arr is not None):
            f_arr = _read_zarr_np(root["freq_mhz"]) if has_voc else (voc_f_arr if voc_f_arr is not None else fft_f_arr)
            z_arr = _read_zarr_np(root["z_score"]) if has_voc else (voc_z_arr if voc_z_arr is not None else fft_z_arr)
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
            from ..compartments import segment_fm_barcodes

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

        # Emit one unified canonical `/tables/cells` table (avoiding duplicate `cells` + `fft_cells`).
        # When `fft` maps exist in the store, prefer full-field FFT/lock-in extraction; otherwise build
        # the canonical domain table directly from persisted Vocoder maps and masks.
        built_fft_tbl = False
        if "fft" in root:
            try:
                from ..fft.process import extract_fft_cell_table_from_store
                from ..utils import get_compute_device

                df_ext = extract_fft_cell_table_from_store(
                    root,
                    sp,
                    output=output,
                    acq_meta=meta.to_dict(),
                    carrier_index=car_ch,
                    image_tensor=ts,
                    device=str(get_compute_device(use_gpu=bool(use_gpu))),
                    save_cell_traces=bool(save_cell_traces),
                )
                built_fft_tbl = df_ext is not None
            except Exception as exc:
                logger.warning(f"Could not extract deferred canonical cells table after segment_domains for {sp}: {exc}")
        if not built_fft_tbl:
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
        tables.append(str(root.attrs.get("cells_table") or root.attrs.get("fft_cells_table", "")))

    return {"cells_tables": tables}


@register_stage(
    "track_4d",
    category="Post-Analysis & Tracking",
    modes=("zarr",),
    reads=["window_masks_3d", "window_freqs_3d", "window_times_s"],
    writes=["tracked_masks_4d", "<stem>_tracks_4d.parquet"],
    key_params=["max_disp_um", "max_df_mhz", "max_gap_windows", "window_s", "step_s"],
    description="Track 3D iso-frequency oscillatory domains across temporal windows in 4D (z, y, x, f*) space.",
)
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
            from .spectral import run_windowed_vocoder_stage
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


@register_stage(
    "coherence",
    category="Post-Analysis & Tracking",
    modes=("zarr",),
    reads=["<stem>_cells.parquet", "masks"],
    writes=["updated <stem>_cells.parquet"],
    key_params=["coherence_radius_um", "freq_col", "stoich_col", "min_stoich_diff"],
    description="Attach Crofton morphology and neighborhood spectral synchronization coherence metrics.",
)
def run_coherence_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    coherence_radius_um: float = 45.0,
    freq_col: str = "carrier_freq_mhz",
    stoich_col: str = "log2_ED",
    min_stoich_diff: float = 0.38,
) -> Dict[str, Any]:
    """Attach Crofton geometry and neighborhood spectral synchronization metrics to store cell tables."""
    from ..io import read_cell_table

    out_hint = Path(output) if output else None
    updated_paths: List[str] = []
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        df = read_cell_table(root, fallback_dir=out_hint or sp.parent, stem=_clean_stem(sp))
        if df is None:
            tbl_p = _resolve_table_path(sp, root, "cells_table", f"{_clean_stem(sp)}_cells.parquet", out_hint)
            if tbl_p is not None:
                df = load_dataframe_safely(tbl_p)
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


@register_stage(
    "crop_cells",
    category="Export & Visualization",
    modes=("zarr",),
    reads=["raw_timeseries", "processed", "masks"],
    writes=["cells/cell_<id>/* (optionally phase via Hilbert transform)"],
    key_params=["include_analytic_phase", "carrier_channel", "min_mask_size", "padding_fraction"],
    description="Crop per-cell Zarr sub-stores (optionally computing Hilbert analytic phase for downstream FTLE/phase).",
)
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

