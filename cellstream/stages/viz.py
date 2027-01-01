"""
cellstream.stages.viz

3D volumetric rendering (`viz3d`) and ImageJ/BigTIFF hyperstack export stages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.image as mpimg
import numpy as np

from ..io import export_imagej_hyperstack, should_persist_sidecars
from ..viz3d import (
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
    save_volumetric_showcase_card,
    save_volumetric_wave_montage,
)
from .registry import (
    _clean_stem,
    _get_active_timeseries,
    _open_group_rw,
    _read_acq_meta,
    _read_zarr_np,
    _resolve_output_dir,
    iter_zarr_stores,
    register_stage,
)

logger = logging.getLogger(__name__)


@register_stage(
    "viz3d",
    category="Export & Visualization",
    modes=("zarr",),
    reads=["freq_mhz", "z_score", "structural", "optional masks_3d / coupled_cwt"],
    writes=["<stem>_<mode>.png"],
    key_params=["modes", "azimuth_deg", "elevation_deg", "cutaway_deg", "z_min", "max_grid_size"],
    description="Render offscreen 3D raycast, cutaway wedge, smoked-glass shell, optical slice, or 2x2 showcase PNG cards.",
)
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


@register_stage(
    "export_hyperstack",
    category="Export & Visualization",
    modes=("zarr",),
    reads=["wave_enhanced_4ch or processed or raw_timeseries"],
    writes=["<stem>_hyperstack.tif", "<stem>_hyperstack_open_in_fiji.ijm"],
    key_params=["source_key", "write_ijm", "channel_luts"],
    description="Export 4D/5D volumes as ImageJ/BigTIFF hyperstacks with optional 1-click Fiji launch macro.",
)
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


@register_stage(
    "qc_report",
    category="Export & Visualization",
    modes=("zarr",),
    reads=["batch_summary.csv", "<stem>.zarr", "<stem>_cells.parquet", "<stem>_shifts_2d.parquet"],
    writes=["qc_report.html"],
    key_params=["title", "max_drift_px_warn", "max_drift_um_warn", "min_snr_z_warn", "z_thresh_thumb"],
    description="Generate a self-contained batch HTML QC report (`qc_report.html`) with FM thumbnails and warning badges.",
    dataset_zarr=True,
)
def run_qc_report_stage(
    zarr_path: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    max_drift_px_warn: float = 8.0,
    max_drift_um_warn: float = 5.0,
    min_snr_z_warn: float = 3.5,
    z_thresh_thumb: float = 3.5,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    thumb_px: int = 220,
) -> Dict[str, Any]:
    """Generate a self-contained `qc_report.html` summarizing all FOVs in the batch output folder."""
    from ..qc_report import generate_qc_report

    if not should_persist_sidecars(zarr_path):
        logger.debug("Skipping qc_report disk HTML export because persist_sidecars=False for %s.", zarr_path)
        return {"qc_report": None}

    zp = Path(zarr_path)
    target_dir = Path(output) if output else (zp.parent if zp.suffix.lower() == ".zarr" else zp)
    report_p = generate_qc_report(
        target_dir,
        output_path=output_path,
        title=title,
        max_drift_px_warn=float(max_drift_px_warn),
        max_drift_um_warn=float(max_drift_um_warn),
        min_snr_z_warn=float(min_snr_z_warn),
        z_thresh_thumb=float(z_thresh_thumb),
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        thumb_px=int(thumb_px),
    )
    return {"qc_report": str(report_p)}


