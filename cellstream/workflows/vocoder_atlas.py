"""
cellstream.workflows.vocoder_atlas

Multi-cellular Phase Vocoder, iso-frequency domain segmentation, and 2D
stoichiometry-to-frequency manifold workflow:
- Sub-bin Phase Vocoder with harmonic lock and optional 3D Z-stack spectral projection
- Iso-frequency node-bridged oscillatory domain segmentation
- 2D `(D, E) -> Frequency` reference manifold fitting and additive `dF` decomposition
- Crofton boundary geometry and aclonal spatial coherence (`C_nc`, `r_1/2`)
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..compartments import (
    segment_isofreq_objects,
    segment_oscillatory_foreground,
)
from ..io import (
    CANONICAL_SCHEMA_VERSION,
    circular_mean_rad,
    discover_image_and_mask_pairs,
    load_image,
    load_masks_optional,
    sanitize_channel_names,
    save_dataframe_safely,
)
from ..manifolds import apply_manifold_demodulation, fit_reference_manifold
from ..metadata import AcquisitionMetadata
from ..registration import register_wave_safe
from ..spectral import generate_vocoder_features

logger = logging.getLogger(__name__)


def run_vocoder_atlas_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    e_channel: Optional[int] = 1,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    register: bool = True,
    z_thresh: float = 5.0,
    e_z_thresh: float = 4.0,
    segment_isofreq: bool = True,
    freq_cliff_mhz: float = 2.25,
    min_area_px: int = 16,
    reference_pattern: Optional[str] = None,
    manifold_bins: int = 20,
    coherence_radius_um: float = 45.0,
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
    save_pixel_table: bool = False,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
    compact: bool = False,
    include_diagnostics: Optional[bool] = None,
    d_channel: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run multi-FOV Phase Vocoder feature extraction, iso-frequency cell segmentation,
    2D stoichiometry-to-frequency manifold calibration, and aclonal spatial coherence.
    """
    if d_channel is not None:
        warnings.warn(
            "Parameter 'd_channel' in run_vocoder_atlas_workflow is deprecated; use 'carrier_channel' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        carrier_channel = int(d_channel)
    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    out_dir = Path(output) if output else (Path(images_directory).parent / "vocoder_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    fov_dfs: List[pd.DataFrame] = []
    pix_rows: List[pd.DataFrame] = []

    is_spectral_3d = str(z_policy).lower() == "spectral_3d"
    for img_fp, mask_fp in pairs:
        load_policy = "keep" if is_spectral_3d else z_policy
        img_t, meta_raw = load_image(
            str(img_fp),
            downsample_by=downsample_by,
            z_policy=load_policy,
            return_metadata=True,
        )
        meta = meta_raw if isinstance(meta_raw, AcquisitionMetadata) else AcquisitionMetadata.from_dict(meta_raw)
        dt_s = float(meta.dt_s or 1.0)
        px_um = float((meta.voxel_um or {}).get("x") or 1.0)

        if img_t.dim() == 5:
            T, Z, C, H, W = img_t.shape
            img_for_seg = img_t.max(dim=1).values
        else:
            T, C, H, W = img_t.shape
            img_for_seg = img_t

        d_ch = min(int(carrier_channel), C - 1)
        has_e = e_channel is not None and 0 <= int(e_channel) < C and int(e_channel) != d_ch
        e_ch = int(e_channel) if has_e else d_ch

        if register and T >= 3 and img_t.dim() == 4:
            img_t = register_wave_safe(img_t, reg_channel=d_ch, dt_s=dt_s)
            img_for_seg = img_t

        voc = generate_vocoder_features(
            img_t,
            dt_s=dt_s,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            channel_delays_s=meta.channel_delays_s,
            carrier_channel=d_ch,
            z_policy=z_policy,
            device=device,
            compact=compact,
            include_diagnostics=include_diagnostics,
        )

        f_d = voc["freq_mhz"][d_ch].numpy()
        z_d = voc["z_score"][d_ch].numpy()
        a_d = voc["amp_phys"][d_ch].numpy()
        dphi_e = voc["dphi_deg"][e_ch].numpy() if has_e else np.zeros_like(f_d)

        raw_mask = load_masks_optional(mask_fp, downsample_by=downsample_by)
        voc_attrs = voc.get("_attrs") or {}
        eff_px_um = float(meta.voxel_um["x"]) if (meta.voxel_um and meta.voxel_um.get("x")) else None
        if raw_mask is not None:
            lbl = raw_mask[0].numpy() if raw_mask.dim() == 3 else raw_mask.numpy()
        elif segment_isofreq:
            lbl = segment_isofreq_objects(
                f_d,
                z_d,
                intensity_proj=img_for_seg[:, d_ch].float().mean(dim=0).numpy(),
                z_thresh=z_thresh,
                freq_cliff_mhz=freq_cliff_mhz,
                min_area_px=min_area_px,
                df_step_mhz=voc_attrs.get("df_mhz"),
                n_band_bins=int(voc_attrs.get("n_band_bins") or 80),
                pixel_um=eff_px_um,
            )
            if not np.any(lbl > 0):
                min_a_fb = 16 if isinstance(min_area_px, str) else int(min_area_px)
                lbl = segment_oscillatory_foreground(img_for_seg, dt_s=dt_s, min_area_px=min_a_fb)
        else:
            min_a_fb = 16 if isinstance(min_area_px, str) else int(min_area_px)
            lbl = segment_oscillatory_foreground(img_for_seg, dt_s=dt_s, min_area_px=min_a_fb)

        mean_int = img_for_seg.float().mean(dim=0).numpy()  # (C, H, W)
        d_int = mean_int[d_ch]
        e_int = mean_int[e_ch] if has_e else a_d
        ch_names = sanitize_channel_names(meta.channel_names, C)

        is_ref = bool(re.search(str(reference_pattern), img_fp.name)) if reference_pattern else True
        fov_rows: List[Dict[str, Any]] = []
        for cid in sorted(int(x) for x in np.unique(lbl) if int(x) > 0):
            m = lbl == cid
            n_px = int(m.sum())
            if n_px == 0:
                continue
            osc_m = m & (z_d >= float(z_thresh)) & np.isfinite(f_d)
            if not np.any(osc_m):
                osc_m = m & np.isfinite(f_d)
            ys, xs = np.where(m)

            d_val = float(np.mean(d_int[m]))
            e_val = float(np.mean(e_int[m])) if has_e else np.nan
            l2_ed = float(math.log2(max(e_val, 1e-6) / max(d_val, 1e-6))) if has_e and d_val > 1e-6 and e_val > 1e-6 else np.nan
            c_freq = float(np.nanmean(f_d[osc_m])) if np.any(osc_m) else np.nan
            c_amp = float(np.nanmean(a_d[osc_m])) if np.any(osc_m) else np.nan
            c_z = float(np.nanmean(z_d[m]))
            row: Dict[str, Any] = {
                "movie_stem": img_fp.stem,
                "source_file": img_fp.name,
                "cell_id": cid,
                "cell_uid": f"{img_fp.stem}__cell_{cid}",
                "is_reference": is_ref,
                "area_px": n_px,
                "n_osc_pixels": int((m & (z_d >= float(z_thresh))).sum()),
                "centroid_y": float(ys.mean()),
                "centroid_x": float(xs.mean()),
                "carrier_channel": int(d_ch),
                "carrier_freq_mhz": c_freq,
                "carrier_z_score": c_z,
                "carrier_amp": c_amp,
            }
            for c_i in range(C):
                ch_nm = ch_names[c_i]
                row[f"{ch_nm}_mean_adu"] = float(np.nanmean(mean_int[c_i][m]))
                row[f"{ch_nm}_freq_mhz"] = float(np.nanmean(voc["freq_mhz"][c_i].numpy()[osc_m])) if np.any(osc_m) else np.nan
                row[f"{ch_nm}_z_score"] = float(np.nanmean(voc["z_score"][c_i].numpy()[m]))
                row[f"{ch_nm}_amp"] = float(np.nanmean(voc["amp_phys"][c_i].numpy()[osc_m])) if np.any(osc_m) else np.nan
                if "dphi_deg" in voc:
                    row[f"{ch_nm}_phase_rad"] = circular_mean_rad(np.deg2rad(voc["dphi_deg"][c_i].numpy()[osc_m])) if np.any(osc_m) else np.nan
            row.update(
                {
                    "D_mean": d_val,
                    "E_mean": e_val,
                    "log2_ED": l2_ed,
                    "harmonic_lock_frac": float(np.mean(voc["harmonic_lock"][e_ch].numpy()[m])) if has_e else 1.0,
                }
            )
            fov_rows.append(row)

        fov_df = pd.DataFrame(fov_rows)
        if not fov_df.empty:
            from .stemcell_manifold import compute_spatial_coherence_and_geometry

            fov_df = compute_spatial_coherence_and_geometry(
                fov_df,
                masks=lbl,
                pixel_um=px_um,
                radius_um=coherence_radius_um,
                freq_col="carrier_freq_mhz",
                stoich_col="log2_ED" if has_e else None,
            )
            fov_dfs.append(fov_df)

        if save_pixel_table:
            osc_all = (z_d >= float(z_thresh)) & np.isfinite(f_d)
            if has_e:
                osc_all &= voc["z_score"][e_ch].numpy() >= float(e_z_thresh)
            pys, pxs = np.where(osc_all)
            if len(pys) > 0:
                pix_rows.append(
                    pd.DataFrame(
                        {
                            "filename": img_fp.name,
                            "y": pys,
                            "x": pxs,
                            "D": d_int[pys, pxs],
                            "E": e_int[pys, pxs],
                            "freq_mhz": f_d[pys, pxs],
                            "z_score": z_d[pys, pxs],
                            "amp_phys": a_d[pys, pxs],
                        }
                    )
                )

    if not fov_dfs:
        empty = pd.DataFrame()
        p_out = save_dataframe_safely(empty, dataframe_output_path or (out_dir / "vocoder_cells.parquet"))
        return {"cells_df": empty, "cells_path": str(p_out), "manifold": {}}

    cells_df = pd.concat(fov_dfs, ignore_index=True)

    # Fit 2D reference manifold (D_mean, E_mean) -> carrier_freq_mhz (or D_mean, carrier_amp for 1ch)
    use_de = "E_mean" in cells_df.columns and cells_df["E_mean"].notna().sum() >= 4
    ref_sub = cells_df[cells_df["is_reference"]]
    if len(ref_sub) < 4:
        ref_sub = cells_df

    y_man_col = "E_mean" if use_de else "carrier_amp"
    manifold: Dict[str, Any] = {}
    if ref_sub["carrier_freq_mhz"].notna().sum() >= 1:
        manifold = fit_reference_manifold(
            ref_sub,
            x_col="D_mean",
            y_col=y_man_col,
            target_col="carrier_freq_mhz",
            bins=manifold_bins,
            min_count=1,
        )
        cells_df = apply_manifold_demodulation(cells_df, manifold, out_prefix="dF")
    cells_df.attrs["schema_version"] = CANONICAL_SCHEMA_VERSION

    out_path = save_dataframe_safely(cells_df, dataframe_output_path or (out_dir / "vocoder_cells.parquet"))
    man_path = out_dir / "vocoder_manifold.npz"
    if manifold:
        np.savez_compressed(
            str(man_path),
            grid=manifold["grid"],
            x_bounds=np.asarray(manifold["x_bounds"]),
            y_bounds=np.asarray(manifold["y_bounds"]),
            f_eq=np.asarray(manifold["f_eq"]),
        )

    pix_path = None
    if save_pixel_table and pix_rows:
        pix_df = pd.concat(pix_rows, ignore_index=True)
        pix_path = str(save_dataframe_safely(pix_df, out_dir / "vocoder_pixels.parquet"))

    return {
        "cells_df": cells_df,
        "cells_path": str(out_path),
        "manifold": manifold,
        "manifold_path": str(man_path) if manifold else None,
        "pixels_path": pix_path,
    }
