"""
cellstream.workflows.volumetric_3d

5D `(T, Z, C, Y, X)` volumetric light-sheet and confocal restoration pipeline:
wave-safe 3D rigid registration `(dZ, dY, dX)`, lag-compensated wave extraction,
anisotropic 3D iso-frequency domain segmentation, 4D `(z, y, x, f*)` tracking,
empirical-null coupled burst calling, and offscreen 3D visualization.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..compartments import segment_isofreq_objects_3d, track_isofreq_domains_4d
from ..io import (
    export_imagej_hyperstack,
    open_stream,
    save_dataframe_safely,
    write_to_zarr,
    write_unified_zarr,
)
from ..registration import (
    apply_shifts_to_volume_3d,
    build_shifts_3d_dataframe,
    compute_wave_safe_shifts_3d,
    warp_label_masks_3d,
)
from ..spectral import (
    compute_wave_enhanced_channels_3d,
    generate_vocoder_features,
    verify_coupled_bursts_with_null,
)
from ..viz3d import save_volumetric_showcase_card
from ..zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy
from ._common import (
    discover_image_and_mask_pairs,
    extract_cell_traces_from_volume,
    load_masks_optional,
)

logger = logging.getLogger(__name__)


def _clean_stem(fp: Path) -> str:
    if fp.name.lower().endswith(".ome.tif"):
        return fp.name[:-8]
    if fp.name.lower().endswith(".ome.tiff"):
        return fp.name[:-9]
    return fp.stem


def _crop_and_pool_ext_mask_3d(
    raw_mask: torch.Tensor,
    crop_box_yx: Optional[Tuple[int, int, int, int]],
    pool_factor: int,
) -> torch.Tensor:
    m = raw_mask
    if crop_box_yx is not None:
        y0, y1, x0, x1 = [int(v) for v in crop_box_yx]
        m = m[..., y0:y1, x0:x1]
    pf = max(1, int(pool_factor))
    if pf > 1:
        m = m[..., ::pf, ::pf]
    return m.to(dtype=torch.int64)


def run_volumetric_3d_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    responder_channel: Optional[int] = 1,
    min_freq_mhz: float = 12.0,
    max_freq_mhz: float = 48.0,
    dark_offset_au: Optional[float] = None,
    auto_crop_tissue: bool = True,
    crop_margin_px: int = 16,
    pool_xy: Optional[int] = None,
    t_stride: int = 1,
    register: bool = True,
    temporal_block_s: Optional[float] = 30.0,
    reg_upsample_factor: int = 6,
    align_channel_lag: bool = True,
    export_imagej_hyperstack_tif: bool = False,
    write_ijm: bool = True,
    save_registered_zarr: bool = True,
    save_spectral_zarr: bool = True,
    segment_isofreq: bool = True,
    z_thresh: float = 4.5,
    freq_cliff_mhz: float = 2.25,
    node_bridge_um: float = 1.8,
    min_voxels: int = 20,
    max_domain_radius_um: Optional[float] = 16.0,
    track_domains_4d: bool = True,
    window_s: Optional[float] = None,
    step_s: Optional[float] = None,
    quantify_coupling: bool = True,
    fdr_alpha: float = 0.05,
    min_burst_cycles: float = 4.0,
    render_showcase: bool = True,
    max_grid_size: int = 160,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Execute the end-to-end 3D volumetric processing, restoration, spectral barcode,
    optional 4D tracking & null-verified coupling, and raycast showcase pipeline.
    """
    # Allow TOML alias `export_imagej_hyperstack = true`
    if "export_imagej_hyperstack" in kwargs:
        export_imagej_hyperstack_tif = bool(kwargs["export_imagej_hyperstack"])

    pairs = discover_image_and_mask_pairs(images_directory, masks_directory=masks_directory)
    out_dir = Path(output) if output else (Path(images_directory).parent / "volumetric_3d_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []

    for img_fp, mask_fp in pairs:
        stem = _clean_stem(img_fp)
        with open_stream(img_fp) as stream:
            meta_raw = stream.metadata
            T_raw = max(1, int(meta_raw.sizes.get("T", 1)))
            Z_raw = max(1, int(meta_raw.sizes.get("Z", 1)))
            C_raw = max(1, int(meta_raw.sizes.get("C", 1)))
            Y_raw = max(1, int(meta_raw.sizes.get("Y", 1)))
            X_raw = max(1, int(meta_raw.sizes.get("X", 1)))

            sample_pos = np.unique(np.linspace(0, T_raw - 1, num=min(3, T_raw)).round().astype(int)).tolist()
            sample_5d = stream.read_frames(sample_pos, z_policy="keep")

            dark_off = (
                float(dark_offset_au)
                if dark_offset_au is not None
                else (
                    float(meta_raw.stage_telemetry["dark_offset_au"])
                    if meta_raw.stage_telemetry.get("dark_offset_au") is not None
                    else estimate_dark_offset(sample_5d)
                )
            )
            eff_pool = max(1, int(pool_xy)) if pool_xy is not None else (4 if min(Y_raw, X_raw) >= 512 else 1)
            crop_box = (
                find_tissue_bbox_3d(
                    sample_5d,
                    dark_offset=dark_off,
                    margin_xy_px=crop_margin_px,
                    multiple_of=max(1, eff_pool),
                )
                if (auto_crop_tissue and min(Y_raw, X_raw) >= 48)
                else None
            )

            t_indices = list(range(0, T_raw, max(1, int(t_stride))))
            mem_plan = stream.plan(
                downsample_by=1.0 / float(eff_pool),
                t_stride=t_stride,
                z_policy="keep",
            )
            step = max(1, min(len(t_indices), int(mem_plan.chunk_frames)))
            pooled_chunks: List[torch.Tensor] = []
            for s in range(0, len(t_indices), step):
                chunk_raw = stream.read_frames(t_indices[s : s + step], z_policy="keep")
                pooled_chunks.append(
                    pool_volume_xy(chunk_raw, pool_factor=eff_pool, dark_offset=dark_off, crop_box_yx=crop_box)
                )
            vol_5d = torch.cat(pooled_chunks, dim=0)  # (T, Z, C, H, W)

        meta_out = meta_raw.transformed(
            downsample_by=1.0 / float(eff_pool),
            t_stride=t_stride,
            z_reduced=False,
            z_policy="keep",
        )
        T, Z, C, H, W = vol_5d.shape
        meta_out.sizes["T"] = int(T)
        meta_out.sizes["Z"] = int(Z)
        meta_out.sizes["C"] = int(C)
        meta_out.sizes["Y"] = int(H)
        meta_out.sizes["X"] = int(W)
        meta_out.stage_telemetry = dict(meta_out.stage_telemetry)
        meta_out.stage_telemetry["dark_offset_au"] = float(dark_off)
        meta_out.stage_telemetry["pool_xy"] = int(eff_pool)
        if crop_box is not None:
            meta_out.stage_telemetry["crop_box_yx"] = [int(v) for v in crop_box]

        dt_s = float(meta_out.dt_s or 1.0)
        dz_um = float((meta_out.voxel_um or {}).get("z") or 2.5)
        dy_um = float((meta_out.voxel_um or {}).get("y") or 1.0)
        dx_um = float((meta_out.voxel_um or {}).get("x") or 1.0)
        voxel_um = (dz_um, dy_um, dx_um)

        car_ch = min(max(0, int(carrier_channel)), C - 1)
        has_resp = responder_channel is not None and 0 <= int(responder_channel) < C and int(responder_channel) != car_ch
        resp_ch = int(responder_channel) if has_resp else car_ch

        ext_mask_t: Optional[torch.Tensor] = None
        if mask_fp is not None:
            loaded_m = load_masks_optional(mask_fp, z_policy="keep")
            if loaded_m is not None:
                ext_mask_t = _crop_and_pool_ext_mask_3d(loaded_m, crop_box, eff_pool)

        # Stage 1: 3D wave-safe registration (dZ, dY, dX)
        shifts_path: Optional[Path] = None
        max_shift_3d_um = 0.0
        if register and T >= 3:
            shifts_zyx, raw_shifts_zyx = compute_wave_safe_shifts_3d(
                vol_5d,
                reg_channel=car_ch,
                dt_s=dt_s,
                temporal_block_s=temporal_block_s,
                upsample_factor=reg_upsample_factor,
                return_raw=True,
            )
            vol_5d, _ = apply_shifts_to_volume_3d(vol_5d, shifts_zyx, mode="bilinear", padding_mode="border")
            if ext_mask_t is not None and ext_mask_t.dim() == 4:
                ext_mask_t = warp_label_masks_3d(ext_mask_t, shifts_zyx)
            shifts_df = build_shifts_3d_dataframe(
                shifts_zyx,
                raw_shifts_zyx=raw_shifts_zyx,
                dt_s=dt_s,
                voxel_um=meta_out.voxel_um,
                pool_xy=eff_pool,
            )
            shifts_path = out_dir / f"{stem}_reg3d_shifts.csv"
            save_dataframe_safely(shifts_df, shifts_path, fallback_csv=True)
            max_shift_3d_um = float(
                np.max(np.sqrt(shifts_df["dz_um"] ** 2 + shifts_df["dy_um"] ** 2 + shifts_df["dx_um"] ** 2))
            )

        reg_zarr_path: Optional[Path] = None
        if save_registered_zarr:
            reg_zarr_path = out_dir / f"{stem}_reg3d.zarr"
            vol_u16 = vol_5d.clamp(0.0, 65535.0).round().to(torch.uint16)
            write_unified_zarr(
                reg_zarr_path,
                raw_data=vol_u16,
                save_raw_timeseries=True,
                acquisition_metadata=meta_out,
            )

        # Stage 2: Optional lag-restored ImageJ 4-channel wave hyperstack
        ij_tif_path: Optional[Path] = None
        if export_imagej_hyperstack_tif:
            if has_resp:
                enh = compute_wave_enhanced_channels_3d(
                    vol_5d,
                    dt_s=dt_s,
                    carrier_channel=car_ch,
                    responder_channel=resp_ch,
                    channel_delays_s=meta_out.channel_delays_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    align_lag=align_channel_lag,
                    device=device,
                )
                ij_tif_path = export_imagej_hyperstack(
                    enh["hyperstack_4ch"],
                    out_dir / f"{stem}_wave4ch_ImageJ.tif",
                    dt_s=dt_s,
                    voxel_um=meta_out.voxel_um,
                    channel_luts=["Green", "Magenta", "Cyan", "Fire"],
                    write_ijm=write_ijm,
                )
            else:
                ij_tif_path = export_imagej_hyperstack(
                    vol_5d,
                    out_dir / f"{stem}_reg3d_ImageJ.tif",
                    dt_s=dt_s,
                    voxel_um=meta_out.voxel_um,
                    write_ijm=write_ijm,
                )

        # Stage 3: Full-3D Vocoder & anisotropic iso-frequency domain segmentation
        voc = generate_vocoder_features(
            vol_5d,
            dt_s=dt_s,
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            channel_delays_s=meta_out.channel_delays_s,
            carrier_channel=car_ch,
            z_policy="keep",
            device=device,
        )
        f_car = voc["freq_mhz"][car_ch].numpy()
        z_car = voc["z_score"][car_ch].numpy()
        a_car = voc["amp_phys"][car_ch].numpy()
        dphi_resp = voc["dphi_deg"][resp_ch].numpy() if has_resp else np.zeros_like(f_car)
        struct_zyx = vol_5d[:, :, car_ch].float().mean(dim=0).numpy()

        if ext_mask_t is not None and ext_mask_t.dim() in (3, 4):
            masks_3d = (ext_mask_t[0] if ext_mask_t.dim() == 4 else ext_mask_t).numpy().astype(np.int32)
        elif segment_isofreq:
            masks_3d = segment_isofreq_objects_3d(
                f_car,
                z_car,
                voxel_um=voxel_um,
                z_thresh=z_thresh,
                freq_cliff_mhz=freq_cliff_mhz,
                node_bridge_um=node_bridge_um,
                min_voxels=min_voxels,
                max_domain_radius_um=max_domain_radius_um,
            )
        else:
            masks_3d = (z_car >= float(z_thresh)).astype(np.int32)

        spectral_zarr_path: Optional[Path] = None
        if save_spectral_zarr:
            spectral_zarr_path = out_dir / f"{stem}_spectral3d.zarr"
            write_to_zarr(
                {
                    "freq_mhz": f_car,
                    "z_score": z_car,
                    "amp_phys": a_car,
                    "dphi_deg": dphi_resp,
                    "masks_3d": masks_3d,
                    "structural": struct_zyx,
                    "_attrs": {
                        "acquisition": meta_out.to_dict(),
                        "voxel_um": list(voxel_um),
                        "carrier_channel": car_ch,
                    },
                },
                str(spectral_zarr_path),
            )

        # Stage 4: Optional 4D (z, y, x, f*) domain tracking across sliding windows
        tracks_path: Optional[Path] = None
        n_tracks = 0
        if track_domains_4d and T >= 24:
            f_mid_hz = max(0.5 * (float(min_freq_mhz) + float(max_freq_mhz)) / 1000.0, 1e-6)
            w_sec = float(window_s) if window_s is not None else max(10.0 * dt_s, min(0.5 * T * dt_s, 6.0 / f_mid_hz))
            s_sec = float(step_s) if step_s is not None else 0.5 * w_sec
            W_f = max(12, min(T, int(round(w_sec / dt_s))))
            S_f = max(4, int(round(s_sec / dt_s)))
            starts = list(range(0, T - W_f + 1, S_f))
            if len(starts) >= 2:
                win_masks, win_freqs, win_times = [], [], []
                for st in starts:
                    wv = generate_vocoder_features(
                        vol_5d[st : st + W_f],
                        dt_s=dt_s,
                        min_freq_mhz=min_freq_mhz,
                        max_freq_mhz=max_freq_mhz,
                        carrier_channel=car_ch,
                        z_policy="keep",
                        device=device,
                    )
                    wf = wv["freq_mhz"][car_ch].numpy()
                    wz = wv["z_score"][car_ch].numpy()
                    wm = segment_isofreq_objects_3d(
                        wf,
                        wz,
                        voxel_um=voxel_um,
                        z_thresh=z_thresh,
                        freq_cliff_mhz=freq_cliff_mhz,
                        node_bridge_um=node_bridge_um,
                        min_voxels=max(8, min_voxels // 2),
                        max_domain_radius_um=max_domain_radius_um,
                    )
                    win_masks.append(wm)
                    win_freqs.append(wf)
                    win_times.append((st + 0.5 * W_f) * dt_s)
                _, tracks_df = track_isofreq_domains_4d(win_masks, win_freqs, win_times, voxel_um=voxel_um)
                n_tracks = int(len(tracks_df))
                if not tracks_df.empty:
                    tracks_path = save_dataframe_safely(tracks_df, out_dir / f"{stem}_tracks_4d.parquet", fallback_csv=True)

        # Stage 5: Optional 3D domain trace extraction & empirical-null coupled burst calling
        domain_ids = [int(c) for c in np.unique(masks_3d) if int(c) > 0]
        events_path: Optional[Path] = None
        domains_path: Optional[Path] = None
        domain_burst_z_map: Optional[Dict[int, float]] = None
        n_bursts = 0
        n_bursting_domains = 0
        empirical_fdr = 0.0

        if len(domain_ids) > 0:
            cids, traces_nct, vox_counts, centroids_zyx = extract_cell_traces_from_volume(vol_5d, masks_3d)
            dom_f_med = [
                float(np.nanmedian(f_car[masks_3d == cid])) if np.any(masks_3d == cid) else np.nan
                for cid in cids
            ]
            dom_z_med = [
                float(np.nanmedian(z_car[masks_3d == cid])) if np.any(masks_3d == cid) else np.nan
                for cid in cids
            ]
            dom_df = pd.DataFrame(
                {
                    "dataset": img_fp.name,
                    "cell_id": cids,
                    "n_voxels": vox_counts,
                    "centroid_z_um": centroids_zyx[:, 0] * dz_um,
                    "centroid_y_um": centroids_zyx[:, 1] * dy_um,
                    "centroid_x_um": centroids_zyx[:, 2] * dx_um,
                    "carrier_freq_mhz": dom_f_med,
                    "carrier_z_med": dom_z_med,
                }
            )
            if has_resp and quantify_coupling and T >= 8:
                ev_df, csum_df, bmeta = verify_coupled_bursts_with_null(
                    cids,
                    traces_nct,
                    dt_s=dt_s,
                    carrier_channel=car_ch,
                    responder_channel=resp_ch,
                    channel_delays_s=meta_out.channel_delays_s,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    min_burst_cycles=min_burst_cycles,
                    fdr_alpha=fdr_alpha,
                )
                n_bursts = int(len(ev_df))
                empirical_fdr = float(bmeta.get("empirical_fdr", 0.0))
                if not csum_df.empty:
                    dom_df = dom_df.merge(csum_df.drop(columns=["carrier_freq_mhz"], errors="ignore"), on="cell_id", how="left")
                    n_bursting_domains = int(dom_df["bursting"].fillna(False).sum())
                    domain_burst_z_map = dict(zip(dom_df["cell_id"].astype(int), dom_df["max_z"].astype(float)))
                if not ev_df.empty:
                    ev_df.insert(0, "dataset", img_fp.name)
                events_path = save_dataframe_safely(ev_df, out_dir / f"{stem}_burst_events.parquet", fallback_csv=True)
            domains_path = save_dataframe_safely(dom_df, out_dir / f"{stem}_domains.parquet", fallback_csv=True)

        # Stage 6: Offscreen 2x2 3D Visualization Showcase
        showcase_path: Optional[Path] = None
        if render_showcase:
            showcase_path = save_volumetric_showcase_card(
                out_dir / f"{stem}_3d_showcase.png",
                freq_zyx=f_car,
                z_score_zyx=z_car,
                structural_zyx=struct_zyx,
                domain_labels_zyx=masks_3d,
                responder_values=domain_burst_z_map,
                voxel_um=voxel_um,
                title=f"{stem}: 3D FM Barcodes, Cutaway & Smoked-Glass Coupling",
                z_min=z_thresh,
                max_grid_size=max_grid_size,
            )

        summary_rows.append(
            {
                "dataset": img_fp.name,
                "T": int(T),
                "Z": int(Z),
                "C": int(C),
                "H": int(H),
                "W": int(W),
                "dt_s": dt_s,
                "dz_um": dz_um,
                "dy_um": dy_um,
                "dx_um": dx_um,
                "dark_offset_au": float(dark_off),
                "pool_xy": int(eff_pool),
                "max_shift_3d_um": max_shift_3d_um,
                "n_active_voxels": int((z_car >= float(z_thresh)).sum()),
                "n_domains": int(len(domain_ids)),
                "n_tracks_4d": n_tracks,
                "n_bursting_domains": n_bursting_domains,
                "n_verified_bursts": n_bursts,
                "empirical_fdr": empirical_fdr,
                "reg3d_zarr": str(reg_zarr_path) if reg_zarr_path else "",
                "spectral3d_zarr": str(spectral_zarr_path) if spectral_zarr_path else "",
                "showcase_png": str(showcase_path) if showcase_path else "",
            }
        )
        artifacts.append(
            {
                "dataset": img_fp.name,
                "reg3d_zarr": str(reg_zarr_path) if reg_zarr_path else None,
                "spectral3d_zarr": str(spectral_zarr_path) if spectral_zarr_path else None,
                "shifts_csv": str(shifts_path) if shifts_path else None,
                "imagej_tif": str(ij_tif_path) if ij_tif_path else None,
                "tracks_4d": str(tracks_path) if tracks_path else None,
                "domains": str(domains_path) if domains_path else None,
                "burst_events": str(events_path) if events_path else None,
                "showcase_png": str(showcase_path) if showcase_path else None,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    out_table = Path(dataframe_output_path) if dataframe_output_path else (out_dir / "volumetric_3d_summary.parquet")
    saved_table = save_dataframe_safely(summary_df, out_table, fallback_csv=True)
    return {
        "summary_df": summary_df,
        "summary_path": str(saved_table),
        "artifacts": artifacts,
    }
