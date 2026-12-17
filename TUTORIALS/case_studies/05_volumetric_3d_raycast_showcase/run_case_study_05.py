"""Case Study 05: 3D Volumetric Beer-Lambert Cutaway Raycasting & Wave Showcase.

Builds on Base Case 06 (`d10_s2_starved_EGF_spim/`, with automatic synthetic 3D
spheroid fallback when the SPIM directory is absent) to demonstrate `cellstream.viz3d`
offscreen optical slicing, Beer-Lambert cutaway raycasting, 2x2 showcase cards, and
3D wave-playback keyframe montages.
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import cellstream as cs
from cellstream.compartments import segment_isofreq_objects_3d
from cellstream.io import open_stream
from cellstream.viz3d import (
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
    save_volumetric_showcase_card,
    save_volumetric_wave_montage,
)
from cellstream.zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy

CASE_DIR = Path(__file__).resolve().parent
SPIM_DIR = CASE_DIR / "../../base_cases/06_volumetric_3d_spheroid/d10_s2_starved_EGF_spim"
OUT_DIR = CASE_DIR / "outputs"

CARRIER_CHANNEL = 1
RESPONDER_CHANNEL = 0
MIN_FREQ_MHZ = 12.0
MAX_FREQ_MHZ = 48.0
SLICE_START_FRAME = 100
SLICE_NUM_FRAMES = 72
POOL_XY = 1


def generate_synthetic_3d_spheroid(
    n_frames: int = 64,
    nz: int = 24,
    ny: int = 80,
    nx: int = 80,
    dt_s: float = 9.0,
) -> Tuple[torch.Tensor, float, Tuple[float, float, float], List[float]]:
    """Create a fast synthetic 5D (T, Z, C, Y, X) oscillating 3D spheroid fallback."""
    rng = np.random.default_rng(42)
    t_s = np.arange(n_frames, dtype=np.float32) * dt_s
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    cz, cy, cx = 0.5 * (nz - 1), 0.5 * (ny - 1), 0.5 * (nx - 1)
    # Physical radii scaled by voxel spacing (2.5, 1.6, 1.6) um
    r_phys = np.sqrt(((zz - cz) * 2.5) ** 2 + ((yy - cy) * 1.6) ** 2 + ((xx - cx) * 1.6) ** 2)
    shell = np.exp(-0.5 * ((r_phys - 22.0) / 14.0) ** 2) * (r_phys <= 42.0)

    vol = np.zeros((n_frames, nz, 2, ny, nx), dtype=np.float32)
    base_struct = 60.0 + 260.0 * shell

    # Place 14 distinct 3D cell spheres with unique FM carrier frequencies (16..44 mHz)
    centers = [
        (cz + dz, cy + dy, cx + dx)
        for dz in (-5.0, 0.0, 5.0)
        for dy in (-14.0, 0.0, 14.0)
        for dx in (-14.0, 14.0)
    ][:14]
    freqs_mhz = np.linspace(16.0, 44.0, len(centers), dtype=np.float32)

    carrier_signal = np.zeros((n_frames, nz, ny, nx), dtype=np.float32)
    responder_signal = np.zeros((n_frames, nz, ny, nx), dtype=np.float32)
    for idx, ((pz, py, px), f_mhz) in enumerate(zip(centers, freqs_mhz)):
        dist2 = ((zz - pz) * 2.5) ** 2 + ((yy - py) * 1.6) ** 2 + ((xx - px) * 1.6) ** 2
        blob = np.exp(-dist2 / (2.0 * 7.5**2)).astype(np.float32)
        omega = 2.0 * np.pi * (float(f_mhz) / 1000.0)
        phase_grad = 0.08 * (xx - px)
        wave = np.cos(omega * t_s[:, None, None, None] + phase_grad[None, ...] + 0.5 * idx)
        carrier_signal += 140.0 * blob[None, ...] * wave
        resp_gain = 85.0 if (idx % 2 == 0) else 20.0
        responder_signal += resp_gain * blob[None, ...] * np.cos(omega * t_s[:, None, None, None] + 0.3)

    vol[:, :, 0] = np.clip(base_struct[None, ...] + responder_signal + rng.normal(0.0, 6.0, size=(n_frames, nz, ny, nx)), 0.0, 65535.0)
    vol[:, :, 1] = np.clip(base_struct[None, ...] + carrier_signal + rng.normal(0.0, 6.0, size=(n_frames, nz, ny, nx)), 0.0, 65535.0)
    return torch.from_numpy(vol), dt_s, (2.5, 1.6, 1.6), [0.0, 0.0]


def load_volumetric_slice(
    spim_dir: Path = SPIM_DIR,
    start_frame: int = SLICE_START_FRAME,
    num_frames: int = SLICE_NUM_FRAMES,
    pool_xy: int = POOL_XY,
) -> Tuple[torch.Tensor, float, Tuple[float, float, float], List[float], str]:
    """Load a cropped, XY-pooled 5D SPIM time slice, or fall back to a synthetic 3D spheroid."""
    resolved = spim_dir.resolve()
    if resolved.exists() and any(resolved.glob("*.tif")):
        with open_stream(resolved) as stream:
            meta = stream.metadata
            t_total = max(1, int(meta.sizes.get("T", 1)))
            t0 = min(max(0, start_frame), max(0, t_total - num_frames))
            t1 = min(t_total, t0 + num_frames)
            frame_indices = list(range(t0, t1))

            # Estimate dark offset and tight tissue crop from 3 evenly spaced frames
            probe_idx = [frame_indices[0], frame_indices[len(frame_indices) // 2], frame_indices[-1]]
            probe = stream.read_frames(probe_idx, z_policy="keep")
            dark_off = estimate_dark_offset(probe, percentile=1.0)
            crop_box = find_tissue_bbox_3d(probe, dark_offset=dark_off, margin_xy_px=12, multiple_of=max(1, pool_xy))

            raw_slice = stream.read_frames(frame_indices, z_policy="keep")
            vol_pooled = pool_volume_xy(raw_slice, pool_factor=pool_xy, dark_offset=dark_off, crop_box_yx=crop_box)

        dt_s = float(meta.dt_s or 8.98)
        vox = meta.voxel_um or {}
        voxel_um = (
            float(vox.get("z") or 2.5),
            float(vox.get("y") or 0.8125) * float(pool_xy),
            float(vox.get("x") or 0.8125) * float(pool_xy),
        )
        delays = list(meta.channel_delays_s or [0.0, 0.0])
        return vol_pooled.float(), dt_s, voxel_um, delays, f"SPIM ({resolved.name}, frames {t0}..{t1})"

    vol_syn, dt_s, voxel_um, delays = generate_synthetic_3d_spheroid()
    return vol_syn, dt_s, voxel_um, delays, "Synthetic 3D Spheroid Fallback"


def summarize_3d_domains(
    labels_zyx: np.ndarray,
    freq_zyx: np.ndarray,
    z_carrier_zyx: np.ndarray,
    z_responder_zyx: np.ndarray,
    voxel_um: Tuple[float, float, float],
) -> Tuple[pd.DataFrame, Dict[int, float]]:
    """Build a per-domain 3D physical morphology and spectral summary table."""
    dz, dy, dx = voxel_um
    vox_vol = dz * dy * dx
    rows: List[Dict[str, Any]] = []
    responder_values: Dict[int, float] = {}

    for did in sorted(int(c) for c in np.unique(labels_zyx) if int(c) > 0):
        mask = labels_zyx == did
        n_vox = int(mask.sum())
        zs, ys, xs = np.where(mask)
        f_med = float(np.nanmedian(freq_zyx[mask]))
        z_car_med = float(np.nanmedian(z_carrier_zyx[mask]))
        z_resp_med = float(np.nanmedian(z_responder_zyx[mask]))
        responder_values[did] = z_resp_med
        rows.append(
            {
                "domain_id": did,
                "n_voxels": n_vox,
                "volume_um3": float(n_vox * vox_vol),
                "centroid_z_um": float(zs.mean() * dz),
                "centroid_y_um": float(ys.mean() * dy),
                "centroid_x_um": float(xs.mean() * dx),
                "carrier_freq_mhz": f_med,
                "carrier_z_score": z_car_med,
                "responder_z_score": z_resp_med,
            }
        )
    return pd.DataFrame(rows), responder_values


def run_analysis(
    spim_dir: Path = SPIM_DIR,
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    """Execute 3D lag-alignment, 3D Phase Vocoder, 3D domain segmentation, and viz3d renders."""
    warnings.filterwarnings("ignore")
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cropped 5D SPIM time slice (or synthetic 3D spheroid fallback)
    vol, dt_s, voxel_um, delays, source_label = load_volumetric_slice(spim_dir=spim_dir)

    # 2. Compensate sequential Z-sweep inter-channel lag in Fourier space
    if any(abs(float(d)) > 1e-6 for d in delays):
        vol = cs.shift_channel_lag_fourier(vol, dt_s=dt_s, channel_delays_s=delays, align_to_channel=0)

    # 3. Compute full 3D (Z, Y, X) Phase Vocoder features (z_policy="keep")
    vocoder = cs.generate_vocoder_features(
        vol,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        carrier_channel=CARRIER_CHANNEL,
        z_policy="keep",
    )
    freq_zyx = vocoder["freq_mhz"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_car_zyx = vocoder["z_score"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_resp_zyx = vocoder["z_score"][RESPONDER_CHANNEL].detach().cpu().numpy()
    structural_zyx = vol[:, :, RESPONDER_CHANNEL].mean(dim=0).detach().cpu().numpy()

    # 4. Segment anisotropic 3D iso-frequency oscillatory domains
    labels_zyx = segment_isofreq_objects_3d(
        freq_zyx,
        z_car_zyx,
        voxel_um=voxel_um,
        z_thresh=4.5,
        freq_cliff_mhz=2.0,
        min_voxels=15,
    )
    domains_df, responder_values = summarize_3d_domains(
        labels_zyx,
        freq_zyx,
        z_car_zyx,
        z_resp_zyx,
        voxel_um=voxel_um,
    )
    csv_path = out_dir / "case_study_05_3d_domains.csv"
    domains_df.to_csv(csv_path, index=False)

    # 5. Direct calls to viz3d optical slice and Beer-Lambert cutaway raycaster
    img_slice = render_optical_slice_fm(
        freq_zyx=freq_zyx,
        z_score_zyx=z_car_zyx,
        structural_zyx=structural_zyx,
        z_min=4.0,
    )
    img_cutaway = render_volumetric_raycast(
        scalar_zyx=freq_zyx,
        weight_zyx=z_car_zyx,
        structural_zyx=structural_zyx,
        domain_labels_zyx=labels_zyx if int(labels_zyx.max()) > 0 else None,
        voxel_um=voxel_um,
        azimuth_deg=35.0,
        elevation_deg=20.0,
        mode="cutaway",
        cutaway_deg=90.0,
        cutaway_azimuth_deg=35.0,
        cmap="turbo",
        weight_thresh=4.0,
        max_grid_size=144,
    )

    # 6. Save 2x2 showcase card
    showcase_path = save_volumetric_showcase_card(
        output_path=out_dir / "case_study_05_showcase_card.png",
        freq_zyx=freq_zyx,
        z_score_zyx=z_car_zyx,
        structural_zyx=structural_zyx,
        domain_labels_zyx=labels_zyx if int(labels_zyx.max()) > 0 else None,
        responder_values=responder_values if responder_values else None,
        voxel_um=voxel_um,
        title=f"Case Study 05: 3D Volumetric Raycast Showcase ({source_label})",
        z_min=4.0,
        max_grid_size=144,
    )

    # 7. Render fast 8-frame 3D cutaway wave-playback montage card
    fm_wave_movie = render_volumetric_wave_movie(
        vol,
        freq_zyx=freq_zyx,
        z_score_zyx=z_car_zyx,
        structural_zyx=structural_zyx,
        domain_labels_zyx=labels_zyx if int(labels_zyx.max()) > 0 else None,
        mode="fm_wave_cutaway",
        wave_channel=CARRIER_CHANNEL,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        voxel_um=voxel_um,
        num_frames=8,
        frame_stride=2,
        subframe_interp=1,
        max_grid_size=112,
        z_min=4.0,
    )
    montage_path = save_volumetric_wave_montage(
        output_path=out_dir / "case_study_05_wave_montage.png",
        fm_wave_movie=fm_wave_movie,
        title="Case Study 05: 3D Cutaway Wave-Playback Montage",
    )

    elapsed = time.perf_counter() - t_start
    print(
        f"[Case Study 05] Source: {source_label} | shape={tuple(vol.shape)} | "
        f"3D domains={len(domains_df)} | elapsed={elapsed:.2f} s"
    )
    print(f"[Case Study 05] Saved table:    {csv_path}")
    print(f"[Case Study 05] Saved showcase: {showcase_path}")
    print(f"[Case Study 05] Saved montage:  {montage_path}")

    return {
        "source_label": source_label,
        "vol_shape": tuple(vol.shape),
        "voxel_um": voxel_um,
        "domains_df": domains_df,
        "img_slice": img_slice,
        "img_cutaway": img_cutaway,
        "fm_wave_movie": fm_wave_movie,
        "showcase_path": showcase_path,
        "montage_path": montage_path,
    }


def main() -> None:
    """Entry point for standalone headless execution."""
    run_analysis()


if __name__ == "__main__":
    main()
