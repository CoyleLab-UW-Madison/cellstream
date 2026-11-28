#!/usr/bin/env python3
"""
Build the local Flamingo SPIM multi-TIFF sequence folder (`d10_s2_starved_EGF_spim/`)
from an archived Day-10 ERK-active MCF10A spheroid (`d10_s2_starved_EGF`),
preserving all 802 timepoints, 34 Z-planes, 2 spectral channels (C01=ERK-KTR responder,
C02=MinD carrier with 3.87 s sequential Z-sweep lag), physical voxel geometry
(dz=2.5 um, dxy=0.8125 um, dt=8.98 s), dark offset (95 AU), hydrogel border
(for `auto_crop_tissue` demo), and the exact measured 3D (dZ, dY, dX) SPIM drift.

Falls back cleanly via `--synthetic-fallback` if no local researchdrive archive is available.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd
import tifffile
import torch

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO_CS = TUTORIAL_DIR.parent.parent
if str(REPO_CS) not in sys.path:
    sys.path.insert(0, str(REPO_CS))

from cellstream.registration import apply_shifts_to_volume_3d
from cellstream.spectral import shift_channel_lag_fourier

DEFAULT_OUT_DIR = TUTORIAL_DIR / "d10_s2_starved_EGF_spim"


def _resolve_archive_paths(archive_dir: Optional[Path] = None) -> Optional[tuple[Path, Path, Path]]:
    candidates = []
    if archive_dir is not None:
        candidates.append(Path(archive_dir))
    env_dir = os.environ.get("CELLSTREAM_SPIM_ARCHIVE", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    rd_general = Path("/mnt/researchdrive/General")
    if rd_general.is_dir():
        candidates.extend(sorted(rd_general.glob("*/analysis_2026_11_20_july_cohorts")))
    for base in candidates:
        zarr_p = base / "registered_pooled_zarrs" / "d10_s2_starved_EGF_reg3d_pool4_uint16.zarr"
        sh_p = base / "data" / "d10_s2_starved_EGF" / "d10_s2_starved_EGF_reg3d_shifts.csv"
        meta_p = base / "data" / "d10_s2_starved_EGF" / "meta.json"
        if zarr_p.exists() and sh_p.exists() and meta_p.exists():
            return zarr_p, sh_p, meta_p
    return None


def _write_spim_metadata_files(
    out_dir: Path,
    T: int,
    Z: int,
    H: int,
    W: int,
    dt_s: float,
    dz_um: float,
    dxy_um: float,
    lag_c2_s: float,
) -> None:
    flamingo_txt = f"""<MetaData>
  <Experiment>
    Name = d10_s2_starved_EGF_32x_0p8
    Active = true
    Image file location = {out_dir}
    Purpose = Live 3D spheroid ERK-KTR reporter (C01) + MinD carrier (C02) SPIM timelapse
  </Experiment>
  <Image>
    <Size>
      Size = {W} {H} {Z} {T}
      StepSizeX = {dxy_um:.6f}
      StepSizeY = {dxy_um:.6f}
      StepSizeZ = {dz_um:.6f}
      StepSizeT = {dt_s:.6f}
      VoxelSizeX = {dxy_um:.6f}
      VoxelSizeY = {dxy_um:.6f}
      VoxelSizeZ = {dz_um:.6f}
      FramesPerStack = {Z}
    </Size>
  </Image>
  <Illumination>
    <Channel_01>Laser = 488nm @ 0.95% (ERK-KTR reporter)</Channel_01>
    <Channel_02>Laser = 561nm @ 3.03% (MinD carrier)</Channel_02>
  </Illumination>
</MetaData>
"""
    (out_dir / "FlamingoMetaData.txt").write_text(flamingo_txt, encoding="utf-8")

    z_tag = f"P{Z:05d}"
    lines_c1 = [f"{t * dt_s:.4f}\t{dt_s:.4f}\t{Z}" for t in range(min(4, T))]
    lines_c2 = [f"{t * dt_s + lag_c2_s:.4f}\t{dt_s:.4f}\t{Z}" for t in range(min(4, T))]
    (out_dir / f"S000_t000000_V000_R0000_X000_Y000_C01_I0_D1_{z_tag}_ImageTiming.txt").write_text(
        "\n".join(lines_c1) + "\n", encoding="utf-8"
    )
    (out_dir / f"S000_t000000_V000_R0000_X000_Y000_C02_I0_D1_{z_tag}_ImageTiming.txt").write_text(
        "\n".join(lines_c2) + "\n", encoding="utf-8"
    )


def _write_single_t_worker(args):
    out_dir, t_idx, z_tag, vol_c0_u16, vol_c1_u16 = args
    p1 = out_dir / f"S000_t{t_idx:06d}_V000_R0000_X000_Y000_C01_I0_D1_{z_tag}.tif"
    p2 = out_dir / f"S000_t{t_idx:06d}_V000_R0000_X000_Y000_C02_I0_D1_{z_tag}.tif"
    tifffile.imwrite(str(p1), vol_c0_u16, compression="zlib", compressionargs={"level": 1})
    tifffile.imwrite(str(p2), vol_c1_u16, compression="zlib", compressionargs={"level": 1})


def build_from_archive(
    out_dir: Path,
    archive_paths: tuple[Path, Path, Path],
    max_frames: int = 802,
    pad_yx: tuple[int, int] = (20, 24),
) -> None:
    import zarr

    t_start = time.time()
    zarr_path, shifts_path, meta_path = archive_paths
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shifts_df = pd.read_csv(shifts_path)
    zarr_arr = zarr.open(str(zarr_path), mode="r")

    T_all, C, Z, H0, W0 = zarr_arr.shape
    T = min(int(max_frames), int(T_all))
    py, px = int(pad_yx[0]), int(pad_yx[1])
    H, W = H0 + 2 * py, W0 + 2 * px
    dark_offset = float(meta.get("dark_offset_au", 95.0))
    dt_s = float(meta.get("dt_vol_s", 8.98))
    dz_um = float(meta.get("plane_spacing_um", 2.5))
    dxy_um = float(meta.get("pooled_xy_pixel_um", 0.8125))
    lag_c2_s = float(meta.get("lag_c2_minus_c1_s", 3.87))

    print(
        f"[prepare] Streaming d10_s2 archive Zarr {(T, C, Z, H0, W0)} in uint16 chunks...",
        flush=True,
    )
    arr_tczyx = np.empty((T, C, Z, H0, W0), dtype=np.uint16)
    read_blk = int(getattr(zarr_arr, "chunks", (64,))[0] or 64)
    for t0 in range(0, T, read_blk):
        t1 = min(t0 + read_blk, T)
        arr_tczyx[t0:t1] = zarr_arr[t0:t1]
        if (t0 // read_blk) % 3 == 0 or t1 == T:
            print(f"[prepare]   read Zarr frames {t0}..{t1}/{T} ({time.time() - t_start:.1f}s)", flush=True)

    # Re-introduce C02 sequential Z-sweep lag (-lag_c2_s) in Fourier space one Z-slice at a time
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        for z in range(Z):
            zt = torch.from_numpy(np.ascontiguousarray(arr_tczyx[:, :, z], dtype=np.float32)).to(dev)
            shifted_z = shift_channel_lag_fourier(
                zt, dt_s=dt_s, channel_delays_s=[0.0, -lag_c2_s], align_to_channel=0
            )
            arr_tczyx[:, :, z] = np.clip(np.rint(shifted_z.cpu().numpy()), 0, 65535).astype(np.uint16)
            del zt, shifted_z
    print(f"[prepare] Applied C02 Z-sweep lag ({time.time() - t_start:.1f}s)", flush=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_spim_metadata_files(out_dir, T, Z, H, W, dt_s, dz_um, dxy_um, lag_c2_s)

    shifts_inv = -np.stack(
        [
            shifts_df["dz_planes"].values[:T],
            shifts_df["dy_pool_px"].values[:T],
            shifts_df["dx_pool_px"].values[:T],
        ],
        axis=-1,
    ).astype(np.float32)

    rng = np.random.default_rng(2026)
    z_tag = f"P{Z:05d}"
    with torch.no_grad(), ThreadPoolExecutor(max_workers=8) as ex:
        shifts_t = torch.from_numpy(shifts_inv).to(dev)
        for t0 in range(0, T, 32):
            t1 = min(t0 + 32, T)
            b = t1 - t0
            sub = np.full((b, Z, C, H, W), dark_offset + 8.0, dtype=np.float32)
            sub += rng.normal(0.0, 1.4, size=sub.shape).astype(np.float32)
            sub[:, :, :, py : py + H0, px : px + W0] = (
                np.transpose(arr_tczyx[t0:t1], (0, 2, 1, 3, 4)).astype(np.float32) + dark_offset
            )
            chunk_t = torch.from_numpy(sub).to(dev)
            warped_t, _ = apply_shifts_to_volume_3d(
                chunk_t, shifts_t[t0:t1], mode="bilinear", padding_mode="border", chunk_frames=32
            )
            w_u16 = np.clip(np.rint(warped_t.cpu().numpy()), 0, 65535).astype(np.uint16)
            del sub, chunk_t, warped_t
            tasks = [(out_dir, t0 + bi, z_tag, w_u16[bi, :, 0], w_u16[bi, :, 1]) for bi in range(b)]
            list(ex.map(_write_single_t_worker, tasks))
            del w_u16
            if (t0 // 32) % 4 == 0 or t1 == T:
                print(f"[prepare]   wrote TIFF frames {t0}..{t1}/{T} ({time.time() - t_start:.1f}s)", flush=True)

    del arr_tczyx
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    (out_dir / "tutorial_03_manifest.json").write_text(
        json.dumps(
            {
                "source": "d10_s2_starved_EGF",
                "T": T,
                "Z": Z,
                "C": C,
                "H": H,
                "W": W,
                "dt_s": dt_s,
                "voxel_um": [dz_um, dxy_um, dxy_um],
                "channel_delays_s": [0.0, lag_c2_s],
                "dark_offset_au": dark_offset,
                "pad_yx": [py, px],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[prepare] Wrote SPIM sequence ({T} timepoints, {Z} Z-planes, 2 ch) to {out_dir} in {time.time() - t_start:.1f}s")


def build_synthetic_fallback(out_dir: Path, T: int = 96, Z: int = 24, H: int = 128, W: int = 128) -> None:
    """Create a realistic synthetic 3D SPIM spheroid fallback when researchdrive is unmounted."""
    import scipy.ndimage as ndi

    dt_s, dz_um, dxy_um, lag_c2_s = 8.98, 2.5, 0.8125, 3.87
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_spim_metadata_files(out_dir, T, Z, H, W, dt_s, dz_um, dxy_um, lag_c2_s)

    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)
    cy, cx, cz = H * 0.5, W * 0.5, Z * 0.5
    rng = np.random.default_rng(101)
    cell_centers = []
    for phi in np.linspace(0, 2 * np.pi, 18, endpoint=False):
        for zi, rad in ((cz - 5, 22), (cz, 32), (cz + 5, 22)):
            cell_centers.append((zi, cy + rad * np.sin(phi), cx + rad * np.cos(phi), 0.032 + 0.012 * np.sin(phi * 2)))

    base_0 = np.full((Z, H, W), 95.0, dtype=np.float32)
    base_1 = np.full((Z, H, W), 95.0, dtype=np.float32)
    sph = (((zz - cz) / 9.5) ** 2 + ((yy - cy) / 38.0) ** 2 + ((xx - cx) / 38.0) ** 2) <= 1.0
    base_0[sph] += 180.0
    base_1[sph] += 90.0

    z_tag = f"P{Z:05d}"
    for t in range(T):
        ts = t * dt_s
        dz = 2.4 * (t / max(1, T - 1))
        dy = 3.2 * np.sin(0.5 * np.pi * t / max(1, T - 1))
        dx = -11.0 * (t / max(1, T - 1))
        f0 = base_0.copy()
        f1 = base_1.copy()
        for ci, (z0, y0, x0, f_hz) in enumerate(cell_centers):
            r2 = ((zz - z0) / 2.2) ** 2 + ((yy - y0) / 5.0) ** 2 + ((xx - x0) / 5.0) ** 2
            m = np.exp(-r2)
            f0 += m * (600.0 + 180.0 * np.sin(2 * np.pi * f_hz * ts + 0.3 * ci))
            f1 += m * (210.0 + 95.0 * np.sin(2 * np.pi * f_hz * (ts + lag_c2_s) + 0.3 * ci))
        f0 = 95.0 + ndi.shift(f0 - 95.0, (-dz, -dy, -dx), order=1, mode="nearest")
        f1 = 95.0 + ndi.shift(f1 - 95.0, (-dz, -dy, -dx), order=1, mode="nearest")
        u0 = np.clip(f0 + rng.normal(0, 2.0, size=f0.shape), 0, 65535).astype(np.uint16)
        u1 = np.clip(f1 + rng.normal(0, 2.0, size=f1.shape), 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(out_dir / f"S000_t{t:06d}_V000_R0000_X000_Y000_C01_I0_D1_{z_tag}.tif"), u0)
        tifffile.imwrite(str(out_dir / f"S000_t{t:06d}_V000_R0000_X000_Y000_C02_I0_D1_{z_tag}.tif"), u1)
    print(f"[prepare] Wrote synthetic fallback SPIM sequence ({T}, {Z}, 2, {H}, {W}) to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Flamingo SPIM 5D tutorial dataset for Tutorial 03.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output SPIM directory.")
    parser.add_argument("--max-frames", type=int, default=802, help="Max timepoints to export (default: all 802).")
    parser.add_argument("--archive-dir", type=Path, default=None, help="Optional cohort archive directory.")
    parser.add_argument("--synthetic-fallback", action="store_true", help="Force synthetic spheroid generation.")
    args = parser.parse_args()

    archive_paths = None if args.synthetic_fallback else _resolve_archive_paths(args.archive_dir)
    if archive_paths is not None:
        build_from_archive(args.out, archive_paths=archive_paths, max_frames=args.max_frames)
    else:
        build_synthetic_fallback(args.out)


if __name__ == "__main__":
    main()
