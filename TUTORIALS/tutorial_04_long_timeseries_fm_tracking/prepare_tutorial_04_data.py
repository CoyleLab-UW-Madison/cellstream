"""Prepare anonymized 22-hour live-cell FM timelapse dataset for Tutorial 04.

Produces ``u2os_nls_minde_22h.ome.tif`` (9901 x 240 x 240, uint16, dt = 8.0 s,
0.46 um/px) from an archival full-rate timelapse when available locally or via
``--source`` / ``CELLSTREAM_TUTORIAL04_SOURCE``, or generates a synthetic twin-
daughter mitotic FM + sawtooth flash benchmark movie with ``--synthetic``.
"""

from __future__ import annotations

import argparse
from glob import glob
import os
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile


DEFAULT_OUT = Path(__file__).resolve().parent / "u2os_nls_minde_22h.ome.tif"

_CANDIDATE_GLOBS = [
    "/home/*/CODEBASE/cellstream/raw_data/*TwinSisters*22p0h*.tif",
    "/home/*/.gemini/antigravity-cli/scratch/*_nls_analysis/long_traces/*TwinSisters_Full22p0h*.tif",
    "/home/*/scratch/*_nls_analysis/long_traces/*TwinSisters_Full22p0h*.tif",
]


def _find_local_source() -> Optional[Path]:
    env_src = os.environ.get("CELLSTREAM_TUTORIAL04_SOURCE", "").strip()
    if env_src and Path(env_src).is_file():
        return Path(env_src)
    for pattern in _CANDIDATE_GLOBS:
        hits = sorted(glob(pattern))
        for hit in hits:
            p = Path(hit)
            if p.is_file():
                return p
    return None


def _write_anonymized_ome_tiff(arr: np.ndarray, out_path: Path, dt_s: float = 8.0, pixel_um: float = 0.46) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.ome.tif")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, Y, X) movie array, got shape {arr.shape}")
    arr_u16 = np.asarray(arr, dtype=np.uint16, order="C")
    tifffile.imwrite(
        str(tmp_path),
        arr_u16,
        compression="zlib",
        bigtiff=arr_u16.nbytes >= int(3.8 * (1024**3)),
        ome=True,
        metadata={
            "axes": "TYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": float(pixel_um),
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": float(pixel_um),
            "PhysicalSizeYUnit": "um",
            "Channel": {"Name": ["nls-MinDE"]},
            "Description": (
                "U2OS nls-MinDE 22h timelapse (dt=8.0 s, 0.46 um/px): pre-mitotic interphase FM "
                "breathing (0-13.7 h), mitotic NEBD & daughter cleavage (~13.8 h), and post-mitotic "
                "sawtooth cytoplasmic flash trains (14-22 h)."
            ),
        },
    )
    tmp_path.replace(out_path)
    return out_path


def _generate_synthetic_22h_twin_sisters(T: int = 9901, H: int = 240, W: int = 240, dt_s: float = 8.0) -> np.ndarray:
    """Synthetic fallback matching 22h interphase FM + mitotic division + twin-sister flash trains."""
    rng = np.random.default_rng(42)
    t_s = np.arange(T, dtype=np.float32) * float(dt_s)
    t_h = t_s / 3600.0
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

    # Interphase parent cell -> cleavage around 13.8 h into two daughters around (92, 99) and (136, 134)
    split_w = 1.0 / (1.0 + np.exp(-(t_h - 13.8) / 0.12))
    cy1 = 108.0 - 16.0 * split_w
    cx1 = 112.0 - 13.0 * split_w
    cy2 = 108.0 + 28.0 * split_w
    cx2 = 112.0 + 22.0 * split_w

    # FM modulation: interphase ~40 mHz (+/- 4 mHz) -> post-mitotic sawtooth 50 <-> 22 mHz
    pre_f = 0.040 + 0.004 * np.sin(2.0 * np.pi * t_h / 1.1)
    saw_phase = np.mod((t_h - 13.8) / 1.25, 1.0)
    post_f1 = 0.050 - 0.028 * saw_phase
    post_f2 = 0.048 - 0.024 * np.mod((t_h - 13.5) / 1.4, 1.0)
    f1_hz = (1.0 - split_w) * pre_f + split_w * post_f1
    f2_hz = (1.0 - split_w) * (pre_f - 0.002) + split_w * post_f2
    ph1 = 2.0 * np.pi * np.cumsum(f1_hz) * dt_s
    ph2 = 2.0 * np.pi * np.cumsum(f2_hz) * dt_s

    amp_env = 1.0 + 0.45 * split_w
    mov = np.full((T, H, W), 192.0, dtype=np.float32)
    # Render in temporal chunks to keep setup memory modest
    for s0 in range(0, T, 512):
        s1 = min(T, s0 + 512)
        tw = split_w[s0:s1, None, None]
        y1 = cy1[s0:s1, None, None]
        x1 = cx1[s0:s1, None, None]
        y2 = cy2[s0:s1, None, None]
        x2 = cx2[s0:s1, None, None]
        r2_1 = (yy[None] - y1) ** 2 + (xx[None] - x1) ** 2
        r2_2 = (yy[None] - y2) ** 2 + (xx[None] - x2) ** 2
        m1 = np.exp(-r2_1 / (2.0 * (18.0**2)))
        m2 = tw * np.exp(-r2_2 / (2.0 * (16.5**2)))
        drift = 28.0 * np.sin(2.0 * np.pi * t_h[s0:s1, None, None] / 11.0 + 0.4)
        w1 = 42.0 * amp_env[s0:s1, None, None] * np.sin(ph1[s0:s1, None, None] - 0.18 * (xx[None] - x1))
        w2 = 38.0 * amp_env[s0:s1, None, None] * np.sin(ph2[s0:s1, None, None] + 0.16 * (yy[None] - y2))
        noise = rng.normal(0.0, 2.8, size=(s1 - s0, H, W)).astype(np.float32)
        mov[s0:s1] += m1 * (34.0 + drift + w1) + m2 * (30.0 + drift + w2) + noise

    return np.clip(mov, 0.0, 65535.0).astype(np.uint16)


def prepare_tutorial_04_dataset(
    output_path: Path = DEFAULT_OUT,
    source_path: Optional[Path] = None,
    force: bool = False,
    synthetic: bool = False,
) -> Path:
    out_p = Path(output_path)
    if out_p.exists() and not force:
        with tifffile.TiffFile(str(out_p)) as tf:
            if len(tf.pages) == 9901 and tf.pages[0].shape == (240, 240):
                print(f"[prepare_tutorial_04] Existing dataset verified at {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)")
                return out_p

    if not synthetic:
        src = Path(source_path) if source_path is not None else _find_local_source()
        if src is not None and src.is_file():
            print(f"[prepare_tutorial_04] Converting archival source -> {out_p}")
            with tifffile.TiffFile(str(src)) as tf:
                arr = tf.asarray()
            return _write_anonymized_ome_tiff(arr, out_p, dt_s=8.0, pixel_um=0.46)

    print(f"[prepare_tutorial_04] Generating synthetic 22h twin-daughter dataset -> {out_p}")
    arr_syn = _generate_synthetic_22h_twin_sisters()
    return _write_anonymized_ome_tiff(arr_syn, out_p, dt_s=8.0, pixel_um=0.46)


def main():
    parser = argparse.ArgumentParser(description="Prepare anonymized 22h FM dataset for Tutorial 04.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    out = prepare_tutorial_04_dataset(
        output_path=args.output,
        source_path=args.source,
        force=args.force,
        synthetic=args.synthetic,
    )
    print(f"Prepared: {out}")


if __name__ == "__main__":
    main()
