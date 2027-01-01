"""
Wave 5 regression tests: Batch HTML QC Report (`generate_qc_report`,
`[[jobs]] type = "qc_report"`, `cellstream run --report`, and `cellstream report`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import zarr

import cellstream as cs
from cellstream.io import create_zarr_array, save_dataframe_safely, write_dataframe_to_zarr_group
from cellstream.qc_report import generate_qc_report
from cellstream.runner import BatchPipelineError, run_pipeline


def _make_synth_osc_movie(T: int = 48, H: int = 24, W: int = 24, dt_s: float = 2.0, freq_hz: float = 0.04, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float32) * dt_s
    mov = rng.normal(0.0, 0.08, size=(T, 2, H, W)).astype(np.float32) + 120.0
    msk = np.zeros((H, W), dtype=np.uint16)
    msk[3:11, 3:11] = 1
    msk[13:21, 13:21] = 2
    mov[:, 0, 3:11, 3:11] += (12.0 * np.cos(2.0 * np.pi * freq_hz * t))[:, None, None]
    mov[:, 1, 3:11, 3:11] += (6.0 * np.cos(2.0 * np.pi * freq_hz * t - 0.3))[:, None, None]
    mov[:, 0, 13:21, 13:21] += (12.0 * np.cos(2.0 * np.pi * (freq_hz + 0.015) * t))[:, None, None]
    mov[:, 1, 13:21, 13:21] += (6.0 * np.cos(2.0 * np.pi * (freq_hz + 0.015) * t + 0.2))[:, None, None]
    return mov, msk


def test_generate_qc_report_thumbnails_metrics_and_warning_badges(tmp_path: Path):
    """`generate_qc_report` renders self-contained HTML with base64 thumbnails and exact warning badges."""
    out_dir = tmp_path / "batch_out"
    out_dir.mkdir()

    # 1. Healthy FOV (`fov_ok`): compact Zarr with FM maps + masks + canonical /tables/cells + low drift
    z_ok = zarr.open_group(str(out_dir / "fov_ok.zarr"), mode="w")
    freq = np.full((20, 20), 32.0, dtype=np.float32)
    zsc = np.full((20, 20), 10.5, dtype=np.float32)
    msk = np.zeros((20, 20), dtype=np.int32)
    msk[2:10, 2:10] = 1
    msk[11:18, 11:18] = 2
    create_zarr_array(z_ok, name="freq_mhz", data=freq, overwrite=True)
    create_zarr_array(z_ok, name="z_score", data=zsc, overwrite=True)
    create_zarr_array(z_ok, name="masks", data=msk, overwrite=True)
    z_ok.attrs["acquisition"] = {"voxel_um": {"x": 0.5, "y": 0.5}}
    df_ok = pd.DataFrame(
        {
            "cell_id": [1, 2],
            "carrier_freq_mhz": [30.0, 34.0],
            "carrier_z_score": [11.0, 9.5],
            "carrier_amp": [12.0, 10.0],
        }
    )
    write_dataframe_to_zarr_group(z_ok, "cells", df_ok)
    save_dataframe_safely(pd.DataFrame({"frame": [0, 1], "dy_px": [0.5, 1.0], "dx_px": [0.0, 1.0]}), out_dir / "fov_ok_shifts_2d.parquet")

    # 2. High-drift + Low-SNR FOV (`fov_warn`)
    df_warn = pd.DataFrame(
        {
            "cell_id": [1],
            "carrier_freq_mhz": [22.0],
            "carrier_z_score": [2.1],
            "carrier_amp": [1.2],
        }
    )
    save_dataframe_safely(df_warn, out_dir / "fov_warn_cells.parquet")
    save_dataframe_safely(pd.DataFrame({"frame": [0, 1], "dy_px": [0.0, 12.0], "dx_px": [0.0, 5.0]}), out_dir / "fov_warn_shifts_2d.parquet")
    tifffile.imwrite(str(out_dir / "fov_warn_fm_masks.tif"), msk.astype(np.uint16))

    # 3. Zero-masks FOV (`fov_empty`) + 4. Failed FOV (`fov_failed`) via batch_summary.csv
    pd.DataFrame(
        [
            {"movie_stem": "fov_ok", "source_file": "fov_ok.tif", "position": "", "mask_file": "", "status": "ok", "n_cells": 2, "elapsed_s": 1.2, "peak_ram_mb": 250.0, "error": ""},
            {"movie_stem": "fov_warn", "source_file": "fov_warn.tif", "position": "", "mask_file": "", "status": "ok", "n_cells": 1, "elapsed_s": 1.5, "peak_ram_mb": 260.0, "error": ""},
            {"movie_stem": "fov_empty", "source_file": "fov_empty.tif", "position": "", "mask_file": "", "status": "ok", "n_cells": 0, "elapsed_s": 0.9, "peak_ram_mb": 210.0, "error": ""},
            {"movie_stem": "fov_failed", "source_file": "fov_failed.tif", "position": "", "mask_file": "", "status": "failed", "n_cells": 0, "elapsed_s": 0.1, "peak_ram_mb": 200.0, "error": "TiffFileError: corrupt header"},
        ]
    ).to_csv(out_dir / "batch_summary.csv", index=False)

    rep_path = generate_qc_report(out_dir, max_drift_px_warn=8.0, min_snr_z_warn=3.5)
    assert rep_path == out_dir / "qc_report.html"
    assert rep_path.is_file()

    content = rep_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "data:image/png;base64," in content  # embedded FM barcode + mask thumbnails
    assert "fov_ok" in content and "fov_warn" in content and "fov_empty" in content and "fov_failed" in content
    assert "HIGH DRIFT" in content
    assert "LOW SNR" in content
    assert "ZERO MASKS" in content
    assert "FAILED" in content
    assert "TiffFileError: corrupt header" in content
    assert "32.0 mHz" in content  # median frequency of fov_ok


def test_run_pipeline_report_flag_and_qc_report_toml_stage(tmp_path: Path):
    """Both `run_pipeline(..., report=True)` (even with `--continue-on-error`) and `[[jobs]] type = 'qc_report'` emit `qc_report.html`."""
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    mov, msk = _make_synth_osc_movie(seed=5)
    tifffile.imwrite(
        str(img_dir / "well_a1.ome.tif"),
        mov,
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
    )
    tifffile.imwrite(str(msk_dir / "well_a1_masks.tif"), msk)

    # 1. TOML stage `[[jobs]] type = "qc_report"`
    out_stage = tmp_path / "out_stage"
    toml_stage = tmp_path / "stage_report.toml"
    toml_stage.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_stage}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 15.0
max_freq_mhz = 90.0
vocoder = true
lock_in = true

[[jobs]]
type = "qc_report"
title = "Plate A1 QC"
""",
        encoding="utf-8",
    )
    run_pipeline(toml_stage)
    rep1 = out_stage / "qc_report.html"
    assert rep1.is_file()
    txt1 = rep1.read_text(encoding="utf-8")
    assert "Plate A1 QC" in txt1
    assert "well_a1" in txt1
    assert "data:image/png;base64," in txt1

    # 2. `run_pipeline(..., report=True, continue_on_error=True)` writes `qc_report.html` even when a movie fails!
    (img_dir / "well_bad.tif").write_bytes(b"NOT_A_TIFF")
    out_flag = tmp_path / "out_flag"
    toml_flag = tmp_path / "flag_report.toml"
    toml_flag.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_flag}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 15.0
max_freq_mhz = 90.0
vocoder = true
""",
        encoding="utf-8",
    )
    with pytest.raises(BatchPipelineError, match=r"1/2 failed"):
        run_pipeline(toml_flag, continue_on_error=True, report=True)

    rep2 = out_flag / "qc_report.html"
    assert rep2.is_file()
    txt2 = rep2.read_text(encoding="utf-8")
    assert "well_a1" in txt2 and "well_bad" in txt2 and "FAILED" in txt2

    # 3. Standalone CLI `cellstream report <dir> -o <custom.html>`
    custom_html = tmp_path / "standalone_qc.html"
    proc = subprocess.run(
        [sys.executable, "-m", "cellstream.cli", "report", str(out_stage), "-o", str(custom_html)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert custom_html.is_file()
    assert "well_a1" in custom_html.read_text(encoding="utf-8")
    assert "Wrote QC report" in proc.stdout
