"""End-to-end tests for dual_phase_unmix Zarr stage, keep_raw_timeseries=false pruning, and CWT/STFT/segment_domains Zarr parity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tifffile
import zarr

import cellstream as cs
from cellstream.io import load_dataframe_safely, read_dataframe_from_zarr_group


def _make_3ch_movie_and_mask(tmp_path: Path, T: int = 128, H: int = 24, W: int = 24, dt_s: float = 2.0):
    t = np.arange(T, dtype=np.float64)[:, None, None] * dt_s
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    phi = (2.0 * np.pi / W) * xx + (np.pi / H) * yy

    mask = np.zeros((H, W), dtype=np.uint16)
    c1 = (yy >= 2) & (yy < 11) & (xx >= 2) & (xx < 22)
    c2 = (yy >= 13) & (yy < 22) & (xx >= 2) & (xx < 22)
    mask[c1] = 1
    mask[c2] = 2
    fg = (mask > 0).astype(np.float64)

    freq_hz = 16.0 / (T * dt_s)  # 62.5 mHz
    w = 2.0 * np.pi * freq_hz
    th_b = math.radians(-36.0)
    rng = np.random.default_rng(42)

    # Plant sub-frame delays [0.025, 0.091, 0.182]
    ch0 = 100.0 + 10.0 * np.cos(w * (t + 0.025) + phi) * fg + rng.normal(0.0, 0.15, (T, H, W))
    ch1 = (
        100.0
        + (4.5 * c1[None]) * np.cos(w * (t + 0.091) + phi)
        + (3.2 * c1[None] + 5.0 * c2[None]) * np.cos(w * (t + 0.091) + phi + th_b)
        + rng.normal(0.0, 0.15, (T, H, W))
    )
    ch2 = 100.0 + 6.0 * np.cos(w * (t + 0.182) + phi + th_b) * fg + rng.normal(0.0, 0.15, (T, H, W))
    mov = np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)

    img_p = tmp_path / "dual_phase_3ch.tif"
    msk_p = tmp_path / "dual_phase_3ch_masks.tif"
    tifffile.imwrite(img_p, mov, imagej=True, metadata={"axes": "TCYX", "finterval": dt_s})
    tifffile.imwrite(msk_p, mask)
    return img_p, msk_p


def test_toml_dual_phase_unmix_and_compact_zarr_pruning(tmp_path):
    img_p, msk_p = _make_3ch_movie_and_mask(tmp_path)
    out_dir = tmp_path / "out_zarr"
    toml_p = tmp_path / "pipeline.toml"
    toml_p.write_text(
        f"""
[defaults]
output = "{out_dir}"
carrier_channel = 0
use_gpu = false
keep_raw_timeseries = false

[[jobs]]
name = "ingest_fov"
type = "ingest"
images = "{img_p}"
masks = "{msk_p}"

[[jobs]]
name = "lag_align"
type = "lag_align"
channel_delays_s = [0.025, 0.091, 0.182]
align_to_channel = 0

[[jobs]]
name = "fft_vocoder_lock_in"
type = "fft"
process_full_field = true
vocoder = true
return_lock_in = true
phase_mode = "dual_phase"
spatial_weight = "carrier"
min_freq_mhz = 20.0
max_freq_mhz = 120.0
detrend_degree = 1
window = "hann"
normalize_histogram = false
save_full_spectra = false
save_cell_table = true

[[jobs]]
name = "unmix_seats"
type = "dual_phase_unmix"
source = "fft"
readout_channel = 1
seat_1_angle_deg = 0.0
seat_2_source = "carrier_channel"
seat_2_channel = 2
seat_2_offset_deg = 0.0
""",
        encoding="utf-8",
    )

    cs.run_pipeline(toml_p)

    zstore = out_dir / "dual_phase_3ch.zarr"
    assert zstore.exists()
    root = zarr.open(str(zstore), mode="r")

    # Compact results-only Zarr: raw_timeseries & processed pruned, maps & tables preserved!
    assert "raw_timeseries" not in root
    assert "processed" not in root
    assert root.attrs.get("raw_timeseries_pruned") is True
    assert "masks" in root
    assert "dual_phase" in root and "seat_1" in root["dual_phase"] and "seat_2" in root["dual_phase"]
    assert "tables" in root and "cells" in root["tables"]
    assert "fft_cells" not in root["tables"]
    assert isinstance(root.attrs.get("cellstream_pipeline_log"), list)
    assert [s["type"] for s in root.attrs["cellstream_pipeline_log"]] == [
        "ingest",
        "lag_align",
        "fft",
        "dual_phase_unmix",
    ]

    df = read_dataframe_from_zarr_group(root["tables"]["cells"])
    assert df is not None and len(df) == 2
    r1 = df.loc[df["cell_id"] == 1].iloc[0]
    r2 = df.loc[df["cell_id"] == 2].iloc[0]
    assert abs(float(r1["seat_1_amp"]) - 4.5) < 0.4
    assert abs(float(r1["seat_2_amp"]) - 3.2) < 0.4
    assert abs(float(r2["seat_1_amp"]) - 0.0) < 0.4
    assert abs(float(r2["seat_2_amp"]) - 5.0) < 0.4
    assert abs(float(r1["seat_1_angle_deg"]) - 0.0) < 1e-3
    assert abs(float(r1["seat_2_angle_deg"]) - (-36.0)) < 2.0
    assert float(r1["seat_1_dff_pct"]) > 3.5
    assert float(r2["seat_2_dff_pct"]) > 4.0

    # Companion table on disk matches embedded Zarr table
    tbl_p = Path(root.attrs["cells_table"])
    assert tbl_p.exists()
    df_disk = load_dataframe_safely(tbl_p)
    assert len(df_disk) == 2 and "seat_1_amp" in df_disk.columns


def test_toml_segment_domains_fallback_cwt_and_stft_lock_in(tmp_path):
    img_p, _ = _make_3ch_movie_and_mask(tmp_path, T=96, H=20, W=20, dt_s=2.0)
    out_dir = tmp_path / "auto_zarr"
    toml_p = tmp_path / "cwt_stft.toml"
    toml_p.write_text(
        f"""
[defaults]
output = "{out_dir}"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "ingest"
images = "{img_p}"

[[jobs]]
type = "segment_domains"
segment_method = "isofreq"
z_thresh = 3.0
min_area_px = 20

[[jobs]]
type = "cwt"
process_full_field = true
lock_in = true
phase_mode = "dual_phase"
min_freq_mhz = 25.0
max_freq_mhz = 110.0
split_at = 48
blocks = 4
normalize_histogram = false
mean_center = true

[[jobs]]
type = "stft"
n_fft = 32
hop_length = 8
detrend_window = 0
min_freq_mhz = 25.0
max_freq_mhz = 110.0
lock_in = true
phase_mode = "dual_phase"
blocks = 4
""",
        encoding="utf-8",
    )

    cs.run_pipeline(toml_p)
    root = zarr.open(str(out_dir / "dual_phase_3ch.zarr"), mode="r")
    assert "masks" in root and int(np.asarray(root["masks"][:]).max()) >= 1
    assert "cwt" in root and "tables" in root and "cwt_cells" in root["tables"]
    df_cwt = read_dataframe_from_zarr_group(root["tables"]["cwt_cells"])
    assert df_cwt is not None and len(df_cwt) > 0
    assert "stft" in root and "ch1" in root["stft"] and "lock_in_x" in root["stft"]["ch1"]


def test_output_modes_compact_tables_full_streaming_and_parity(tmp_path):
    """Verify `output_mode = 'compact' | 'tables' | 'full'` per-movie in-memory streaming, zero-.zarr tables mode, and numerical parity."""
    import shutil
    from cellstream.io import load_dataframe_safely

    img_dir = tmp_path / "batch_movies"
    img_dir.mkdir()
    m1_dir = tmp_path / "m1"
    m1_dir.mkdir()
    img1, msk1 = _make_3ch_movie_and_mask(m1_dir, T=64, H=24, W=24)
    mov_a = img_dir / "fov_alpha.tif"
    mov_b = img_dir / "fov_beta.tif"
    shutil.copy(img1, mov_a)
    shutil.copy(img1, mov_b)

    def _make_toml(out_dir: Path, mode_str: str) -> Path:
        tp = tmp_path / f"pipe_{mode_str}.toml"
        tp.write_text(
            f"""
[defaults]
output = "{out_dir}"
carrier_channel = 0
use_gpu = false
output_mode = "{mode_str}"

[[jobs]]
name = "ingest_batch"
type = "ingest"
images = "{img_dir}"
z_policy = "max"

[[jobs]]
name = "register_2d"
type = "register"
reg_channel = 0
registration_mode = "WAVE_SAFE"
upsample_factor = 4

[[jobs]]
name = "fm_auto_segment"
type = "segment_domains"
segment_method = "isofreq"
z_thresh = "auto"
freq_cliff_mhz = "auto"
min_area_px = "auto"
fill_holes = true
save_masks_tif = true

[[jobs]]
name = "fft_vocoder"
type = "fft"
process_full_field = true
save_full_spectra = false
save_cell_table = true
min_freq_mhz = 20.0
max_freq_mhz = 120.0
detrend_degree = 1
window = "hann"
vocoder = true
lock_in = true
phase_mode = "dual_phase"
spatial_weight = "carrier"
""",
            encoding="utf-8",
        )
        return tp

    out_tables = tmp_path / "out_tables"
    out_compact = tmp_path / "out_compact"
    out_full = tmp_path / "out_full"
    out_override = tmp_path / "out_override"

    # 1. `output_mode = "tables"`: zero .zarr folders created, all flat tables + masks + shifts written for both movies!
    cs.run_pipeline(_make_toml(out_tables, "tables"))
    assert list(out_tables.glob("*.zarr")) == []
    for stem in ("fov_alpha", "fov_beta"):
        assert (out_tables / f"{stem}_fm_masks.tif").exists()
        assert (out_tables / f"{stem}_shifts_2d.parquet").exists() or (out_tables / f"{stem}_shifts_2d.csv").exists()
        df_t = load_dataframe_safely(out_tables / f"{stem}_cells.parquet")
        assert len(df_t) >= 1

    # 2. `output_mode = "compact"`: compact .zarr (NO raw_timeseries / processed!) + 2D maps + masks + source_path + tables
    tp_compact = _make_toml(out_compact, "compact")
    cs.run_pipeline(tp_compact)
    for stem in ("fov_alpha", "fov_beta"):
        zp = out_compact / f"{stem}.zarr"
        assert zp.exists()
        root = zarr.open(str(zp), mode="r")
        assert "raw_timeseries" not in root
        assert "processed" not in root
        assert "masks" in root
        assert "fft" in root and "processed" in root["fft"]
        assert "frequencies_mhz" in root["fft"]["processed"]
        assert "mean_levels" in root["fft"]["processed"]
        assert "tables" in root and "cells" in root["tables"]
        assert "fft_cells" not in root["tables"]
        assert root.attrs.get("output_mode") == "compact"
        assert root.attrs.get("raw_timeseries_pruned") is True
        assert str(root.attrs.get("source_path") or "").endswith(f"{stem}.tif")

    # 3. `output_mode = "full"`: archival .zarr keeps `processed` & `raw_timeseries`, AND matches `tables`/`compact` numerically!
    cs.run_pipeline(_make_toml(out_full, "full"))
    root_full = zarr.open(str(out_full / "fov_alpha.zarr"), mode="r")
    assert "raw_timeseries" in root_full and "processed" in root_full

    df_tables = load_dataframe_safely(out_tables / "fov_alpha_cells.parquet")
    df_compact = load_dataframe_safely(out_compact / "fov_alpha_cells.parquet")
    df_full = load_dataframe_safely(out_full / "fov_alpha_cells.parquet")
    assert len(df_tables) == len(df_compact) == len(df_full)
    for col in ("area_px", "centroid_y", "centroid_x"):
        assert np.allclose(df_tables[col].to_numpy(), df_full[col].to_numpy(), atol=1e-5)
        assert np.allclose(df_compact[col].to_numpy(), df_full[col].to_numpy(), atol=1e-5)

    # 4. Runtime/CLI override: run a `compact` TOML with `output_mode="tables"` -> writes zero .zarr stores!
    tp_ovr = tmp_path / "pipe_ovr.toml"
    tp_ovr.write_text(tp_compact.read_text(encoding="utf-8").replace(str(out_compact), str(out_override)), encoding="utf-8")
    cs.run_pipeline(tp_ovr, output_mode="tables")
    assert list(out_override.glob("*.zarr")) == []
    assert (out_override / "fov_alpha_fm_masks.tif").exists()


def test_fft_before_segment_domains_then_dual_phase_unmix_populates_fft_cells(tmp_path):
    """Exact pipeline order `ingest -> fft -> segment_domains -> dual_phase_unmix` (mask-free) MUST populate `fft_cells` with all Vocoder + Lock-In + Dual-Phase columns."""
    from cellstream.io import load_dataframe_safely

    img_p, _ = _make_3ch_movie_and_mask(tmp_path, T=64, H=24, W=24)
    out_dir = tmp_path / "out_fft_first"
    toml_p = tmp_path / "fft_then_seg_then_unmix.toml"
    toml_p.write_text(
        f"""
[defaults]
output = "{out_dir}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
name = "ingest_movie"
type = "ingest"
images = "{img_p}"
z_policy = "max"

[[jobs]]
name = "fft_vocoder"
type = "fft"
process_full_field = true
save_full_spectra = false
save_cell_table = true
min_freq_mhz = 20.0
max_freq_mhz = 120.0
detrend_degree = 1
window = "hann"
vocoder = true
lock_in = true
phase_mode = "dual_phase"
spatial_weight = "carrier"

[[jobs]]
name = "fm_auto_segment"
type = "segment_domains"
segment_method = "isofreq"
z_thresh = "auto"
freq_cliff_mhz = "auto"
min_area_px = "auto"
fill_holes = true
save_masks_tif = true

[[jobs]]
name = "unmix_dual_phase"
type = "dual_phase_unmix"
source = "fft"
readout_channel = 1
seat_1_angle_deg = 0.0
seat_2_source = "fixed"
seat_2_angle_deg = -34.0
""",
        encoding="utf-8",
    )

    cs.run_pipeline(toml_p)
    zp = out_dir / "dual_phase_3ch.zarr"
    assert zp.exists()
    root = zarr.open(str(zp), mode="r")
    assert "raw_timeseries" not in root and "processed" not in root
    assert "tables" in root and "cells" in root["tables"]
    assert "fft_cells" not in root["tables"]
    df_zarr = read_dataframe_from_zarr_group(root["tables"]["cells"])
    df_disk = load_dataframe_safely(out_dir / "dual_phase_3ch_cells.parquet")
    assert df_zarr is not None and len(df_zarr) >= 1
    assert len(df_disk) == len(df_zarr)
    cols = set(df_zarr.columns)
    assert any("lock_in_x" in c for c in cols), f"Missing lock_in_x columns: {sorted(cols)}"
    assert any(c.endswith("_amp") for c in cols), f"Missing amp columns: {sorted(cols)}"
    assert any(c.endswith("_freq_mhz") for c in cols), f"Missing freq_mhz columns: {sorted(cols)}"
    assert {"carrier_freq_mhz", "carrier_z_score", "carrier_amp", "seat_1_amp", "seat_2_amp", "seat_1_angle_deg", "seat_2_angle_deg", "seat_1_dff_pct", "seat_2_dff_pct", "vif"} <= cols

    # Verify all 4 single-cell Pixel Inspector trace views are stapled into the compact Zarr!
    assert "cell_traces" in root
    ct = root["cell_traces"]
    cids = np.asarray(ct["cell_ids"][:])
    assert len(cids) == len(df_zarr)
    for k in ("peak_px", "phase_aligned", "pole_ab", "cell_mean"):
        assert k in ct
        arr_k = np.asarray(ct[k][:])
        assert arr_k.shape == (len(cids), 64, 3)
        assert np.all(np.isfinite(arr_k))
    assert np.asarray(ct["peak_yx"][:]).shape == (len(cids), 2)
