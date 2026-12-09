"""
Tests for Carrier-Weighted Spatial Lock-In (`lock_in`, `lock_in_phase`, `lock_in_x`,
`lock_in_y`, `carrier_weighted_amp`) and circular phase statistics across CWT, STFT,
FFT analysis, and Zarr pipelines.
"""

import math
import numpy as np
import pytest
import torch

from cellstream.analysis import extract_single_cell_data
from cellstream.cwt import (
    extract_cwt_cellstreams,
    extract_lock_in_cellstreams,
    generate_cwt_image_cellstreams,
    process_cwt_image_cellstreams,
    process_zarr_store,
)
from cellstream.stft import process_stft_image_cellstreams
from cellstream.utils import scatter_circular_mean_std, smooth_temporal_1d


def _make_cortical_ring_movie(
    t_len: int = 96,
    dt_sec: float = 2.0,
    freq_hz: float = 0.05,
    phase_lag_rad: float = 0.0,
    carrier_scale: float = 1.0,
    noise_sd: float = 0.0,
    seed: int = 42,
):
    """
    Build a synthetic `(T, 2, 24, 24)` movie with a spherical DRG-like cell mask (`label=1`):
      - Outer cortical ring (`4 <= r <= 8`, ~145 px): strong carrier oscillation + phase-locked reporter
      - Inner nuclear core (`r < 4`, ~50 px): non-oscillating interior (`carrier ~ 0`)
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:24, 0:24]
    rr = np.hypot(yy - 12.0, xx - 12.0)
    soma_mask = (rr <= 8.0).astype(np.int32)
    ring_px = (rr >= 4.0) & (rr <= 8.0)

    t_sec = np.arange(t_len, dtype=np.float32) * dt_sec
    # Traveling cortical wave phase around the soma perimeter
    theta_spatial = np.arctan2(yy - 12.0, xx - 12.0).astype(np.float32)
    phase_grid = 2.0 * math.pi * freq_hz * t_sec[:, None, None] + theta_spatial[None, :, :]

    ch0 = np.zeros((t_len, 24, 24), dtype=np.float32)
    ch1 = np.zeros((t_len, 24, 24), dtype=np.float32)
    ch0[:, ring_px] = carrier_scale * np.cos(phase_grid[:, ring_px])
    ch1[:, ring_px] = 0.8 * np.cos(phase_grid[:, ring_px] + phase_lag_rad)

    if noise_sd > 0.0:
        ch0 += rng.normal(0.0, noise_sd * carrier_scale, size=ch0.shape).astype(np.float32)
        ch1 += rng.normal(0.0, noise_sd, size=ch1.shape).astype(np.float32)

    movie = np.stack([ch0, ch1], axis=1)  # (T, 2, Y, X)
    return torch.from_numpy(movie), torch.from_numpy(soma_mask)


def test_circular_phase_wrapping_eliminates_zero_2pi_artifact():
    """Angles straddling 0 / 2*pi (e.g. +0.03 rad and 2*pi - 0.03 rad) must average to ~0, not pi."""
    angles = torch.zeros((4, 1, 2, 2), dtype=torch.float32)
    angles[:, 0, 0, :] = 0.03
    angles[:, 0, 1, :] = (2.0 * math.pi) - 0.03
    mask = torch.ones((2, 2), dtype=torch.int32)

    mean_2pi, std_2pi = extract_cwt_cellstreams(angles, mask, circular=True, circular_wrap="2pi")
    # Cell 1 mean should wrap cleanly to ~0 (or ~2*pi), never pi
    ang_val = float(mean_2pi[1, 0, 0].item())
    dist_to_zero = min(abs(ang_val), abs(ang_val - 2.0 * math.pi))
    assert dist_to_zero < 1e-3
    assert float(std_2pi[1, 0, 0].item()) == pytest.approx(0.03, abs=5e-3)

    # Verify FFT/general analysis helper also uses circular averaging on phase keys
    stats = extract_single_cell_data(
        {"all": mask},
        {"queried_phase_difference": angles[0]},
    )
    fft_ang = float(stats["all"]["queried_phase_difference"][0, 1].item())
    assert min(abs(fft_ang), abs(fft_ang - 2.0 * math.pi)) < 1e-3


def test_carrier_weighted_lock_in_scale_invariance_and_nuclear_suppression():
    """
    Carrier-weighted spatial lock-in must:
      1. Beat uniform spatial lock-in when a cell contains a non-oscillating central nucleus, and
      2. Be strictly invariant to global carrier intensity scaling (e.g. 1x vs 1000x carrier counts).
    """
    mov_1x, mask = _make_cortical_ring_movie(noise_sd=0.25, carrier_scale=1.0, phase_lag_rad=0.55)
    mov_1000x, _ = _make_cortical_ring_movie(noise_sd=0.25, carrier_scale=1000.0, phase_lag_rad=0.55)

    df_cw_1x = process_cwt_image_cellstreams(
        mov_1x,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in", "lock_in_phase"]},
        spatial_weight="carrier",
    )
    df_cw_1000x = process_cwt_image_cellstreams(
        mov_1000x,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in", "lock_in_phase"]},
        spatial_weight="carrier",
    )
    df_unif = process_cwt_image_cellstreams(
        mov_1x,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        spatial_weight="uniform",
    )

    li_1x = df_cw_1x[(df_cw_1x["cell_id"] == 1) & (df_cw_1x["feature"] == "lock_in")]["mean"].to_numpy()
    li_1000x = df_cw_1000x[(df_cw_1000x["cell_id"] == 1) & (df_cw_1000x["feature"] == "lock_in")]["mean"].to_numpy()
    li_unif = df_unif[(df_unif["cell_id"] == 1) & (df_unif["feature"] == "lock_in")]["mean"].to_numpy()

    # 1000x carrier brightness scaling cancels identically in w_p = |W_car,p| / sum(|W_car|)
    np.testing.assert_allclose(li_1x, li_1000x, rtol=1e-4, atol=1e-5)
    # Suppressing the quiet central nucleus increases recovered cortical lock-in amplitude
    assert float(np.median(li_1x[16:-16])) > float(np.median(li_unif[16:-16])) * 1.15


@pytest.mark.parametrize("lag_deg", [0.0, 35.0, 90.0, 180.0])
def test_dual_phase_lag_invariance_and_auto_angle_recovery(lag_deg):
    """Dual-phase lock-in amplitude is invariant from 0 to 180 deg and recovers the true phase lag."""
    lag_rad = math.radians(lag_deg)
    mov, mask = _make_cortical_ring_movie(t_len=96, dt_sec=2.0, freq_hz=0.05, phase_lag_rad=lag_rad, noise_sd=0.0)

    df = process_cwt_image_cellstreams(
        mov,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_names=["MinD", "Reporter"],
        channel_outputs={1: ["lock_in", "lock_in_phase"]},
        phase_mode="dual_phase",
    )
    # Temporary helper keys (`lock_in_x`, `lock_in_y`, unrequested carrier `amp`) must not leak
    assert set(df["feature"].unique()) == {"lock_in", "lock_in_phase"}
    assert set(df["channel"].unique()) == {"Reporter"}

    sub_amp = df[(df["cell_id"] == 1) & (df["feature"] == "lock_in")]["mean"].to_numpy()[20:-20]
    sub_ph = df[(df["cell_id"] == 1) & (df["feature"] == "lock_in_phase")]["mean"].to_numpy()[20:-20]

    assert float(np.median(sub_amp)) > 0.25
    # Compare recovered phase angle circularly against true `lag_rad`
    ang_err = abs(math.atan2(math.sin(float(np.median(sub_ph)) - lag_rad), math.cos(float(np.median(sub_ph)) - lag_rad)))
    assert ang_err < 0.08


def test_in_phase_anti_phase_and_hardware_offset_sec():
    """Verify `in_phase` vs `anti_phase` sign selectivity and `phase_offset_sec` turret-lag correction."""
    dt_turret = 1.10  # seconds
    freq_hz = 0.05
    lag_rad = 2.0 * math.pi * freq_hz * dt_turret  # +19.8 deg hardware turret lag
    mov_lag, mask = _make_cortical_ring_movie(t_len=96, dt_sec=2.0, freq_hz=freq_hz, phase_lag_rad=lag_rad)
    mov_anti, _ = _make_cortical_ring_movie(t_len=96, dt_sec=2.0, freq_hz=freq_hz, phase_lag_rad=math.pi)

    df_uncomp = process_cwt_image_cellstreams(
        mov_lag,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={1: ["lock_in", "lock_in_phase"]},
        sampling={"fs": 0.5, "N": 96},
        phase_mode="in_phase",
    )
    df_comp = process_cwt_image_cellstreams(
        mov_lag,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={1: ["lock_in", "lock_in_phase"]},
        sampling={"fs": 0.5, "N": 96},
        phase_mode="in_phase",
        phase_offset_sec=dt_turret,
    )
    u_val = float(np.median(df_uncomp[(df_uncomp["cell_id"] == 1) & (df_uncomp["feature"] == "lock_in")]["mean"].to_numpy()[20:-20]))
    c_val = float(np.median(df_comp[(df_comp["cell_id"] == 1) & (df_comp["feature"] == "lock_in")]["mean"].to_numpy()[20:-20]))
    c_ph = float(np.median(df_comp[(df_comp["cell_id"] == 1) & (df_comp["feature"] == "lock_in_phase")]["mean"].to_numpy()[20:-20]))
    assert c_val > u_val
    assert abs(c_ph) < 0.06

    # Anti-phase movie gives negative `in_phase` and positive `anti_phase`
    df_in_180 = process_cwt_image_cellstreams(
        mov_anti, mask, min_scale=20, max_scale=140, blocks=2, normalize_histogram=False,
        carrier_channel=0, channel_outputs={1: ["lock_in"]}, phase_mode="in_phase",
    )
    df_anti_180 = process_cwt_image_cellstreams(
        mov_anti, mask, min_scale=20, max_scale=140, blocks=2, normalize_histogram=False,
        carrier_channel=0, channel_outputs={1: ["lock_in"]}, phase_mode="anti_phase",
    )
    in_med = float(np.median(df_in_180[df_in_180["cell_id"] == 1]["mean"].to_numpy()[20:-20]))
    anti_med = float(np.median(df_anti_180[df_anti_180["cell_id"] == 1]["mean"].to_numpy()[20:-20]))
    assert in_med < -0.20
    assert anti_med == pytest.approx(-in_med, rel=1e-5)


def test_stft_lock_in_and_zarr_crop_pipeline(tmp_path):
    """Verify STFT lock-in parity and Zarr crop / `process_zarr_store` integration."""
    mov, mask = _make_cortical_ring_movie(t_len=96, dt_sec=2.0, freq_hz=0.0625, phase_lag_rad=0.8)

    df_stft = process_stft_image_cellstreams(
        mov,
        mask,
        n_fft=32,
        hop_length=2,
        min_bin=1,
        max_bin=12,
        blocks=2,
        normalize_histogram=False,
        mean_center=False,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in", "lock_in_phase"]},
    )
    assert {"amp", "lock_in", "lock_in_phase"} == set(df_stft["feature"].unique())
    stft_ph = df_stft[(df_stft["cell_id"] == 1) & (df_stft["feature"] == "lock_in_phase")]["mean"].to_numpy()[6:-6]
    assert abs(float(np.median(stft_ph)) - 0.8) < 0.12

    # Zarr crop roundtrip via process_cwt_image_cellstreams + process_zarr_store
    z_path = str(tmp_path / "lockin_crops.zarr")
    df_cwt, root = process_cwt_image_cellstreams(
        mov,
        mask,
        min_scale=20,
        max_scale=140,
        blocks=2,
        normalize_histogram=False,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        crop_zarrs=True,
        save_raw_timeseries=True,
        crop_output_path=z_path,
    )
    assert "lock_in_x" not in df_cwt["feature"].unique()
    c_grp = root["cells"][list(root["cells"].group_keys())[0]]
    assert "extracted_ch1_lock_in_bank0_mean" in c_grp.attrs

    # Nan-safe temporal smoothing check for dynamic tracking gaps
    x_gap = torch.ones((2, 1, 15), dtype=torch.float32)
    x_gap[1, 0, 7] = float("nan")
    sm_gap = smooth_temporal_1d(x_gap, 5)
    assert torch.isnan(sm_gap[1, 0, 7])
    assert torch.isfinite(sm_gap[1, 0, 6]) and float(sm_gap[1, 0, 6]) == pytest.approx(1.0)


@pytest.mark.parametrize("vocoder", [True, False])
def test_fft_carrier_weighted_lock_in_scale_invariance_and_phase_modes(vocoder):
    """
    Verify native FFT Carrier-Weighted Spatial Lock-In (`vocoder=True` and `False`):
      1. Strict scale invariance to global carrier intensity scaling (1x vs 1000x).
      2. Carrier weighting suppresses quiet nuclear interiors vs uniform weighting.
      3. `dual_phase`, `in_phase`, `anti_phase`, and `phase_offset_sec` selectivity.
      4. Coherent off-carrier CFAR `lock_in_z` separates real coupling from pure noise.
    """
    from cellstream.fft import process_image_cellstreams
    from cellstream.tensor import CellStreamTensor

    dt_sec = 2.0
    freq_hz = 0.05
    dt_turret = 1.10
    lag_turret = 2.0 * math.pi * freq_hz * dt_turret  # +19.8 deg

    mov_1x, mask = _make_cortical_ring_movie(t_len=96, dt_sec=dt_sec, freq_hz=freq_hz, phase_lag_rad=0.55, noise_sd=0.20, carrier_scale=1.0)
    mov_1000x, _ = _make_cortical_ring_movie(t_len=96, dt_sec=dt_sec, freq_hz=freq_hz, phase_lag_rad=0.55, noise_sd=0.20, carrier_scale=1000.0)
    meta = {"dt_s": dt_sec, "channel_names": ["MinD", "Reporter"]}

    common_kw = dict(
        carrier_index=0,
        channel_names="auto",
        min_freq_mhz=15.0,
        max_freq_mhz=120.0,
        normalize_histogram=False,
        detrend_degree=1,
        window="hann",
        vocoder=vocoder,
        lock_in=True,
    )
    df_1x = process_image_cellstreams(CellStreamTensor(mov_1x, metadata=meta), mask, spatial_weight="carrier", phase_mode="dual_phase", **common_kw)
    df_1000x = process_image_cellstreams(CellStreamTensor(mov_1000x, metadata=meta), mask, spatial_weight="carrier", phase_mode="dual_phase", **common_kw)
    df_unif = process_image_cellstreams(CellStreamTensor(mov_1x, metadata=meta), mask, spatial_weight="uniform", phase_mode="dual_phase", **common_kw)

    c_1x = df_1x[df_1x["cell_id"] == 1].iloc[0]
    c_1000x = df_1000x[df_1000x["cell_id"] == 1].iloc[0]
    c_unif = df_unif[df_unif["cell_id"] == 1].iloc[0]

    # 1. 1000x carrier scaling cancels identically
    assert c_1x["Reporter_lock_in_mean"] == pytest.approx(c_1000x["Reporter_lock_in_mean"], rel=1e-3, abs=1e-4)
    # 2. Carrier weighting beats uniform weighting on cortical ring with quiet nuclear core
    assert c_1x["Reporter_lock_in_mean"] > c_unif["Reporter_lock_in_mean"] * 1.15
    # 3. Coherent phase recovery & strong off-carrier CFAR lock-in Z-score
    assert abs(c_1x["Reporter_lock_in_phase_mean"] - 0.55) < 0.08
    assert c_1x["Reporter_lock_in_z_mean"] > 8.0
    # Carrier-matched coupling ratio should recover ~80% (0.8 / 1.0)
    assert c_1x["Reporter_lock_in_coupling_pct_mean"] == pytest.approx(80.0, rel=0.12)

    # 4. In-phase vs anti-phase sign selectivity & phase_offset_sec compensation
    mov_lag, _ = _make_cortical_ring_movie(t_len=96, dt_sec=dt_sec, freq_hz=freq_hz, phase_lag_rad=lag_turret, noise_sd=0.05)
    mov_anti, _ = _make_cortical_ring_movie(t_len=96, dt_sec=dt_sec, freq_hz=freq_hz, phase_lag_rad=math.pi, noise_sd=0.05)

    df_uncomp = process_image_cellstreams(CellStreamTensor(mov_lag, metadata=meta), mask, phase_mode="in_phase", **common_kw)
    df_comp = process_image_cellstreams(CellStreamTensor(mov_lag, metadata=meta), mask, phase_mode="in_phase", phase_offset_sec=dt_turret, **common_kw)
    c_u = df_uncomp[df_uncomp["cell_id"] == 1].iloc[0]
    c_c = df_comp[df_comp["cell_id"] == 1].iloc[0]
    assert c_c["Reporter_lock_in_mean"] > c_u["Reporter_lock_in_mean"]
    assert abs(c_c["Reporter_lock_in_phase_mean"]) < 0.05

    df_in_180 = process_image_cellstreams(CellStreamTensor(mov_anti, metadata=meta), mask, phase_mode="in_phase", **common_kw)
    df_anti_180 = process_image_cellstreams(CellStreamTensor(mov_anti, metadata=meta), mask, phase_mode="anti_phase", **common_kw)
    v_in = float(df_in_180[df_in_180["cell_id"] == 1]["Reporter_lock_in_mean"].iloc[0])
    v_anti = float(df_anti_180[df_anti_180["cell_id"] == 1]["Reporter_lock_in_mean"].iloc[0])
    z_in = float(df_in_180[df_in_180["cell_id"] == 1]["Reporter_lock_in_z_mean"].iloc[0])
    assert v_in < -0.50 and z_in < -8.0
    assert v_anti == pytest.approx(-v_in, rel=1e-5)

    # 5. Pure-noise reporter yields |Z| < 3 (no false positive hallucination)
    rng = np.random.default_rng(123)
    mov_null = mov_1x.clone()
    mov_null[:, 1] = torch.from_numpy(rng.normal(0.0, 0.30, size=tuple(mov_1x[:, 1].shape)).astype(np.float32))
    df_null = process_image_cellstreams(CellStreamTensor(mov_null, metadata=meta), mask, phase_mode="in_phase", **common_kw)
    assert abs(float(df_null[df_null["cell_id"] == 1]["Reporter_lock_in_z_mean"].iloc[0])) < 3.0


def test_fft_lock_in_zarr_and_toml_pipeline(tmp_path):
    """Verify declarative TOML `ingest -> fft (vocoder=true, lock_in=true, phase_mode='in_phase')` writes Zarr maps & cell parquet."""
    import tifffile
    import zarr
    from cellstream.io import load_dataframe_safely
    from cellstream.runner import run_pipeline

    mov, mask = _make_cortical_ring_movie(t_len=96, dt_sec=2.0, freq_hz=0.05, phase_lag_rad=0.15, noise_sd=0.15)
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "msks"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    msk_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "sample01.tif"),
        mov.numpy().astype(np.float32),
        imagej=True,
        metadata={"axes": "TCYX", "finterval": 2.0},
    )
    tifffile.imwrite(str(msk_dir / "sample01_masks.tif"), mask.numpy().astype(np.uint16))

    toml_path = tmp_path / "fft_lock_in_test.toml"
    toml_path.write_text(
        f"""
[defaults]
images = "{img_dir.as_posix()}"
masks = "{msk_dir.as_posix()}"
output = "{out_dir.as_posix()}"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "ingest"
normalize_histogram = false

[[jobs]]
type = "fft"
process_full_field = true
crop_zarrs = false
normalize_histogram = false
detrend_degree = 1
window = "hann"
vocoder = true
lock_in = true
phase_mode = "in_phase"
spatial_weight = "carrier"
channel_names = ["MinD", "Reporter"]
cutoff_frequency_bin = 2
""",
        encoding="utf-8",
    )

    run_pipeline(toml_path)

    z_path = out_dir / "sample01.zarr"
    assert z_path.exists()
    root = zarr.open_group(str(z_path), mode="r")
    ff = root["fft"]["raw_timeseries"]
    for k in ("lock_in", "lock_in_x", "lock_in_y", "lock_in_phase", "lock_in_z", "lock_in_null_sigma"):
        assert k in ff, f"Missing native full-field FFT lock-in array '{k}' in Zarr"

    tbl_path = out_dir / "sample01_fft_cells.parquet"
    assert tbl_path.exists() or (out_dir / "sample01_fft_cells.csv").exists()
    df = load_dataframe_safely(tbl_path if tbl_path.exists() else (out_dir / "sample01_fft_cells.csv"))
    assert len(df) == 1
    row = df.iloc[0]
    assert int(row["cell_id"]) == 1
    assert row["area_px"] > 100
    assert row["Reporter_lock_in_mean"] > 0.45
    assert row["Reporter_lock_in_z_mean"] > 8.0
    assert row["Reporter_lock_in_coupling_pct_mean"] == pytest.approx(80.0 * math.cos(0.15), rel=0.15)
    # By default full-field TOML FFT jobs omit the 4D `(n_bins, C, Y, X)` spectrum cubes (`save_full_spectra=False`)
    for cube_k in ("full_amplitude", "normalized_amplitude", "phase", "z_score"):
        assert cube_k not in ff
    assert "tables" in root and "fft_cells" in root["tables"]


def test_fft_save_full_spectra_and_vocoder_compact_zarr_options(tmp_path):
    """Verify `save_full_spectra`/`save_spectra` on FFT Zarr and `compact`/`include_diagnostics` on Vocoder."""
    import tifffile
    import zarr
    from cellstream.fft.process import process_zarr_store as process_fft_zarr
    from cellstream.io import read_dataframe_from_zarr_group
    from cellstream.spectral import VOCODER_DIAGNOSTIC_KEYS, generate_vocoder_features
    from cellstream.stages import run_ingest_stage, run_vocoder_stage

    mov, mask = _make_cortical_ring_movie(t_len=64, dt_sec=2.0, freq_hz=0.05, phase_lag_rad=0.1, noise_sd=0.1)
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "msks"
    out_dir = tmp_path / "zarr_out"
    img_dir.mkdir()
    msk_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "fov.tif"),
        mov.numpy().astype(np.float32),
        imagej=True,
        metadata={"axes": "TCYX", "finterval": 2.0},
    )
    tifffile.imwrite(str(msk_dir / "fov_masks.tif"), mask.numpy().astype(np.uint16))

    run_ingest_stage(images_directory=img_dir, masks_directory=msk_dir, output=out_dir, normalize_histogram=False)
    z_path = out_dir / "fov.zarr"

    # 1. Direct Python vocoder: default keeps diagnostics; `compact=True` / `include_diagnostics=False` drops the 6 QC maps
    voc_full = generate_vocoder_features(mov, dt_s=2.0, min_freq_mhz=20.0, max_freq_mhz=100.0, device="cpu")
    voc_comp = generate_vocoder_features(mov, dt_s=2.0, min_freq_mhz=20.0, max_freq_mhz=100.0, device="cpu", compact=True)
    voc_nodg = generate_vocoder_features(
        mov, dt_s=2.0, min_freq_mhz=20.0, max_freq_mhz=100.0, device="cpu", include_diagnostics=False
    )
    for dk in VOCODER_DIAGNOSTIC_KEYS:
        assert dk in voc_full
        assert dk not in voc_comp
        assert dk not in voc_nodg
    for pk in ("freq_mhz", "z_score", "amp_phys", "phase", "dphi_deg", "floater_valid", "harmonic_lock"):
        assert torch.allclose(voc_full[pk], voc_comp[pk], equal_nan=True)

    # 2. Zarr vocoder stage: full -> re-run with `compact=True` removes the 6 QC maps from `vocoder/`
    run_vocoder_stage(z_path, min_freq_mhz=20.0, max_freq_mhz=100.0, device="cpu", compact=False)
    root = zarr.open_group(str(z_path), mode="r")
    for dk in VOCODER_DIAGNOSTIC_KEYS:
        assert dk in root["vocoder"]

    run_vocoder_stage(z_path, min_freq_mhz=20.0, max_freq_mhz=100.0, device="cpu", compact=True)
    root = zarr.open_group(str(z_path), mode="r")
    for dk in VOCODER_DIAGNOSTIC_KEYS:
        assert dk not in root["vocoder"]
    for pk in ("freq_mhz", "z_score", "amp_phys", "phase", "dphi_deg", "floater_valid", "harmonic_lock"):
        assert pk in root["vocoder"]
    assert "cells" in root["tables"]
    df_cells_emb = read_dataframe_from_zarr_group(root["tables"]["cells"])
    assert df_cells_emb is not None and len(df_cells_emb) == 1

    # 3. FFT full-field Zarr: `save_spectra=True` persists 4D cubes; default (`False`) omits/cleans them while keeping 2D maps & table
    process_fft_zarr(str(z_path), process_full_field=True, lock_in=True, save_spectra=True, device="cpu")
    root = zarr.open_group(str(z_path), mode="r")
    ff_grp = root["fft"]["raw_timeseries"]
    for sk in ("full_amplitude", "normalized_amplitude", "phase", "z_score"):
        assert sk in ff_grp

    process_fft_zarr(str(z_path), process_full_field=True, lock_in=True, save_full_spectra=False, device="cpu")
    root = zarr.open_group(str(z_path), mode="r")
    ff_grp = root["fft"]["raw_timeseries"]
    for sk in ("full_amplitude", "normalized_amplitude", "phase", "z_score"):
        assert sk not in ff_grp
    for qk in ("queried_amplitude", "queried_z_score", "frequencies_mhz", "lock_in", "lock_in_z"):
        assert qk in ff_grp
