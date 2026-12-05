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
