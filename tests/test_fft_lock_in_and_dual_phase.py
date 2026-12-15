"""Unit tests for FFT Lock-In parity, custom seat angles, Spatial Lock-In, and 2x2 Dual-Phase Unmixing."""

import math
import numpy as np
import pytest
import torch

import cellstream as cs
from cellstream.fft import generate_fft_features, query_fft_features
from cellstream.metadata import AcquisitionMetadata


def _make_dual_seat_movie(
    T: int = 128,
    H: int = 16,
    W: int = 16,
    dt_s: float = 2.0,
    freq_hz: float = 0.05,
    a_front: float = 4.0,
    a_back: float = 3.0,
    theta_back_deg: float = -36.0,
    channel_delays_s=None,
    noise_std: float = 0.0,
    seed: int = 7,
):
    """
    Build a 3-channel synthetic traveling-wave movie `(T, 3, H, W)`:
      - Ch0 (`MinD` carrier): `10 * cos(w*t + phi_spatial(y,x))`
      - Ch1 (`GFP` multiplexed readout): `a_front * cos(w*t + phi_spatial) + a_back * cos(w*t + phi_spatial + theta_back)`
      - Ch2 (`EBFP-MinE` live 2nd carrier): `6 * cos(w*t + phi_spatial + theta_back)`
    Optional `channel_delays_s` shifts each channel's sampling times by `+delay_c`.
    """
    rng = np.random.default_rng(seed)
    t_base = np.arange(T, dtype=np.float64) * dt_s
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    # Traveling wave phase gradient across each cell (cancels under naive spatial mean, preserved by lock-in!)
    phi_xy = (2.0 * np.pi / float(W)) * xx + (np.pi / float(H)) * yy
    delays = [0.0, 0.0, 0.0] if channel_delays_s is None else list(channel_delays_s)

    t0 = (t_base + delays[0])[:, None, None]
    t1 = (t_base + delays[1])[:, None, None]
    t2 = (t_base + delays[2])[:, None, None]
    w = 2.0 * np.pi * freq_hz
    th_b = math.radians(theta_back_deg)

    ch0 = 100.0 + 10.0 * np.cos(w * t0 + phi_xy[None])
    ch1 = (
        100.0
        + a_front * np.cos(w * t1 + phi_xy[None])
        + a_back * np.cos(w * t1 + phi_xy[None] + th_b)
    )
    ch2 = 100.0 + 6.0 * np.cos(w * t2 + phi_xy[None] + th_b)

    arr = np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)
    if noise_std > 0.0:
        arr = arr + rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
    meta = AcquisitionMetadata(
        source_path="synthetic.nd2",
        format="synthetic",
        raw_axes="TCYX",
        raw_shape=(T, 3, H, W),
        sizes={"T": T, "C": 3, "Y": H, "X": W},
        dtype="float32",
        dt_s=dt_s,
        fs_hz=1.0 / dt_s,
        channel_names=["MinD", "GFP", "MinE"],
        channel_delays_s=delays,
    )
    return cs.attach_metadata(torch.from_numpy(arr), meta), meta


def test_unmix_dual_phase_fixed_and_live_tensors():
    a1_true = torch.tensor([5.0, 0.0, 3.5, 2.0])
    a2_true = torch.tensor([0.0, 4.0, 2.5, 6.0])
    t1_deg = torch.tensor([0.0, 0.0, -2.0, 0.0])
    t2_deg = torch.tensor([-34.0, -38.0, -40.0, -22.0])

    t1 = t1_deg * (math.pi / 180.0)
    t2 = t2_deg * (math.pi / 180.0)
    lx = a1_true * torch.cos(t1) + a2_true * torch.cos(t2)
    ly = a1_true * torch.sin(t1) + a2_true * torch.sin(t2)

    out = cs.unmix_dual_phase(lx, ly, theta_1_deg=t1_deg, theta_2_deg=t2_deg)
    assert torch.allclose(out["seat_1"], a1_true, atol=1e-4)
    assert torch.allclose(out["seat_2"], a2_true, atol=1e-4)
    assert bool(out["valid"].all().item())
    # VIF at 34 deg is 1 / sin(34 deg) ~= 1.788
    assert pytest.approx(float(out["vif"][0]), rel=1e-3) == 1.0 / math.sin(math.radians(34.0))

    # Degenerate collinear angles (< min_sep_deg) must return NaN & valid=False
    deg = cs.unmix_dual_phase(np.array([1.0, 2.0]), np.array([0.5, 1.0]), theta_1_deg=0.0, theta_2_deg=3.0, min_sep_deg=10.0)
    assert not bool(np.any(deg["valid"]))
    assert bool(np.all(np.isnan(deg["seat_1"])))
    assert bool(np.all(np.isnan(deg["seat_2"])))


def test_fft_lock_in_and_vocoder_dual_phase_unmixing_with_channel_delays():
    # Exact bin-aligned frequency: k = 16 / (128 * 2s) = 0.0625 Hz = 62.5 mHz
    delays = [0.025, 0.091, 0.182]
    movie, meta = _make_dual_seat_movie(
        T=128,
        H=12,
        W=12,
        dt_s=2.0,
        freq_hz=16.0 / (128.0 * 2.0),
        a_front=4.5,
        a_back=3.2,
        theta_back_deg=-36.0,
        channel_delays_s=delays,
    )

    # 1. Vocoder path (`vocoder=True`) recovers exact physical amplitudes + delay-compensated phase lag
    fft_raw = generate_fft_features(movie, normalize_histogram=False, detrend_degree=1, window="hann")
    q_voc = query_fft_features(
        fft_raw,
        image=movie,
        carrier_index=0,
        min_freq_mhz=20.0,
        max_freq_mhz=120.0,
        vocoder=True,
        return_lock_in=True,
        phase_mode="custom_angle",
        phase_offset_deg=-36.0,
        return_lock_in_phase=True,
    )
    assert "lock_in_x" in q_voc and "lock_in_y" in q_voc and "lock_in" in q_voc and "lock_in_phase" in q_voc
    assert q_voc["_attrs"]["channel_delays_compensated"] is True

    # Ch2 (MinE) lag vs Ch0 (MinD) should be ~ -36 deg after delay compensation!
    mine_lag_deg = float(torch.rad2deg(q_voc["lock_in_phase"][2]).median().item())
    assert abs(mine_lag_deg - (-36.0)) < 1.5

    # 2x2 Unmixing on Ch1 (GFP) using Ch2's live phase recovers a_front=4.5 and a_back=3.2!
    unmixed = cs.unmix_dual_phase(
        q_voc["lock_in_x"][1],
        q_voc["lock_in_y"][1],
        theta_1_deg=0.0,
        theta_2_deg=mine_lag_deg,
    )
    assert abs(float(unmixed["seat_1"].median().item()) - 4.5) < 0.25
    assert abs(float(unmixed["seat_2"].median().item()) - 3.2) < 0.25

    # 2. Standard FFT path (`vocoder=False`) with custom_angle & delay compensation
    fft_rect = generate_fft_features(movie, normalize_histogram=False)
    q_std = query_fft_features(
        fft_rect,
        carrier_index=0,
        min_freq_mhz=20.0,
        vocoder=False,
        return_lock_in=True,
        phase_mode="custom_angle",
        phase_offset_deg=-36.0,
        return_lock_in_phase=True,
    )
    mine_lag_std = float(torch.rad2deg(q_std["lock_in_phase"][2]).median().item())
    assert abs(mine_lag_std - (-36.0)) < 1.5
    # Verify custom_angle projection matches manual X*cos(-36) + Y*sin(-36)
    th = math.radians(-36.0)
    expected_proj = q_std["lock_in_x"] * math.cos(th) + q_std["lock_in_y"] * math.sin(th)
    assert torch.allclose(q_std["lock_in"], expected_proj, atol=1e-4)


def test_fft_spatial_lock_in_suppresses_rayleigh_noise_floor():
    # Pure noise on Ch1 (zero signal) + strong traveling wave on Ch0 (MinD) across a 32x32 cell mask
    movie, _ = _make_dual_seat_movie(
        T=128,
        H=32,
        W=32,
        dt_s=2.0,
        freq_hz=16.0 / (128.0 * 2.0),
        a_front=0.0,
        a_back=0.0,
        noise_std=3.0,
        seed=42,
    )
    fft_raw = generate_fft_features(movie, normalize_histogram=False)
    q = query_fft_features(
        fft_raw,
        carrier_index=0,
        min_freq_mhz=20.0,
        return_lock_in=True,
        phase_mode="dual_phase",
        return_lock_in_phase=True,
    )
    masks = {"all": torch.ones((32, 32), dtype=torch.int64)}
    cell_stats = cs.extract_single_cell_data(masks, q, spatial_weight="carrier")["all"]

    # Phase-unaware mean pixel amplitude has a large positive Rayleigh noise pedestal;
    # Spatial Lock-In pools signed (X, Y) over 1024 pixels first -> ~32x lower noise floor!
    unaware_ch1 = float(cell_stats["queried_amplitude"][1, 1].item())
    spatial_li_ch1 = float(cell_stats["lock_in"][1, 1].item())
    assert spatial_li_ch1 < 0.2 * unaware_ch1


def test_cwt_and_stft_custom_angle_lock_in():
    movie, _ = _make_dual_seat_movie(
        T=96,
        H=8,
        W=8,
        dt_s=2.0,
        freq_hz=0.05,
        a_front=0.0,
        a_back=5.0,
        theta_back_deg=-35.0,
    )
    from cellstream.cwt.utils import generate_cwt_image_cellstreams
    from cellstream.stft.utils import generate_stft_image_cellstreams

    co = {0: ["amp", "lock_in", "lock_in_x", "lock_in_y"], 1: ["lock_in", "lock_in_x", "lock_in_y"]}
    cwt_res = generate_cwt_image_cellstreams(
        movie,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        carrier_channel=0,
        channel_outputs=co,
        phase_mode="custom_angle",
        phase_offset_deg=-35.0,
        lock_in_smooth_frames=3,
        normalize_histogram=False,
        mean_center=True,
    )
    assert "lock_in" in cwt_res[1]
    assert float(cwt_res[1]["lock_in"].mean().item()) > 0.0

    stft_res = generate_stft_image_cellstreams(
        movie,
        n_fft=32,
        hop_length=4,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        carrier_channel=0,
        channel_outputs=co,
        phase_mode="custom_angle",
        phase_offset_deg=-35.0,
        lock_in_smooth_frames=1,
        normalize_histogram=False,
        mean_center=True,
    )
    assert "lock_in" in stft_res[1]
    assert float(stft_res[1]["lock_in"].mean().item()) > 0.0
