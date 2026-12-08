import math
import numpy as np
import torch
import pytest

import cellstream as cs


def _make_dual_channel_movie(
    T: int = 160,
    H: int = 16,
    W: int = 16,
    dt_s: float = 2.0,
    f1_mhz: float = 26.7,
    f2_mhz: float = 41.3,
    phase_lag_rad: float = 0.4,
    channel_delays_s=(0.0, 0.5),
    ch1_amp: float = 1.0,
    noise_std: float = 0.02,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    t_ch0 = np.arange(T, dtype=np.float32) * dt_s + float(channel_delays_s[0])
    t_ch1 = np.arange(T, dtype=np.float32) * dt_s + float(channel_delays_s[1])

    img = rng.normal(0.0, noise_std, size=(T, 2, H, W)).astype(np.float32) + 100.0
    masks = np.zeros((H, W), dtype=np.int64)
    masks[2:7, 2:7] = 1
    masks[9:14, 9:14] = 2

    # Cell 1: off-bin frequency f1_mhz + linear photobleaching trend
    trend = np.linspace(20.0, 0.0, T, dtype=np.float32)[:, None, None]
    w1_c0 = 10.0 * np.sin(2.0 * math.pi * (f1_mhz / 1000.0) * t_ch0)[:, None, None]
    w1_c1 = (10.0 * ch1_amp) * np.sin(2.0 * math.pi * (f1_mhz / 1000.0) * t_ch1 + phase_lag_rad)[:, None, None]
    img[:, 0, 2:7, 2:7] += trend + w1_c0
    img[:, 1, 2:7, 2:7] += trend + w1_c1

    # Cell 2: off-bin frequency f2_mhz
    w2_c0 = 10.0 * np.sin(2.0 * math.pi * (f2_mhz / 1000.0) * t_ch0)[:, None, None]
    w2_c1 = (10.0 * ch1_amp) * np.sin(2.0 * math.pi * (f2_mhz / 1000.0) * t_ch1 + phase_lag_rad)[:, None, None]
    img[:, 0, 9:14, 9:14] += w2_c0
    img[:, 1, 9:14, 9:14] += w2_c1

    meta = {
        "dt_s": dt_s,
        "voxel_um": {"z": None, "y": 0.65, "x": 0.65},
        "channel_names": ["MinD", "Cargo"],
        "channel_delays_s": list(channel_delays_s),
    }
    tensor = cs.CellStreamTensor(torch.from_numpy(img), metadata=meta)
    return tensor, torch.from_numpy(masks)


def test_cellstream_tensor_slicing_preserves_metadata_across_fft_and_cwt():
    img, masks = _make_dual_channel_movie(T=120, dt_s=2.0, channel_delays_s=(0.0, 0.4))
    pre = img[:60]
    post = img[60:]
    strided = img[::2]
    crop = img[:, :, 1:15, 1:15]

    assert isinstance(pre, cs.CellStreamTensor)
    assert pre.dt_s == pytest.approx(2.0)
    assert post.dt_s == pytest.approx(2.0)
    assert pre.metadata.sizes["T"] == 60
    assert post.metadata.sizes["T"] == 60
    assert strided.dt_s == pytest.approx(4.0)
    assert crop.metadata.sizes["Y"] == 14 and crop.metadata.sizes["X"] == 14
    assert pre.channel_names == ["MinD", "Cargo"]
    assert pre.channel_delays_s == [0.0, 0.4]

    df_pre = cs.fft.process_image_cellstreams(pre, masks=masks, channel_names="auto", vocoder=True, min_freq_mhz=10.0, max_freq_mhz=80.0)
    assert "MinD_frequencies_mhz_mean" in df_pre.columns
    c1 = df_pre[df_pre["cell_id"] == 1].iloc[0]
    assert abs(c1["MinD_frequencies_mhz_mean"] - 26.7) < 0.35


def test_fft_vocoder_subbin_precision_and_delay_compensation():
    # T=160, dt=2s -> df = 3.125 mHz; 26.7 mHz sits ~halfway between bins 8 (25.0) and 9 (28.125)!
    img, masks = _make_dual_channel_movie(
        T=160, dt_s=2.0, f1_mhz=26.7, f2_mhz=41.3, phase_lag_rad=0.45, channel_delays_s=(0.0, 0.5)
    )

    # 1) Direct process_image_cellstreams(..., vocoder=True)
    df_voc = cs.fft.process_image_cellstreams(
        img,
        masks=masks,
        carrier_index=0,
        channel_names="auto",
        min_freq_mhz=10.0,
        max_freq_mhz=80.0,
        vocoder=True,
    )
    c1 = df_voc[df_voc["cell_id"] == 1].iloc[0]
    c2 = df_voc[df_voc["cell_id"] == 2].iloc[0]
    assert abs(c1["MinD_frequencies_mhz_mean"] - 26.7) < 0.15
    assert abs(c2["MinD_frequencies_mhz_mean"] - 41.3) < 0.15
    # Delay-compensated phase difference should recover ~0.45 rad (not 0.45 + 2*pi*f*0.5)
    assert abs(c1["Cargo_queried_phase_difference_mean"] - 0.45) < 0.12
    assert c1["MinD_queried_z_score_mean"] > 8.0

    # 2) Precomputed generate_fft_features (with detrend + hann) -> query_fft_features(..., vocoder=True)
    fft_f = cs.fft.generate_fft_features(
        img,
        normalize_histogram=False,
        detrend_degree=1,
        window="hann",
        min_freq_mhz=10.0,
        max_freq_mhz=80.0,
    )
    qf_lp = cs.fft.query_fft_features(fft_f, carrier_index=0, vocoder=True)
    assert qf_lp["_attrs"]["vocoder"] is True
    assert qf_lp["_attrs"]["vocoder_mode"] == "log_parabolic_cfar"
    f_c1_lp = float(qf_lp["frequencies_mhz"][0, 2:7, 2:7].median())
    assert abs(f_c1_lp - 26.7) < 0.35

    # 3) query_fft_features(..., vocoder=True, image=img) triggers full 2-subwindow Phase Vocoder
    qf_2s = cs.fft.query_fft_features(fft_f, carrier_index=0, vocoder=True, image=img)
    assert qf_2s["_attrs"]["vocoder_mode"] == "phase_vocoder_2subwin"
    f_c1_2s = float(qf_2s["frequencies_mhz"][0, 2:7, 2:7].median())
    assert abs(f_c1_2s - 26.7) < 0.15


def test_fft_and_cwt_epoch_dict_input_with_static_and_tracked_masks():
    pre, masks = _make_dual_channel_movie(T=80, dt_s=2.0, f1_mhz=25.0, f2_mhz=40.0, ch1_amp=0.05, seed=1)
    post, _ = _make_dual_channel_movie(T=80, dt_s=2.0, f1_mhz=25.0, f2_mhz=40.0, ch1_amp=1.0, seed=2)

    # Tracked 3D mask spanning full T_pre + T_post = 160 frames
    tracks_160 = masks.unsqueeze(0).repeat(160, 1, 1)

    df_fft = cs.fft.process_image_cellstreams(
        {"pre": pre, "post": post},
        masks=masks,
        carrier_index=0,
        channel_names="auto",
        min_freq_mhz=10.0,
        max_freq_mhz=80.0,
        vocoder=True,
    )
    assert list(df_fft["epoch"].unique()) == ["pre", "post"]
    pre_amp = df_fft[(df_fft["epoch"] == "pre") & (df_fft["cell_id"] == 1)]["Cargo_queried_amplitude_mean"].iloc[0]
    post_amp = df_fft[(df_fft["epoch"] == "post") & (df_fft["cell_id"] == 1)]["Cargo_queried_amplitude_mean"].iloc[0]
    assert post_amp > 5.0 * pre_amp

    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        {"pre": pre, "post": post},
        masks=tracks_160,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in"]},
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
    )
    assert set(df_cwt["epoch"].unique()) == {"pre", "post"}
    assert df_cwt["frame"].min() == 0 and df_cwt["frame"].max() == 159
    sub = df_cwt[(df_cwt["cell_id"] == 1) & (df_cwt["channel"] == "Cargo") & (df_cwt["feature"] == "lock_in")]
    pre_li = sub[sub["epoch"] == "pre"]["mean"].median()
    post_li = sub[sub["epoch"] == "post"]["mean"].median()
    assert post_li > 5.0 * pre_li


def test_cwt_split_at_prevents_cross_seam_wavelet_bleed_and_auto_gap():
    T = 160
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    rng = np.random.default_rng(7)
    img = rng.normal(0.0, 0.02, size=(T, 2, 12, 12)).astype(np.float32) + 100.0
    masks = np.zeros((12, 12), dtype=np.int64)
    masks[2:10, 2:10] = 1

    # Carrier oscillates continuously at 30 mHz; cargo is ZERO before frame 80, turns ON strongly at frame 80
    carrier = 10.0 * np.sin(2.0 * math.pi * 0.030 * t)
    cargo = np.where(np.arange(T) >= 80, 12.0 * np.sin(2.0 * math.pi * 0.030 * t + 0.3), 0.0)
    img[:, 0, 2:10, 2:10] += carrier[:, None, None]
    img[:, 1, 2:10, 2:10] += cargo[:, None, None]

    # Add a huge DC step jump on post frames so unsplit wavelet definitely smears backward across frame 80
    img[80:, 1, :, :] += 80.0
    tensor = cs.CellStreamTensor(torch.from_numpy(img), metadata={"dt_s": dt_s, "channel_names": ["MinD", "Cargo"]})

    df_unsplit = cs.cwt.process_cwt_image_cellstreams(
        tensor,
        masks=masks,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
    )
    df_split = cs.cwt.process_cwt_image_cellstreams(
        tensor,
        masks=masks,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
        split_at=80,
    )

    u_pre_edge = df_unsplit[
        (df_unsplit["cell_id"] == 1)
        & (df_unsplit["channel"] == "Cargo")
        & (df_unsplit["feature"] == "lock_in")
        & (df_unsplit["frame"].between(70, 79))
    ]["mean"].max()
    s_pre_edge = df_split[
        (df_split["cell_id"] == 1)
        & (df_split["channel"] == "Cargo")
        & (df_split["feature"] == "lock_in")
        & (df_split["frame"].between(70, 79))
    ]["mean"].max()
    s_post = df_split[
        (df_split["cell_id"] == 1)
        & (df_split["channel"] == "Cargo")
        & (df_split["feature"] == "lock_in")
        & (df_split["frame"].between(95, 145))
    ]["mean"].median()

    assert s_pre_edge < 0.25 * u_pre_edge
    assert s_post > 10.0 * max(s_pre_edge, 1e-4)

    # Also test split_at="auto" detecting the DC/pipetting step jump and excising gap frames to NaN
    df_auto = cs.cwt.process_cwt_image_cellstreams(
        tensor,
        masks=masks,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
        split_at="auto",
    )
    auto_cargo = df_auto[
        (df_auto["cell_id"] == 1) & (df_auto["channel"] == "Cargo") & (df_auto["feature"] == "lock_in")
    ]
    assert auto_cargo["mean"].isna().any()  # excised pipetting gap frames are NaN
    assert auto_cargo[auto_cargo["frame"].between(95, 145)]["mean"].median() > 2.0
