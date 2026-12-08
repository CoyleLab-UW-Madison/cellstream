import math
import numpy as np
import torch

import cellstream as cs


def _make_migrating_2d_movie(T: int = 240, H: int = 40, W: int = 40, dt_s: float = 2.0, seed: int = 11):
    """Two oscillating cells migrating slowly across the FOV with distinct FM barcodes (22 mHz vs 44 mHz)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float32) * dt_s
    img = rng.normal(0.0, 0.25, size=(T, 2, H, W)).astype(np.float32) + 50.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    for ti in range(T):
        frac = ti / float(max(1, T - 1))
        # Cell A moves rightwards at 22 mHz
        cy_a, cx_a = 12.0, 10.0 + 10.0 * frac
        ma = ((yy - cy_a) ** 2 + (xx - cx_a) ** 2) <= 4.2**2
        va = 12.0 * math.sin(2.0 * math.pi * 0.022 * float(t[ti]))
        img[ti, 0, ma] += va
        img[ti, 1, ma] += 0.8 * va

        # Cell B moves leftwards at 44 mHz
        cy_b, cx_b = 28.0, 30.0 - 10.0 * frac
        mb = ((yy - cy_b) ** 2 + (xx - cx_b) ** 2) <= 4.2**2
        vb = 12.0 * math.sin(2.0 * math.pi * 0.044 * float(t[ti]))
        img[ti, 0, mb] += vb
        img[ti, 1, mb] += 0.8 * vb

    meta = {
        "dt_s": dt_s,
        "voxel_um": {"z": None, "y": 1.0, "x": 1.0},
        "channel_names": ["MinD", "Cargo"],
    }
    return cs.CellStreamTensor(torch.from_numpy(img), metadata=meta)


def test_segment_fm_barcodes_timeseries_and_track_into_cwt():
    img = _make_migrating_2d_movie(T=240, H=40, W=40, dt_s=2.0)

    win_masks, info = cs.segment_fm_barcodes_timeseries(
        img,
        window_frames=80,
        step_frames=40,
        carrier_channel=0,
        min_freq_mhz=10.0,
        max_freq_mhz=80.0,
        min_area_px=12,
        z_thresh=4.0,
        device="cpu",
    )
    assert win_masks.ndim == 3
    assert win_masks.shape[0] == len(info["window_bounds"])
    assert win_masks.shape[1:] == (40, 40)

    tracks_full, tracks_df = cs.track_fm_barcodes(
        win_masks,
        info,
        max_disp_px=15.0,
        max_df_mhz=4.0,
        expand_to_frames=len(img),
        min_track_windows=2,
    )
    assert tracks_full.shape == (240, 40, 40)
    assert len(tracks_df) == 2
    freqs_sorted = sorted(tracks_df["freq_med_mhz"].tolist())
    assert abs(freqs_sorted[0] - 22.0) < 1.5
    assert abs(freqs_sorted[1] - 44.0) < 1.5
    assert (tracks_df["alive_frac"] >= 0.8).all()

    # Feed expanded (T, Y, X) tracks directly into cs.cwt
    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        img,
        masks=tracks_full,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in"]},
        min_freq_mhz=12.0,
        max_freq_mhz=65.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
    )
    assert set(df_cwt["cell_id"].unique()) >= {1, 2}
    sub_li = df_cwt[(df_cwt["cell_id"] == 1) & (df_cwt["channel"] == "Cargo") & (df_cwt["feature"] == "lock_in")]
    assert float(sub_li["mean"].median()) > 2.0


def test_segment_fm_barcodes_timeseries_from_stft_dict():
    img = _make_migrating_2d_movie(T=180, H=32, W=32, dt_s=2.0)
    stft_feats = cs.stft.generate_stft_image_cellstreams(
        img,
        n_fft=64,
        hop_length=32,
        carrier_channel=0,
        channel_names="auto",
        channel_outputs={0: ["amp", "freq", "z_score"]},
        min_freq_mhz=10.0,
        max_freq_mhz=80.0,
        blocks=2,
        normalize_histogram=False,
        mean_center=True,
        use_gpu=False,
    )
    win_masks, info = cs.segment_fm_barcodes_timeseries(
        stft_feats,
        carrier_channel=0,
        min_area_px=8,
        z_thresh=2.5,
    )
    assert win_masks.ndim == 3
    assert win_masks.shape[1:] == (32, 32)
    assert int(win_masks.max()) >= 1


def test_track_fm_barcodes_fm_crossing_gap_closing_and_nodal_coalescence():
    # Construct 5 synthetic 2D windows (40x40):
    # - Cell 1 (20 mHz) moves right across center; drops out in window 2 (gap closing!)
    # - Cell 2 (45 mHz) moves left across center, passes right next to Cell 1, AND splits at a nodal waist in window 3!
    H, W = 40, 40
    yy, xx = np.mgrid[0:H, 0:W]
    w_masks = []
    w_freqs = []

    c1_pos = [(20, 12), (20, 18), None, (20, 26), (20, 31)]
    c2_pos = [(20, 30), (20, 24), (20, 19), (20, 14), (20, 9)]

    for wi in range(5):
        lbl = np.zeros((H, W), dtype=np.int32)
        fmap = np.full((H, W), np.nan, dtype=np.float32)
        next_id = 1
        if c1_pos[wi] is not None:
            cy, cx = c1_pos[wi]
            m1 = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 3.5**2
            lbl[m1] = next_id
            fmap[m1] = 20.0 + 0.3 * wi  # slight slow FM drift
            next_id += 1

        cy2, cx2 = c2_pos[wi]
        m2 = ((yy - cy2) ** 2 + (xx - cx2) ** 2) <= 3.8**2
        if wi == 3:
            # Simulate standing-wave nodal line pinching Cell 2 into two adjacent halves at same 45 mHz
            m2_left = m2 & (xx < cx2)
            m2_right = m2 & (xx > cx2)
            lbl[m2_left] = next_id
            fmap[m2_left] = 45.0
            next_id += 1
            lbl[m2_right] = next_id
            fmap[m2_right] = 45.2
            next_id += 1
        else:
            lbl[m2] = next_id
            fmap[m2] = 45.0
            next_id += 1

        w_masks.append(lbl)
        w_freqs.append(fmap)

    tracked, df = cs.track_fm_barcodes(
        w_masks,
        w_freqs,
        window_times_s=[0, 100, 200, 300, 400],
        max_disp_px=12.0,
        max_df_mhz=4.0,
        max_gap_windows=2,
        coalesce_nodal_splits=True,
        coalesce_df_mhz=1.5,
        coalesce_dilate_px=2,
    )
    # Must yield exactly 2 tracks (no swap on crossing, gap closed in w=2, nodal split coalesced in w=3)
    assert len(df) == 2
    assert tracked.shape == (5, H, W)
    # Window 3 must have ONLY the 2 track IDs (nodal twin merged into Cell 2's track!)
    assert set(int(v) for v in torch.unique(tracked[3]).tolist() if v > 0) == {1, 2}
    t_low = df.loc[df["freq_med_mhz"].idxmin()]
    t_high = df.loc[df["freq_med_mhz"].idxmax()]
    assert t_low["n_windows"] == 4  # seen in w=0,1,3,4
    assert t_high["n_windows"] == 5  # seen in all 5 windows


def test_track_fm_barcodes_3d_volumetric():
    # 3 windows of 3D (Z=6, H=24, W=24) with 2 moving 3D domains
    Z, H, W = 6, 24, 24
    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W]
    w_masks, w_freqs = [], []
    for wi in range(3):
        lbl = np.zeros((Z, H, W), dtype=np.int32)
        fmap = np.full((Z, H, W), np.nan, dtype=np.float32)
        m1 = ((zz - 2) ** 2 + ((yy - (8 + wi)) / 2.5) ** 2 + ((xx - 8) / 2.5) ** 2) <= 1.2
        m2 = ((zz - 4) ** 2 + ((yy - 16) / 2.5) ** 2 + ((xx - (16 - wi)) / 2.5) ** 2) <= 1.2
        lbl[m1] = 1
        fmap[m1] = 24.0
        lbl[m2] = 2
        fmap[m2] = 39.0
        w_masks.append(lbl)
        w_freqs.append(fmap)

    tracked, df = cs.track_fm_barcodes(
        w_masks,
        w_freqs,
        window_times_s=[0.0, 60.0, 120.0],
        voxel_um=(2.5, 0.8, 0.8),
        max_disp_um=10.0,
        max_df_mhz=4.0,
    )
    assert tracked.shape == (3, Z, H, W)
    assert len(df) == 2
    assert "disp_3d_um" in df.columns
    assert (df["n_windows"] == 3).all()
