import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch

import cellstream as cs


def test_coupling_spatial_lock_in_recovers_intracellular_traveling_waves(tmp_path):
    """
    Demonstrate directly why pixel-level Spatial Lock-In (`coupling_mode='spatial_lock_in'`)
    rescues intracellular traveling waves that 1D whole-cell averaging (`coupling_mode='soma_trace'`)
    cancels out!
    """
    T, C, H, W = 72, 2, 24, 24
    dt_s = 3.0
    t = np.arange(T, dtype=np.float32) * dt_s
    freq_hz = 0.030  # 30 mHz

    masks = np.zeros((H, W), dtype=np.uint16)
    masks[2:18, 2:18] = 1  # Large 16x16 cell spanning an exact full 2*pi traveling-wave wavelength!
    masks[19:23, 19:23] = 2  # NONOSC cell

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Spatial wave phase spans exactly [0, 2*pi) across x in [2, 18) -> soma mean of sin(wt - kx) == 0!
    kx = (2.0 * math.pi / 16.0) * (xx - 2.0)

    arr = np.full((T, C, H, W), 100.0, dtype=np.float32)
    m1 = masks == 1
    phase_grid = 2.0 * math.pi * freq_hz * t[:, None, None] - kx[None, :, :]
    carrier_wave = 20.0 * np.sin(phase_grid)
    post_on = (np.arange(T, dtype=np.float32) >= 36)[:, None, None]
    cargo_wave = 14.0 * np.sin(phase_grid + 0.6) * post_on

    arr[:, 0, m1] += carrier_wave[:, m1]
    arr[:, 1, m1] += cargo_wave[:, m1]

    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    fp = img_dir / "traveling_wave.ome.tif"
    tifffile.imwrite(str(fp), arr, ome=True, metadata={"axes": "TCYX", "TimeIncrement": dt_s, "TimeIncrementUnit": "s"})
    tifffile.imwrite(str(mask_dir / "traveling_wave_masks.tif"), masks)

    res_lockin = cs.workflows.run_carrier_coupling_workflow(
        img_dir,
        masks_directory=mask_dir,
        output=tmp_path / "out_lockin",
        carrier_channel=0,
        signal_channels=[1],
        channel_names=["MinD", "Cargo"],
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        coupling_mode="spatial_lock_in",
        register=False,
        auto_detect_perturbation=False,
        pre_end_frame=34,
        post_start_frame=38,
        device="cpu",
    )
    res_soma = cs.workflows.run_carrier_coupling_workflow(
        img_dir,
        masks_directory=mask_dir,
        output=tmp_path / "out_soma",
        carrier_channel=0,
        signal_channels=[1],
        channel_names=["MinD", "Cargo"],
        min_freq_mhz=12.0,
        max_freq_mhz=60.0,
        coupling_mode="soma_trace",
        register=False,
        auto_detect_perturbation=False,
        pre_end_frame=34,
        post_start_frame=38,
        device="cpu",
    )

    c1_li = res_lockin["metrics_df"][res_lockin["metrics_df"]["cell_id"] == 1].iloc[0]
    c1_sm = res_soma["metrics_df"][res_soma["metrics_df"]["cell_id"] == 1].iloc[0]

    assert c1_li["Cargo_responder"] == True  # noqa: E712
    assert c1_li["Cargo_peak_dk"] > 0.35
    # Under 1D soma averaging, the exact full-wavelength traveling wave cancels to ~0 carrier & ~0 coupling!
    assert c1_sm["pre_carrier_amp_med"] < 1e-3
    assert c1_li["pre_carrier_amp_med"] > 5.0


def test_core_promoted_helpers_and_workflow_compat_shims(tmp_path):
    # 1. Core extract_roi_timeseries (2D static, 2D+T tracked, 5D volumetric, and as_dataframe=True)
    img_4d = cs.CellStreamTensor(
        torch.ones((10, 2, 12, 12), dtype=torch.float32) * 5.0,
        metadata={"dt_s": 2.0, "channel_names": ["MinD", "Cargo"]},
    )
    img_4d[:, 1, 2:6, 2:6] = 12.0
    m2d = torch.zeros((12, 12), dtype=torch.int64)
    m2d[2:6, 2:6] = 1
    m2d[7:10, 7:10] = 2

    cids, traces, sizes, centroids = cs.extract_roi_timeseries(img_4d, m2d)
    assert cids == [1, 2]
    assert traces.shape == (2, 2, 10)
    assert np.allclose(traces[0, 1], 12.0)

    df_roi = cs.extract_roi_timeseries(img_4d, m2d.unsqueeze(0).repeat(10, 1, 1), channel_names="auto", as_dataframe=True)
    assert set(df_roi["channel"].unique()) == {"MinD", "Cargo"}
    assert "time_s" in df_roi.columns

    vol_5d = torch.ones((6, 3, 2, 8, 8), dtype=torch.float32) * 3.0
    m3d = torch.zeros((3, 8, 8), dtype=torch.int64)
    m3d[:, 1:4, 1:4] = 1
    cids3, tr3, vox3, cen3 = cs.extract_roi_timeseries(vol_5d, m3d)
    assert cids3 == [1] and tr3.shape == (1, 2, 6) and cen3.shape == (1, 3)

    # 2. Core discover_image_and_mask_pairs & compute_mask_geometry
    img_dir = tmp_path / "fovs"
    msk_dir = tmp_path / "msks"
    img_dir.mkdir()
    msk_dir.mkdir()
    tifffile.imwrite(str(img_dir / "well1.tif"), np.zeros((4, 1, 8, 8), dtype=np.float32))
    tifffile.imwrite(str(msk_dir / "well1_masks.tif"), np.ones((8, 8), dtype=np.uint16))
    pairs = cs.discover_image_and_mask_pairs(img_dir, msk_dir)
    assert len(pairs) == 1 and pairs[0][1] is not None

    geom_df = cs.compute_mask_geometry(pd.DataFrame({"cell_id": [1, 2]}), m2d)
    assert {"area_px", "perimeter_crofton_px", "circularity", "centroid_y", "centroid_x"}.issubset(geom_df.columns)

    # 3. Backwards-compatible shims for relocated workflow functions & top-level __getattr__
    assert callable(cs.rasterize_dmd_rois)
    assert callable(cs.compute_piecewise_coupled_cwt)
    assert callable(cs.save_volumetric_showcase_card)
    assert callable(cs.workflows.run_stemcell_manifold_workflow)
    assert callable(cs.workflows.classify_fm_states_and_slow_mod)
    assert callable(cs.manifolds.classify_fm_states_and_slow_mod)
    assert callable(cs.compartments.partition_dmd_zones)
    assert callable(cs.compartments.compute_spatial_coherence_and_geometry)
    assert callable(cs.spectral.compute_piecewise_coupled_cwt)
    assert "rasterize_dmd_rois" not in cs.__all__
    assert "compute_piecewise_coupled_cwt" not in cs.__all__


def test_viz_2d_notebook_plotters_render_cleanly():
    H, W = 32, 32
    fmap = np.full((H, W), 28.0, dtype=np.float32)
    zmap = np.zeros((H, W), dtype=np.float32)
    masks = np.zeros((H, W), dtype=np.int32)
    masks[4:14, 4:14] = 1
    masks[16:26, 16:26] = 2
    fmap[masks == 1] = 22.5
    fmap[masks == 2] = 44.0
    zmap[masks > 0] = 8.0

    fig1, ax1 = cs.plot_fm_barcode(fmap, z_map=zmap, masks=masks, pixel_um=0.65, title="Test FM")
    assert fig1 is not None and ax1 is not None
    plt.close(fig1)

    # Kymograph from both DataFrame and ndarray
    rows = []
    for cid in (0, 1, 2, 3):
        for fr in range(20):
            rows.append(
                {"cell_id": cid, "frame": fr, "time_s": fr * 2.0, "channel": "Cargo", "feature": "lock_in", "mean": float(cid) * (1.0 if fr >= 10 else 0.1)}
            )
    df_k = pd.DataFrame(rows)
    fig2, (ax_k, ax_t) = cs.plot_trace_kymograph(df_k, channel="Cargo", feature="lock_in", split_at_s=20.0, title="Test Kymo")
    assert fig2 is not None and ax_k is not None and ax_t is not None
    plt.close(fig2)

    # Manifold portrait with fitted manifold
    rng = np.random.default_rng(0)
    d_vals = rng.uniform(100, 500, 40)
    e_vals = rng.uniform(100, 500, 40)
    f_vals = 20.0 + 0.04 * e_vals - 0.02 * d_vals
    df_m = pd.DataFrame({"D_mean": d_vals, "E_mean": e_vals, "freq_mhz_mean": f_vals})
    man = cs.manifolds.fit_reference_manifold(df_m, bins=10)
    fig3, ax3 = cs.plot_manifold_portrait(df_m, manifold=man, title="Test Manifold")
    assert fig3 is not None and ax3 is not None
    plt.close(fig3)
