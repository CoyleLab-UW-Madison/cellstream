"""
Tests for nuclear-localized wave analysis & general boundary-shell add-ons:
  1. Pure-PyTorch `savgol_smooth_1d` / `savgol_detrend_1d` numerical parity with SciPy
     (`mode='interp'`) and suppression of `padtype='reflect'` photobleaching edge hooks in CWT.
  2. Foreground-masked CWT (`fg_mask`, `fg_only`, `fg_stride`), multi-compartment
     `masks: dict[str, Tensor]` single-pass CWT, and exact `1:1` OLS `lock_in_coupling_pct`.
  3. Exact `1:1` OLS carrier-weighted slope recovery in `compute_spatial_lock_in_coupling`
     under spatially varying carrier wave amplitude.
  4. Debris-immune `log1p`-consensus registration (`compute_log_consensus_shifts`) +
     `compute_shift_band_rms_px` vs. 25,000-ADU floating debris.
  5. Timestamp-agnostic hardware PFS Z-slew seam detection (`detect_pfs_zslew_gap`,
     `detect_perturbation_seam`, and `split_at='auto'` metadata integration).
  6. General signed-distance `build_boundary_shells`, `build_erosion_cascade` (`fallback=False`
     guardrail), `build_nuclear_compartments` (`fallback_core_px` rescue), `compute_boundary_profile`,
     and `compute_compartment_qc_metrics`.
  7. Seam-aware `extract_cell_inspector_trace_bank` (`align_mode='time_shift'`, `return_delay_map=True`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal as sp_sig
import torch

import cellstream as cs
from cellstream.workflows.coupling import compute_spatial_lock_in_coupling


def test_savgol_pytorch_matches_scipy_interp_and_eliminates_cwt_bleach_hook():
    """Verify pure-PyTorch SavGol matches scipy `mode='interp'` and kills post-split reflect cusps."""
    rng = np.random.default_rng(19)
    traces_np = rng.normal(0.0, 4.0, size=(8, 3, 140)).astype(np.float32)
    t_ax = np.linspace(0.0, 1.0, 140, dtype=np.float32)
    traces_np += (800.0 * np.exp(-1.4 * t_ax))[None, None, :]

    tr_t = torch.from_numpy(traces_np)
    sm_torch = cs.savgol_smooth_1d(tr_t, window_frames=41, polyorder=2, dim=-1).numpy()
    sm_scipy = sp_sig.savgol_filter(traces_np, window_length=41, polyorder=2, axis=-1, mode="interp")
    np.testing.assert_allclose(sm_torch, sm_scipy, rtol=1e-4, atol=1e-3)

    # Also test non-trailing dimension (dim=0)
    sm_dim0 = cs.savgol_smooth_1d(tr_t.permute(2, 1, 0), window_frames=41, polyorder=2, dim=0).permute(2, 1, 0).numpy()
    np.testing.assert_allclose(sm_dim0, sm_scipy, rtol=1e-4, atol=1e-3)

    # Simulate a 2-channel POST segment (240 frames, dt = 2.0 s) with strong exponential photobleaching
    # in BOTH carrier (ch0) and UNCOUPLED reporter (ch1 = pure photobleach, ZERO carrier wave!).
    # Under scalar mean_center=True + padtype="reflect", the reflected bleach slope cusp at frame 0
    # creates a spurious in-phase lock-in hook; detrend="savgol" removes it completely.
    T = 240
    dt_s = 2.0
    t_s = np.arange(T, dtype=np.float32) * dt_s
    bleach = 1200.0 * np.exp(-t_s / 500.0)
    carrier_wave = 90.0 * np.cos(2.0 * math.pi * 0.025 * t_s)  # 25 mHz (40 s period)

    img = np.zeros((T, 2, 10, 10), dtype=np.float32) + 500.0
    mask = np.zeros((10, 10), dtype=np.int32)
    mask[2:8, 2:8] = 1
    img[:, 0, 2:8, 2:8] += (bleach + carrier_wave)[:, None, None]
    img[:, 1, 2:8, 2:8] += (1.5 * bleach)[:, None, None]  # ZERO 25 mHz wave in channel 1!

    df_mean = cs.cwt.process_cwt_image_cellstreams(
        torch.from_numpy(img),
        masks=mask,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        dt_s=dt_s,
        min_freq_mhz=12.0,
        max_freq_mhz=55.0,
        wavelet=("morlet", {"mu": 6.0}),
        normalize_histogram=False,
        mean_center=True,
        phase_mode="in_phase",
    )
    df_sg = cs.cwt.process_cwt_image_cellstreams(
        torch.from_numpy(img),
        masks=mask,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in"]},
        dt_s=dt_s,
        min_freq_mhz=12.0,
        max_freq_mhz=55.0,
        wavelet=("morlet", {"mu": 6.0}),
        normalize_histogram=False,
        mean_center=False,
        detrend="savgol",
        detrend_window_s=110.0,
        phase_mode="in_phase",
    )

    hook_mean = float(
        df_mean[(df_mean["cell_id"] == 1) & (df_mean["channel"] == 1) & (df_mean["frame"] < 20)]["mean"].abs().max()
    )
    hook_sg = float(
        df_sg[(df_sg["cell_id"] == 1) & (df_sg["channel"] == 1) & (df_sg["frame"] < 20)]["mean"].abs().max()
    )
    car_sg = float(
        df_sg[(df_sg["cell_id"] == 1) & (df_sg["channel"] == 0) & (df_sg["frame"].between(40, 200))]["mean"].median()
    )
    assert hook_sg < 0.15 * hook_mean
    assert hook_sg < 2.0
    assert car_sg > 60.0  # 25 mHz carrier amplitude is preserved unattenuated


def test_foreground_cwt_fastpath_multimask_and_ols_coupling_pct():
    """Verify foreground-only CWT matches full-FOV bit-for-bit, supports mask dicts, and recovers 1:1 OLS slope."""
    T = 120
    dt_s = 2.0
    t_s = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:32, 0:32]
    rr = np.hypot(yy - 16.0, xx - 16.0)

    whole_mask = (rr <= 10.0).astype(np.int32)
    core_mask = (rr <= 5.0).astype(np.int32)
    # Spatially inhomogeneous carrier wave amplitude (strong in outer ring, 4x weaker in center)
    # with exact 0.35x linear coupling slope everywhere: X_reporter(p, t) = 0.35 * X_carrier(p, t).
    amp_map = np.where(rr <= 5.0, 30.0, 120.0).astype(np.float32)
    theta = np.arctan2(yy - 16.0, xx - 16.0).astype(np.float32)
    wave = np.cos(2.0 * math.pi * 0.030 * t_s[:, None, None] + theta[None, :, :])

    img = np.zeros((T, 2, 32, 32), dtype=np.float32) + 200.0
    img[:, 0] += amp_map[None, :, :] * wave
    img[:, 1] += (0.35 * amp_map)[None, :, :] * wave
    img_t = torch.from_numpy(img)

    # 1. Exact parity between fg_only=True and fg_only=False on cell_id == 1
    df_full = cs.cwt.process_cwt_image_cellstreams(
        img_t,
        masks=whole_mask,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in", "lock_in_coupling_pct"]},
        dt_s=dt_s,
        min_freq_mhz=15.0,
        max_freq_mhz=50.0,
        normalize_histogram=True,
        fg_only=False,
    )
    df_fg = cs.cwt.process_cwt_image_cellstreams(
        img_t,
        masks=whole_mask,
        carrier_channel=0,
        channel_outputs={0: ["amp"], 1: ["lock_in", "lock_in_coupling_pct"]},
        dt_s=dt_s,
        min_freq_mhz=15.0,
        max_freq_mhz=50.0,
        normalize_histogram=True,
        fg_only=True,
    )
    for feat in ("amp", "lock_in", "lock_in_coupling_pct"):
        v_full = df_full[(df_full["cell_id"] == 1) & (df_full["feature"] == feat)]["mean"].to_numpy()
        v_fg = df_fg[(df_fg["cell_id"] == 1) & (df_fg["feature"] == feat)]["mean"].to_numpy()
        np.testing.assert_allclose(v_fg, v_full, rtol=1e-5, atol=1e-5)

    # 2. Multi-compartment dict + exact 35.0% OLS slope despite 4x spatial carrier gradient
    df_multi = cs.cwt.process_cwt_image_cellstreams(
        img_t,
        masks={"whole": whole_mask, "core": core_mask},
        carrier_channel=0,
        channel_outputs={1: ["lock_in_coupling_pct"]},
        dt_s=dt_s,
        min_freq_mhz=15.0,
        max_freq_mhz=50.0,
        normalize_histogram=False,
        mean_center=True,
        phase_mode="in_phase",
    )
    assert set(df_multi["mask_type"].unique()) == {"whole", "core"}
    for mtype in ("whole", "core"):
        cp_med = float(
            df_multi[
                (df_multi["cell_id"] == 1) & (df_multi["mask_type"] == mtype) & (df_multi["frame"].between(25, 95))
            ]["mean"].median()
        )
        assert cp_med == pytest.approx(35.0, abs=1.2)

    # 3. Verify `compute_spatial_lock_in_coupling` also recovers exact 0.35 OLS ratio (not 1.25x inflated!)
    coup = compute_spatial_lock_in_coupling(
        img_t,
        whole_mask,
        cell_ids=[1],
        dt_s=dt_s,
        carrier_channel=0,
        signal_channels=[1],
        min_freq_mhz=15.0,
        max_freq_mhz=50.0,
        phase_mode="in_phase",
        spatial_weight="carrier",
    )
    ratio_ols = np.median(coup["amp_in_phase"][1][0, 25:95] / coup["carrier_amp"][0, 25:95])
    assert float(ratio_ols) == pytest.approx(0.35, abs=0.015)

    # 4. Direct `fg_mask` support on `query_cwt_block`
    traces_nct = torch.randn(10, 2, 64)
    fg_1d = torch.tensor([1, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=torch.bool)
    res_m = cs.cwt.query_cwt_block(traces_nct, min_scale=4, max_scale=12, fg_mask=fg_1d)
    assert float(res_m[0]["amp"][~fg_1d].abs().max().item()) == 0.0
    assert float(res_m[0]["amp"][fg_1d].abs().max().item()) > 0.0


def test_log_consensus_registration_resists_bright_floating_debris():
    """Verify log1p-consensus registration tracks dim adherent cells despite a 25,000-ADU floater."""
    T, H, W = 48, 96, 96
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(11)

    # 14 stationary/slow-drifting adherent cells (~600 ADU above 100 ADU background)
    centers = rng.uniform(20.0, 76.0, size=(14, 2))
    true_dy = np.linspace(0.0, 3.6, T, dtype=np.float32)
    true_dx = np.linspace(0.0, -2.8, T, dtype=np.float32)

    mov = np.full((T, 2, H, W), 100.0, dtype=np.float32)
    for t in range(T):
        field = np.zeros((H, W), dtype=np.float32)
        for cy, cx in centers:
            d2 = (yy - (cy + true_dy[t])) ** 2 + (xx - (cx + true_dx[t])) ** 2
            field += 650.0 * np.exp(-0.5 * d2 / (3.8**2))
        # Ultra-bright 25,000-ADU detached rounded floater moving rapidly in the OPPOSITE direction
        fy = 32.0 - 0.35 * float(t)
        fx = 30.0 + 0.40 * float(t)
        floater = 25000.0 * np.exp(-0.5 * ((yy - fy) ** 2 + (xx - fx) ** 2) / (4.2**2))
        mov[t, 0] += field + floater
        mov[t, 1] += 0.8 * field + floater
    mov += rng.normal(0.0, 3.0, size=mov.shape).astype(np.float32)

    mov_t = torch.from_numpy(mov)
    shifts_lin = cs.registration.compute_wave_safe_shifts(
        mov_t, reg_channel=0, dt_s=2.0, max_shift_px=25.0, log_compress=False
    ).numpy()
    shifts_log = cs.compute_log_consensus_shifts(
        mov_t, dt_s=2.0, smooth_window_s=34.0, despike_frames=5, max_shift_px=25.0
    ).numpy()

    true_shifts = np.column_stack([-true_dy, -true_dx])
    # Note: phase correlation convention returns (+dy, +dx) matching translation of mov relative to ref
    sign = 1.0 if np.dot(shifts_log[-1], [true_dy[-1], true_dx[-1]]) >= 0 else -1.0
    target_shifts = sign * np.column_stack([true_dy, true_dx])

    err_lin = float(np.max(np.hypot(shifts_lin[:, 0] - target_shifts[:, 0], shifts_lin[:, 1] - target_shifts[:, 1])))
    err_log = float(np.max(np.hypot(shifts_log[:, 0] - target_shifts[:, 0], shifts_log[:, 1] - target_shifts[:, 1])))
    band_rms = cs.compute_shift_band_rms_px(shifts_log, dt_s=2.0)

    assert err_log < 0.45
    assert err_log < 0.25 * err_lin
    assert band_rms < 0.05


def test_timestamp_agnostic_pfs_zslew_seam_detection_and_auto_split():
    """Verify PFS Z-slew seam detector works at arbitrary addition times and ignores untouched controls."""
    T = 400
    dt_s = 2.0
    t_s = np.arange(T, dtype=np.float64) * dt_s

    # Case 1: Untouched flat Z-trace -> None
    z_flat = 4120.0 + 0.05 * np.sin(0.02 * t_s)
    assert cs.detect_pfs_zslew_gap(z_flat, dt_s=dt_s) is None

    # Case 2: Meniscus Z-slew occurring at t = 520 s (frame 260, well away from 5.0 min = 300 s!)
    # lasting ~35 s (17 frames) before settling at +11.5 um plateau
    z_slew = np.full(T, 4120.0, dtype=np.float64)
    slew_mask = t_s >= 520.0
    z_slew[slew_mask] = 4120.0 + 11.5 * (1.0 - np.exp(-(t_s[slew_mask] - 520.0) / 14.0))
    gap = cs.detect_pfs_zslew_gap(z_slew, dt_s=dt_s)
    assert gap is not None
    pre_end, post_start = gap
    assert 245 <= pre_end <= 260
    assert 272 <= post_start <= 305

    # Case 3: End-to-end `split_at="auto"` on a CellStreamTensor with zero optical flash
    # (pure axial Z-slew stored in AcquisitionMetadata.stage_telemetry["z_trace_um"])
    img = torch.ones((T, 1, 6, 6), dtype=torch.float32) * 100.0
    mask = torch.zeros((6, 6), dtype=torch.int32)
    mask[1:5, 1:5] = 1
    meta = cs.AcquisitionMetadata(
        source_path="synthetic.nd2",
        format="nd2",
        raw_axes="TCYX",
        raw_shape=(T, 1, 6, 6),
        sizes={"T": T, "Z": 1, "C": 1, "Y": 6, "X": 6},
        dtype="float32",
        dt_s=dt_s,
        fs_hz=0.5,
        stage_telemetry={"z_trace_um": z_slew.tolist(), "stage_z_range_um": 11.5},
    )
    cs_tensor = cs.attach_metadata(img, meta)
    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        cs_tensor,
        masks=mask,
        min_freq_mhz=15.0,
        max_freq_mhz=50.0,
        dt_s=dt_s,
        split_at="auto",
        normalize_histogram=False,
    )
    c1 = df_cwt[(df_cwt["cell_id"] == 1) & (df_cwt["feature"] == "amp")].sort_values("frame")
    # Excised PFS meniscus-slew frames around frame 260 must be NaN!
    assert np.isnan(c1.loc[c1["frame"] == 262, "mean"].iloc[0])
    assert np.isfinite(c1.loc[c1["frame"] == 100, "mean"].iloc[0])
    assert np.isfinite(c1.loc[c1["frame"] == 340, "mean"].iloc[0])


def test_boundary_shells_erosion_cascade_nuclear_preset_and_qc_metrics():
    """Verify touching-cell safety, cascade non-fallback, nuclear fallback, boundary profile, and QC."""
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    masks = np.zeros((H, W), dtype=np.int32)

    # Cell 1 (large radius=20) and Cell 2 (large radius=20) directly touching along x=48!
    c1 = ((yy - 48) ** 2 + (xx - 31) ** 2) <= 20**2
    c2 = ((yy - 48) ** 2 + (xx - 65) ** 2) <= 20**2
    # Cell 3 (small radius=7, area ~153 px -> survives 5-px fallback core (~29-45 px), fails 8-px deep core!)
    c3 = ((yy - 48) ** 2 + (xx - 102) ** 2) <= 7.2**2
    masks[c1] = 1
    masks[c2 & (~c1)] = 2
    masks[c3] = 3

    # 1. Touching boundary between Cell 1 and Cell 2 must have d_in == 1 (never fused!)
    clean, signed_d, owner = cs.compute_signed_boundary_distance(masks, max_exterior_px=12)
    shared_col = clean[:, 48]
    assert np.any(shared_col == 1)
    assert float(signed_d[clean == 1].min()) >= 1.0
    # Pixels right on the touching seam x=48 inside Cell 1 are at distance <= 2 px from Cell 2
    seam_px = (clean == 1) & (np.roll(clean == 2, 1, axis=1) | np.roll(clean == 2, -1, axis=1))
    assert np.any(seam_px)
    assert float(signed_d[seam_px].max()) == pytest.approx(1.0, abs=1e-5)

    # 2. Erosion cascade (`fallback=False`): Cell 3 is present at 0 and 4 px, but DROPS OUT at 8 px!
    cascade = cs.build_erosion_cascade(masks, erosions_px=(0, 4, 8), min_area_px=20)
    assert set(np.unique(cascade["erode_0px"])) - {0} == {1, 2, 3}
    assert set(np.unique(cascade["erode_4px"])) - {0} == {1, 2, 3}
    assert set(np.unique(cascade["erode_8px"])) - {0} == {1, 2}

    # 3. Nuclear compartments (`fallback_core_px=5`): Cell 3 is RESCUED by 5-px fallback and recorded!
    nuc_shells, _, info_df = cs.build_nuclear_compartments(
        masks,
        core_erosion_px=8,
        fallback_core_px=5,
        min_nuc_area_px=100,
        min_core_area_px=15,
        border_margin_px=4,
        return_info=True,
    )
    info_idx = info_df.set_index("cell_id")
    assert set(info_idx.index) == {1, 2, 3}
    assert not bool(info_idx.loc[1, "used_fallback_core"])
    assert bool(info_idx.loc[3, "used_fallback_core"])
    assert int(info_idx.loc[3, "core_erosion_px_used"]) == 5
    # Verify cyto_annulus never overlaps any nucleus
    assert not np.any((nuc_shells["cyto_annulus"] > 0) & (nuc_shells["nuc_whole"] > 0))
    # Verify nuc_core and nuc_rim_in partition nuc_whole cleanly
    np.testing.assert_array_equal(
        (nuc_shells["nuc_core"] > 0) | (nuc_shells["nuc_rim_in"] > 0),
        nuc_shells["nuc_whole"] > 0,
    )
    assert not np.any((nuc_shells["nuc_core"] > 0) & (nuc_shells["nuc_rim_in"] > 0))

    # 4. Boundary profile + Continuous QC metrics
    mean_im = np.full((2, H, W), 100.0, dtype=np.float32)
    mean_im[1][masks > 0] = 1500.0
    voc_mock = {
        "amp_phys": torch.full((2, H, W), 50.0),
        "amp_phys_locked": torch.full((2, H, W), 20.0),
        "lock_in_x": torch.stack([torch.full((H, W), 50.0), torch.where(torch.from_numpy(masks > 0), 15.0, 0.0)]),
        "lock_in_y": torch.zeros((2, H, W)),
        "lock_in_z": torch.full((2, H, W), 6.0),
        "_attrs": {"carrier_channel": 0},
    }
    prof = cs.compute_boundary_profile(
        voc_mock, masks, dist_range_px=(-6, 12), channel_names=["MinD", "PKA_NLS"], mean_image=mean_im, pixel_um=0.36
    )
    pka_prof = prof[prof["channel"] == "PKA_NLS"]
    in_kx = float(pka_prof[pka_prof["signed_dist_px"] > 3.0]["lock_in_kx_pct"].median())
    out_kx = float(pka_prof[pka_prof["signed_dist_px"] < -2.0]["lock_in_kx_pct"].median())
    assert in_kx == pytest.approx(30.0, abs=0.5)
    assert abs(out_kx) < 0.5

    qc_df = cs.compute_compartment_qc_metrics(
        masks, mean_im, signal_channel=1, pre_image=mean_im, post_image=mean_im
    ).set_index("cell_id")
    assert qc_df.loc[1, "circularity"] > 0.85
    assert qc_df.loc[1, "solidity"] > 0.95
    assert qc_df.loc[1, "interior_to_annulus_ratio"] > 50.0
    assert qc_df.loc[1, "registered_crawl_px"] == pytest.approx(0.0, abs=1e-4)
    assert qc_df.loc[1, "core_stay_frac"] > 0.95


def test_seam_safe_time_shift_trace_bank_recovers_traveling_wave_amplitude():
    """Verify `extract_cell_inspector_trace_bank(..., align_mode='time_shift')` recovers ~5x cancelled wave."""
    T, H, W = 180, 28, 28
    dt_s = 2.0
    t_s = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mask = (((yy - 14.0) ** 2 + (xx - 14.0) ** 2) <= 9.0**2).astype(np.int32)

    # Traveling plane wave across 18-px diameter cell spanning almost a full 2*pi wavelength
    # so naive spatial `cell_mean` destructively cancels >80% of the wave!
    f0_hz = 0.025  # 40 s period
    kx_spatial = (2.0 * math.pi) / 17.5
    phase = 2.0 * math.pi * f0_hz * t_s[:, None, None] - kx_spatial * (xx[None, :, :] - 14.0)

    mov = np.full((T, 2, H, W), 500.0, dtype=np.float32)
    mov[:, 0] += 200.0 * np.cos(phase)
    # Channel 1 turns ON after frame 70 (excised seam 60..70 with huge artifact flash at frame 65)
    post_on = (np.arange(T) >= 70).astype(np.float32)[:, None, None]
    mov[:, 1] += post_on * (100.0 * np.cos(phase))
    mov[63:67, :] += 8000.0  # Huge pipetting flash inside excised gap!

    tb = cs.extract_cell_inspector_trace_bank(
        torch.from_numpy(mov),
        mask,
        carrier_channel=0,
        dt_s=dt_s,
        min_freq_mhz=12.0,
        max_freq_mhz=50.0,
        segments=[(0, 60), (70, T)],
        detrend="savgol",
        align_mode="time_shift",
        phase_ref_slice=(75, 175),
        return_delay_map=True,
    )
    assert "arrival_delay_s_map" in tb
    assert np.all(np.isnan(tb["phase_aligned"][0, 60:70, :]))  # Seam is cleanly excised

    # Pre-stimulus Ch1 is flat; Post-stimulus Ch1 time-shift aligned recovers >>4x unaligned cell_mean!
    unal_post = tb["cell_mean"][0, 85:165, 1]
    unal_p2p = float(np.percentile(unal_post - np.mean(unal_post), 95) - np.percentile(unal_post - np.mean(unal_post), 5))
    alig_post = tb["phase_aligned"][0, 85:165, 1]
    alig_fin = alig_post[np.isfinite(alig_post)]
    alig_p2p = float(np.percentile(alig_fin, 95) - np.percentile(alig_fin, 5))
    car_fin = tb["phase_aligned"][0, 85:165, 0]
    valid_both = np.isfinite(alig_post) & np.isfinite(car_fin)
    r_post = float(np.corrcoef(car_fin[valid_both], alig_post[valid_both])[0, 1])

    assert alig_p2p > 4.0 * max(unal_p2p, 1.0)
    assert alig_p2p > 150.0  # True 200 ADU peak-to-trough (+/-100 ADU) closely recovered!
    assert r_post > 0.97


def test_compartments_stage_nuclear_concentric_and_erosion_cascade(tmp_path):
    """Verify declarative `run_compartments_stage` writes concentric shells and erosion cascades to Zarr."""
    import zarr

    z_path = tmp_path / "comp_stage.zarr"
    root = zarr.open_group(str(z_path), mode="w")
    yy, xx = np.mgrid[0:48, 0:48]
    mask = (((yy - 24) ** 2 + (xx - 24) ** 2) <= 14**2).astype(np.int32)
    root.create_dataset("raw_timeseries", data=np.ones((8, 1, 48, 48), dtype=np.float32) * 100.0)
    root.create_dataset("masks", data=mask)

    cs.stages.run_compartments_stage(z_path, compartment_mode="nuclear_concentric", core_erosion_px=6, min_area_px=20)
    assert set(root["compartments"].array_keys()).issuperset(
        {"nuc_whole", "nuc_core", "nuc_rim_in", "nuc_rim_out", "cyto_annulus"}
    )

    cs.stages.run_compartments_stage(z_path, compartment_mode="erosion_cascade", erosions_px=(0, 3, 6), min_area_px=20)
    assert set(root["compartments"].array_keys()).issuperset({"erode_0px", "erode_3px", "erode_6px"})

