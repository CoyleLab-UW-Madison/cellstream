"""
tests/test_volumetric_3d_and_viz3d.py

Integration and unit tests for 5D volumetric restoration, 3D domain tracking, and 3D visualization:
- Flamingo SPIM sequence metadata, incomplete-scan skipping, and bounded 5D `MovieStream`
- Dark-offset estimation, 3D tissue bbox auto-crop, and XY pooling
- Wave-safe 3D `(dZ, dY, dX)` rigid registration & 3D nearest-neighbor label mask warping
- Fourier inter-channel lag restoration, 3D Vocoder (`z_policy="keep"`), wave-enhanced 4ch
  hyperstack + ImageJ `.tif`/`.ijm` export
- Anisotropic 3D iso-frequency domain segmentation (preserving hollow-nucleus rings),
  4D `(z, y, x, f*)` Hungarian domain tracking, and empirical-null coupled burst calling
- `cellstream.viz3d` offscreen optical slice, Beer-Lambert raycast, cutaway wedge, smoked-glass shell
- Declarative `volumetric_3d` TOML pipeline, CLI preset (`spheroid_3d` alias), and MCP `render_3d_volume`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch

from cellstream import (
    export_imagej_hyperstack,
    inspect_file_metadata,
    open_stream,
    register_wave_safe_3d,
    run_pipeline,
)
from cellstream.compartments import segment_isofreq_objects_3d, track_isofreq_domains_4d
from cellstream.io import load_dataframe_safely
from cellstream.mcp_server import handle_jsonrpc_message
from cellstream.metadata import build_folder_manifest
from cellstream.registration import compute_wave_safe_shifts_3d, warp_label_masks_3d
from cellstream.spectral import (
    compute_wave_enhanced_channels_3d,
    generate_vocoder_features,
    shift_channel_lag_fourier,
    verify_coupled_bursts_with_null,
)
from cellstream.viz3d import (
    apply_cutaway_wedge_mask,
    render_optical_slice_fm,
    render_volumetric_raycast,
    render_volumetric_wave_movie,
    save_volumetric_showcase_card,
    save_volumetric_wave_montage,
)
from cellstream.workflows._common import extract_cell_traces_from_volume
from cellstream.workflows.templates import expand_preset_config
from cellstream.zstack import estimate_dark_offset, find_tissue_bbox_3d, pool_volume_xy


def _write_synthetic_spim_dir(
    spim_dir: Path,
    T: int = 32,
    Z: int = 12,
    H: int = 36,
    W: int = 40,
    dt_s: float = 8.0,
    lag_s: float = 3.2,
) -> Path:
    """Create a realistic synthetic 2-channel Flamingo SPIM sequence with drift, waves, and a burst."""
    spim_dir.mkdir(parents=True, exist_ok=True)
    dur_s = int(round((T - 1) * dt_s))
    mm, ss = divmod(dur_s, 60)
    hh, mm = divmod(mm, 60)
    (spim_dir / "Workflow.txt").write_text(
        f"""<Workflow Settings>
  <Experiment Settings>
    Plane spacing (um) = 2.5
    Duration (dd:hh:mm:ss) = 00:{hh:02d}:{mm:02d}:{ss:02d}
    Interval (dd:hh:mm:ss) = 00:00:00:00
  </Experiment Settings>
  <Illumination Source>
    Laser 2 2: 488 nm MLE = 0.95 1
    Laser 3 3: 561 nm MLE = 3.03 1
  </Illumination Source>
  <Illumination Path>
    Left path = ON 1
    Right path = OFF 0
  </Illumination Path>
  <Illumination Options>
    Run stack with multiple lasers on = false
  </Illumination Options>
</Workflow Settings>
""",
        encoding="utf-8",
    )
    (spim_dir / "FlamingoMetaData.txt").write_text(
        """<MetaData>
  <Experiment>
    Name = 32x/0.8
  </Experiment>
  <Instrument>
    <Type>
      Objective lens magnification = 16
      Tube lens design focal length (mm) = 200
      Tube lens length (mm) = 400
    </Type>
  </Instrument>
</MetaData>
""",
        encoding="utf-8",
    )
    (spim_dir / "S000_t000000_V000_R0000_X000_Y000_C01_I0_D1_P00012_ImageTiming.txt").write_text(
        """camera = 1 - pco.panda 4.2 - 14400503
stack acquisition time (us) = 895,395
""",
        encoding="utf-8",
    )

    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)
    # Domain 1 (shallow/upper left ring, ~28 mHz, burst coupled)
    r1 = np.sqrt(((yy - 14.0) ** 2 + (xx - 14.0) ** 2))
    d1 = (zz >= 2) & (zz <= 6) & (r1 <= 5.5) & (r1 >= 1.8)
    # Domain 2 (deeper/lower right cell, ~40 mHz, quiet responder)
    r2 = np.sqrt(((yy - 24.0) ** 2 + (xx - 26.0) ** 2))
    d2 = (zz >= 6) & (zz <= 10) & (r2 <= 5.0)
    spheroid_shell = (((zz - 6.0) / 5.0) ** 2 + ((yy - 19.0) / 11.0) ** 2 + ((xx - 20.0) / 12.0) ** 2) <= 1.0

    t_axis = np.arange(T, dtype=np.float32) * float(dt_s)
    f1_hz = 0.028  # 28 mHz
    f2_hz = 0.040  # 40 mHz

    for t in range(T):
        c0_base = np.full((Z, H, W), 95.0, dtype=np.float32)
        c1_base = np.full((Z, H, W), 95.0, dtype=np.float32)

        c0_base[spheroid_shell] += 180.0
        c1_base[spheroid_shell] += 140.0
        c0_base[d1] += 260.0 + 75.0 * np.sin(2.0 * np.pi * f1_hz * t_axis[t])
        c0_base[d2] += 240.0 + 75.0 * np.sin(2.0 * np.pi * f2_hz * t_axis[t])

        # Responder on C02 (delayed +lag_s) bursts in phase on d1 across middle frames
        burst_env = math.exp(-0.5 * ((t - 0.5 * T) / max(3.0, 0.25 * T)) ** 2)
        c1_base[d1] += 120.0 * burst_env * np.sin(2.0 * np.pi * f1_hz * (t_axis[t] + lag_s))

        # Apply small progressive 3D drift so registration has real displacement to recover
        if t >= T // 2:
            shift_vec = (1.2, 1.5, -1.5)
            c0_base = 95.0 + ndi.shift(c0_base - 95.0, shift_vec, order=1, mode="nearest")
            c1_base = 95.0 + ndi.shift(c1_base - 95.0, shift_vec, order=1, mode="nearest")

        tifffile.imwrite(
            str(spim_dir / f"S000_t{t:06d}_V000_R0000_X000_Y000_C01_I0_D1_P{Z:05d}.tif"),
            np.clip(np.rint(c0_base), 0, 65535).astype(np.uint16),
        )
        tifffile.imwrite(
            str(spim_dir / f"S000_t{t:06d}_V000_R0000_X000_Y000_C02_I0_D1_P{Z:05d}.tif"),
            np.clip(np.rint(c1_base), 0, 65535).astype(np.uint16),
        )

    # Dropped scan at t=T: only C01 present -> must be gracefully skipped!
    tifffile.imwrite(
        str(spim_dir / f"S000_t{T:06d}_V000_R0000_X000_Y000_C01_I0_D1_P{Z:05d}.tif"),
        np.full((Z, H, W), 95, dtype=np.uint16),
    )
    return spim_dir


def test_spim_metadata_manifest_streaming_crop_and_pool(tmp_path):
    spim_dir = _write_synthetic_spim_dir(tmp_path / "cohort" / "spheroid_01", T=16, Z=8, H=40, W=44, dt_s=8.0)

    meta = inspect_file_metadata(spim_dir)
    assert meta.format == "spim_dir"
    assert meta.sizes["T"] == 16 and meta.sizes["Z"] == 8 and meta.sizes["C"] == 2
    assert meta.voxel_um["z"] == 2.5
    assert abs(float(meta.voxel_um["x"]) - 0.203125) < 1e-5
    assert abs(float(meta.dt_s) - 8.0) < 1e-3
    assert len(meta.channel_delays_s) == 2 and meta.channel_delays_s[1] > 1.0
    assert meta.stage_telemetry["n_incomplete_skipped"] == 1

    # Folder manifest collapses all individual TIFFs inside spim_dir into ONE logical dataset row
    man = build_folder_manifest(tmp_path / "cohort")
    assert len(man) == 1
    assert man.iloc[0]["format"] == "spim_dir"
    assert int(man.iloc[0]["T"]) == 16

    with open_stream(spim_dir) as stream:
        vol = stream.to_tensor(z_policy="keep")
    assert vol.shape == (16, 8, 2, 40, 44)

    dark = estimate_dark_offset(vol[:2])
    assert 85.0 <= dark <= 105.0
    bbox = find_tissue_bbox_3d(vol[:2], dark_offset=dark, margin_xy_px=2, multiple_of=2)
    y0, y1, x0, x1 = bbox
    assert (y1 - y0) % 2 == 0 and (x1 - x0) % 2 == 0
    assert (y1 - y0) < 40 or (x1 - x0) < 44

    pooled = pool_volume_xy(vol, pool_factor=2, dark_offset=dark, crop_box_yx=bbox)
    assert pooled.shape == (16, 8, 2, (y1 - y0) // 2, (x1 - x0) // 2)


def test_wave_safe_3d_registration_and_mask_warping():
    rng = np.random.default_rng(11)
    T, Z, H, W = 24, 14, 32, 32
    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)

    blob1 = 150.0 * np.exp(-((zz - 6.0) ** 2 / (2 * 1.8**2) + (yy - 13.0) ** 2 / (2 * 2.5**2) + (xx - 13.0) ** 2 / (2 * 2.5**2)))
    blob2 = 130.0 * np.exp(-((zz - 8.5) ** 2 / (2 * 1.8**2) + (yy - 21.0) ** 2 / (2 * 2.5**2) + (xx - 21.0) ** 2 / (2 * 2.5**2)))
    base = blob1 + blob2

    m0 = np.zeros((Z, H, W), dtype=np.int32)
    m0[((zz - 6.0) ** 2 + (yy - 13.0) ** 2 + (xx - 13.0) ** 2) <= 6.0] = 1

    col_fpn = rng.normal(0.0, 8.0, size=(Z, 1, W)).astype(np.float32)
    true_dz, true_dy, true_dx = 1.6, -2.2, 1.8
    vol = np.zeros((T, Z, 1, H, W), dtype=np.float32)
    m4d = np.zeros((T, Z, H, W), dtype=np.int32)

    t_vals = np.arange(T, dtype=np.float32)
    for t in range(T):
        wave = 22.0 * np.sin(0.35 * xx + 0.45 * t_vals[t]) * (base > 25.0).astype(np.float32)
        v = 40.0 + base + wave
        if t >= T // 2:
            v = ndi.shift(v, (true_dz, true_dy, true_dx), order=1, mode="nearest")
            m4d[t] = ndi.shift(m0, (true_dz, true_dy, true_dx), order=0, mode="constant", cval=0)
        else:
            m4d[t] = m0
        vol[t, :, 0] = v + col_fpn

    t_vol = torch.from_numpy(vol)
    shifts = compute_wave_safe_shifts_3d(
        t_vol,
        reg_channel=0,
        dt_s=1.0,
        temporal_block_s=None,
        smooth_sigma_frames=0.0,
        upsample_factor=8,
    )
    late = shifts[T // 2 + 1 :].numpy()
    assert abs(float(np.median(late[:, 0])) - true_dz) < 0.35
    assert abs(float(np.median(late[:, 1])) - true_dy) < 0.35
    assert abs(float(np.median(late[:, 2])) - true_dx) < 0.35

    reg_v, reg_m, reg_sh = register_wave_safe_3d(
        t_vol, masks=m4d, reg_channel=0, dt_s=1.0, temporal_block_s=6.0, smooth_sigma_frames=0.0, return_shifts=True
    )
    assert reg_v.shape == t_vol.shape
    zs_end, ys_end, xs_end = np.where(reg_m[-1].numpy() == 1)
    assert abs(float(zs_end.mean()) - 6.0) < 0.6, f"shifts[-1]={reg_sh[-1].tolist()}"
    assert abs(float(ys_end.mean()) - 13.0) < 0.6, f"shifts[-1]={reg_sh[-1].tolist()} ys_mean={ys_end.mean()}"
    assert abs(float(xs_end.mean()) - 13.0) < 0.6, f"shifts[-1]={reg_sh[-1].tolist()}"

    # Also verify standalone nearest-neighbor 3D warp
    m3_warp = warp_label_masks_3d(m0, shifts)
    assert m3_warp.shape == (T, Z, H, W)


def test_lag_shift_3d_vocoder_wave_channels_isofreq_4d_tracking_and_bursts(tmp_path):
    T, Z, C, H, W = 56, 10, 2, 28, 28
    dt_s = 6.0
    lag_s = 2.4
    t = np.arange(T, dtype=np.float32) * dt_s

    # Exact Fourier lag compensation check
    x0 = 100.0 + 25.0 * np.sin(2.0 * np.pi * 0.032 * t)
    x1_lagged = 120.0 + 18.0 * np.sin(2.0 * np.pi * 0.032 * (t + lag_s))
    tr_pair = np.stack([x0, x1_lagged], axis=0)[np.newaxis, :, :]  # (1, 2, T)
    tr_corr = shift_channel_lag_fourier(tr_pair, dt_s=dt_s, channel_delays_s=[0.0, lag_s], align_to_channel=0)
    r_before = float(np.corrcoef(x0[8:-8], x1_lagged[8:-8])[0, 1])
    r_after = float(np.corrcoef(tr_corr[0, 0, 8:-8].numpy(), tr_corr[0, 1, 8:-8].numpy())[0, 1])
    assert r_after > 0.99 and r_after > r_before

    # Synthetic 3D volume with two anisotropic iso-frequency domains (hollow ring + deep cell)
    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)
    r_ring = np.sqrt((yy - 10.0) ** 2 + (xx - 10.0) ** 2)
    dom1 = (zz >= 1) & (zz <= 4) & (r_ring <= 4.5) & (r_ring >= 1.5)
    dom2 = (zz >= 5) & (zz <= 8) & (((yy - 19.0) ** 2 + (xx - 19.0) ** 2) <= 12.0)

    vol = np.full((T, Z, C, H, W), 30.0, dtype=np.float32)
    f1, f2 = 0.024, 0.042
    vol_c0 = vol[:, :, 0]
    vol_c1 = vol[:, :, 1]
    vol_c0[:, dom1] = 200.0 + 30.0 * np.sin(2.0 * np.pi * f1 * t)[:, None]
    vol_c0[:, dom2] = 200.0 + 30.0 * np.sin(2.0 * np.pi * f2 * t)[:, None]

    burst = np.exp(-0.5 * ((t - 180.0) / 48.0) ** 2)
    vol_c1[:, dom1] = 150.0 + 25.0 * burst[:, None] * np.sin(2.0 * np.pi * f1 * (t + lag_s))[:, None]
    vol_c1[:, dom2] = 150.0 + 0.5 * np.sin(2.0 * np.pi * 0.015 * t)[:, None]

    t_vol = torch.from_numpy(vol)
    voc = generate_vocoder_features(
        t_vol,
        dt_s=dt_s,
        min_freq_mhz=10.0,
        max_freq_mhz=60.0,
        channel_delays_s=[0.0, lag_s],
        carrier_channel=0,
        z_policy="keep",
    )
    assert voc["freq_mhz"].shape == (C, Z, H, W)
    assert voc["dphi_deg"].shape == (C, Z, H, W)

    masks_3d = segment_isofreq_objects_3d(
        voc["freq_mhz"][0],
        voc["z_score"][0],
        voxel_um=(2.5, 0.8, 0.8),
        z_thresh=4.0,
        freq_cliff_mhz=2.5,
        min_voxels=15,
    )
    dom_ids = [int(x) for x in np.unique(masks_3d) if int(x) > 0]
    assert len(dom_ids) == 2

    # Track across two sliding windows (translating dom1 slightly in Y)
    masks_w2 = np.roll(masks_3d, shift=1, axis=1)
    relabeled, tracks_df = track_isofreq_domains_4d(
        [masks_3d, masks_w2],
        [voc["freq_mhz"][0], voc["freq_mhz"][0]],
        [60.0, 180.0],
        voxel_um=(2.5, 0.8, 0.8),
    )
    assert len(relabeled) == 2 and len(tracks_df) == 2
    assert (tracks_df["n_windows"] == 2).all()

    # Wave-enhanced 4ch & ImageJ hyperstack export
    enh = compute_wave_enhanced_channels_3d(
        t_vol,
        dt_s=dt_s,
        carrier_channel=0,
        responder_channel=1,
        channel_delays_s=[0.0, lag_s],
        min_freq_mhz=10.0,
        max_freq_mhz=55.0,
    )
    assert enh["hyperstack_4ch"].shape == (T, Z, 4, H, W)
    assert float(enh["in_phase_score"][T // 2][dom1].mean()) > float(enh["in_phase_score"][T // 2][dom2].mean()) + 1.5

    ij_path = export_imagej_hyperstack(
        enh["hyperstack_4ch"][:8],
        tmp_path / "test_4ch.tif",
        dt_s=dt_s,
        voxel_um={"z": 2.5, "y": 0.8, "x": 0.8},
        write_ijm=True,
    )
    assert ij_path.exists() and ij_path.with_name("test_4ch_open_in_fiji.ijm").exists()
    with tifffile.TiffFile(str(ij_path)) as tf:
        assert tf.is_imagej
        assert tf.series[0].shape == (8, Z, 4, H, W)

    # Extract 3D domain traces & verify empirical-null bursts
    cids, traces_nct, vox_n, ctr_zyx = extract_cell_traces_from_volume(t_vol, masks_3d)
    assert len(cids) == 2 and ctr_zyx.shape == (2, 3)
    ev_df, sum_df, bmeta = verify_coupled_bursts_with_null(
        cids,
        traces_nct,
        dt_s=dt_s,
        carrier_channel=0,
        responder_channel=1,
        channel_delays_s=[0.0, lag_s],
        min_freq_mhz=10.0,
        max_freq_mhz=55.0,
        fdr_alpha=0.05,
    )
    assert len(ev_df) >= 1
    assert sum_df.loc[sum_df["bursting"], "cell_id"].shape[0] == 1
    assert float(bmeta["empirical_fdr"]) <= 0.05


def test_viz3d_renderers_showcase_toml_and_mcp(tmp_path):
    spim_dir = _write_synthetic_spim_dir(tmp_path / "spim_in", T=28, Z=10, H=32, W=36, dt_s=8.0)
    out_dir = tmp_path / "vol_out"

    toml_path = tmp_path / "spheroid_test.toml"
    toml_path.write_text(
        f"""
preset = "spheroid_3d"

[defaults]
images = "{spim_dir}"
output = "{out_dir}"
carrier_channel = 0
responder_channel = 1
min_freq_mhz = 14.0
max_freq_mhz = 50.0
auto_crop_tissue = true
crop_margin_px = 2
pool_xy = 1
register = true
temporal_block_s = 24.0
export_imagej_hyperstack = true
write_ijm = true
z_thresh = 3.5
min_voxels = 12
max_grid_size = 64
"""
    )

    # Confirm preset alias expansion & full pipeline execution
    expanded = expand_preset_config({"preset": "spheroid_3d", "defaults": {"images": str(spim_dir)}})
    assert expanded["jobs"][-1]["type"] == "volumetric_3d"

    run_pipeline(toml_path)

    sum_df = load_dataframe_safely(out_dir / "volumetric_3d_summary.parquet")
    assert len(sum_df) == 1
    assert int(sum_df.iloc[0]["n_domains"]) >= 1
    assert (out_dir / "spim_in_reg3d_shifts.csv").exists()
    assert (out_dir / "spim_in_wave4ch_ImageJ.tif").exists()
    assert (out_dir / "spim_in_wave4ch_ImageJ_open_in_fiji.ijm").exists()
    reg_zarr = Path(sum_df.iloc[0]["reg3d_zarr"])
    spec_zarr = Path(sum_df.iloc[0]["spectral3d_zarr"])
    showcase_png = Path(sum_df.iloc[0]["showcase_png"])
    assert reg_zarr.exists() and spec_zarr.exists() and showcase_png.exists()
    assert showcase_png.stat().st_size > 1000

    # Verify standalone viz3d renderers return finite [0, 1] RGB frames
    from cellstream import load_zarr

    st = load_zarr(str(spec_zarr))
    f3 = st["freq_mhz"].numpy()
    z3 = st["z_score"].numpy()
    s3 = st["structural"].numpy()
    m3 = st["masks_3d"].numpy()

    slc_rgb = render_optical_slice_fm(f3, z3, structural_zyx=s3, z_min=3.0)
    assert slc_rgb.shape == (f3.shape[1], f3.shape[2], 3) and np.all(np.isfinite(slc_rgb))

    kept = apply_cutaway_wedge_mask(m3.shape, azimuth_deg=25.0, wedge_deg=90.0)
    assert kept.shape == m3.shape and kept.dtype == bool and (~kept).any() and kept.any()

    for r_mode in ("full", "cutaway", "smoked_glass"):
        rc = render_volumetric_raycast(
            scalar_zyx=f3 if r_mode != "smoked_glass" else z3,
            weight_zyx=z3,
            structural_zyx=s3,
            domain_labels_zyx=m3,
            voxel_um=(2.5, 0.25, 0.25),
            mode=r_mode,
            max_grid_size=48,
        )
        assert rc.ndim == 3 and rc.shape[2] == 3
        assert float(rc.min()) >= 0.0 and float(rc.max()) <= 1.0 and float(rc.std()) > 0.0

    # Verify MCP render_3d_volume tool + new example TOML
    mcp_png = tmp_path / "mcp_cutaway.png"
    resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "render_3d_volume",
                "arguments": {"zarr_path": str(spec_zarr), "output_png": str(mcp_png), "mode": "cutaway"},
            },
        }
    )
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["status"] == "ok" and mcp_png.exists()

    card_p = save_volumetric_showcase_card(
        tmp_path / "direct_card.png", f3, z3, structural_zyx=s3, domain_labels_zyx=m3, max_grid_size=48
    )
    assert card_p.exists()

    # Verify wave-cutaway 3D movie renderers (`fm_wave_cutaway` & `responder_wave_cutaway`)
    reg_st = load_zarr(str(reg_zarr))
    vol_5d = reg_st["processed"].numpy() if "processed" in reg_st.keys() else reg_st["raw_timeseries"].numpy()
    fm_mov = render_volumetric_wave_movie(
        vol=vol_5d,
        freq_zyx=f3,
        z_score_zyx=z3,
        structural_zyx=s3,
        domain_labels_zyx=m3,
        mode="fm_wave_cutaway",
        wave_channel=0,
        dt_s=8.0,
        min_freq_mhz=14.0,
        max_freq_mhz=50.0,
        voxel_um=(2.5, 0.25, 0.25),
        start_frame=0,
        num_frames=4,
        frame_stride=1,
        subframe_interp=2,
        z_min=3.0,
        max_grid_size=48,
        device="cpu",
    )
    assert fm_mov.ndim == 4 and fm_mov.shape[0] == 7 and fm_mov.shape[-1] == 3
    assert fm_mov.dtype == np.uint8
    assert float(np.abs(fm_mov[1].astype(np.float32) - fm_mov[0].astype(np.float32)).mean()) > 0.05

    resp_mov = render_volumetric_wave_movie(
        vol=vol_5d,
        structural_zyx=s3,
        mode="responder_wave_cutaway",
        wave_channel=1,
        dt_s=8.0,
        voxel_um=(2.5, 0.25, 0.25),
        start_frame=0,
        num_frames=4,
        frame_stride=2,
        subframe_interp=1,
        wave_cmap="coolwarm_heated",
        max_grid_size=48,
        device="cpu",
    )
    assert resp_mov.ndim == 4 and resp_mov.shape[0] == 4 and resp_mov.shape[-1] == 3
    assert resp_mov.dtype == np.uint8
    assert float(np.abs(resp_mov[2].astype(np.float32) - resp_mov[0].astype(np.float32)).mean()) > 0.05

    montage_p = save_volumetric_wave_montage(
        tmp_path / "wave_montage.png",
        fm_wave_movie=fm_mov,
        responder_wave_movie=resp_mov,
    )
    assert montage_p.exists() and montage_p.stat().st_size > 1000

    # Check both canonical volumetric_3d_waves.toml and legacy spheroid_3d_lightsheet.toml load cleanly
    from cellstream.runner import load_job_config

    ex_canon = load_job_config(Path(__file__).resolve().parents[1] / "examples" / "workflows" / "volumetric_3d_waves.toml")
    assert ex_canon["jobs"][-1]["type"] == "segment_domains"
    ex_legacy = load_job_config(
        Path(__file__).resolve().parents[1] / "examples" / "legacy" / "workflows" / "spheroid_3d_lightsheet.toml"
    )
    assert ex_legacy["jobs"][-1]["type"] == "volumetric_3d"
