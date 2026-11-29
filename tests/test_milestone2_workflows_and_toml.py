"""
tests/test_milestone2_workflows_and_toml.py

Integration tests verifying Milestone 2 workflows (GLP1R coupling, OptoMinDE DMD triage,
StemCell Phase Vocoder + 2D manifold, NLS Wave Navigator + 5D Z-stack spectral_3d projection)
executed declaratively through `.toml` runner configs, CLI presets, and MCP tools.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
import tifffile
import torch

from cellstream import load_dataframe_safely, run_pipeline
from cellstream.mcp_server import handle_jsonrpc_message
from cellstream.registration import (
    compute_wave_safe_shifts,
    register_and_transform_image_timeseries,
    register_wave_safe,
)


def test_wave_safe_registration_and_mask_warping():
    rng = np.random.default_rng(7)
    T, H, W = 36, 40, 40
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 2 Gaussian cells + traveling wave
    c1 = 120.0 * np.exp(-((yy - 14.0) ** 2 + (xx - 14.0) ** 2) / (2.0 * 3.0**2))
    c2 = 110.0 * np.exp(-((yy - 26.0) ** 2 + (xx - 26.0) ** 2) / (2.0 * 3.0**2))
    base_cells = c1 + c2

    # Base 2D integer mask matching initial cell positions
    m0 = np.zeros((H, W), dtype=np.int32)
    m0[(yy - 14.0) ** 2 + (xx - 14.0) ** 2 <= 9.0] = 1
    m0[(yy - 26.0) ** 2 + (xx - 26.0) ** 2 <= 9.0] = 2

    # Stationary vertical sCMOS column fixed-pattern stripe noise
    col_fpn = rng.normal(0.0, 12.0, size=(1, W)).astype(np.float32)

    true_dy, true_dx = 3.4, -2.6
    stack = np.zeros((T, 1, H, W), dtype=np.float32)
    m3d = np.zeros((T, H, W), dtype=np.int32)

    for t in range(T):
        wave = 20.0 * np.sin(0.35 * xx + 0.4 * t) * ((base_cells > 10.0).astype(np.float32))
        frame = 50.0 + base_cells + wave
        if t >= 15:
            frame = ndi.shift(frame, (true_dy, true_dx), order=3, mode="nearest")
            m3d[t] = ndi.shift(m0, (true_dy, true_dx), order=0, mode="constant", cval=0)
        else:
            m3d[t] = m0
        # Stationary camera FPN stays locked to detector X columns across shifts
        stack[t, 0] = frame + col_fpn

    t_stack = torch.from_numpy(stack)
    shifts = compute_wave_safe_shifts(
        t_stack,
        reg_channel=0,
        dt_s=1.0,
        temporal_block_s=None,
        suppress_col_fpn=True,
        upsample_factor=10,
    )
    post_shifts = shifts[15:].numpy()
    assert abs(float(np.median(post_shifts[:, 0])) - true_dy) < 0.30
    assert abs(float(np.median(post_shifts[:, 1])) - true_dx) < 0.30

    reg_img, reg_masks = register_wave_safe(t_stack, masks=m3d, reg_channel=0, suppress_col_fpn=True)
    # Exact integer labels preserved and shifted back onto reference frame 0 center
    uniq_vals = set(int(v) for v in np.unique(reg_masks[-1].numpy()))
    assert uniq_vals.issubset({0, 1, 2}) and 1 in uniq_vals and 2 in uniq_vals
    ys_end, xs_end = np.where(reg_masks[-1].numpy() == 1)
    assert abs(float(ys_end.mean()) - 14.0) < 0.6
    assert abs(float(xs_end.mean()) - 14.0) < 0.6

    # Also test WAVE_SAFE entrypoint on legacy wrapper (full-res & downsampled compact uint16 + temporal block)
    stack_u16 = np.clip(stack, 0, 65535).astype(np.uint16)
    reg2, sh2 = register_and_transform_image_timeseries(
        stack_u16,
        registration_mode="WAVE_SAFE",
        downsample_factor=1.0,
        dt_s=2.0,
        temporal_block_s=10.0,
        return_tmats=True,
    )
    assert reg2.shape == t_stack.shape and reg2.dtype == torch.float32
    assert abs(float(np.median(sh2[18:, 0])) - true_dy) < 0.35
    assert abs(float(np.median(sh2[18:, 1])) - true_dx) < 0.35

    reg_ds, sh_ds = register_and_transform_image_timeseries(
        stack_u16,
        registration_mode="WAVE_SAFE",
        downsample_factor=0.5,
        return_tmats=True,
    )
    assert reg_ds.shape == t_stack.shape
    assert abs(float(np.median(sh_ds[15:, 0])) - true_dy) < 0.55


def test_workflow1_glp1r_coupling_via_toml(tmp_path):
    T, C, H, W = 64, 3, 24, 24
    dt_s = 4.0
    t = np.arange(T, dtype=np.float32) * dt_s
    freq_hz = 0.025  # 25 mHz (40 s period)
    turret_delay_s = 1.2

    masks = np.zeros((H, W), dtype=np.uint16)
    masks[2:7, 2:7] = 1    # Responder cell
    masks[2:7, 14:19] = 2  # Non-responder oscillating carrier cell
    masks[14:19, 2:7] = 3  # NONOSC cell

    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    out_dir = tmp_path / "results_glp1r"
    img_dir.mkdir()
    mask_dir.mkdir()

    def _make_movie(is_treated: bool) -> np.ndarray:
        arr = np.full((T, C, H, W), 100.0, dtype=np.float32)
        car_wave = 18.0 * np.sin(2.0 * np.pi * freq_hz * t)
        # Observed PKA (ch 1) has hardware turret delay -> phase shifted by +2*pi*f*1.2s
        pka_wave_delayed = 12.0 * np.sin(2.0 * np.pi * freq_hz * (t + turret_delay_s))

        for cid in (1, 2):
            m = masks == cid
            arr[:, 0, m] += car_wave[:, None]
        if is_treated:
            m1 = masks == 1
            post_ramp = (np.arange(T, dtype=np.float32) >= 22).astype(np.float32)
            arr[:, 1, m1] += (pka_wave_delayed * post_ramp)[:, None]
            arr[:, 2, m1] += (10.0 * np.sin(2.0 * np.pi * freq_hz * t) * post_ramp)[:, None]

        # Global pipetting intensity spike around frames 17-18
        arr[17:19, :, :, :] += 350.0
        return arr

    for name, treated in [("control_neg.ome.tif", False), ("treated_glp1r.ome.tif", True)]:
        fp = img_dir / name
        tifffile.imwrite(
            str(fp),
            _make_movie(treated),
            ome=True,
            metadata={"axes": "TCYX", "TimeIncrement": dt_s, "TimeIncrementUnit": "s"},
        )
        stem = fp.stem
        tifffile.imwrite(str(mask_dir / f"{stem}_masks.tif"), masks)

    toml_path = tmp_path / "glp1r.toml"
    toml_path.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{mask_dir}"
output = "{out_dir}"
carrier_channel = 0
signal_channels = [1, 2]
channel_names = ["MinD", "PKA", "ERK"]
channel_delays_s = [0.0, {turret_delay_s}, 0.0]
min_freq_mhz = 10.0
max_freq_mhz = 55.0
control_pattern = "control"
auto_detect_perturbation = true
register = false

[[jobs]]
type = "manifest"

[[jobs]]
type = "coupling"
"""
    )

    run_pipeline(toml_path)

    metrics_df = load_dataframe_safely(out_dir / "coupling_metrics.parquet")
    assert len(metrics_df) == 6
    c1_treated = metrics_df[(metrics_df["filename"] == "treated_glp1r.ome.tif") & (metrics_df["cell_id"] == 1)].iloc[0]
    c2_treated = metrics_df[(metrics_df["filename"] == "treated_glp1r.ome.tif") & (metrics_df["cell_id"] == 2)].iloc[0]
    c3_treated = metrics_df[(metrics_df["filename"] == "treated_glp1r.ome.tif") & (metrics_df["cell_id"] == 3)].iloc[0]

    assert c1_treated["responder_class"] == "DUAL_RESPONDER"
    assert c1_treated["PKA_peak_dk"] > c2_treated["PKA_peak_dk"] + 0.25
    assert c2_treated["responder_class"] == "NONRESP"
    assert c3_treated["responder_class"] == "NONOSC"
    assert (out_dir / "coupling_traces.npz").exists()
    tr = np.load(out_dir / "coupling_traces.npz")
    assert bool(tr["artifact_mask"][17]) is True


def test_workflow2_opto_dmd_triage_preset_toml(tmp_path):
    T, C, H, W = 48, 1, 32, 32
    dt_s = 4.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    cell_in = ((yy - 16.0) ** 2 + (xx - 7.0) ** 2) <= 10.0     # Inside left circular ROI
    cell_dark = ((yy - 16.0) ** 2 + (xx - 25.0) ** 2) <= 10.0  # Outside dilated ROI (DARK control)

    arr = np.full((T, C, H, W), 40.0, dtype=np.float32)
    arr[:, 0, cell_in] += 90.0
    arr[:, 0, cell_dark] += 90.0

    wave = 30.0 * np.sin(2.0 * np.pi * 0.025 * t)
    # ROI cell silenced on frames >= 24; DARK cell continues oscillating throughout
    pre_only = (np.arange(T, dtype=np.float32) < 24).astype(np.float32)
    arr[:, 0, cell_in] += (wave * pre_only)[:, None]
    arr[:, 0, cell_dark] += wave[:, None]

    img_dir = tmp_path / "opto_images"
    out_dir = tmp_path / "opto_out"
    img_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "opto_01.ome.tif"),
        arr,
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": dt_s, "TimeIncrementUnit": "s"},
    )

    # Concise preset TOML without external masks!
    toml_path = tmp_path / "opto.toml"
    toml_path.write_text(
        f"""
preset = "opto_dmd_triage"

[defaults]
images = "{img_dir}"
output = "{out_dir}"
drift_threshold_px = 5.0
guard_dilation_px = 4
dmd_roi_override = [{{shapeType = "Circle", centerX = -0.5625, centerY = 0.0, sizeX = 0.5, sizeY = 0.5}}]
epochs_override = [
  {{name = "PRE", state = "PRE", i0 = 0, i1 = 24}},
  {{name = "ON_1", state = "ON", i0 = 24, i1 = 48}},
]
"""
    )

    run_pipeline(toml_path)

    sum_df = load_dataframe_safely(out_dir / "opto_triage_summary.parquet")
    assert len(sum_df) == 1
    row = sum_df.iloc[0]
    assert row["qc_flag"] == "CLEAN_DARK_CONTROL"
    assert row["phenotype"] == "WAVE_SILENCE"
    assert row["in_roi_px"] > 0 and row["dark_px"] > 0


def test_workflow3_stemcell_vocoder_and_manifold_via_toml(tmp_path):
    T, C, H, W = 48, 2, 32, 32
    dt_s = 4.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Off-bin frequencies (df_mhz = 250 / 48 = 5.208 mHz)
    f1_hz = 0.0223  # 22.3 mHz
    f2_hz = 0.0347  # 34.7 mHz
    m1 = (yy >= 4) & (yy < 13) & (xx >= 4) & (xx < 13)
    m2 = (yy >= 18) & (yy < 27) & (xx >= 18) & (xx < 27)
    m3 = (yy >= 4) & (yy < 13) & (xx >= 18) & (xx < 27)

    arr = np.full((T, C, H, W), 30.0, dtype=np.float32)
    for mask_k, d_bg, e_bg, f_hz in [(m1, 100.0, 120.0, f1_hz), (m2, 220.0, 440.0, f2_hz), (m3, 180.0, 260.0, f1_hz)]:
        arr[:, 0, mask_k] = d_bg + 25.0 * np.sin(2.0 * np.pi * f_hz * t)[:, None]
        arr[:, 1, mask_k] = e_bg + 20.0 * np.sin(2.0 * np.pi * f_hz * t)[:, None]

    img_dir = tmp_path / "stem_imgs"
    out_dir = tmp_path / "stem_out"
    img_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "colony_ctrl_01.ome.tif"),
        arr,
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": dt_s,
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 1.0,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 1.0,
            "PhysicalSizeYUnit": "um",
        },
    )

    toml_path = tmp_path / "vocoder.toml"
    toml_path.write_text(
        f"""
[defaults]
images = "{img_dir}"
output = "{out_dir}"
d_channel = 0
e_channel = 1
min_freq_mhz = 10.0
max_freq_mhz = 55.0
segment_isofreq = true
register = false
z_thresh = 4.0

[[jobs]]
type = "vocoder"
"""
    )

    run_pipeline(toml_path)

    cells_df = load_dataframe_safely(out_dir / "vocoder_cells.parquet")
    assert len(cells_df) == 3
    freqs_sorted = sorted(cells_df["freq_mhz_mean"].tolist())
    assert abs(freqs_sorted[0] - 22.3) < 0.9
    assert abs(freqs_sorted[-1] - 34.7) < 0.9

    # Exact additive manifold identity: (F - F_eq) == dF_stoich + dF_manifold
    lhs = cells_df["freq_mhz_mean"] - cells_df["F_eq"]
    rhs = cells_df["dF_stoich"] + cells_df["dF_manifold"]
    assert np.allclose(lhs.to_numpy(), rhs.to_numpy(), atol=1e-6)
    assert "c_all" in cells_df.columns and "perimeter_crofton_px" in cells_df.columns
    assert np.isfinite(cells_df["c_aclonal"]).any()


def test_workflow4_wave_navigator_isochrons_5d_zstack_cli_and_mcp(tmp_path, capsys):
    # 5D volumetric Z-stack (T, Z, C, Y, X) where Z=0 and Z=2 are out-of-phase in one cell!
    T, Z, C, H, W = 48, 3, 2, 24, 24
    dt_s = 4.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    nuc_m = ((yy - 12.0) ** 2 + (xx - 12.0) ** 2) <= 9.0
    masks = np.where(nuc_m, 1, 0).astype(np.uint16)

    arr5 = np.full((T, Z, C, H, W), 40.0, dtype=np.float32)
    f_hz = 0.030  # 30 mHz
    for z_idx, phase_off in enumerate([0.0, 0.5 * np.pi, np.pi]):
        w_n = 20.0 * np.sin(2.0 * np.pi * f_hz * t + phase_off)
        w_c = 15.0 * np.sin(2.0 * np.pi * f_hz * t + phase_off + 1.0)
        arr5[:, z_idx, 0, nuc_m] = 120.0 + w_n[:, None]
        arr5[:, z_idx, 0, (~nuc_m) & (((yy - 12.0) ** 2 + (xx - 12.0) ** 2) <= 36.0)] = 90.0 + w_c[:, None]
        arr5[:, z_idx, 1, nuc_m] = 180.0 + 0.5 * w_n[:, None]

    img_dir = tmp_path / "nav_imgs"
    mask_dir = tmp_path / "nav_masks"
    out_dir = tmp_path / "nav_out"
    img_dir.mkdir()
    mask_dir.mkdir()

    img_fp = img_dir / "zstack_nls_01.ome.tif"
    tifffile.imwrite(
        str(img_fp),
        arr5,
        ome=True,
        metadata={"axes": "TZCYX", "TimeIncrement": dt_s, "TimeIncrementUnit": "s"},
    )
    tifffile.imwrite(str(mask_dir / "zstack_nls_01.ome_masks.tif"), masks)

    nav_toml = tmp_path / "navigator.toml"
    nav_toml.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{mask_dir}"
output = "{out_dir}"
carrier_channel = 0
secondary_channel = 1
window_s = 64.0
step_s = 24.0
min_freq_mhz = 10.0
max_freq_mhz = 55.0
demodulate_envelope = true
window_mode = "hann2"
z_thresh = 2.5
z_policy = "spectral_3d"
prefetch = true

[[jobs]]
type = "navigator"
"""
    )

    run_pipeline(nav_toml)

    win_df = load_dataframe_safely(out_dir / "navigator_windows.parquet")
    cells_df = load_dataframe_safely(out_dir / "navigator_cells.parquet")
    assert len(win_df) >= 4
    assert len(cells_df) == 1
    assert abs(float(cells_df["nuc_freq_med_mhz"].iloc[0]) - 30.0) < 2.0
    assert (out_dir / "navigator_transitions.csv").exists()
    assert (out_dir / "navigator_isochrons.npz").exists()
    iso = np.load(out_dir / "navigator_isochrons.npz")
    assert "struts" in iso and "fulcrum_amp" in iso

    # Verify CLI templates + init
    from cellstream.cli import main as cli_main

    init_toml = tmp_path / "generated_opto.toml"
    with patch.object(sys, "argv", ["cellstream", "templates"]):
        cli_main()
    out_txt = capsys.readouterr().out
    assert "opto_dmd_triage" in out_txt and "zstack_3d_waves" in out_txt

    with patch.object(
        sys,
        "argv",
        ["cellstream", "init", "opto_dmd_triage", "-o", str(init_toml), "--images", str(img_dir), "--results-dir", str(out_dir)],
    ):
        cli_main()
    assert init_toml.exists()

    # Verify shipped example TOMLs parse and pass dry-run validation
    examples_dir = Path(__file__).resolve().parents[1] / "examples" / "workflows"
    for ex_toml in sorted(examples_dir.glob("*.toml")):
        from cellstream.runner import load_job_config
        cfg = load_job_config(ex_toml)
        assert len(cfg["jobs"]) >= 1

    # Verify zero-dependency MCP JSON-RPC tool handlers
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "cellstream"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"inspect_dataset", "list_workflows", "generate_workflow_toml", "validate_pipeline_toml", "run_pipeline_toml"} <= tool_names

    insp_resp = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect_dataset", "arguments": {"path": str(img_fp)}}}
    )
    insp_payload = json.loads(insp_resp["result"]["content"][0]["text"])
    assert insp_payload["acquisition"]["sizes"]["Z"] == 3

    val_resp = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "validate_pipeline_toml", "arguments": {"config_path": str(nav_toml)}}}
    )
    val_payload = json.loads(val_resp["result"]["content"][0]["text"])
    assert val_payload["valid"] is True and val_payload["jobs"][0]["job_type"] == "navigator"
