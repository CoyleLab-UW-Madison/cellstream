"""
tests/test_milestone4_composable_stages.py

Integration tests verifying composable Zarr-backed `.toml` pipeline stages,
arbitrary `type = "custom"` Python hooks, seamless bridging to `cellstream.phase`
(FTLE/defects), `cellstream stages` / `init --composable` CLI, and MCP stage discovery.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import tifffile

from cellstream import list_pipeline_stages, load_dataframe_safely, load_zarr, run_pipeline
from cellstream.cli import main as cli_main
from cellstream.mcp_server import handle_jsonrpc_message
from cellstream.runner import load_job_config


def test_composable_3d_hybrid_pipeline_and_custom_hook(tmp_path):
    T, Z, C, H, W = 32, 6, 2, 32, 32
    dt_s = 5.0
    t = np.arange(T, dtype=np.float32) * dt_s
    freq_hz = 0.025  # 25 mHz (40 s period)

    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)
    shell = (((zz - 2.5) / 2.2) ** 2 + ((yy - 16.0) / 10.0) ** 2 + ((xx - 16.0) / 10.0) ** 2) <= 1.0
    core = (((zz - 2.5) / 1.8) ** 2 + ((yy - 16.0) / 4.2) ** 2 + ((xx - 16.0) / 4.2) ** 2) <= 1.0

    vol = np.full((T, Z, C, H, W), 80.0, dtype=np.float32)
    lag_s = 2.0
    rng = np.random.default_rng(11)
    for ti in range(T):
        # Introduce gradual lateral drift across time to exercise 3D registration stage
        dy = 0.06 * ti
        dx = -0.05 * ti
        car_w = 55.0 * np.sin(2.0 * np.pi * freq_hz * t[ti])
        resp_w = 45.0 * np.sin(2.0 * np.pi * freq_hz * (t[ti] + lag_s))

        f0 = np.full((Z, H, W), 80.0, dtype=np.float32)
        f1 = np.full((Z, H, W), 80.0, dtype=np.float32)
        f0[shell] += 140.0
        f1[shell] += 110.0
        f0[core] += 120.0 + car_w
        f1[core] += 100.0 + resp_w
        if dy != 0.0 or dx != 0.0:
            f0 = 80.0 + ndi.shift(f0 - 80.0, (0.0, dy, dx), order=1, mode="nearest")
            f1 = 80.0 + ndi.shift(f1 - 80.0, (0.0, dy, dx), order=1, mode="nearest")

        vol[ti, :, 0] = f0 + rng.normal(0.0, 0.8, size=(Z, H, W))
        vol[ti, :, 1] = f1 + rng.normal(0.0, 0.8, size=(Z, H, W))

    img_dir = tmp_path / "images"
    out_dir = tmp_path / "hybrid_results"
    img_dir.mkdir()
    img_fp = img_dir / "spheroid_3d.tif"
    tifffile.imwrite(
        str(img_fp),
        np.clip(vol, 0.0, 65535.0).astype(np.float32),
        imagej=True,
        resolution=(1.0 / 0.8, 1.0 / 0.8),
        metadata={"axes": "TZCYX", "finterval": dt_s, "spacing": 2.5, "unit": "um"},
    )

    hook_py = tmp_path / "my_hook.py"
    hook_py.write_text(
        """
import numpy as np
import pandas as pd
from cellstream.io import load_zarr

def compute_domain_index(stores):
    rows = []
    for sp in stores:
        st = load_zarr(str(sp))
        freq = st["freq_mhz"].numpy()
        zsc = st["z_score"].numpy()
        lbl = st["masks_3d"].numpy()
        active = lbl > 0
        rows.append(
            {
                "store": sp.name,
                "n_domains": int(lbl.max()),
                "active_voxels": int(active.sum()),
                "median_freq_mhz": float(np.nanmedian(freq[active])) if active.any() else np.nan,
                "peak_z": float(np.nanmax(zsc)),
            }
        )
    return pd.DataFrame(rows)
""",
        encoding="utf-8",
    )

    toml_fp = tmp_path / "hybrid.toml"
    toml_fp.write_text(
        f"""
[defaults]
images = "{img_dir}"
output = "{out_dir}"
carrier_channel = 0
responder_channel = 1
min_freq_mhz = 12.0
max_freq_mhz = 48.0

[[jobs]]
type = "ingest"
z_policy = "keep"
auto_crop_tissue = true
margin_xy_px = 4

[[jobs]]
type = "lag_align"
channel_delays_s = [0.0, {lag_s}]

[[jobs]]
type = "register"
reg_channel = 0
temporal_block_s = 40.0

[[jobs]]
type = "vocoder"
z_policy = "keep"

[[jobs]]
type = "segment_domains"
z_thresh = 2.5
min_voxels = 8

[[jobs]]
type = "windowed_vocoder"
window_s = 80.0
step_s = 40.0
z_thresh = 2.5
min_voxels = 8

[[jobs]]
type = "track_4d"

[[jobs]]
type = "coupled_cwt"
coupling_mode = "burst_null"
save_wave_channels = true
fdr_alpha = 0.25
min_z_floor = 2.0
min_r_floor = 0.25
min_burst_cycles = 2.0

[[jobs]]
type = "viz3d"
modes = ["showcase", "cutaway"]
z_min = 2.5
max_grid_size = 48

[[jobs]]
type = "export_hyperstack"
write_ijm = true

[[jobs]]
type = "custom"
callable = "my_hook.py:compute_domain_index"
table_name = "custom_domain_index"
""",
        encoding="utf-8",
    )

    run_pipeline(toml_fp)

    store_p = out_dir / "spheroid_3d.zarr"
    assert store_p.exists()
    st = load_zarr(str(store_p))
    for k in ("raw_timeseries", "processed", "freq_mhz", "z_score", "masks_3d", "window_masks_3d", "tracked_masks_4d", "wave_enhanced_4ch"):
        assert k in st, f"Missing expected key '{k}' in {store_p}"

    cells_df = load_dataframe_safely(out_dir / "spheroid_3d_cells.parquet")
    tracks_df = load_dataframe_safely(out_dir / "spheroid_3d_tracks_4d.parquet")
    bursts_df = load_dataframe_safely(out_dir / "spheroid_3d_burst_summary.parquet")
    custom_df = load_dataframe_safely(out_dir / "custom_domain_index.parquet")

    assert len(cells_df) >= 1
    assert len(tracks_df) >= 1
    assert len(bursts_df) >= 1
    assert len(custom_df) == 1 and int(custom_df["n_domains"].iloc[0]) >= 1
    assert abs(float(custom_df["median_freq_mhz"].iloc[0]) - 25.0) < 3.0

    assert (out_dir / "spheroid_3d_showcase.png").exists()
    assert (out_dir / "spheroid_3d_cutaway.png").exists()
    assert (out_dir / "spheroid_3d_hyperstack.tif").exists()
    assert (out_dir / "spheroid_3d_hyperstack_open_in_fiji.ijm").exists()


def test_composable_2d_compartments_manifold_and_phase_bridge(tmp_path):
    T, C, H, W = 40, 2, 32, 32
    dt_s = 3.0
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    out_dir = tmp_path / "out_2d"
    img_dir.mkdir()
    mask_dir.mkdir()

    def _make_fov(stem: str, d_amp: float, e_amp: float, f1_hz: float, f2_hz: float):
        arr = np.full((T, C, H, W), 50.0, dtype=np.float32)
        masks = np.zeros((H, W), dtype=np.uint16)
        c1 = ((yy - 10.0) ** 2 + (xx - 10.0) ** 2) <= 12.0
        c2 = ((yy - 22.0) ** 2 + (xx - 22.0) ** 2) <= 12.0
        masks[c1] = 1
        masks[c2] = 2

        for ti in range(T):
            # Traveling wave phase gradient inside cells so FTLE/defects work cleanly
            w1 = 15.0 * np.sin(2.0 * np.pi * f1_hz * t[ti] - 0.35 * xx)
            w2 = 15.0 * np.sin(2.0 * np.pi * f2_hz * t[ti] - 0.35 * xx)
            arr[ti, 0, c1] += d_amp + w1[c1]
            arr[ti, 1, c1] += e_amp + 0.6 * w1[c1]
            arr[ti, 0, c2] += 1.2 * d_amp + w2[c2]
            arr[ti, 1, c2] += 1.4 * e_amp + 0.6 * w2[c2]

        tifffile.imwrite(
            str(img_dir / f"{stem}.tif"),
            arr,
            imagej=True,
            resolution=(1.0 / 0.5, 1.0 / 0.5),
            metadata={"axes": "TCYX", "finterval": dt_s, "unit": "um"},
        )
        tifffile.imwrite(str(mask_dir / f"{stem}_masks.tif"), masks)

    _make_fov("ctrl_fov", d_amp=100.0, e_amp=80.0, f1_hz=0.020, f2_hz=0.032)
    _make_fov("pert_fov", d_amp=110.0, e_amp=90.0, f1_hz=0.028, f2_hz=0.036)

    toml_fp = tmp_path / "pipe_2d.toml"
    toml_fp.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{mask_dir}"
output = "{out_dir}"
carrier_channel = 0
d_channel = 0
e_channel = 1
min_freq_mhz = 8.0
max_freq_mhz = 60.0

[[jobs]]
type = "ingest"

[[jobs]]
type = "register"
reg_channel = 0

[[jobs]]
type = "compartments"
compartment_mode = "nuclear_cyto"

[[jobs]]
type = "windowed_vocoder"
window_s = 60.0
step_s = 30.0
z_thresh = 2.0

[[jobs]]
type = "vocoder"

[[jobs]]
type = "manifold"
reference_pattern = "ctrl"
manifold_bins = 8

[[jobs]]
type = "coherence"
coherence_radius_um = 40.0

[[jobs]]
type = "crop_cells"
include_analytic_phase = true
min_mask_size = 8

[[jobs]]
type = "phase"
ftle_integration_time = 8
smooth_sigma = 1.0
defect_window_size = 3
""",
        encoding="utf-8",
    )

    run_pipeline(toml_fp)

    st_ctrl = load_zarr(str(out_dir / "ctrl_fov.zarr"))
    assert "nuclear_masks" in st_ctrl and "cyto_masks" in st_ctrl
    assert "manifold" in st_ctrl
    assert "cells" in st_ctrl

    man_df = load_dataframe_safely(out_dir / "cells_manifold.parquet")
    assert len(man_df) == 4
    assert {"dF_manifold", "dF_stoich", "log2_ED"}.issubset(man_df.columns)

    ctrl_cells = load_dataframe_safely(out_dir / "ctrl_fov_cells.parquet")
    assert {"perimeter_crofton_px", "c_all", "dF_manifold"}.issubset(ctrl_cells.columns)
    nav_cells = load_dataframe_safely(out_dir / "ctrl_fov_navigator_cells.parquet")
    assert len(nav_cells) == 2

    phase_pq = load_dataframe_safely(out_dir / "ctrl_fov_phase_features.parquet")
    assert len(phase_pq) > 0
    cell_keys = [k for k in st_ctrl["cells"].keys() if k != "_attrs"]
    assert len(cell_keys) == 2
    c0 = st_ctrl["cells"][cell_keys[0]]
    assert "phase" in c0 and "defects" in c0 and "flow" in c0
    assert "winding_number" in c0["defects"]
    assert "ftle_forward" in c0["flow"]


def test_cli_stages_composable_init_and_mcp_stage_catalog(tmp_path, capsys):
    stages = list_pipeline_stages()
    names = {s["name"] for s in stages}
    assert {"ingest", "lag_align", "register", "compartments", "segment_domains", "vocoder", "windowed_vocoder", "track_4d", "coupled_cwt", "manifold", "coherence", "crop_cells", "phase", "viz3d", "export_hyperstack", "custom"} <= names

    with patch.object(sys, "argv", ["cellstream", "stages"]):
        cli_main()
    out_txt = capsys.readouterr().out
    assert "lag_align" in out_txt and "custom" in out_txt

    comp_toml = tmp_path / "volumetric_composable.toml"
    with patch.object(
        sys,
        "argv",
        ["cellstream", "init", "volumetric_3d", "--composable", "-o", str(comp_toml), "--images", str(tmp_path), "--results-dir", str(tmp_path / "res")],
    ):
        cli_main()
    cfg = load_job_config(comp_toml)
    job_types = [j["type"] for j in cfg["jobs"]]
    assert job_types == ["manifest", "ingest", "lag_align", "register", "vocoder", "segment_domains", "track_4d", "coupled_cwt", "viz3d"]

    mcp_list = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "list_pipeline_stages", "arguments": {}}})
    mcp_payload = json.loads(mcp_list["result"]["content"][0]["text"])
    assert any(s["name"] == "custom" for s in mcp_payload["stages"])

    mcp_gen = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "generate_workflow_toml",
                "arguments": {
                    "preset": "stemcell_vocoder",
                    "images": str(tmp_path),
                    "output": str(tmp_path / "res"),
                    "composable": True,
                },
            },
        }
    )
    gen_payload = json.loads(mcp_gen["result"]["content"][0]["text"])
    assert gen_payload["composable"] is True and 'type = "manifold"' in gen_payload["toml"]
