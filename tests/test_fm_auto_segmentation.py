"""
Comprehensive unit and integration tests for general-purpose, mask-free 2D and 3D
FM-barcode auto-segmentation across Python API, FFT/CWT/STFT pipelines, TOML
presets, CLI, and MCP.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
import torch

import cellstream as cs
from cellstream.compartments import (
    extract_fm_maps_from_fft,
    segment_fm_barcodes,
    segment_isofreq_objects,
    segment_isofreq_objects_3d,
)
from cellstream.cwt.process import process_cwt_image_cellstreams
from cellstream.fft.process import process_folder_cellstreams, process_image_cellstreams
from cellstream.fft.utils import generate_fft_features
from cellstream.mcp_server import handle_jsonrpc_message
from cellstream.runner import load_job_config, resolve_job_params, run_job, run_pipeline
from cellstream.spectral import generate_vocoder_features
from cellstream.stft.process import process_stft_image_cellstreams
from cellstream.workflows.templates import get_workflow_template


def _make_touching_fm_movie_2d(
    T: int = 120,
    H: int = 64,
    W: int = 64,
    dt_s: float = 2.0,
    add_drift_step: bool = False,
    seed: int = 11,
):
    """
    Create a 2-channel 2D movie (T, 2, H, W) containing:
      - Cell 1 (22 mHz): solid disk touching Cell 2
      - Cell 2 (40 mHz): solid disk touching Cell 1
      - Cell 3 (31 mHz): hollow-nucleus ring cell (dark unoscillating core)
      - Cell 4 (52 mHz): 2-lobe standing-wave cell separated by a 2-px node gap
      - Optional thin 2-px neurite-like filament (18 mHz) for radius-filter testing
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    c1 = ((yy - 18.0) ** 2 + (xx - 16.0) ** 2) <= 7.0**2
    c2 = ((yy - 18.0) ** 2 + (xx - 29.0) ** 2) <= 7.0**2  # touches c1 at x=22..23
    c3_outer = ((yy - 44.0) ** 2 + (xx - 18.0) ** 2) <= 8.0**2
    c3_core = ((yy - 44.0) ** 2 + (xx - 18.0) ** 2) <= 3.0**2
    c3_ring = c3_outer & (~c3_core)

    # Standing-wave cell: two opposite-phase lobes separated by a 2-px node along x=47..48
    c4_left = ((yy - 42.0) ** 2 + (xx - 43.0) ** 2) <= 4.5**2
    c4_right = ((yy - 42.0) ** 2 + (xx - 52.0) ** 2) <= 4.5**2
    c4_bridge = (np.abs(yy - 42.0) <= 3.0) & (xx >= 44.0) & (xx <= 51.0)

    # Thin filament (width ~2 px, length 18 px)
    filament = (np.abs(yy - 16.0) <= 1.0) & (xx >= 42.0) & (xx <= 59.0)

    ch0 = np.full((T, H, W), 120.0, dtype=np.float32) + rng.normal(0.0, 2.0, (T, H, W)).astype(np.float32)
    ch1 = np.full((T, H, W), 100.0, dtype=np.float32) + rng.normal(0.0, 2.0, (T, H, W)).astype(np.float32)

    # Bright basal fluorescence on cells (including the standing-wave node bridge)
    for m, base in [(c1, 180.0), (c2, 180.0), (c3_ring, 190.0), (c4_left | c4_right | c4_bridge, 185.0), (filament, 160.0)]:
        ch0[:, m] += base
        ch1[:, m] += 0.8 * base

    # Distinct FM barcodes
    ch0[:, c1] += 50.0 * np.sin(2.0 * np.pi * 0.022 * t)[:, None]
    ch1[:, c1] += 35.0 * np.cos(2.0 * np.pi * 0.022 * t)[:, None]

    ch0[:, c2] += 50.0 * np.sin(2.0 * np.pi * 0.040 * t)[:, None]
    ch1[:, c2] += 35.0 * np.sin(2.0 * np.pi * 0.040 * t + 0.5)[:, None]

    ch0[:, c3_ring] += 50.0 * np.sin(2.0 * np.pi * 0.031 * t)[:, None]
    ch1[:, c3_ring] += 30.0 * np.sin(2.0 * np.pi * 0.031 * t + 1.0)[:, None]

    ch0[:, c4_left] += 50.0 * np.sin(2.0 * np.pi * 0.052 * t)[:, None]
    ch0[:, c4_right] += 50.0 * np.sin(2.0 * np.pi * 0.052 * t + np.pi)[:, None]  # opposite phase across node
    ch1[:, c4_left | c4_right] += 30.0 * np.cos(2.0 * np.pi * 0.052 * t)[:, None]

    ch0[:, filament] += 45.0 * np.sin(2.0 * np.pi * 0.018 * t)[:, None]

    if add_drift_step:
        # Smooth ligand-pipetting ramp + exponential photobleaching (multiplicative on cells + slow drift on a bg patch)
        ramp = (180.0 / (1.0 + np.exp(-(t - 0.4 * T * dt_s) / 14.0)) + 130.0 * np.exp(-t / 95.0)).astype(np.float32)
        fg_union = c1 | c2 | c3_ring | c4_left | c4_right | c4_bridge | filament
        ch0[:, fg_union] += ramp[:, None]
        # Purely non-oscillating slow-drift background corner to test left-shoulder self-suppression
        bg_drift = ((yy - 8.0) ** 2 + (xx - 8.0) ** 2) <= 4.0**2
        ch0[:, bg_drift] += (0.8 * ramp)[:, None]

    mov = np.stack([ch0, ch1], axis=1)
    regions = {
        "c1": c1,
        "c2": c2,
        "c3_outer": c3_outer,
        "c3_core": c3_core,
        "c4_left": c4_left,
        "c4_right": c4_right,
        "filament": filament,
    }
    return mov, regions


def test_vocoder_subband_drift_exclusion_and_left_shoulder_guard():
    mov, regions = _make_touching_fm_movie_2d(T=120, dt_s=2.0, add_drift_step=True)
    # Without sub-band exclusion, strong pipetting step inflates background std and crushes z_score
    voc_old = generate_vocoder_features(
        mov[:, 0],
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        exclude_subband_from_bg=False,
        device="cpu",
    )
    voc_new = generate_vocoder_features(
        mov[:, 0],
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        exclude_subband_from_bg=True,
        device="cpu",
    )
    z_old_c1 = float(voc_old["z_score"][0][regions["c1"]].median())
    z_new_c1 = float(voc_new["z_score"][0][regions["c1"]].median())
    assert z_new_c1 > z_old_c1 + 2.0
    assert z_new_c1 > 6.0

    # Background non-oscillating drift corner must remain low z_score (left-shoulder guard)
    bg_corner = np.zeros((64, 64), dtype=bool)
    bg_corner[4:12, 4:12] = True
    z_bg = float(voc_new["z_score"][0][bg_corner].median())
    assert z_bg < 4.5
    assert voc_new["_attrs"]["k_min"] >= 3
    assert voc_new["_attrs"]["n_band_bins"] > 5


def test_segment_fm_barcodes_2d_touching_hollow_node_radius_and_downsample(tmp_path):
    mov, regions = _make_touching_fm_movie_2d(T=120, dt_s=2.0, add_drift_step=True)
    save_p = tmp_path / "saved_fm_masks.tif"

    masks, feat = segment_fm_barcodes(
        mov,
        carrier_channel=0,
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        z_thresh="auto",
        freq_cliff_mhz="auto",
        min_area_px="auto",
        fill_holes=True,
        save_masks_path=save_p,
        device="cpu",
        return_features=True,
    )

    assert masks.shape == (64, 64)
    assert save_p.exists()
    reloaded = tifffile.imread(str(save_p))
    assert np.array_equal(reloaded, masks)

    # 1. Touching cells c1 (22 mHz) and c2 (40 mHz) split into distinct labels
    lbl_c1 = int(masks[18, 16])
    lbl_c2 = int(masks[18, 29])
    assert lbl_c1 > 0 and lbl_c2 > 0 and lbl_c1 != lbl_c2

    # 2. Hollow-nucleus cell c3 filled across its dark unoscillating core
    lbl_c3_ring = int(masks[44, 12])
    lbl_c3_core = int(masks[44, 18])
    assert lbl_c3_ring > 0 and lbl_c3_core == lbl_c3_ring

    # 3. Standing-wave 2-lobe cell c4 bridged into a single object
    lbl_c4_l = int(masks[42, 43])
    lbl_c4_r = int(masks[42, 52])
    assert lbl_c4_l > 0 and lbl_c4_l == lbl_c4_r

    # 4. Thin filament suppression via min_object_radius_px
    lbl_fil_before = int(masks[16, 50])
    assert lbl_fil_before > 0
    masks_soma_only = segment_fm_barcodes(
        mov,
        carrier_channel=0,
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        min_object_radius_px=2.5,
        device="cpu",
    )
    assert int(masks_soma_only[16, 50]) == 0
    assert int(masks_soma_only[18, 16]) > 0
    assert int(masks_soma_only[18, 29]) > 0
    assert int(masks_soma_only[44, 18]) > 0

    # 5. Scale-adaptive 0.5x spatial downsampling invariance (no hardcoded pixel sizes)
    mov_half = mov[:, :, ::2, ::2]
    masks_half, feat_half = segment_fm_barcodes(
        mov_half,
        carrier_channel=0,
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        device="cpu",
        return_features=True,
    )
    assert masks_half.shape == (32, 32)
    h1 = int(masks_half[9, 8])
    h2 = int(masks_half[9, 14])
    h3 = int(masks_half[22, 9])
    assert h1 > 0 and h2 > 0 and h3 > 0
    assert len({h1, h2, h3}) == 3
    assert feat_half["info"]["min_area_px"] < feat["info"]["min_area_px"]


def test_segment_fm_barcodes_3d_volumetric_split():
    # 5D (T, Z, C, Y, X) synthetic spheroid with two touching 3D oscillating cells at 20 mHz vs 42 mHz
    T, Z, C, H, W = 64, 10, 2, 32, 32
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    zz, yy, xx = np.mgrid[0:Z, 0:H, 0:W].astype(np.float32)

    cell_a = (((zz - 4.0) / 2.2) ** 2 + ((yy - 16.0) / 5.5) ** 2 + ((xx - 11.0) / 5.5) ** 2) <= 1.0
    cell_b = (((zz - 5.0) / 2.2) ** 2 + ((yy - 16.0) / 5.5) ** 2 + ((xx - 21.0) / 5.5) ** 2) <= 1.0

    rng = np.random.default_rng(19)
    vol = np.full((T, Z, C, H, W), 100.0, dtype=np.float32) + rng.normal(0.0, 2.0, (T, Z, C, H, W)).astype(np.float32)
    vol[:, :, 0][np.broadcast_to(cell_a, (T, Z, H, W))] += np.broadcast_to(
        (55.0 * np.sin(2.0 * np.pi * 0.020 * t))[:, None, None, None], (T, Z, H, W)
    )[np.broadcast_to(cell_a, (T, Z, H, W))]
    vol[:, :, 0][np.broadcast_to(cell_b, (T, Z, H, W))] += np.broadcast_to(
        (55.0 * np.sin(2.0 * np.pi * 0.042 * t))[:, None, None, None], (T, Z, H, W)
    )[np.broadcast_to(cell_b, (T, Z, H, W))]

    masks_3d, feat_3d = segment_fm_barcodes(
        vol,
        carrier_channel=0,
        dt_s=dt_s,
        min_freq_mhz=10.0,
        max_freq_mhz=70.0,
        voxel_um=(2.0, 1.0, 1.0),
        z_policy="keep",
        device="cpu",
        return_features=True,
    )
    assert masks_3d.shape == (Z, H, W)
    la = int(masks_3d[4, 16, 11])
    lb = int(masks_3d[5, 16, 21])
    assert la > 0 and lb > 0 and la != lb
    assert feat_3d["info"]["n_objects"] == 2


def test_extract_fm_maps_from_fft_and_mask_free_fft_cwt_stft_pipelines(tmp_path):
    mov, regions = _make_touching_fm_movie_2d(T=96, H=48, W=48, dt_s=2.0, add_drift_step=False)
    mov_t = torch.from_numpy(mov)

    # 1. Reuse precomputed generate_fft_features -> extract_fm_maps_from_fft -> segment_fm_barcodes
    fft_feat = generate_fft_features(mov_t, normalize_histogram=False, device="cpu")
    fm_maps = extract_fm_maps_from_fft(fft_feat, carrier_index=0, cutoff_frequency_bin=3, max_bin=18, dt_s=2.0)
    assert fm_maps["freq_mhz"].shape == (48, 48)
    assert abs(float(np.median(fm_maps["freq_mhz"][regions["c1"]])) - 22.0) < 2.0
    assert abs(float(np.median(fm_maps["freq_mhz"][regions["c2"]])) - 40.0) < 2.0

    masks_from_fft = segment_fm_barcodes(
        mov_t,
        fft_features=fft_feat,
        carrier_channel=0,
        dt_s=2.0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        device="cpu",
    )
    assert int(masks_from_fft[18, 16]) > 0
    assert int(masks_from_fft[18, 29]) > 0
    assert int(masks_from_fft[18, 16]) != int(masks_from_fft[18, 29])

    # 2. Mask-free process_image_cellstreams (FFT)
    df_fft, auto_masks_fft = process_image_cellstreams(
        mov_t,
        masks=None,
        carrier_index=0,
        channel_names=["minD", "minE"],
        sampling={"fs": 0.5, "N": 96},
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        device="cpu",
        return_masks=True,
    )
    assert len(df_fft[df_fft["cell_id"] > 0]) >= 3
    assert auto_masks_fft.shape == (48, 48) and int(auto_masks_fft.max()) >= 3

    # 3. Mask-free process_folder_cellstreams saves auto_masks/*_fm_masks.tif
    img_dir = tmp_path / "imgs"
    out_dir = tmp_path / "fft_out"
    img_dir.mkdir()
    tif_p = img_dir / "demo_fm.ome.tif"
    tifffile.imwrite(
        str(tif_p),
        np.clip(mov, 0, 65535).astype(np.uint16),
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
    )
    df_folder = process_folder_cellstreams(
        str(img_dir),
        masks_directory=None,
        carrier_index=0,
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        output=str(out_dir),
        save_auto_masks=True,
        device="cpu",
    )
    assert len(df_folder[df_folder["cell_id"] > 0]) >= 3
    assert (out_dir / "auto_masks" / "demo_fm.ome_fm_masks.tif").exists()

    # 4. Mask-free CWT with Lock-In demodulation
    df_cwt, cwt_masks = process_cwt_image_cellstreams(
        mov_t,
        masks=None,
        carrier_channel=0,
        channel_names=["minD", "minE"],
        channel_outputs={0: ["amp", "freq"], 1: ["amp", "lock_in", "lock_in_phase"]},
        sampling={"fs": 0.5, "N": 96},
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        blocks=4,
        use_gpu=False,
        return_masks=True,
    )
    assert len(df_cwt) > 0
    assert int(cwt_masks.max()) >= 3
    assert "lock_in" in set(df_cwt["feature"].unique())
    assert "lock_in_phase" in set(df_cwt["feature"].unique())

    # 5. Mask-free STFT
    df_stft, stft_masks = process_stft_image_cellstreams(
        mov_t,
        masks=None,
        carrier_channel=0,
        channel_names=["minD", "minE"],
        channel_outputs={0: ["amp", "freq"], 1: ["amp"]},
        n_fft=32,
        hop_length=8,
        sampling={"fs": 0.5, "N": 96},
        min_freq_mhz=14.0,
        max_freq_mhz=70.0,
        blocks=4,
        use_gpu=False,
        return_masks=True,
    )
    assert len(df_stft) > 0
    assert int(stft_masks.max()) >= 3


def test_fm_segment_preset_cli_runner_and_mcp(tmp_path, capsys):
    mov, _ = _make_touching_fm_movie_2d(T=96, H=48, W=48, dt_s=2.0, add_drift_step=False)
    img_dir = tmp_path / "fm_imgs"
    out_compact = tmp_path / "out_compact"
    out_comp = tmp_path / "out_composable"
    img_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "sample_01.ome.tif"),
        np.clip(mov, 0, 65535).astype(np.uint16),
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
    )

    # 1. Compact fm_segment TOML executes end-to-end without masks
    toml_compact = tmp_path / "fm_compact.toml"
    toml_compact.write_text(
        get_workflow_template(
            "fm_segment",
            images=str(img_dir),
            output=str(out_compact),
            overrides={"min_freq_mhz": 14.0, "max_freq_mhz": 70.0, "device": "cpu"},
        ),
        encoding="utf-8",
    )
    run_pipeline(toml_compact)
    assert any(out_compact.glob("manifest.*"))
    assert (out_compact / "auto_masks" / "sample_01.ome_fm_masks.tif").exists()
    assert any(out_compact.glob("fft_summary.*"))

    # 2. Composable fm_segment TOML (manifest -> ingest -> vocoder -> segment_domains)
    toml_comp = tmp_path / "fm_composable.toml"
    toml_comp.write_text(
        get_workflow_template(
            "fft_auto_segment",  # verify alias resolution too
            images=str(img_dir),
            output=str(out_comp),
            overrides={"min_freq_mhz": 14.0, "max_freq_mhz": 70.0, "device": "cpu"},
            composable=True,
        ),
        encoding="utf-8",
    )
    cfg_comp = load_job_config(toml_comp)
    assert [j["type"] for j in cfg_comp["jobs"]] == ["manifest", "ingest", "vocoder", "segment_domains"]
    run_pipeline(toml_comp)
    assert any(out_comp.glob("*_fm_masks.tif"))

    # 3. CLI `cellstream init fm_segment`
    from cellstream.cli import main as cli_main

    cli_toml = tmp_path / "cli_fm.toml"
    with patch.object(
        sys,
        "argv",
        ["cellstream", "init", "fm_segment", "-o", str(cli_toml), "--images", str(img_dir), "--results-dir", str(out_compact)],
    ):
        cli_main()
    assert cli_toml.exists()
    assert "auto_segment" in cli_toml.read_text(encoding="utf-8")

    # 4. MCP list_workflows + generate_workflow_toml + validate_pipeline_toml
    resp_list = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_workflows", "arguments": {}}})
    assert "fm_segment" in resp_list["result"]["content"][0]["text"]

    mcp_toml = tmp_path / "mcp_fm.toml"
    resp_gen = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "generate_workflow_toml",
                "arguments": {
                    "preset": "fm_segment",
                    "images": str(img_dir),
                    "output": str(out_compact),
                    "output_path": str(mcp_toml),
                },
            },
        }
    )
    assert mcp_toml.exists()
    resp_val = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "validate_pipeline_toml", "arguments": {"config_path": str(mcp_toml)}},
        }
    )
    assert resp_val["result"]["isError"] is False
