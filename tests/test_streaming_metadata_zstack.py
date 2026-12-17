"""
tests/test_streaming_metadata_zstack.py

Tests for bounded-memory streaming, hardware metadata inspection, and Z-stack policies:
- Pure-PyTorch `scatter_mean_std` & `nan_for_missing` track extraction
- Hardware metadata inspection (OME-TIFF, ImageJ TIFF, mocked ND2 turret/stim/DMD/PFS)
- 5D Z-stack policies & 3D out-of-phase post-spectral projection
- Chunked `MovieStream`, ring-buffer `iter_temporal_windows`, `/dev/shm` T-chunked Zarr
- `traces_to_4d` / `traces_from_4d` direct trace transforms
- `cellstream inspect` CLI & `manifest -> preprocess -> cwt -> fft` runner metadata propagation
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
import torch

import cellstream as cs
from cellstream.analysis import extract_single_cell_data
from cellstream.cwt.utils import extract_cwt_cellstreams, generate_cwt_image_cellstreams
from cellstream.fft.utils import generate_fft_features, query_fft_features
from cellstream.io import (
    TorchZarrStore,
    load_image,
    load_masks,
    open_stream,
    plan_memory_strategy,
)
from cellstream.large_data import convert_to_t_chunked_zarr
from cellstream.metadata import (
    AcquisitionMetadata,
    build_epochs_from_pulses,
    build_folder_manifest,
    freq_mhz_to_fft_bins,
    inspect_file_metadata,
    rasterize_dmd_rois,
)
from cellstream.runner import run_pipeline
from cellstream.stft.utils import extract_stft_cellstreams
from cellstream.utils import (
    normalize_dims,
    scatter_mean_std,
    traces_from_4d,
    traces_to_4d,
)
from cellstream.zstack import project_spectral_across_z, reduce_z_stack


def test_pure_torch_scatter_mean_std_and_dynamic_tracks():
    # Static 2D mask with uint16 labels (no int64 upfront cast needed)
    src = torch.tensor(
        [
            [1.0, 2.0, 10.0, 20.0],
            [3.0, 4.0, 30.0, 40.0],
        ],
        dtype=torch.float32,
    )
    idx = torch.tensor([0, 0, 2, 2], dtype=torch.uint16)
    mean, std = scatter_mean_std(src, idx, dim=-1, dim_size=3, unbiased=True, empty_fill=float("nan"))

    assert torch.allclose(mean[:, 0], torch.tensor([1.5, 3.5]))
    assert torch.isnan(mean[:, 1]).all()
    assert torch.allclose(mean[:, 2], torch.tensor([15.0, 35.0]))
    assert torch.allclose(std[:, 0], torch.tensor([math.sqrt(0.5), math.sqrt(0.5)]), atol=1e-5)

    # Dynamic tracked masks in CWT/STFT extraction with absent cell frame -> NaN
    feats = torch.ones((4, 1, 4, 4), dtype=torch.float32) * 3.0
    feats[2] = 7.0
    masks = torch.zeros((4, 4, 4), dtype=torch.int32)
    masks[:, 0:2, 0:2] = 1
    masks[0:2, 2:4, 2:4] = 2  # Cell 2 disappears on frames 2 and 3

    cwt_m, cwt_s = extract_cwt_cellstreams(feats, masks, nan_for_missing=True, time_chunk_size=2)
    assert cwt_m.shape == (3, 1, 4)
    assert torch.allclose(cwt_m[1, 0], torch.tensor([3.0, 3.0, 7.0, 3.0]))
    assert torch.allclose(cwt_m[2, 0, :2], torch.tensor([3.0, 3.0]))
    assert torch.isnan(cwt_m[2, 0, 2:]).all()
    assert torch.isnan(cwt_s[2, 0, 2:]).all()

    stft_m, _ = extract_stft_cellstreams(feats, masks, nan_for_missing=True, time_chunk_size=2)
    assert torch.isnan(stft_m[2, 0, 2:]).all()


def test_metadata_ome_tiff_and_mocked_nd2(tmp_path):
    # 1. OME-TIFF 5D TZCYX inspection
    arr5d = np.zeros((6, 3, 2, 16, 16), dtype=np.uint16)
    ome_path = tmp_path / "sample.ome.tif"
    tifffile.imwrite(
        str(ome_path),
        arr5d,
        ome=True,
        metadata={
            "axes": "TZCYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "um",
            "PhysicalSizeZ": 2.0,
            "PhysicalSizeZUnit": "um",
            "TimeIncrement": 4.0,
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["MinD", "MinE"]},
        },
    )
    meta = inspect_file_metadata(ome_path)
    assert meta.format == "tiff"
    assert meta.sizes["T"] == 6 and meta.sizes["Z"] == 3 and meta.sizes["C"] == 2
    assert meta.dt_s == pytest.approx(4.0)
    assert meta.fs_hz == pytest.approx(0.25)
    assert meta.voxel_um["x"] == pytest.approx(0.5)
    assert meta.voxel_um["z"] == pytest.approx(2.0)
    assert meta.channel_names == ["MinD", "MinE"]
    assert any("Z-stack" in w for w in meta.warnings)

    meta_ds = meta.transformed(downsample_by=0.5, t_stride=2, channels=[1, 0])
    assert meta_ds.sizes["T"] == 3 and meta_ds.sizes["Z"] == 1
    assert meta_ds.sizes["Y"] == 8 and meta_ds.sizes["X"] == 8
    assert meta_ds.voxel_um["x"] == pytest.approx(1.0)
    assert meta_ds.dt_s == pytest.approx(8.0)
    assert meta_ds.channel_names == ["MinE", "MinD"]

    # 2. Mocked ND2 header with turret delay, stimulation pulses, PFS drop, and Ring/Rectangle ROIs
    class _MockND2:
        sizes = {"T": 10, "C": 3, "Y": 64, "X": 64}
        shape = (10, 3, 64, 64)
        dtype = np.dtype("uint16")
        text_info = {
            "description": (
                "Camera Name: Prime 95B\n"
                "Plane #1: 555\nTurret-Up: 2\n"
                "Plane #2: 475\nTurret-Up: 2\n"
                "Plane #3: DAPI\nTurret-Up: 6\nTurret-Lo: 2\n"
            )
        }
        metadata = SimpleNamespace(
            channels=[
                SimpleNamespace(
                    channel=SimpleNamespace(name="555"),
                    microscope=SimpleNamespace(objectiveMagnification=20.0, objectiveNumericalAperture=0.75),
                ),
                SimpleNamespace(channel=SimpleNamespace(name="475"), microscope=None),
                SimpleNamespace(channel=SimpleNamespace(name="DAPI"), microscope=None),
            ]
        )
        rois = {}

        class _Rdr:
            chunkmap = {b"CustomData|RoiMetadata_v1!": 1}

            @staticmethod
            def _decode_chunk(_k):
                return {
                    "RoiMetadata_v1": {
                        "Global_Size": 2,
                        "Global_0": {
                            "Id": 1,
                            "Info": {"InterpType": 4, "ShapeType": 11},  # Ring
                            "AnimParams_0": {
                                "Enabled": True,
                                "CenterX": 0.0,
                                "CenterY": 0.0,
                                "RotationZ": 0.0,
                                "InnerToOuterRatio": 0.5,
                                "BoxShape": {"SizeX": 1.0, "SizeY": 1.0},
                            },
                        },
                        "Global_1": {
                            "Id": 2,
                            "Info": {"InterpType": 4, "ShapeType": 3},  # Rectangle
                            "AnimParams_0": {
                                "Enabled": True,
                                "CenterX": -0.5,
                                "CenterY": -0.5,
                                "RotationZ": 0.0,
                                "BoxShape": {"SizeX": 0.5, "SizeY": 0.5},
                            },
                        },
                    }
                }

        _rdr = _Rdr()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def voxel_size(self):
            return SimpleNamespace(x=0.325, y=0.325, z=None)

        def frame_metadata(self, t):
            base = float(t) * 4000.0
            return SimpleNamespace(
                channels=[
                    SimpleNamespace(time=SimpleNamespace(relativeTimeMs=base + 0.0)),
                    SimpleNamespace(time=SimpleNamespace(relativeTimeMs=base + 50.0)),
                    SimpleNamespace(time=SimpleNamespace(relativeTimeMs=base + 1086.5)),
                ]
            )

        def events(self, orient="records"):
            return [
                {"Time [s]": 0.0, "T Index": 0, "X Coord [µm]": 0.0, "Y Coord [µm]": 0.0, "PFS Status": 1},
                {"Time [s]": 8.0, "Events": "Stimulation Begin (475 nm: 20.0%)"},
                {"Time [s]": 12.0, "Events": "Stimulation End"},
                {"Time [s]": 13.0, "Events": "Stimulation Begin (475 nm: 20.0%)"},  # merges (<2.5s gap)
                {"Time [s]": 16.0, "Events": "Stimulation End"},
                {"Time [s]": 36.0, "T Index": 9, "X Coord [µm]": 8.0, "Y Coord [µm]": 0.0, "PFS Status": 0},
            ]

    fake_nd2 = tmp_path / "mock.nd2"
    fake_nd2.write_bytes(b"fake")
    with patch("nd2.ND2File", return_value=_MockND2()):
        nd2_meta = inspect_file_metadata(fake_nd2)

    assert nd2_meta.dt_s == pytest.approx(4.0)
    assert nd2_meta.channel_delays_s == pytest.approx([0.0, 0.05, 1.0865])
    assert len(nd2_meta.turret_info) == 3
    assert len(nd2_meta.dmd_rois) == 2
    assert any("turret" in w.lower() for w in nd2_meta.warnings)
    assert any("pfs" in w.lower() for w in nd2_meta.warnings)
    assert any("displacement" in w.lower() for w in nd2_meta.warnings)

    # Merged pulses yield PRE, ON_1, POST_1 epochs
    epoch_states = [e["state"] for e in nd2_meta.epochs]
    assert epoch_states == ["PRE", "ON", "POST"]

    # Verify Ring inner/outer rasterization
    ring_mask = rasterize_dmd_rois([nd2_meta.dmd_rois[0]], 64, 64)
    assert not ring_mask[32, 32]  # inside hole (r=0 < 0.5*R)
    assert ring_mask[32, 44]  # inside annulus (dx=12, R=16, r_hole=8 -> 8 <= 12 <= 16)
    assert not ring_mask[32, 60]  # outside outer radius


def test_zstack_policies_and_3d_spectral_projection():
    # Sharp signal concentrated at Z=1
    T, Z, C, Y, X = 12, 4, 2, 16, 16
    vol = torch.zeros((T, Z, C, Y, X), dtype=torch.float32)
    vol[:, 1, :, 4:12, 4:12] = 10.0
    vol[:, 1, :, 6:10, 6:10] = 25.0
    vol[:, 3, :, :, :] = 5.0  # blurry constant background at Z=3

    assert normalize_dims(vol, z_policy="max").shape == (T, C, Y, X)
    assert normalize_dims(vol, z_policy="keep").shape == (T, Z, C, Y, X)
    assert normalize_dims(vol[:, :, 0], axes="TZYX", z_policy="mean").shape == (T, 1, Y, X)

    bf = reduce_z_stack(vol, z_policy="best_focus")
    assert torch.allclose(bf, vol[:, 1])

    fw = reduce_z_stack(vol, z_policy="focus_weighted")
    assert fw.shape == (T, C, Y, X)

    sl = reduce_z_stack(vol, z_policy="slice", z_index=3)
    assert torch.allclose(sl, vol[:, 3])

    sm = reduce_z_stack(vol, z_policy="slab_max", z_range=(2, 4))
    assert torch.allclose(sm, vol[:, 2:4].max(dim=1).values)

    pct = reduce_z_stack(vol, z_policy="percentile", z_percentile=75.0)
    assert pct.shape == (T, C, Y, X)

    # Synthetic 3D out-of-phase wave across Z=2:
    # Slice z=0 and z=1 oscillate in anti-phase (pi offset), so raw intensity MIP/mean cancels oscillation,
    # while per-Z FFT + project_spectral_across_z preserves the oscillation!
    Tz = 40
    t = torch.arange(Tz, dtype=torch.float32).view(Tz, 1, 1, 1)
    w0 = 10.0 + 3.0 * torch.sin(2.0 * math.pi * 6.0 * t / Tz)
    w1 = 10.0 - 3.0 * torch.sin(2.0 * math.pi * 6.0 * t / Tz)  # pi shift
    vol_wave = torch.zeros((Tz, 2, 1, 8, 8), dtype=torch.float32)
    vol_wave[:, 0] = w0
    vol_wave[:, 1] = w1

    # Inject small noise so normalize_histogram isn't dividing zero spatial std
    rng = torch.Generator().manual_seed(42)
    vol_wave[:, :, :, :, :] += 0.01 * torch.randn(vol_wave.shape, generator=rng)
    vol_wave[:, :, :, 0, 0] += 5.0  # anchor spatial frame contrast so spatial z-score doesn't kill temporal wave

    mip_4d = reduce_z_stack(vol_wave, z_policy="max")
    fft_mip = generate_fft_features(mip_4d, normalize_histogram=False)
    q_mip = query_fft_features(fft_mip, cutoff_frequency_bin=2, carrier_index=0)

    per_z_queried = []
    for z_idx in range(2):
        f_z = generate_fft_features(vol_wave[:, z_idx], normalize_histogram=False)
        q_z = query_fft_features(f_z, cutoff_frequency_bin=2, carrier_index=0)
        per_z_queried.append(q_z)
    proj = project_spectral_across_z(per_z_queried)

    # At pixel (4, 4), per-Z projection recovers bin=6 & higher amplitude than MIP (where frequency doubled/cancelled)
    assert int(proj["argmaxes"][0, 4, 4].item()) == 6
    assert proj["queried_amplitude"][0, 4, 4].item() > q_mip["queried_amplitude"][0, 4, 4].item()


def test_streaming_chunked_load_ring_buffer_and_t_chunked_zarr(tmp_path):
    T, Z, C, Y, X = 16, 2, 2, 12, 12
    rng = np.random.default_rng(7)
    arr = rng.integers(100, 1000, size=(T, Z, C, Y, X), dtype=np.uint16)
    tif_path = tmp_path / "stream_test.ome.tif"
    tifffile.imwrite(
        str(tif_path),
        arr,
        ome=True,
        metadata={
            "axes": "TZCYX",
            "PhysicalSizeX": 0.4,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.4,
            "PhysicalSizeYUnit": "um",
            "TimeIncrement": 2.0,
            "TimeIncrementUnit": "s",
        },
    )

    # Chunked load + inline downsample + metadata parity
    img_loaded, acq_dict = load_image(tif_path, downsample_by=0.5, z_policy="max", return_metadata=True)
    assert img_loaded.shape == (T, C, 6, 6)
    assert acq_dict["voxel_um"]["x"] == pytest.approx(0.8)
    assert acq_dict["fs_hz"] == pytest.approx(0.5)

    # Verify exact match against manual max-Z + avg_pool2d
    expected = torch.from_numpy(arr.max(axis=1).astype(np.float32))
    expected = torch.nn.functional.avg_pool2d(expected, kernel_size=2, stride=2)
    assert torch.allclose(img_loaded, expected, atol=1e-4)

    # Verify MemoryError guard triggers cleanly when budget exceeded
    with open_stream(tif_path) as s:
        with pytest.raises(MemoryError, match="iter_temporal_windows"):
            s.to_tensor(max_ram_fraction=1e-12)

        # Verify ring-buffer iter_temporal_windows matches slices identically
        full = s.to_tensor(z_policy="max")
        wins = list(s.iter_temporal_windows(window_size=6, step_size=3, z_policy="max", prefetch=2))
        assert [(a, b) for a, b, _ in wins] == [(0, 6), (3, 9), (6, 12), (9, 15)]
        for a, b, w in wins:
            assert torch.allclose(w, full[a:b])

        # Verify iter_z_planes
        z_planes = list(s.iter_z_planes())
        assert len(z_planes) == 2
        assert z_planes[0][1].shape == (T, C, Y, X)

    # Verify T-chunked Zarr conversion & TorchZarrStore lazy slicing + acquisition attrs
    z_out_path = tmp_path / "t_chunked.zarr"
    convert_to_t_chunked_zarr(tif_path, z_out_path, spatial_chunk=(6, 6), downsample_scale=0.5, z_policy="max", prefer_shm=True)
    store = TorchZarrStore(z_out_path)
    assert store.acquisition_metadata is not None
    assert store.acquisition_metadata["voxel_um"]["x"] == pytest.approx(0.8)
    sl = store.get_slice("data", (slice(0, 5), slice(None), slice(0, 4), slice(0, 4)))
    assert sl.shape == (5, C, 4, 4)
    assert torch.allclose(sl, img_loaded[:5, :, :4, :4], atol=1e-4)


def test_traces_to_4d_and_roundtrip_fft_cwt():
    T = 64
    t = torch.arange(T, dtype=torch.float32)
    sig_bin8 = torch.sin(2.0 * math.pi * 8.0 * t / T)
    sig_bin12 = torch.sin(2.0 * math.pi * 12.0 * t / T)

    # 2D (N_cells, T)
    traces_2d = torch.stack([sig_bin8, sig_bin12], dim=0)
    t4, meta2 = traces_to_4d(traces_2d, time_dim=-1)
    assert t4.shape == (T, 1, 2, 1)

    fft_res = generate_fft_features(t4, normalize_histogram=False)
    q_res = query_fft_features(fft_res, cutoff_frequency_bin=2, carrier_index=0)
    unpacked_q = traces_from_4d(q_res, meta2)
    assert unpacked_q["argmaxes"].tolist() == [8, 12]

    unpacked_fft = traces_from_4d(fft_res, meta2)
    assert unpacked_fft["full_amplitude"].shape == (2, T // 2 + 1)

    # 1D (T,) with CWT (1-bank -> (T,)) and 2D multi-bank (N, T) -> (N, B, T)
    t4_1d, meta1 = traces_to_4d(sig_bin8)
    cwt_res = generate_cwt_image_cellstreams(
        t4_1d, min_scale=4, max_scale=20, num_filter_banks=1, blocks=1, normalize_histogram=False
    )
    unpacked_cwt = traces_from_4d(cwt_res, meta1)
    assert unpacked_cwt[0]["amp"].shape == (T,)

    cwt_res_2b = generate_cwt_image_cellstreams(
        t4, min_scale=4, max_scale=20, num_filter_banks=2, blocks=1, normalize_histogram=False
    )
    unpacked_cwt_2b = traces_from_4d(cwt_res_2b, meta2)
    assert unpacked_cwt_2b[0]["amp"].shape == (2, 2, T)


def test_cli_inspect_and_runner_metadata_propagation(tmp_path, capsys):
    # Create synthetic multi-channel TIFF + mask + TOML pipeline
    T, C, Y, X = 24, 2, 8, 8
    t = np.arange(T, dtype=np.float32).reshape(T, 1, 1, 1)
    wave = 100.0 + 20.0 * np.sin(2.0 * np.pi * 4.0 * t / T)
    img = np.broadcast_to(wave, (T, C, Y, X)).copy()
    mask = np.zeros((Y, X), dtype=np.uint16)
    mask[1:4, 1:4] = 1
    mask[4:7, 4:7] = 2

    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    out_dir = tmp_path / "results"
    img_dir.mkdir()
    mask_dir.mkdir()

    img_file = img_dir / "movie_01.ome.tif"
    mask_file = mask_dir / "movie_01.ome_masks.tif"
    tifffile.imwrite(
        str(img_file),
        img.astype(np.float32),
        ome=True,
        metadata={
            "axes": "TCYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "um",
            "TimeIncrement": 4.0,
            "TimeIncrementUnit": "s",
        },
    )
    tifffile.imwrite(str(mask_file), mask)

    # 1. Test `cellstream inspect` CLI
    from cellstream.cli import main as cli_main

    with patch.object(sys, "argv", ["cellstream", "inspect", str(img_file)]):
        cli_main()
    captured = capsys.readouterr().out
    assert "dt_s=4.0" in captured
    assert "fs_hz=0.25" in captured

    # 2. Test runner manifest + preprocess + fft chain
    import importlib.util
    import pandas as pd

    has_pyarrow = importlib.util.find_spec("pyarrow") is not None
    manifest_file = out_dir / ("manifest.parquet" if has_pyarrow else "manifest.csv")
    zarr_file = out_dir / "movie_01.ome.zarr"

    cfg_path = tmp_path / "pipeline.toml"
    cfg_path.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{mask_dir}"
output = "{out_dir}"
carrier_channel = 0

[[jobs]]
type = "manifest"
output_path = "{manifest_file}"

[[jobs]]
type = "preprocess"
normalize_histogram = false
crop_zarrs = false

[[jobs]]
type = "fft"
input = "{zarr_file}"
process_full_field = true
min_freq_mhz = 20.0
max_freq_mhz = 80.0
normalize_histogram = false
"""
    )
    run_pipeline(cfg_path)

    assert manifest_file.exists()
    mdf = pd.read_parquet(manifest_file) if has_pyarrow else pd.read_csv(manifest_file)
    assert len(mdf) == 1 and mdf["dt_s"].iloc[0] == pytest.approx(4.0)

    store = TorchZarrStore(zarr_file)
    assert store.acquisition_metadata is not None
    assert store.acquisition_metadata["fs_hz"] == pytest.approx(0.25)
    assert "fft" in store
    fft_proc = store["fft"]["processed"]
    assert "frequencies" in fft_proc


def test_nd2_auto_exposure_delay_estimation_and_turret_detection(tmp_path):
    """When ND2 stamps identical per-channel relativeTimeMs, auto-estimate delays from Plane #k Exposure & Readout."""
    desc_3ch = (
        "Metadata:\n"
        "Camera Name: Prime 95B, A19H203003\n"
        "Plane #1:\n"
        " Name: 555\n"
        " Component Count: 1\n"
        " Camera Settings:   Binning: 1x1\n"
        "  Exposure: 50 ms\n"
        "  Readout Speed: 100.0MHz\n"
        "  Nikon Ti2, FilterChanger(Turret-Up): 2 (Full Multiband Penta)\n"
        "  Nikon Ti2, FilterChanger(Turret-Lo): 1 (Empty)\n"
        "Plane #2:\n"
        " Name: 475\n"
        " Component Count: 1\n"
        " Camera Settings:   Binning: 1x1\n"
        "  Exposure: 50 ms\n"
        "  Readout Speed: 100.0MHz\n"
        "  Nikon Ti2, FilterChanger(Turret-Up): 2 (Full Multiband Penta)\n"
        "  Nikon Ti2, FilterChanger(Turret-Lo): 1 (Empty)\n"
        "Plane #3:\n"
        " Name: DAPI\n"
        " Component Count: 1\n"
        " Camera Settings:   Binning: 1x1\n"
        "  Exposure: 100 ms\n"
        "  Readout Speed: 100.0MHz\n"
        "  Nikon Ti2, FilterChanger(Turret-Up): 6 (Empty)\n"
        "  Nikon Ti2, FilterChanger(Turret-Lo): 2 (DAPI)\n"
    )

    class _MockFastLambdaND2:
        def __init__(self, n_ch=3, desc=desc_3ch):
            self.sizes = {"T": 8, "C": n_ch, "Y": 1608, "X": 1608}
            self.shape = (8, n_ch, 1608, 1608)
            self.dtype = np.dtype("uint16")
            self.text_info = {"description": desc}
            names = ["555", "475", "DAPI"][:n_ch]
            self.metadata = SimpleNamespace(
                channels=[
                    SimpleNamespace(
                        channel=SimpleNamespace(name=nm),
                        microscope=SimpleNamespace(objectiveMagnification=20.0, objectiveNumericalAperture=0.75),
                    )
                    for nm in names
                ]
            )
            self.rois = {}
            self._rdr = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def voxel_size(self):
            return SimpleNamespace(x=0.36, y=0.36, z=None)

        def frame_metadata(self, idx):
            t_ms = 10000.0 + idx * 2500.0
            # Nikon fast-lambda stamps identical relativeTimeMs across all channels
            return SimpleNamespace(
                channels=[SimpleNamespace(time=SimpleNamespace(relativeTimeMs=t_ms)) for _ in range(self.sizes["C"])]
            )

        def events(self, orient="records"):
            return [{"Time [s]": 10.0 + i * 2.5, "T Index": i} for i in range(8)]

    fake_3ch = tmp_path / "fast_lambda_3ch.nd2"
    fake_3ch.write_bytes(b"fake")
    with patch("nd2.ND2File", return_value=_MockFastLambdaND2(n_ch=3, desc=desc_3ch)):
        m3 = inspect_file_metadata(fake_3ch)

    assert m3.dt_s == pytest.approx(2.5)
    assert m3.stage_telemetry["channel_delays_source"] == "nd2_plane_exposure_estimate"
    assert m3.channel_delays_s == pytest.approx([0.0, 0.0659, 0.1569], abs=1e-3)
    assert m3.stage_telemetry["channel_midpoint_times_s"] == pytest.approx([0.025, 0.0909, 0.1819], abs=1e-3)
    assert m3.turret_info[0]["turret_up"] == "2 (Full Multiband Penta)"
    assert m3.turret_info[2]["turret_up"] == "6 (Empty)"
    assert any("turret changed" in w.lower() for w in m3.warnings)

    # 2-channel same-turret acquisition should estimate [0.0, 0.0659] with NO turret-switch warning
    desc_2ch = desc_3ch.split("Plane #3:")[0]
    fake_2ch = tmp_path / "fast_lambda_2ch.nd2"
    fake_2ch.write_bytes(b"fake")
    with patch("nd2.ND2File", return_value=_MockFastLambdaND2(n_ch=2, desc=desc_2ch)):
        m2 = inspect_file_metadata(fake_2ch)

    assert m2.stage_telemetry["channel_delays_source"] == "nd2_plane_exposure_estimate"
    assert m2.channel_delays_s == pytest.approx([0.0, 0.0659], abs=1e-3)
    assert not any("turret changed" in w.lower() for w in m2.warnings)
