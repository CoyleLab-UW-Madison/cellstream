"""Wave 3 tests: thread-safe `memory_zarr_session`, zero-sidecar execution, hooks, and canonical TOML serializers."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore

import numpy as np
import pandas as pd
import pytest

import cellstream as cs
from cellstream.io import (
    _ACTIVE_MEMORY_STORES,
    _sanitize_metadata,
    create_zarr_array,
    get_memory_zarr,
    memory_zarr_session,
    read_dataframe_from_zarr_group,
    should_persist_sidecars,
)
from cellstream.runner import PipelineCancelledError, execute_stages_on_zarr, validate_pipeline_config
from cellstream.workflows.templates import (
    serialize_result_pipeline_toml,
    serialize_workspace_pipeline_toml,
)


def _make_synthetic_oscillating_movie(T: int = 48, H: int = 24, W: int = 24, dt_s: float = 2.0):
    """Build a deterministic 3-channel traveling-wave movie with two oscillating cells."""
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W]
    m1 = ((yy - 7) ** 2 + (xx - 7) ** 2) <= 16
    m2 = ((yy - 17) ** 2 + (xx - 17) ** 2) <= 16
    masks = np.zeros((H, W), dtype=np.int32)
    masks[m1] = 1
    masks[m2] = 2

    ch0 = np.full((T, H, W), 500.0, dtype=np.float32)
    ch1 = np.full((T, H, W), 400.0, dtype=np.float32)
    ch2 = np.full((T, H, W), 400.0, dtype=np.float32)

    w1 = 40.0 * np.cos(2.0 * np.pi * 0.045 * t)
    w2 = 40.0 * np.cos(2.0 * np.pi * 0.065 * t)
    # Cell 1: in-phase + back-seat component; Cell 2: pure -34 deg back-seat
    ch0[:, m1] += w1[:, None]
    ch0[:, m2] += w2[:, None]
    ch1[:, m1] += (12.0 * np.cos(2.0 * np.pi * 0.045 * t) + 10.0 * np.cos(2.0 * np.pi * 0.045 * t - np.deg2rad(34.0)))[:, None]
    ch1[:, m2] += (14.0 * np.cos(2.0 * np.pi * 0.065 * t - np.deg2rad(34.0)))[:, None]
    ch2[:, m1] += (25.0 * np.cos(2.0 * np.pi * 0.045 * t - np.deg2rad(34.0)))[:, None]
    ch2[:, m2] += (25.0 * np.cos(2.0 * np.pi * 0.065 * t - np.deg2rad(34.0)))[:, None]

    movie = np.stack([ch0, ch1, ch2], axis=1)  # (T, C, H, W)
    acq = {
        "source_path": "synthetic_wave.tif",
        "format": "tiff",
        "raw_axes": "TCYX",
        "raw_shape": list(movie.shape),
        "sizes": {"T": T, "C": 3, "Y": H, "X": W},
        "dtype": "float32",
        "dt_s": dt_s,
        "fs_hz": 1.0 / dt_s,
        "channel_names": ["MinD", "Biosensor", "MinE"],
        "channel_delays_s": [0.0, 0.1, 0.2],
        "voxel_um": {"x": 0.5, "y": 0.5},
    }
    return movie, masks, acq


def _custom_stage_summary(zarr_path=None):
    root = get_memory_zarr(zarr_path)
    df = read_dataframe_from_zarr_group(root["tables"]["cells"])
    return pd.DataFrame({"cell_id": df["cell_id"].to_numpy(), "custom_metric": np.arange(len(df), dtype=np.float32) + 1.0})


def test_memory_zarr_session_cleanup_and_thread_safety(tmp_path):
    """Concurrent `memory_zarr_session` contexts stay isolated and clean up even on error."""
    barrier = threading.Barrier(6)

    def _worker(idx: int) -> bool:
        vp = tmp_path / f"thread_{idx}.zarr"
        with memory_zarr_session(vp, persist_sidecars=False) as root:
            barrier.wait(timeout=5.0)
            assert get_memory_zarr(vp) is root
            assert should_persist_sidecars(root) is False
            assert should_persist_sidecars(vp) is False
            create_zarr_array(root, name="arr", data=np.full((4, 4), idx, dtype=np.float32))
            sub = root.require_group("nested")
            assert should_persist_sidecars(sub) is False
            assert int(root["arr"][0, 0]) == idx
        assert get_memory_zarr(vp) is None
        return True

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_worker, range(6)))
    assert all(results)

    # Exception cleanup: store is unregistered AND cleared
    vp_err = tmp_path / "err_session.zarr"
    leaked_ref = None
    with pytest.raises(RuntimeError, match="boom"):
        with memory_zarr_session(vp_err, persist_sidecars=False) as root:
            leaked_ref = root
            create_zarr_array(root, name="payload", data=np.ones((8, 8), dtype=np.float32))
            raise RuntimeError("boom")
    assert get_memory_zarr(vp_err) is None
    assert leaked_ref is not None and len(leaked_ref) == 0
    assert list(tmp_path.rglob("*")) == []


def test_persist_sidecars_false_writes_zero_disk_files(tmp_path):
    """Running a full composable pipeline with `persist_sidecars=False` creates ZERO files on disk."""
    movie, masks, acq = _make_synthetic_oscillating_movie()
    virtual_store = tmp_path / "never_written_dir" / "movie.zarr"

    stages = [
        {"type": "lag_align", "name": "lag"},
        {"type": "register", "name": "reg", "params": {"reg_channel": 0, "upsample_factor": 4}},
        {
            "type": "fft",
            "name": "fft_voc",
            "params": {
                "process_full_field": True,
                "min_freq_mhz": 20.0,
                "max_freq_mhz": 120.0,
                "vocoder": True,
                "lock_in": True,
                "save_cell_traces": True,
            },
        },
        {
            "type": "dual_phase_unmix",
            "name": "unmix",
            "params": {
                "source": "fft",
                "readout_channel": 1,
                "seat_1_angle_deg": 0.0,
                "seat_2_source": "carrier_channel",
                "seat_2_channel": 2,
            },
        },
        {
            "type": "custom",
            "name": "custom_post",
            "params": {
                "callable": f"{__name__}:_custom_stage_summary",
                "table_name": "custom_out",
            },
        },
    ]

    with memory_zarr_session(virtual_store, persist_sidecars=False) as mem_root:
        create_zarr_array(mem_root, name="raw_timeseries", data=movie, chunks=True, overwrite=True)
        create_zarr_array(mem_root, name="masks", data=masks, chunks=True, overwrite=True)
        mem_root.attrs["acquisition"] = _sanitize_metadata(acq)

        out = execute_stages_on_zarr(
            virtual_store,
            stages,
            defaults={"carrier_channel": 0, "use_gpu": False},
            output=tmp_path,
        )
        assert len(out["executed"]) == 5
        assert "cells" in mem_root["tables"]
        assert "fft_cells" not in mem_root["tables"]
        df_fft = read_dataframe_from_zarr_group(mem_root["tables"]["cells"])
        assert df_fft is not None and len(df_fft) == 2
        assert "seat_1_amp" in df_fft.columns and "seat_2_amp" in df_fft.columns
        assert "custom_out" in mem_root["tables"]
        df_cust = read_dataframe_from_zarr_group(mem_root["tables"]["custom_out"])
        assert df_cust is not None and list(df_cust["custom_metric"]) == [1.0, 2.0]

    # Zero disk artifacts or subdirectories created anywhere under tmp_path!
    assert list(tmp_path.rglob("*")) == []
    assert len(_ACTIVE_MEMORY_STORES) == 0


def test_execute_stages_on_zarr_progress_and_cancellation(tmp_path):
    """`execute_stages_on_zarr` fires 5-arg `progress_cb` and raises `PipelineCancelledError` mid-run."""
    movie, masks, acq = _make_synthetic_oscillating_movie(T=32, H=16, W=16)
    virtual_store = tmp_path / "cancel_test.zarr"

    progress_events = []
    stages_done = []
    cancel_flag = {"stop": False}

    def _prog(idx, tot, name, frac, msg):
        progress_events.append((idx, tot, name, frac, msg))

    def _done(idx, tot, stype, sname, params):
        stages_done.append(stype)
        cancel_flag["stop"] = True  # cancel immediately after stage 1

    stages = [
        {"type": "lag_align", "name": "lag"},
        {"type": "fft", "name": "fft_step", "params": {"process_full_field": True, "vocoder": True}},
        {"type": "segment_domains", "name": "seg_step"},
    ]

    with pytest.raises(PipelineCancelledError):
        with memory_zarr_session(virtual_store, persist_sidecars=False) as mem_root:
            create_zarr_array(mem_root, name="raw_timeseries", data=movie, chunks=True, overwrite=True)
            create_zarr_array(mem_root, name="masks", data=masks, chunks=True, overwrite=True)
            mem_root.attrs["acquisition"] = _sanitize_metadata(acq)
            execute_stages_on_zarr(
                virtual_store,
                stages,
                defaults={"carrier_channel": 0, "use_gpu": False},
                progress_cb=_prog,
                cancel_check=lambda: cancel_flag["stop"],
                on_stage_done=_done,
            )

    # Only stage 1 completed before cancellation; store cleaned up cleanly
    assert stages_done == ["lag_align"]
    assert len(progress_events) >= 1
    assert progress_events[0][0] == 0 and progress_events[0][1] == 3
    assert get_memory_zarr(virtual_store) is None
    assert cs.PipelineCancelledError is PipelineCancelledError
    assert cs.memory_zarr_session is memory_zarr_session


def test_canonical_toml_serializers_roundtrip():
    """`serialize_workspace_pipeline_toml` and `serialize_result_pipeline_toml` emit schema-valid TOML."""
    ws = {
        "_attrs": {
            "is_workspace": True,
            "acquisition": {"source_path": "/data/exp01/fov_01.nd2", "dt_s": 2.0},
            "masks_source_path": "/data/exp01/fov_01_cp_masks.tif",
        },
        "_pipeline_log": [
            {"kind": "stage", "type": "ingest", "name": "ingest", "params": {"images": "/data/exp01/fov_01.nd2", "z_policy": "max"}},
            {"kind": "stage", "type": "fft", "name": "fft_1", "params": {"min_freq_mhz": 8.0, "max_freq_mhz": 65.0, "vocoder": True, "return_lock_in": True, "cutoff_frequency_bin": 2, "max_bin": 64}},
            {"kind": "note", "type": "note", "name": "plot_kymograph", "params": {"cmap": "turbo"}},
            {"kind": "stage", "type": "dual_phase_unmix", "name": "unmix", "params": {"readout_channel": 1, "seat_2_angle_deg": -34.0}},
        ],
    }

    toml_min = serialize_workspace_pipeline_toml(ws, root_name="fov_01", batch_folder_mode=True)
    parsed_min = tomllib.loads(toml_min)
    validate_pipeline_config(parsed_min)
    assert parsed_min["defaults"]["images"] == "/data/exp01"
    assert parsed_min["defaults"]["masks"] == "/data/exp01"
    # Raw FFT bins pruned because physical mHz band is present; `return_lock_in` normalized to `lock_in`
    fft_job = next(j for j in parsed_min["jobs"] if j["type"] == "fft")
    assert fft_job["lock_in"] is True
    assert "return_lock_in" not in fft_job
    assert "cutoff_frequency_bin" not in fft_job
    assert "# [GUI-only note] plot_kymograph" in toml_min

    # Legacy standalone result dicts serialize to schema-valid TOML
    for rname, rdata in [
        ("FFT_Result_1", {"_attrs": {"job_type": "fft", "vocoder": True, "lock_in": True, "min_freq_mhz": 10.0, "max_freq_mhz": 60.0}}),
        ("CWT_Result_1", {"_attrs": {"job_type": "cwt", "use_mhz_band": True, "min_freq_mhz": 12.0, "max_freq_mhz": 65.0, "lock_in": True}}),
        ("STFT_Result_1", {"_attrs": {"job_type": "stft", "n_fft": 128, "hop_length": 4, "lock_in": True}}),
        ("FM_Auto_Segment_1", {"_attrs": {"job_type": "fm_segment", "z_thresh": 4.0}}),
        ("Vocoder_3D_1", {"_attrs": {"job_type": "volumetric_3d", "min_freq_mhz": 15.0, "max_freq_mhz": 50.0}}),
    ]:
        t_str = serialize_result_pipeline_toml(rname, rdata, fallback_source_path="/data/movie.tif")
        cfg = tomllib.loads(t_str)
        validate_pipeline_config(cfg)
