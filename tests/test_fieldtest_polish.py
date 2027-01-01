"""Regression tests for all P0, P1, and P2 field-test polish fixes on `cellstream3`."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch

import cellstream as cs
from cellstream.io.schema import canonicalize_cell_table
from cellstream.runner import run_pipeline


def _make_two_channel_wave(
    *,
    T: int = 128,
    H: int = 24,
    W: int = 24,
    dt_s: float = 1.0,
    freq_mhz: float = 55.0,
    lag_rad: float = -0.65,
) -> tuple[torch.Tensor, np.ndarray]:
    """Synthetic 2-channel movie (ch0=reporter lagging ch1=carrier) + non-contiguous mask {0, 2, 7, 15}."""
    t = np.arange(T, dtype=np.float32) * float(dt_s)
    w = 2.0 * np.pi * (freq_mhz * 1e-3)
    masks = np.zeros((H, W), dtype=np.int32)
    masks[2:8, 2:8] = 2
    masks[2:8, 12:18] = 7
    masks[12:18, 6:14] = 15

    rng = np.random.default_rng(42)
    img = rng.normal(0.0, 0.5, size=(T, 2, H, W)).astype(np.float32) + 100.0
    for cid, f_off in ((2, 0.0), (7, 8.0), (15, -7.0)):
        w_c = 2.0 * np.pi * ((freq_mhz + f_off) * 1e-3)
        sel = masks == cid
        img[:, 1, sel] += (25.0 * np.sin(w_c * t))[:, None]
        img[:, 0, sel] += (12.0 * np.sin(w_c * t + lag_rad))[:, None]
    return torch.from_numpy(img), masks


def test_p0_1_non_contiguous_masks_drop_phantom_rows_fft_cli_cwt_stft(tmp_path: Path):
    """Non-contiguous mask IDs `{0, 2, 7, 15}` emit strictly 3 foreground rows with geometry across FFT, CLI, CWT, and STFT."""
    img, masks = _make_two_channel_wave()
    sampling = {"fs": 1.0, "N": int(img.shape[0])}

    # 1. Python API: `fft.process_image_cellstreams`
    df_fft = cs.fft.process_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        channel_names=["MinE", "MinD"],
        min_freq_mhz=15.0,
        max_freq_mhz=100.0,
        sampling=sampling,
        vocoder=True,
        lock_in=True,
        device="cpu",
    )
    assert len(df_fft) == 3
    assert set(df_fft["cell_id"].astype(int)) == {2, 7, 15}
    for gcol in ("area_px", "centroid_y", "centroid_x"):
        assert gcol in df_fft.columns
    assert (df_fft["area_px"] > 0).all()
    assert df_fft["centroid_y"].notna().all() and df_fft["centroid_x"].notna().all()

    # `include_background=True` keeps row 0 + the 3 active foreground cells (still zero gap rows!)
    df_bg = cs.fft.process_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        channel_names=["MinE", "MinD"],
        min_freq_mhz=15.0,
        max_freq_mhz=100.0,
        sampling=sampling,
        vocoder=True,
        lock_in=True,
        include_background=True,
        device="cpu",
    )
    assert set(df_bg["cell_id"].astype(int)) == {0, 2, 7, 15}

    # 2. CLI `run_pipeline` + `qc_report` (`extract_fft_cell_table_from_store`)
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "masks"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    msk_dir.mkdir()
    tifffile.imwrite(
        str(img_dir / "fov_gap.ome.tif"),
        img.numpy().astype(np.float32),
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": 1.0, "TimeIncrementUnit": "s"},
    )
    tifffile.imwrite(str(msk_dir / "fov_gap_masks.tif"), masks.astype(np.uint16))
    toml_p = tmp_path / "pipe.toml"
    toml_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_dir}"
output_mode = "compact"
carrier_channel = 1
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 15.0
max_freq_mhz = 100.0
vocoder = true
lock_in = true
channel_names = ["MinE", "MinD"]
""",
        encoding="utf-8",
    )
    run_pipeline(toml_p, report=True)

    df_cli = cs.load_dataframe_safely(out_dir / "fov_gap_cells.parquet")
    assert len(df_cli) == 3
    assert set(df_cli["cell_id"].astype(int)) == {2, 7, 15}
    assert (df_cli["area_px"] > 0).all()

    bs = pd.read_csv(out_dir / "batch_summary.csv")
    assert int(bs.loc[0, "n_cells"]) == 3
    assert (out_dir / "qc_report.html").is_file()

    # 3. CWT & STFT with 3D tracked mask where label 15 only appears in the second half of frames
    masks_3d = np.repeat(masks[None, ...], int(img.shape[0]), axis=0)
    masks_3d[: int(img.shape[0]) // 2][masks_3d[: int(img.shape[0]) // 2] == 15] = 0

    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        img,
        masks=masks_3d,
        carrier_channel=1,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        sampling=sampling,
        blocks=2,
        device="cpu",
    )
    assert set(df_cwt["cell_id"].astype(int)) == {2, 7, 15}
    assert 0 not in set(df_cwt["cell_id"].astype(int))

    df_stft = cs.stft.process_stft_image_cellstreams(
        img,
        masks=masks_3d,
        carrier_channel=1,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        n_fft=64,
        hop_length=16,
        sampling=sampling,
        blocks=2,
        device="cpu",
    )
    assert set(df_stft["cell_id"].astype(int)) == {2, 7, 15}
    assert 0 not in set(df_stft["cell_id"].astype(int))


def test_p1_1_canonical_phase_rad_wraps_signed_pi():
    """Canonical `*_phase_rad` and `*_lock_in_phase_rad` wrap consistently to `[-pi, pi]`."""
    raw = pd.DataFrame(
        {
            "cell_id": [1, 2],
            "MinE_queried_phase_difference_mean": [5.63, 0.25],
            "MinE_lock_in_phase_mean": [-0.65, 3.30],
            "MinD_frequencies_mhz_mean": [55.0, 60.0],
        }
    )
    canon = canonicalize_cell_table(raw, channel_names=["MinE", "MinD"], carrier_channel=1)
    assert np.all((canon["MinE_phase_rad"] >= -np.pi) & (canon["MinE_phase_rad"] <= np.pi))
    assert np.all((canon["MinE_lock_in_phase_rad"] >= -np.pi) & (canon["MinE_lock_in_phase_rad"] <= np.pi))
    assert np.isclose(canon["MinE_phase_rad"].iloc[0], 5.63 - 2.0 * np.pi, atol=1e-5)

    # Also verify live FFT vocoder path emits `[-pi, pi]` matching `lock_in_phase_rad`
    img, masks = _make_two_channel_wave(lag_rad=-0.65)
    df = cs.fft.process_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        channel_names=["MinE", "MinD"],
        min_freq_mhz=15.0,
        max_freq_mhz=100.0,
        sampling={"fs": 1.0, "N": int(img.shape[0])},
        vocoder=True,
        lock_in=True,
        device="cpu",
    )
    assert np.all((df["MinE_phase_rad"] >= -np.pi) & (df["MinE_phase_rad"] <= np.pi))
    assert np.all((df["MinE_lock_in_phase_rad"] >= -np.pi) & (df["MinE_lock_in_phase_rad"] <= np.pi))
    assert np.allclose(df["MinE_phase_rad"].to_numpy(), df["MinE_lock_in_phase_rad"].to_numpy(), atol=0.15)


def test_p1_2_stft_and_cwt_device_multichannel_default_and_freq_mhz():
    """STFT/CWT accept `device=`, default `channel_outputs=None` covers all channels in mHz, and explicit `'freq'` stays Hz."""
    img, masks = _make_two_channel_wave(freq_mhz=55.0)
    sampling = {"fs": 1.0, "N": int(img.shape[0])}

    # Default `channel_outputs=None` covers both channels {0, 1} and emits `"freq_mhz"` in mHz
    df_stft = cs.stft.process_stft_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        n_fft=64,
        hop_length=16,
        sampling=sampling,
        blocks=2,
        device="cpu",
    )
    assert set(df_stft["channel"].unique()) == {0, 1}
    assert "freq_mhz" in set(df_stft["feature"].unique())
    med_stft_mhz = float(df_stft[(df_stft["channel"] == 1) & (df_stft["feature"] == "freq_mhz")]["mean"].median())
    assert 35.0 < med_stft_mhz < 80.0

    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        sampling=sampling,
        blocks=2,
        device="cpu",
    )
    assert set(df_cwt["channel"].unique()) == {0, 1}
    assert "freq_mhz" in set(df_cwt["feature"].unique())
    med_cwt_mhz = float(df_cwt[(df_cwt["channel"] == 1) & (df_cwt["feature"] == "freq_mhz")]["mean"].median())
    assert 35.0 < med_cwt_mhz < 80.0

    # Explicit `channel_outputs={1: ["freq", "freq_mhz"]}` keeps `"freq"` in Hz and `"freq_mhz"` in mHz
    df_both = cs.stft.process_stft_image_cellstreams(
        img,
        masks=masks,
        carrier_channel=1,
        channel_outputs={1: ["freq", "freq_mhz"]},
        min_freq_mhz=20.0,
        max_freq_mhz=100.0,
        n_fft=64,
        hop_length=16,
        sampling=sampling,
        blocks=2,
        device="cpu",
    )
    f_hz = float(df_both[df_both["feature"] == "freq"]["mean"].median())
    f_mhz = float(df_both[df_both["feature"] == "freq_mhz"]["mean"].median())
    assert np.isclose(f_mhz, f_hz * 1000.0, rtol=1e-4)


def test_p2_ergonomics_and_no_spurious_vocoder_warning(caplog):
    """Metadata `.axes`/`.shape`, MemoryPlan `.mode`, array-like `savgol_detrend_1d(window_length=)`, and clean vocoder logs."""
    repo_root = Path(__file__).resolve().parents[1]
    ex_img = repo_root / "examples" / "images" / "example_timeseries_mini_0.tif"
    if ex_img.is_file():
        meta = cs.inspect_file_metadata(ex_img)
        assert meta.axes == meta.raw_axes
        assert meta.shape == meta.raw_shape
        plan = cs.plan_memory_strategy(meta)
        assert plan.mode == plan.recommended_mode

    # NumPy array + SciPy-style `window_length=` kwarg
    t = np.linspace(0.0, 20.0, 101, dtype=np.float32)
    sig_np = 50.0 + 2.0 * t + 5.0 * np.sin(2.0 * np.pi * 0.25 * t)
    dt_out = cs.savgol_detrend_1d(sig_np, window_length=31, polyorder=2)
    assert isinstance(dt_out, torch.Tensor)
    assert dt_out.shape == (101,)
    assert abs(float(dt_out.mean())) < 1.0

    # `query_fft_features(..., vocoder=True)` should not log spurious `normalized_amplitude not in features` warning
    img, _ = _make_two_channel_wave(T=64, H=8, W=8)
    fft_raw = cs.fft.generate_fft_features(
        img,
        fft_features_to_process=["full_amplitude", "phase"],
        return_timeseries=True,
        device="cpu",
    )
    with caplog.at_level(logging.WARNING, logger="cellstream.fft.utils"):
        cs.fft.query_fft_features(
            fft_raw,
            cutoff_frequency_bin=2,
            carrier_channel=1,
            vocoder=True,
            dt_s=1.0,
            min_freq_mhz=20.0,
            max_freq_mhz=100.0,
        )
    assert not any("not in features; defaulting to" in r.message for r in caplog.records)


def test_p0_2_bundled_example_and_case_study_hook_smoke(tmp_path: Path):
    """Shipped auto-FM example and Case Study 01 custom hook TOML run cleanly under canonical v0.3.0 schema."""
    repo_root = Path(__file__).resolve().parents[1]
    auto_ex = repo_root / "examples" / "fft" / "cellstream_fft_example___auto_fm_segmentation.py"
    hook_toml = repo_root / "TUTORIALS" / "case_studies" / "01_stoichiometry_manifold_and_coherence" / "pipeline_with_hook.toml"
    if not (auto_ex.is_file() and hook_toml.is_file()):
        pytest.skip("Example/tutorial files not present in checkout")

    png_out = tmp_path / "auto_fm.png"
    proc = subprocess.run(
        [sys.executable, str(auto_ex), "--no-show", "--save", str(png_out)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert png_out.is_file()
    assert "Auto-segmented" in proc.stdout

    hook_out = tmp_path / "hook_out"
    run_pipeline(hook_toml, output=str(hook_out))
    assert (hook_out / "hook_manifold_summary.png").is_file()


def test_p1_new_filter_masks_by_area_never_mutates_caller_inputs():
    """`filter_masks_by_area` and `process_image_cellstreams(..., min_area=...)` must not mutate Tensor or ndarray masks in place."""
    img, masks_np = _make_two_channel_wave(T=64)
    # Give label 2 a small area (36 px), label 7 (36 px), label 15 larger (48 px)
    orig_np = masks_np.copy()
    masks_t = torch.from_numpy(orig_np.copy())
    orig_t = masks_t.clone()

    # 1. Direct calls on both Tensor and NumPy ndarray
    filt_t = cs.utils.filter_masks_by_area(masks_t, min_area=40)
    filt_np = cs.utils.filter_masks_by_area(masks_np, min_area=40)

    assert torch.equal(masks_t, orig_t), "filter_masks_by_area mutated caller torch.Tensor in place!"
    assert np.array_equal(masks_np, orig_np), "filter_masks_by_area mutated caller np.ndarray in place!"
    assert set(int(x) for x in torch.unique(filt_t).tolist()) == {0, 15}
    assert set(int(x) for x in np.unique(filt_np).tolist()) == {0, 15}

    # 2. Through `process_image_cellstreams(..., min_area=40)`
    df_filt = cs.fft.process_image_cellstreams(
        img,
        masks=masks_t,
        carrier_channel=1,
        channel_names=["MinE", "MinD"],
        min_freq_mhz=15.0,
        max_freq_mhz=100.0,
        sampling={"fs": 1.0, "N": int(img.shape[0])},
        vocoder=True,
        min_area=40,
        device="cpu",
    )
    assert set(df_filt["cell_id"].astype(int)) == {15}
    assert torch.equal(masks_t, orig_t), "process_image_cellstreams(..., min_area=...) mutated caller masks!"

