from pathlib import Path
import numpy as np
import tifffile
import torch
import pytest

from cellstream.io import LazyMovieStream
from cellstream.stft.utils import generate_stft_image_cellstreams
from cellstream.cwt.utils import generate_cwt_image_cellstreams
from cellstream.runner import JOB_DISPATCH, run_pipeline


def _make_synthetic_fm_tiff(path: Path, T: int = 120, H: int = 48, W: int = 48, dt_s: float = 8.0) -> tuple:
    """Create compressed multi-frame OME-TIFF with slow drift and localized FM chirp."""
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    mask = ((yy >= 10) & (yy < 28) & (xx >= 12) & (xx < 30)).astype(np.float32)

    # Instantaneous frequency chirps cleanly from 22 mHz to 46 mHz across the movie
    f_inst_hz = np.linspace(0.022, 0.046, T, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(f_inst_hz) * dt_s
    slow_drift = 220.0 + 35.0 * np.exp(-t / 400.0)
    osc = 45.0 * np.sin(phase)[:, None, None] * mask[None, :, :]
    movie = np.clip(slow_drift[:, None, None] + osc, 0, 65535).astype(np.uint16)

    tifffile.imwrite(
        str(path),
        movie,
        compression="zlib",
        ome=True,
        metadata={
            "axes": "TYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": 0.46,
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": 0.46,
            "PhysicalSizeYUnit": "um",
        },
    )
    return path, movie


def test_lazy_movie_stream_slicing_pixel_cache_and_roi(tmp_path):
    tif_path, gt = _make_synthetic_fm_tiff(tmp_path / "fm_chirp.ome.tif")
    lazy = LazyMovieStream(tif_path, cache_max_frames=16, pixel_cache_max=8)
    try:
        assert lazy.is_lazy is True
        assert lazy.ndim == 4
        assert lazy.shape == (120, 1, 48, 48)
        assert np.isclose(lazy.metadata.dt_s, 8.0)

        fr5 = lazy[5]
        assert fr5.shape == (1, 48, 48)
        assert np.array_equal(fr5[0], gt[5])

        slc = lazy[10:18:2, 0, 10:20, 12:24]
        assert slc.shape == (4, 10, 12)
        assert np.array_equal(slc, gt[10:18:2, 10:20, 12:24])

        lo, hi = lazy.sample_contrast_limits()
        assert hi > lo

        tr1 = lazy.read_pixel_trace(18, 20)
        assert tr1.shape == (120, 1)
        assert np.allclose(tr1[:, 0], gt[:, 18, 20].astype(np.float64))
        assert (18, 20, None) in lazy._pixel_cache

        roi = lazy.extract_roi(t_start=20, t_end=100, t_stride=2, y0=8, y1=32, x0=10, x1=34)
        assert isinstance(roi, torch.Tensor)
        assert roi.shape == (40, 1, 24, 24)
        assert torch.allclose(roi[:, 0], torch.from_numpy(gt[20:100:2, 8:32, 10:34].astype(np.float32)))
    finally:
        lazy.close()


def test_gpu_or_cpu_stft_and_cwt_strided_mhz(tmp_path):
    tif_path, gt = _make_synthetic_fm_tiff(tmp_path / "fm_chirp_stft.ome.tif")
    lazy = LazyMovieStream(tif_path)
    try:
        roi = lazy.extract_roi(y0=8, y1=32, x0=10, x1=34)
    finally:
        lazy.close()

    use_gpu = bool(torch.cuda.is_available())
    stft_res = generate_stft_image_cellstreams(
        roi,
        n_fft=64,
        hop_length=4,
        detrend_window=15,
        freq_unit="mhz",
        min_bin=1,
        max_bin=28,
        blocks="auto",
        use_gpu=use_gpu,
        normalize_histogram=False,
        mean_center=True,
        carrier_channel=0,
        channel_outputs={0: ["amp", "freq", "z_score"]},
        sampling={"fs": 0.125, "N": int(roi.shape[0])},
    )
    assert 0 in stft_res
    amp = stft_res[0]["amp"]
    freq = stft_res[0]["freq"]
    assert amp.shape[0] == stft_res["_attrs"]["output_T"]
    assert amp.shape[-2:] == (24, 24)
    assert np.isclose(stft_res["_attrs"]["effective_dt_s"], 32.0)
    # Active center pixel should recover physical frequencies ~15..55 mHz
    center_freq = freq[:, 0, 10, 10].numpy()
    assert 15.0 <= float(np.median(center_freq)) <= 55.0
    assert float(center_freq[-3:].mean()) > float(center_freq[:3].mean())

    cwt_res = generate_cwt_image_cellstreams(
        roi,
        min_scale=2,
        max_scale=45,
        temporal_stride=2,
        freq_unit="mhz",
        blocks="auto",
        use_gpu=use_gpu,
        normalize_histogram=False,
        mean_center=True,
        carrier_channel=0,
        channel_outputs={0: ["amp", "freq", "z_score"]},
        sampling={"fs": 0.125, "N": int(roi.shape[0])},
        nv=16,
    )
    assert cwt_res[0]["amp"].shape == (60, 1, 24, 24)
    assert cwt_res[0]["freq"].shape == (60, 1, 24, 24)


def test_toml_runner_stft_zarr_pipeline(tmp_path):
    assert JOB_DISPATCH["stft"]["zarr"] is not None
    tif_path, _ = _make_synthetic_fm_tiff(tmp_path / "sample_fm.ome.tif")
    ingest_dir = tmp_path / "ingest_out"
    toml_path = tmp_path / "stft_job.toml"
    toml_path.write_text(
        f"""
[pipeline]
name = "stft_zarr_test"
stop_on_error = true

[[jobs]]
name = "ingest_step"
type = "ingest"
images = "{tif_path.as_posix()}"
output = "{ingest_dir.as_posix()}"

[[jobs]]
name = "stft_step"
type = "stft"
carrier_channel = 0
min_freq_mhz = 10.0
max_freq_mhz = 55.0
n_fft = 64
hop_length = 4
detrend_window = 15
use_gpu = false
normalize_histogram = false
""",
        encoding="utf-8",
    )
    run_pipeline(toml_path)

    import zarr

    stores = sorted(ingest_dir.glob("*.zarr"))
    assert len(stores) == 1
    root = zarr.open(str(stores[0]), mode="r")
    assert "stft" in root
    assert "amp" in root["stft"]
    assert "freq_mhz" in root["stft"]
    assert np.isclose(float(root.attrs["stft_dt_s"]), 32.0)


def test_uint16_lazy_and_torch_transforms_and_napari_patch(tmp_path):
    """Ensure uint16 LazyMovieStream/arrays/tensors work in DSP ops and patch_napari_for_torch skips removed attrs."""
    import sys
    import types
    from cellstream.fft.utils import generate_fft_features
    from cellstream.filters import apply_fir_filter, create_ir_filter
    from cellstream.hilbert import hilbert_transform
    from cellstream.utils import (
        convolve_along_timeseries,
        downsample,
        hann_image_series,
        normalize_histogram,
    )
    from cellstream.viz import color_by_axis, patch_napari_for_torch

    tif_path, gt = _make_synthetic_fm_tiff(tmp_path / "uint16_dsp.ome.tif", T=40, H=24, W=24)
    lazy = LazyMovieStream(tif_path)
    try:
        # LazyMovieStream downsample_by < 1.0 bugfix check
        ds_roi = lazy.extract_roi(downsample_by=0.5)
        assert ds_roi.shape == (40, 1, 12, 12)
        assert ds_roi.dtype == torch.float32

        # Direct FFT / CWT / STFT on raw LazyMovieStream and np.uint16
        fft_res = generate_fft_features(
            lazy,
            normalize_histogram=True,
            max_bin=12,
            batch_size="auto",
            fft_features_to_process=["full_amplitude", "normalized_amplitude", "phase", "z_score"],
            device=torch.device("cpu"),
        )
        assert fft_res["z_score"].shape == (12, 1, 24, 24)
    finally:
        lazy.close()

    arr_u16 = gt[:, None, :, :].astype(np.uint16)
    test_inputs = [arr_u16]
    if hasattr(torch, "uint16"):
        test_inputs.append(torch.from_numpy(arr_u16))

    ir = create_ir_filter(0.1, window_size=9)
    for inp in test_inputs:
        assert normalize_histogram(inp).dtype == torch.float32
        assert downsample(inp, 0.5).shape == (40, 1, 12, 12)
        assert generate_fft_features(inp, normalize_histogram=True, max_bin=8, device=torch.device("cpu"))["z_score"].dtype == torch.float32
        assert generate_cwt_image_cellstreams(inp, min_scale=2, max_scale=10, blocks=2, use_gpu=False, normalize_histogram=True)[0]["amp"].dtype == torch.float32
        assert generate_stft_image_cellstreams(inp, n_fft=16, hop_length=4, blocks=2, use_gpu=False, normalize_histogram=True)[0]["amp"].dtype == torch.float32
        assert hilbert_transform(inp, normalize_histogram=True)["amplitude"].dtype == torch.float32
        assert apply_fir_filter(inp, ir).dtype == torch.float32
        assert hann_image_series(inp, norm_histogram=True).dtype == torch.float32
        assert convolve_along_timeseries(inp, [1.0, -1.0]).dtype == torch.float32
        assert color_by_axis(inp[:4, 0], axis=0).dtype == torch.float32

    # Verify LazyMovieStream(keep_dtype=True) preserves compact uint16 + numerical equivalence across FFT/CWT/STFT
    lazy_compact = LazyMovieStream(tif_path)
    try:
        arr_compact = lazy_compact.extract_roi(keep_dtype=True)
        assert isinstance(arr_compact, np.ndarray) and arr_compact.dtype == np.uint16
        assert arr_compact.shape == (40, 1, 24, 24)
        assert np.array_equal(arr_compact[:, 0], gt[:, :24, :24])
    finally:
        lazy_compact.close()

    arr_u16_full = gt[:, None, :, :].astype(np.uint16)
    f32_full = torch.from_numpy(arr_u16_full.astype(np.float32))
    dev_cpu = torch.device("cpu")

    fft_compact = generate_fft_features(arr_u16_full, normalize_histogram=True, max_bin=10, batch_size=64, device=dev_cpu)
    fft_ref = generate_fft_features(f32_full, normalize_histogram=True, max_bin=10, batch_size=None, device=dev_cpu)
    for key in ("full_amplitude", "normalized_amplitude", "z_score"):
        assert torch.allclose(fft_compact[key], fft_ref[key], atol=1e-4, rtol=1e-4), key

    cwt_compact = generate_cwt_image_cellstreams(
        arr_u16_full,
        min_scale=2,
        max_scale=12,
        temporal_stride=2,
        detrend_window=7,
        mean_center=True,
        normalize_histogram=True,
        blocks=4,
        use_gpu=False,
        downsample_by=1.0,
    )
    cwt_ref = generate_cwt_image_cellstreams(
        f32_full,
        min_scale=2,
        max_scale=12,
        temporal_stride=2,
        detrend_window=7,
        mean_center=True,
        normalize_histogram=True,
        blocks=4,
        use_gpu=False,
        return_timeseries=True,
    )
    assert torch.allclose(cwt_compact[0]["amp"], cwt_ref[0]["amp"], atol=1e-4, rtol=1e-4)

    stft_compact = generate_stft_image_cellstreams(
        arr_u16_full,
        n_fft=16,
        hop_length=4,
        detrend_window=7,
        mean_center=True,
        normalize_histogram=True,
        blocks=4,
        use_gpu=False,
        downsample_by=1.0,
    )
    stft_ref = generate_stft_image_cellstreams(
        f32_full,
        n_fft=16,
        hop_length=4,
        detrend_window=7,
        mean_center=True,
        normalize_histogram=True,
        blocks=4,
        use_gpu=False,
        return_timeseries=True,
    )
    assert torch.allclose(stft_compact[0]["amp"], stft_ref[0]["amp"], atol=1e-4, rtol=1e-4)

    # Simulate napari >= 0.5 where napari.view_image was removed
    class _FakeViewer:
        def add_image(self, data, **kw):
            return data

        def add_labels(self, data, **kw):
            return data

    fake_napari = types.ModuleType("napari")
    fake_napari.Viewer = _FakeViewer
    orig_mod = sys.modules.get("napari")
    sys.modules["napari"] = fake_napari
    try:
        patch_napari_for_torch()
        patch_napari_for_torch()  # idempotent
        assert _FakeViewer().add_image(torch.zeros(2, 2)).__class__ is np.ndarray
    finally:
        if orig_mod is not None:
            sys.modules["napari"] = orig_mod
        else:
            sys.modules.pop("napari", None)
