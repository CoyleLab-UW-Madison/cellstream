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
