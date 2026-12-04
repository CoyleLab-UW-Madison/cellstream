import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from cellstream.cwt import (
    CellStreamCWT,
    cwt,
    cwt_subband_and_stats,
    freq_to_scale,
    generate_cwt_image_cellstreams,
    process_cwt_image_cellstreams,
    process_scales,
    query_cwt_block,
    scale_to_freq,
)
from cellstream.metadata import freq_mhz_to_cwt_scales


def test_generate_cwt_image_cellstreams(synthetic_image):
    result = generate_cwt_image_cellstreams(
        synthetic_image,
        min_scale=4,
        max_scale=8,
        num_filter_banks=1,
        blocks=1,
    )
    assert 0 in result
    assert "amp" in result[0]
    assert result[0]["amp"].shape[0] == synthetic_image.shape[0]


def test_query_cwt_block_carrier_and_mhz_outputs():
    t = torch.linspace(0.0, 200.0, 100)  # dt = 2.0 s -> fs = 0.5 Hz
    carrier = torch.cos(2.0 * torch.pi * 0.025 * t)  # 25 mHz
    lagged = torch.cos(2.0 * torch.pi * 0.025 * t - 0.8)  # 0.8 rad phase lag
    data = torch.stack(
        [
            carrier.unsqueeze(0).expand(12, -1),
            lagged.unsqueeze(0).expand(12, -1),
        ],
        dim=1,
    )  # (12, 2, 100)

    s0, s1 = freq_mhz_to_cwt_scales(
        min_freq_mhz=18.0,
        max_freq_mhz=35.0,
        fs_hz=0.5,
        n_frames=100,
        wavelet="gmw",
        nv=32,
    )

    # Request outputs ONLY on channel 1 while carrier_channel=0 is not in channel_outputs
    out = query_cwt_block(
        data,
        min_scale=s0,
        max_scale=s1,
        num_filter_banks=1,
        carrier_channel=0,
        channel_outputs={
            1: ["amp", "normalized_amplitude", "z_score", "freq", "phase", "phase_difference"]
        },
        sampling={"fs": 0.5, "N": 100},
        freq_unit="mhz",
        batch_chunk=5,
    )
    assert set(out[1].keys()) == {
        "amp",
        "normalized_amplitude",
        "z_score",
        "freq",
        "phase",
        "phase_difference",
    }
    mid_freq = float(out[1]["freq"][:, 0, 25:75].mean().item())
    assert 22.0 <= mid_freq <= 28.0
    assert torch.isfinite(out[1]["z_score"]).all()
    assert torch.isfinite(out[1]["normalized_amplitude"]).all()


def test_cellstream_cwt_module_direct_freqs_and_3d_batch():
    fs = 0.5
    t = torch.arange(200, dtype=torch.float32) / fs
    # Shape: (n_cells=7, n_channels=2, T=200)
    sig_20 = 1500.0 + 50.0 * torch.cos(2.0 * torch.pi * 0.020 * t)
    sig_45 = 2500.0 + 50.0 * torch.cos(2.0 * torch.pi * 0.045 * t)
    x = torch.stack([sig_20, sig_45], dim=0).unsqueeze(0).expand(7, -1, -1).contiguous()

    freqs_hz = torch.linspace(0.010, 0.060, 26)  # 10 to 60 mHz in 2 mHz steps
    mod = CellStreamCWT(freqs_hz=freqs_hz, fs=fs, wavelet="gmw", batch_chunk=4)

    wx = mod(x, output="complex")
    assert wx.shape == (7, 2, 26, 200)
    assert wx.dtype == torch.complex64

    mag = mod(x, output="magnitude", out_device=torch.device("cpu"))
    assert torch.allclose(mag, wx.abs().cpu(), atol=1e-5)

    ch0_peak_hz = float(freqs_hz[int(mag[0, 0, :, 100].argmax())])
    ch1_peak_hz = float(freqs_hz[int(mag[0, 1, :, 100].argmax())])
    assert abs(ch0_peak_hz - 0.020) <= 0.003
    assert abs(ch1_peak_hz - 0.045) <= 0.003


@pytest.mark.parametrize(
    "wavelet_spec",
    [
        "gmw",
        "('gmw', {'beta': 20, 'gamma': 3})",
        "morlet",
        ("morlet", {"mu": 4.0}),
        "bump",
        ("bump", {"mu": 5.0, "s": 1.0, "om": 0.2}),
        "cmhat",
        "hhhat",
    ],
)
def test_all_wavelets_and_options(wavelet_spec):
    rng = np.random.default_rng(7)
    x = (800.0 + 20.0 * rng.standard_normal(128)).astype(np.float32)
    wx, scales, dwx = cwt(x, wavelet=wavelet_spec, nv=16, fs=0.5, derivative=True)
    assert wx.shape == (len(scales), 128)
    assert dwx.shape == wx.shape
    assert np.all(np.isfinite(wx))
    assert np.all(np.isfinite(dwx))

    freqs = scale_to_freq(scales, wavelet=wavelet_spec, N=128, fs=0.5)
    assert freqs.shape == scales.shape
    assert np.all((freqs >= 0.0) & (freqs <= 0.25 + 1e-6))

    s_roundtrip = freq_to_scale(np.array([0.02, 0.05], dtype=np.float32), wavelet=wavelet_spec, fs=0.5)
    f_roundtrip = scale_to_freq(s_roundtrip, wavelet=wavelet_spec, fs=0.5)
    assert np.allclose(f_roundtrip, [0.02, 0.05], rtol=1e-4)


def test_runtime_succeeds_when_ssqueezepy_uninstalled():
    """Simulate an environment where `ssqueezepy` is completely absent."""
    img = torch.randn(32, 2, 6, 6) + 500.0
    masks = torch.zeros((6, 6), dtype=torch.int32)
    masks[1:3, 1:3] = 1
    masks[3:5, 3:5] = 2

    with patch.dict(sys.modules, {"ssqueezepy": None, "ssqueezepy.experimental": None}):
        s0, s1 = freq_mhz_to_cwt_scales(15.0, 60.0, fs_hz=0.5, n_frames=32, wavelet="gmw", nv=16)
        df = process_cwt_image_cellstreams(
            img,
            masks,
            min_scale=s0,
            max_scale=s1,
            blocks="auto",
            nv=16,
            sampling={"fs": 0.5, "N": 32},
        )
        assert len(df) > 0
        assert set(df["cell_id"].unique()).issuperset({1, 2})


def test_ssqueezepy_exact_parity_when_available():
    ssq = pytest.importorskip("ssqueezepy")
    rng = np.random.default_rng(123)
    x = (1200.0 + 60.0 * np.sin(np.linspace(0, 10 * np.pi, 361)) + 15.0 * rng.standard_normal(361)).astype(
        np.float32
    )

    for wspec in ["gmw", ("gmw", {"beta": 20, "gamma": 3}), "morlet", "bump", "cmhat", "hhhat"]:
        w_ref, s_ref = ssq.cwt(x, wavelet=wspec, scales="log-piecewise", nv=32)
        w_new, s_new = cwt(x, wavelet=wspec, scales="log-piecewise", nv=32)
        assert s_ref.shape == s_new.shape
        assert np.allclose(s_ref, s_new, rtol=1e-6, atol=1e-6)
        rel_err = float(np.linalg.norm(w_ref - w_new) / np.linalg.norm(w_ref))
        assert rel_err < 5e-5, f"Parity exceeded 5e-5 for {wspec}: {rel_err:.3e}"
