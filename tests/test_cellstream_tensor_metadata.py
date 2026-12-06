"""
Unit and integration tests for `CellStreamTensor`, automatic metadata & `MovieStream`
propagation across low-level DSP primitives, turret/Z-sweep lag compensation without
double-correction, and plain `torch.Tensor` / NumPy fallback.
"""

from __future__ import annotations

import copy
import io
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

import cellstream as cs
from cellstream.cwt.process import process_cwt_image_cellstreams
from cellstream.cwt.utils import generate_cwt_image_cellstreams
from cellstream.fft.process import process_image_cellstreams
from cellstream.fft.utils import generate_fft_features, query_fft_features
from cellstream.filters import apply_fir_filter, create_bandpass_filter
from cellstream.hilbert import hilbert_transform
from cellstream.io import LazyMovieStream, load_image, open_stream
from cellstream.metadata import AcquisitionMetadata
from cellstream.phase.utils import generate_phase_features
from cellstream.registration import register_wave_safe
from cellstream.spectral import generate_vocoder_features, shift_channel_lag_fourier
from cellstream.stft.process import process_stft_image_cellstreams
from cellstream.stft.utils import generate_stft_image_cellstreams
from cellstream.tensor import CellStreamTensor, attach_metadata, extract_metadata


def _write_synthetic_ome_tif(
    path: Path,
    T: int = 120,
    H: int = 32,
    W: int = 32,
    dt_s: float = 2.0,
    pixel_um: float = 0.65,
    freq_hz: float = 0.030,
) -> Path:
    t = np.arange(T, dtype=np.float32) * dt_s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cell = ((yy - H / 2.0) ** 2 + (xx - W / 2.0) ** 2) <= 7.0**2
    rng = np.random.default_rng(13)
    ch0 = np.full((T, H, W), 200.0, dtype=np.float32) + rng.normal(0.0, 1.5, (T, H, W)).astype(np.float32)
    ch1 = np.full((T, H, W), 180.0, dtype=np.float32) + rng.normal(0.0, 1.5, (T, H, W)).astype(np.float32)
    ch0[:, cell] += 60.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None]
    ch1[:, cell] += 45.0 * np.cos(2.0 * np.pi * freq_hz * t + 0.4)[:, None]
    arr = np.clip(np.stack([ch0, ch1], axis=1), 0, 65535).astype(np.uint16)
    tifffile.imwrite(
        str(path),
        arr,
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": float(dt_s),
            "TimeIncrementUnit": "s",
            "PhysicalSizeX": float(pixel_um),
            "PhysicalSizeXUnit": "um",
            "PhysicalSizeY": float(pixel_um),
            "PhysicalSizeYUnit": "um",
            "Channel": {"Name": ["MinD", "PKA"]},
        },
    )
    return path


def test_cellstream_tensor_loading_slicing_downsampling_and_serialization(tmp_path):
    tif_p = _write_synthetic_ome_tif(tmp_path / "exp_meta.ome.tif", T=100, H=32, W=32, dt_s=2.0, pixel_um=0.65)

    # Default load_image() returns a CellStreamTensor (which IS a torch.Tensor with .metadata!)
    img = load_image(tif_p)
    assert isinstance(img, torch.Tensor)
    assert isinstance(img, CellStreamTensor)
    assert img.metadata is not None
    assert abs(img.dt_s - 2.0) < 1e-6
    assert abs(img.fs_hz - 0.5) < 1e-6
    assert abs(img.voxel_um["x"] - 0.65) < 1e-4
    assert "dt_s=2" in repr(img)

    # Backwards-compatible return_metadata=True still returns (CellStreamTensor, dict)
    img2, meta_d = load_image(tif_p, return_metadata=True)
    assert isinstance(img2, CellStreamTensor)
    assert isinstance(meta_d, dict)
    assert abs(meta_d["dt_s"] - 2.0) < 1e-6

    # Slicing, temporal striding, channel selection, spatial striding & downsampling update metadata
    img_t = img[20:80]
    assert isinstance(img_t, CellStreamTensor) and img_t.shape[0] == 60
    assert abs(img_t.dt_s - 2.0) < 1e-6 and img_t.metadata.sizes["T"] == 60

    img_stride = img[::2]
    assert isinstance(img_stride, CellStreamTensor)
    assert abs(img_stride.dt_s - 4.0) < 1e-6 and abs(img_stride.fs_hz - 0.25) < 1e-6

    img_xy = img[:, :, ::2, ::2]
    assert isinstance(img_xy, CellStreamTensor)
    assert abs(img_xy.voxel_um["x"] - 1.30) < 1e-4

    img_ds = cs.downsample(img, 0.5)
    assert isinstance(img_ds, CellStreamTensor)
    assert img_ds.shape == (100, 2, 16, 16)
    assert abs(img_ds.voxel_um["x"] - 1.30) < 1e-4

    # Elementwise arithmetic & preprocessing preserve metadata
    img_norm = cs.normalize_histogram(img)
    assert isinstance(img_norm, CellStreamTensor) and abs(img_norm.dt_s - 2.0) < 1e-6
    img_centered = img - img.mean(dim=0, keepdim=True)
    assert isinstance(img_centered, CellStreamTensor) and abs(img_centered.dt_s - 2.0) < 1e-6

    # Non-movie reductions / static frame / rfft drop back to plain torch.Tensor
    assert type(img.mean()) is torch.Tensor
    assert type(img[0]) is torch.Tensor
    assert type(torch.fft.rfft(img, dim=0)) is torch.Tensor
    assert type(img.as_tensor()) is torch.Tensor

    # deepcopy & torch.save/torch.load round-trip
    img_dc = copy.deepcopy(img)
    assert isinstance(img_dc, CellStreamTensor) and abs(img_dc.dt_s - 2.0) < 1e-6
    assert img_dc.metadata is not img.metadata

    buf = io.BytesIO()
    torch.save(img, buf)
    buf.seek(0)
    img_reloaded = torch.load(buf, weights_only=False)
    assert isinstance(img_reloaded, CellStreamTensor)
    assert abs(img_reloaded.dt_s - 2.0) < 1e-6
    assert abs(img_reloaded.voxel_um["x"] - 0.65) < 1e-4


def test_zero_boilerplate_low_level_transforms_from_loaded_tensor_and_streams(tmp_path):
    tif_p = _write_synthetic_ome_tif(tmp_path / "flow.ome.tif", T=120, H=32, W=32, dt_s=2.0, pixel_um=0.65, freq_hz=0.030)

    # 1. Load -> register -> FFT -> query -> CWT -> STFT -> Vocoder -> FM segment with ZERO manual metadata passing
    img = load_image(tif_p)
    img_reg = register_wave_safe(img, reg_channel=0)
    assert isinstance(img_reg, CellStreamTensor)
    assert abs(img_reg.dt_s - 2.0) < 1e-6

    fft = generate_fft_features(img_reg, max_freq_mhz=80.0, device="cpu")
    assert "_attrs" in fft and "acquisition" in fft["_attrs"]
    assert abs(fft["_attrs"]["dt_s"] - 2.0) < 1e-6
    # 80 mHz at T=120, dt=2s (df = 4.167 mHz) -> max_bin ~ 20..21 (much smaller than Nyquist bin 61)
    assert fft["full_amplitude"].shape[0] <= 24

    q = query_fft_features(fft, min_freq_mhz=10.0, carrier_index=0)
    assert "frequencies" in q and "frequencies_mhz" in q
    assert "_attrs" in q and "acquisition" in q["_attrs"]
    peak_mhz = float(q["frequencies_mhz"][0, 16, 16])
    assert abs(peak_mhz - 30.0) < 5.0

    # CWT directly in mHz without passing sampling or min_scale/max_scale!
    cwt = generate_cwt_image_cellstreams(
        img_reg,
        carrier_channel=0,
        min_freq_mhz=15.0,
        max_freq_mhz=65.0,
        channel_outputs={0: ["amp", "freq"], 1: ["amp", "lock_in", "lock_in_phase"]},
        blocks=2,
        use_gpu=False,
    )
    assert "acquisition" in cwt["_attrs"]
    assert abs(cwt["_attrs"]["dt_s"] - 2.0) < 1e-6
    med_cwt_hz = float(cwt[0]["freq"][:, 0, 14:18, 14:18].median())
    assert 0.020 <= med_cwt_hz <= 0.042

    # STFT directly in mHz without passing sampling or min_bin/max_bin!
    stft = generate_stft_image_cellstreams(
        img_reg,
        carrier_channel=0,
        min_freq_mhz=15.0,
        max_freq_mhz=65.0,
        n_fft=48,
        hop_length=4,
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in"]},
        blocks=2,
        use_gpu=False,
    )
    assert "acquisition" in stft["_attrs"]
    assert abs(stft["_attrs"]["effective_dt_s"] - 8.0) < 1e-6
    assert abs(stft["_attrs"]["acquisition"]["dt_s"] - 8.0) < 1e-6

    # Vocoder & FM auto-segmentation directly from CellStreamTensor without dt_s or pixel_um!
    voc = generate_vocoder_features(img_reg, min_freq_mhz=10.0, max_freq_mhz=80.0, device="cpu")
    assert abs(voc["_attrs"]["dt_s"] - 2.0) < 1e-6
    assert abs(float(voc["freq_mhz"][0, 16, 16]) - 30.0) < 2.0

    masks, fm_feat = cs.segment_fm_barcodes(img_reg, carrier_channel=0, min_freq_mhz=10.0, max_freq_mhz=80.0, device="cpu", return_features=True)
    assert int(masks[16, 16]) > 0
    assert abs(fm_feat["info"]["dt_s"] - 2.0) < 1e-6

    # FIR -> Hilbert -> Phase features carry metadata all the way through
    bp = create_bandpass_filter(0.05, 0.30, window_size=21)
    filt = apply_fir_filter(img_reg, bp, batch_size=None)
    assert isinstance(filt, CellStreamTensor) and abs(filt.dt_s - 2.0) < 1e-6
    ht = hilbert_transform(filt, normalize_histogram=False, batch_size=None, device="cpu")
    assert isinstance(ht["phase"], CellStreamTensor) and abs(ht["phase"].dt_s - 2.0) < 1e-6
    ph_feats = generate_phase_features(ht["phase"][:, 0], device="cpu", phase_features_to_process=["velocity", "speed"])
    assert abs(ph_feats["_attrs"]["dt_s"] - 2.0) < 1e-6
    assert abs(ph_feats["_attrs"]["voxel_um"]["x"] - 0.65) < 1e-4

    # 2. Direct MovieStream & LazyMovieStream pass-through
    with open_stream(tif_p) as stream:
        fft_s = generate_fft_features(stream, max_freq_mhz=80.0, device="cpu")
        assert abs(fft_s["_attrs"]["dt_s"] - 2.0) < 1e-6
        q_s = query_fft_features(fft_s, min_freq_mhz=10.0, carrier_index=0)
        assert abs(float(q_s["frequencies_mhz"][0, 16, 16]) - 30.0) < 5.0

        voc_s = generate_vocoder_features(stream, min_freq_mhz=10.0, max_freq_mhz=80.0, device="cpu")
        assert abs(float(voc_s["freq_mhz"][0, 16, 16]) - 30.0) < 2.0

        masks_s = cs.segment_fm_barcodes(stream, carrier_channel=0, min_freq_mhz=10.0, max_freq_mhz=80.0, device="cpu")
        assert int(masks_s[16, 16]) > 0

    lazy = LazyMovieStream(tif_p)
    try:
        cwt_l = generate_cwt_image_cellstreams(
            lazy, carrier_channel=0, min_freq_mhz=15.0, max_freq_mhz=65.0,
            channel_outputs={0: ["amp", "freq"]}, blocks=2, use_gpu=False,
        )
        assert abs(cwt_l["_attrs"]["dt_s"] - 2.0) < 1e-6
    finally:
        lazy.close()

    # 3. High-level process_* pipelines emit physical time_s + df.attrs['acquisition']
    df_cwt = process_cwt_image_cellstreams(
        img_reg, masks=torch.from_numpy(masks), carrier_channel=0,
        min_freq_mhz=15.0, max_freq_mhz=65.0,
        channel_outputs={0: ["amp", "freq"]}, blocks=2, use_gpu=False,
    )
    assert "time_s" in df_cwt.columns
    assert "acquisition" in df_cwt.attrs
    assert abs(float(df_cwt[df_cwt["frame"] == 10]["time_s"].iloc[0]) - 20.0) < 1e-6

    df_stft = process_stft_image_cellstreams(
        img_reg, masks=torch.from_numpy(masks), carrier_channel=0,
        min_freq_mhz=15.0, max_freq_mhz=65.0, n_fft=48, hop_length=4,
        channel_outputs={0: ["amp", "freq"]}, blocks=2, use_gpu=False,
    )
    assert "time_s" in df_stft.columns
    assert abs(float(df_stft[df_stft["frame"] == 2]["time_s"].iloc[0]) - 16.0) < 1e-6


def test_turret_lag_auto_compensation_and_no_double_correction():
    # Two truly in-phase 40 mHz oscillations (dphi_true = 0), but ch1 acquired +3.125 s later
    # At f = 0.040 Hz, 2*pi*f*delay = 2*pi*0.04*3.125 = pi/4 rad (45 degrees apparent lag)
    T, H, W, dt_s = 120, 16, 16, 2.0
    f_hz = 0.040
    delay_s = 3.125
    expected_lag_rad = 2.0 * np.pi * f_hz * delay_s
    t = np.arange(T, dtype=np.float32) * dt_s
    ch0 = 200.0 + 50.0 * np.cos(2.0 * np.pi * f_hz * t)[:, None, None] * np.ones((1, H, W), dtype=np.float32)
    ch1 = 200.0 + 50.0 * np.cos(2.0 * np.pi * f_hz * (t + delay_s))[:, None, None] * np.ones((1, H, W), dtype=np.float32)
    raw = torch.from_numpy(np.stack([ch0, ch1], axis=1))

    meta = AcquisitionMetadata(
        source_path="turret_test.nd2",
        format="nd2",
        raw_axes="TCYX",
        raw_shape=(T, 2, H, W),
        sizes={"T": T, "Z": 1, "C": 2, "Y": H, "X": W},
        dtype="float32",
        dt_s=dt_s,
        fs_hz=1.0 / dt_s,
        duration_s=(T - 1) * dt_s,
        channel_names=["MinD", "PKA"],
        channel_delays_s=[0.0, delay_s],
    )
    img = CellStreamTensor(raw, metadata=meta)

    def _circ_abs_rad(angle_rad: float) -> float:
        return abs(float(np.arctan2(np.sin(angle_rad), np.cos(angle_rad))))

    # 1. FFT query auto-compensates turret lag -> ~0 rad (vs ~pi/2 when disabled)
    fft = generate_fft_features(img, normalize_histogram=False, device="cpu")
    q_comp = query_fft_features(fft, min_freq_mhz=10.0, carrier_index=0)
    q_raw = query_fft_features(fft, min_freq_mhz=10.0, carrier_index=0, compensate_channel_delays=False)
    assert q_comp["_attrs"]["channel_delays_compensated"] is True
    assert _circ_abs_rad(float(q_comp["queried_phase_difference"][1, 8, 8])) < 0.15
    assert abs(_circ_abs_rad(float(q_raw["queried_phase_difference"][1, 8, 8])) - expected_lag_rad) < 0.15

    # 2. Vocoder auto-compensates turret lag -> ~0 deg
    voc = generate_vocoder_features(img, min_freq_mhz=10.0, max_freq_mhz=80.0, carrier_channel=0, device="cpu")
    assert voc["_attrs"]["channel_delays_compensated"] is True
    assert abs(float(voc["dphi_deg"][1, 8, 8])) < 5.0

    # 3. CWT & STFT lock-in auto-compensate turret lag -> ~0 rad (vs ~pi/2 when disabled)
    cwt_comp = generate_cwt_image_cellstreams(
        img, carrier_channel=0, min_freq_mhz=20.0, max_freq_mhz=70.0,
        normalize_histogram=False, mean_center=True,
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in", "lock_in_phase"]},
        blocks=2, use_gpu=False,
    )
    cwt_raw = generate_cwt_image_cellstreams(
        img, carrier_channel=0, min_freq_mhz=20.0, max_freq_mhz=70.0,
        normalize_histogram=False, mean_center=True, compensate_channel_delays=False,
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in", "lock_in_phase"]},
        blocks=2, use_gpu=False,
    )
    mid_cwt_comp = float(cwt_comp[1]["lock_in_phase"][30:90, 0, 8, 8].median())
    mid_cwt_raw = float(cwt_raw[1]["lock_in_phase"][30:90, 0, 8, 8].median())
    assert _circ_abs_rad(mid_cwt_comp) < 0.20
    assert abs(_circ_abs_rad(mid_cwt_raw) - expected_lag_rad) < 0.20

    stft_comp = generate_stft_image_cellstreams(
        img, carrier_channel=0, min_freq_mhz=20.0, max_freq_mhz=70.0,
        n_fft=64, hop_length=2, normalize_histogram=False, mean_center=True,
        channel_outputs={0: ["amp", "freq"], 1: ["lock_in", "lock_in_phase"]},
        blocks=2, use_gpu=False,
    )
    mid_stft_comp = float(stft_comp[1]["lock_in_phase"][15:45, 0, 8, 8].median())
    assert _circ_abs_rad(mid_stft_comp) < 0.20

    # 4. Fourier lag alignment zeroes channel_delays_s so downstream transforms NEVER double-correct!
    img_aligned = shift_channel_lag_fourier(img)
    assert isinstance(img_aligned, CellStreamTensor)
    assert img_aligned.channel_delays_s == [0.0, 0.0]

    voc_after = generate_vocoder_features(img_aligned, min_freq_mhz=10.0, max_freq_mhz=80.0, carrier_channel=0, device="cpu")
    assert abs(float(voc_after["dphi_deg"][1, 8, 8])) < 5.0

    fft_after = generate_fft_features(img_aligned, normalize_histogram=False, device="cpu")
    q_after = query_fft_features(fft_after, min_freq_mhz=10.0, carrier_index=0)
    assert q_after["_attrs"]["channel_delays_compensated"] is False
    assert _circ_abs_rad(float(q_after["queried_phase_difference"][1, 8, 8])) < 0.15


def test_plain_tensor_and_numpy_inputs_without_metadata_remain_frictionless():
    T, C, H, W = 64, 2, 20, 20
    t = np.arange(T, dtype=np.float32)
    sig = 100.0 + 30.0 * np.sin(2.0 * np.pi * (8.0 / T) * t)[:, None, None, None]
    plain_t = torch.from_numpy(np.broadcast_to(sig, (T, C, H, W)).copy())
    plain_np = plain_t.numpy()

    for inp in (plain_t, plain_np):
        fft = generate_fft_features(inp, normalize_histogram=False, device="cpu")
        assert "acquisition" not in fft["_attrs"]
        q = query_fft_features(fft, cutoff_frequency_bin=2, carrier_index=0)
        assert int(q["argmaxes"][0, 10, 10]) == 8
        assert "frequencies" not in q

        cwt = generate_cwt_image_cellstreams(inp, min_scale=2, max_scale=20, blocks=2, use_gpu=False)
        assert "acquisition" not in cwt["_attrs"]

        stft = generate_stft_image_cellstreams(inp, n_fft=32, min_bin=1, max_bin=12, blocks=2, use_gpu=False)
        assert "acquisition" not in stft["_attrs"]

        voc = generate_vocoder_features(inp, device="cpu")
        assert "acquisition" not in voc["_attrs"]

        reg = register_wave_safe(inp)
        assert type(reg) is torch.Tensor
