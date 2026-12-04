from unittest.mock import patch
import numpy as np
import torch

from cellstream.cwt import cwt
from cellstream.utils import empty_device_cache, get_compute_device, query_hardware_telemetry


def test_get_compute_device_cuda_mps_cpu_priority():
    with patch("torch.cuda.is_available", return_value=False), patch(
        "cellstream.utils.is_mps_available", return_value=True
    ):
        assert get_compute_device(use_gpu=True).type == "mps"
        assert get_compute_device(use_gpu=False).type == "cpu"
        # Explicit 'cuda' falls back to 'mps' cleanly when CUDA is absent on Mac
        assert get_compute_device(use_gpu=True, preferred="cuda").type == "mps"
        assert get_compute_device(use_gpu=True, preferred="mps").type == "mps"

    with patch("torch.cuda.is_available", return_value=False), patch(
        "cellstream.utils.is_mps_available", return_value=False
    ):
        assert get_compute_device(use_gpu=True).type == "cpu"
        assert get_compute_device(use_gpu=True, preferred="mps").type == "cpu"


def test_query_hardware_telemetry_simulated_mps_and_cpu():
    with patch("torch.cuda.is_available", return_value=False), patch(
        "cellstream.utils.is_mps_available", return_value=True
    ):
        hw_mps = query_hardware_telemetry(use_gpu=True)
        assert hw_mps["mps_available"] is True
        assert hw_mps["cuda_available"] is False
        assert hw_mps["has_gpu"] is True
        assert hw_mps["active_backend"] == "mps"
        assert hw_mps["ram_total_bytes"] > 0

        hw_mps_off = query_hardware_telemetry(use_gpu=False)
        assert hw_mps_off["has_gpu"] is True
        assert hw_mps_off["active_backend"] == "cpu"

    empty_device_cache()

    # Verify float64 input to CWT never fails dtype coercion path
    x64 = np.sin(np.linspace(0.0, 6.28, 64)).astype(np.float64)
    wx, scales = cwt(x64, wavelet="gmw", nv=16)
    assert wx.shape == (len(scales), 64)


def test_fft_device_fallback_and_sort_bank_method():
    from cellstream.cwt.utils import query_cwt_block
    from cellstream.fft.utils import generate_fft_features
    from cellstream.stft.utils import query_stft_block

    img = torch.randn(32, 2, 4, 4) + 100.0
    with patch("torch.cuda.is_available", return_value=False), patch(
        "cellstream.utils.is_mps_available", return_value=False
    ):
        feats = generate_fft_features(img, device="cuda", batch_size="auto", max_bin=10)
        assert feats["z_score"].shape == (10, 2, 4, 4)
        assert feats["_attrs"]["device"] == "cpu"

    data = torch.randn(6, 2, 64)
    for k_banks in (1, 3):
        cwt_res = query_cwt_block(
            data,
            min_scale=5,
            max_scale=25,
            num_filter_banks=k_banks,
            bank_method="sort",
            carrier_channel=1,
            channel_outputs={0: ["amp", "phase_difference", "z_score", "normalized_amp"]},
            sampling={"fs": 1.0, "N": 64},
            nv=16,
        )
        assert cwt_res[0]["amp"].shape == (6, k_banks, 64)
        assert cwt_res[0]["phase_difference"].shape == (6, k_banks, 64)

        stft_res = query_stft_block(
            data,
            n_fft=32,
            min_bin=2,
            max_bin=14,
            num_filter_banks=k_banks,
            bank_method="sort",
            carrier_channel=1,
            channel_outputs={0: ["amp", "phase_difference", "z_score", "normalized_amp"], 1: ["freq"]},
            sampling={"fs": 1.0, "N": 64},
        )
        assert stft_res[0]["amp"].shape == (6, k_banks, 64)
        assert stft_res[1]["freq"].shape == (6, k_banks, 64)
