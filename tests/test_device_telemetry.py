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
