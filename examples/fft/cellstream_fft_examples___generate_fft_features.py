"""
FFT Example 1: Pixel-Level Spectral Feature Maps

Computes per-pixel Fast Fourier Transform (FFT) amplitude, normalized amplitude,
spectral Z-score (SNR), and phase maps across a 2-channel MinE/MinD movie and
writes the resulting dictionary to a Zarr store.
"""

from pathlib import Path
import cellstream
from cellstream.utils import get_compute_device

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "images" / "example_timeseries_mini_0.tif"
out_zarr = HERE / "fft_features.zarr"

img = cellstream.load_image(str(image_path))
device = str(get_compute_device(use_gpu=True))

fft_features = cellstream.fft.generate_fft_features(
    img,
    batch_size="auto",
    device=device,
    max_bin=50,
)

cellstream.write_to_zarr(fft_features, str(out_zarr))
print(f"Saved FFT feature maps ({list(fft_features.keys())}) to {out_zarr.name} using device='{device}'.")
