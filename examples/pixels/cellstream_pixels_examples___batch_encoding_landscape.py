"""
Pixels Example 2: Multi-Movie Stoichiometry-to-Frequency Encoding Landscape

Pools oscillatory pixel profiles across all movies in `examples/images/` (with
automatic drift registration) to construct an ensemble 2D `(MinD, MinE) -> F_bin`
frequency encoding surface.
"""

from pathlib import Path
import cellstream
from cellstream.utils import get_compute_device

HERE = Path(__file__).resolve().parent
images_dir = HERE.parent / "images"
device = str(get_compute_device(use_gpu=True))

pixel_features = cellstream.pixels.batch_profile_pixels(
    str(images_dir),
    channel_names={0: "E", 1: "D"},
    # FFT frequency bin window
    min_bin=4,
    max_bin=40,
    max_fft_bin=50,
    # Coherent dual-channel spectral Z-score product gate
    filter_method="product",
    c_val=35.0,
    filter_channel=0,
    peak_constraint="exactly_one",
    # Compute backend (`cuda` -> `mps` -> `cpu`)
    device=device,
    fft_batch_size=2500,
)

pixel_landscape = cellstream.pixels.compute_2d_landscape(
    pixel_features,
    x_col="D",
    y_col="E",
    z_col="F_bin",
    bins=25,
    x_range=None,
    y_range=None,
    min_count=10,
    percentiles=(5.0, 95.0),
)

cellstream.pixels.plot_2d_landscape(
    pixel_landscape,
    cmap="turbo",
)
