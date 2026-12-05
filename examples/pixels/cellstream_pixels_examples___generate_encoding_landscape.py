"""
Pixels Example 1: Single-Movie Stoichiometry-to-Frequency Encoding Landscape

Profiles oscillatory pixels directly without cell segmentation masks, selecting
pixels whose joint MinE * MinD spectral Z-score product (`filter_method='product'`)
exceeds `c_val = 35.0`, and maps how local `(MinD, MinE)` fluorescence levels
shape the dominant oscillation frequency (`F_bin`).
"""

from pathlib import Path
import cellstream
from cellstream.utils import get_compute_device

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "images" / "example_timeseries_mini_0.tif"
device = str(get_compute_device(use_gpu=True))

img = cellstream.load_image(str(image_path))

pixel_features = cellstream.pixels.profile_image_pixels(
    img,
    channel_names={0: "E", 1: "D"},
    filename_label=image_path.name,
    # FFT frequency bin window
    min_bin=4,
    max_bin=40,
    max_fft_bin=50,
    # Select pixels where both channels oscillate coherently at a single dominant peak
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
