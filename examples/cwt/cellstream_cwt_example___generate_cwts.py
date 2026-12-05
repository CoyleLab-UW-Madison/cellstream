"""
CWT Example 1: Pixel-Level Wavelet Feature Maps

Computes carrier-locked Continuous Wavelet Transform (CWT) features across a
2-channel MinE/MinD time-lapse movie (`example_timeseries_mini_0.tif`).
Channel 1 (`MinD`) serves as the oscillatory carrier: at each pixel and frame,
its strongest oscillation scale within `[min_scale, max_scale]` sets the
instantaneous frequency at which `MinE` amplitude and phase difference are read.
"""

from pathlib import Path
import cellstream

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "images" / "example_timeseries_mini_0.tif"

timeseries_image = cellstream.load_image(str(image_path))

results = cellstream.cwt.generate_cwt_image_cellstreams(
    timeseries_image,
    # Wavelet scale band (smaller scale = faster oscillation, larger scale = slower)
    min_scale=80,
    max_scale=180,
    num_filter_banks=1,
    blocks="auto",
    use_gpu=True,
    bank_method="max_pool",
    normalize_amplitudes=False,
    # Per-frame intensity standardization to compensate for photobleaching
    normalize_histogram=True,
    # Channel assignment: MinD (Ch 1) drives carrier frequency; MinE (Ch 0) is queried against it
    channel_names=["MinE", "MinD"],
    carrier_channel=1,
    channel_outputs={
        0: ["amp", "phase_difference"],
        1: ["amp", "freq"],
    },
    sampling={"fs": 1.0, "N": int(timeseries_image.shape[0])},
)

for ch_name in ("MinE", "MinD"):
    shapes = {k: tuple(v.shape) for k, v in results[ch_name].items()}
    print(f"{ch_name} CWT outputs: {shapes}")
