"""
STFT Example 1: Sliding-Window Short-Time Fourier Transform Feature Maps

Computes multi-bank Short-Time Fourier Transform (STFT) feature maps across a
2-channel MinE/MinD movie (`n_fft=64` frames -> 33 positive frequency bins `0..32`,
compressing bins `5..30` into `num_filter_banks=8` subbands locked onto `MinD`).
"""

from pathlib import Path
import cellstream

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "images" / "example_timeseries_mini_0.tif"

timeseries_image = cellstream.load_image(str(image_path))

results = cellstream.stft.generate_stft_image_cellstreams(
    timeseries_image,
    min_bin=5,
    max_bin=30,
    n_fft=64,
    num_filter_banks=8,
    blocks="auto",
    use_gpu=True,
    bank_method="max_pool",
    normalize_amplitudes=False,
    normalize_histogram=True,
    channel_names=["MinE", "MinD"],
    carrier_channel=1,
    channel_outputs={
        0: ["amp", "normalized_amp", "z_score", "phase_difference"],
        1: ["amp", "normalized_amp", "z_score", "freq"],
    },
    sampling={"fs": 1.0, "N": int(timeseries_image.shape[0])},
)

for ch_name in ("MinE", "MinD"):
    shapes = {k: tuple(v.shape) for k, v in results[ch_name].items()}
    print(f"{ch_name} STFT outputs: {shapes}")
