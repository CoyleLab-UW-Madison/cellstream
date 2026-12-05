"""
FFT Example 2: Batch Folder Single-Cell Spectral Profiling

Processes all movies and segmentation masks in `examples/images/` and
`examples/masks/`, querying each cell's oscillatory amplitude, phase difference,
and dominant frequency bin at the MinD carrier peak (`carrier_index=1`).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import cellstream
from cellstream.utils import get_compute_device

HERE = Path(__file__).resolve().parent
images_dir = HERE.parent / "images"
masks_dir = HERE.parent / "masks"
results_dir = HERE.parent / "results"
device = str(get_compute_device(use_gpu=True))

data = cellstream.fft.process_folder_cellstreams(
    str(images_dir),
    str(masks_dir),
    # Preprocessing
    downsample_by=None,
    normalize_histogram=True,
    # Batched FFT acceleration (`cuda` -> `mps` -> `cpu`)
    batch_size="auto",
    device=device,
    # Peak search above bin 6 suppresses slow baseline drift / photobleaching
    cutoff_frequency_bin=6,
    carrier_index=1,
    threshold_cutoffs={"normalized_amplitude": 0.02},
    max_bin=None,
    peak_method="normalized_amplitude",
    fft_features_to_process=["z_score", "normalized_amplitude", "phase"],
    # Output configuration
    channel_names=["minE", "minD"],
    return_fft_features=False,
    return_timeseries=True,
    crop_zarrs=True,
    crop_output_dir=str(results_dir),
)

# Exclude background label 0 and plot cells passing the oscillatory amplitude gate
cells = data[data["cell_id"] > 0]
amp_d = "minD_queried_normalized_amplitude_mean___thresh_queried_normalized_amplitude_at_0.02"
amp_e = "minE_queried_normalized_amplitude_mean___thresh_queried_normalized_amplitude_at_0.02"
freq_bin = "minD_argmaxes_mean___thresh_queried_normalized_amplitude_at_0.02"

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
sc0 = axes[0].scatter(cells[amp_d], cells[amp_e], c=cells[freq_bin], cmap="turbo", vmin=6, vmax=26)
axes[0].set_xlabel("MinD Normalized Spectral Amplitude")
axes[0].set_ylabel("MinE Normalized Spectral Amplitude")
axes[0].set_title("Oscillation Amplitude Coupling")
fig.colorbar(sc0, ax=axes[0], label="Dominant FFT Bin")

lvl_d = "minD_levels_mean___thresh_queried_normalized_amplitude_at_0.02"
lvl_e = "minE_levels_mean___thresh_queried_normalized_amplitude_at_0.02"
sc1 = axes[1].scatter(cells[lvl_d], cells[lvl_e], c=cells[freq_bin], cmap="turbo", vmin=6, vmax=26)
axes[1].set_xlabel("Mean MinD Fluorescence")
axes[1].set_ylabel("Mean MinE Fluorescence")
axes[1].set_title("Expression Stoichiometry vs. Frequency")
fig.colorbar(sc1, ax=axes[1], label="Dominant FFT Bin")

fig.tight_layout()
plt.show()
