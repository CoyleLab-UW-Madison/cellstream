"""
STFT Example 2: Extracting Single-Cell Signaling Trajectories via Tracked Masks

Computes carrier-locked STFT features on a 3-channel agonist-stimulation movie
(`minD` carrier in Channel 0, `pkc_activity` in Channel 1, `pka_activity` in
Channel 2; `dt = 3.0 s`, `N = 261` frames) and aggregates per-cell signaling
trajectories over dynamic cell-tracking masks.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import torch
import cellstream

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "cwt" / "timeseries_for_cwt.tif"
masks_path = HERE.parent / "cwt" / "timeseries_masks_for_cwt.tif"

timeseries_image = cellstream.load_image(str(image_path))
track_masks = cellstream.load_masks(str(masks_path))

# With n_fft=128, positive frequency bins span 0..64 (Nyquist = fs / 2 = 0.167 Hz)
features = cellstream.stft.generate_stft_image_cellstreams(
    timeseries_image,
    min_bin=4,
    max_bin=60,
    n_fft=128,
    win_length=32,
    window=torch.hann_window(32),
    num_filter_banks=1,
    blocks="auto",
    use_gpu=True,
    bank_method="max_pool",
    normalize_histogram=True,
    mean_center=True,
    channel_names=["minD", "pkc_activity", "pka_activity"],
    carrier_channel=0,
    channel_outputs={
        0: ["amp", "z_score", "normalized_amp", "freq"],
        1: ["amp", "z_score", "normalized_amp", "phase_difference"],
        2: ["amp", "z_score", "normalized_amp", "phase_difference"],
    },
    sampling={"fs": 1.0 / 3.0, "N": int(timeseries_image.shape[0])},
)

# Concatenate normalized amplitude and phase-difference features across channels
amp_features = torch.cat(
    [
        features["minD"]["normalized_amp"],
        features["pka_activity"]["normalized_amp"],
        features["pkc_activity"]["normalized_amp"],
    ],
    dim=1,
)
phase_features = torch.cat(
    [
        features["pka_activity"]["phase_difference"],
        features["pkc_activity"]["phase_difference"],
    ],
    dim=1,
)

# Extract single-cell trajectories `(num_masks, C_concat, T)`
amp_signaling_cellstreams, _ = cellstream.stft.extract_stft_cellstreams(amp_features, track_masks)
phase_signaling_cellstreams, _ = cellstream.stft.extract_stft_cellstreams(phase_features, track_masks)

plt.figure(figsize=(8, 4))
plt.plot(amp_signaling_cellstreams[6][1], label="PKA (Normalized STFT Amp)")
plt.plot(amp_signaling_cellstreams[6][2], label="PKC (Normalized STFT Amp)")
plt.title("Cell 6 Agonist-Coupled PKA & PKC Oscillatory Amplitude")
plt.xlabel("Frame (3 s / frame)")
plt.ylabel("Normalized Amplitude")
plt.legend()
plt.tight_layout()
plt.show()
