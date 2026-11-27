"""
Tutorial 01 — Interactive FFT Frequency Barcodes & Time-Resolved CWT Overlay
==========================================================================

Reproduces the Tutorial Video 01 workflow directly from this folder using
`example_timeseries_mini_0.tif`:
  1. Load the 361-frame, 2-channel MinE / MinD movie (Channel 1 = MinD).
  2. Compute pixelwise FFT features (`max_bin=40`) and False-Color Spectra
     across bins 6–30 (18–85 mHz) to resolve overlapping cells by frequency.
  3. Compute carrier-locked CWT features (`scales 90–145`, `carrier_channel=1`)
     for time-resolved `amp`, `freq`, and `z_score` maps.
  4. Export CWT features to `./outputs/tutorial_01_cwt.zarr` and save a
     4-panel summary figure (`./outputs/tutorial_01_summary.png`).

Run headless (default):
    python run_tutorial_01.py

Launch the interactive napari GUI preloaded with the dataset:
    python run_tutorial_01.py --gui
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import cellstream
from cellstream.cwt import generate_cwt_image_cellstreams
from cellstream.fft import generate_fft_features
from cellstream.io import load_image, write_to_zarr
from cellstream.viz import color_by_axis

TUTORIAL_DIR = Path(__file__).resolve().parent
DATA_PATH = TUTORIAL_DIR / "example_timeseries_mini_0.tif"
OUT_DIR = TUTORIAL_DIR / "outputs"

# Clean spike-free reference pixel highlighted in the video walkthrough
TARGET_ROW, TARGET_COL = 139, 117


def launch_interactive_gui():
    """Open napari + cellstream SpectralWidget with the Tutorial 01 dataset loaded."""
    import napari
    from napari_cellstream.spectral_analyzer import SpectralWidget

    viewer = napari.Viewer(title="Tutorial 01 — FFT Barcodes & CWT Overlay")
    sw = SpectralWidget(viewer, use_gpu=torch.cuda.is_available())
    viewer.window.add_dock_widget(sw, name="Spectral Analyzer", area="right")
    sw.load_image(str(DATA_PATH))
    if len(viewer.layers) > 0:
        img_layer = viewer.layers[0]
        img_layer.colormap = "gray"
        img_layer.contrast_limits = (132.0, 860.0)
        viewer.dims.set_current_step(1, 1)  # Channel 1 (MinD)
    napari.run()


def run_headless_pipeline():
    """Execute the Tutorial 01 FFT + False-Color + CWT pipeline from this folder."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available()
    os.environ["SSQ_GPU"] = "1" if use_gpu else "0"
    device = torch.device("cuda" if use_gpu else "cpu")

    print(f"[Tutorial 01] Loading {DATA_PATH.name}...")
    img, meta = load_image(str(DATA_PATH), return_metadata=True)
    print(f"  Loaded tensor shape={tuple(img.shape)} (T, C, Y, X), dtype={img.dtype}")

    # 1. Whole-field FFT (bins 0..40 -> 0..111 mHz)
    print("[Tutorial 01] Computing whole-field FFT features (max_bin=40)...")
    fft_res = generate_fft_features(
        img.float(),
        normalize_histogram=True,
        max_bin=40,
        batch_size=512,
        device=device,
        fft_features_to_process=["full_amplitude", "z_score"],
    )
    fft_z = fft_res["z_score"].cpu()  # (40, C, Y, X)
    print(f"  FFT z_score shape: {tuple(fft_z.shape)}")

    # 2. False-Color Spectra over bins 6..30 (18..85 mHz)
    print("[Tutorial 01] Generating False-Color Spectra (bins 6–30, cmap='turbo')...")
    false_color = color_by_axis(fft_z[6:30], axis=0, cmap="turbo").numpy()  # (C, Y, X, 3)

    # Free cached CUDA blocks before full-res CWT
    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()

    # 3. Carrier-locked CWT (scales 90..145, carrier_channel=1 MinD)
    print("[Tutorial 01] Computing CWT features (scales 90–145, carrier_channel=1)...")
    cwt_res = generate_cwt_image_cellstreams(
        img.float(),
        min_scale=90,
        max_scale=145,
        num_filter_banks=1,
        blocks=128,
        use_gpu=use_gpu,
        bank_method="max_pool",
        normalize_amplitudes=False,
        normalize_histogram=True,
        mean_center=False,
        carrier_channel=1,
        channel_outputs={
            0: ["amp", "freq", "z_score"],
            1: ["amp", "freq", "z_score"],
        },
        wavelet=("gmw", {"gamma": 3, "beta": 60}),
        nv=32,
    )

    zarr_path = OUT_DIR / "tutorial_01_cwt.zarr"
    write_to_zarr(cwt_res, str(zarr_path))
    print(f"  Exported CWT results to {zarr_path}")

    # 4. Save 4-panel visual summary
    raw_np = img.numpy()
    t_show = 120
    cwt_amp = cwt_res[1]["amp"][t_show, 0].numpy()
    cwt_freq = cwt_res[1]["freq"][t_show, 0].numpy()

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.1), facecolor="#0b0e14")
    titles = [
        f"Raw MinD (Ch 1, t={t_show})",
        "FFT Z-Score Slice (Bin 21, 58 mHz)",
        "False-Color FFT Barcode (Bins 6–30)",
        f"CWT Transparent freq/amp (t={t_show})",
    ]
    axes[0].imshow(raw_np[t_show, 1], cmap="gray", vmin=132, vmax=860)
    axes[0].plot(TARGET_COL, TARGET_ROW, "co", ms=7, mfc="none", mew=1.8)
    axes[1].imshow(fft_z[21, 1].numpy(), cmap="gray", vmin=0.8, vmax=6.2)
    axes[2].imshow(np.clip(false_color[1], 0.0, 1.0))

    axes[3].imshow(cwt_amp, cmap="gray", vmin=0.03, vmax=0.48)
    axes[3].imshow(cwt_freq, cmap="turbo", vmin=92.0, vmax=136.0, alpha=0.42)

    for ax, title in zip(axes, titles):
        ax.set_title(title, color="#e2e8f0", fontsize=12, pad=10)
        ax.axis("off")

    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.03, wspace=0.04)
    fig_path = OUT_DIR / "tutorial_01_summary.png"
    plt.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved summary figure to {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Tutorial 01 (FFT Barcodes & CWT Overlay)")
    parser.add_argument("--gui", action="store_true", help="Launch interactive napari-cellstream GUI")
    args = parser.parse_args()
    if args.gui:
        launch_interactive_gui()
    else:
        run_headless_pipeline()


if __name__ == "__main__":
    main()
