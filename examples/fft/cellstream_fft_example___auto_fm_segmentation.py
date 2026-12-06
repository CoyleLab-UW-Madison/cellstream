"""
FFT Example 3: Mask-Free FM-Barcode Auto-Segmentation & Stoichiometry Mapping

Demonstrates single-cell oscillation profiling WITHOUT Cellpose or pre-drawn
segmentation masks. Passing `masks=None` to `process_image_cellstreams` (or
calling `cellstream.segment_fm_barcodes` directly) segments every oscillating
cell from its unique carrier frequency barcode (`freq_mhz`), resolves touching
neighbors via frequency cliffs, bridges standing-wave nodes, fills hollow
nuclei, and extracts single-cell MinD/MinE amplitude and stoichiometry curves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cellstream
from cellstream.io import load_image
from cellstream.utils import get_compute_device


def main(save_path: str | None = None, show: bool = True) -> None:
    here = Path(__file__).resolve().parent
    movie_path = here.parent / "images" / "example_timeseries_mini_0.tif"
    device = str(get_compute_device(use_gpu=True))

    img = load_image(str(movie_path))  # (T, C, Y, X) where ch0=MinE, ch1=MinD

    # 1. Direct mask-free FM-barcode auto-segmentation (scale-adaptive, zero hardcoded pixel sizes)
    masks, feat = cellstream.segment_fm_barcodes(
        img,
        carrier_channel=1,  # MinD carrier
        dt_s=1.0,
        cutoff_frequency_bin=6,
        z_thresh="auto",
        freq_cliff_mhz="auto",
        min_area_px="auto",
        fill_holes=True,
        device=device,
        return_features=True,
    )
    n_cells = int(masks.max())
    print(f"Auto-segmented {n_cells} oscillating cells from {movie_path.name} (resolved info: {feat['info']})")

    # 2. Or pass `masks=None` directly to `process_image_cellstreams` for one-call profiling
    df, auto_masks = cellstream.fft.process_image_cellstreams(
        img,
        masks=None,
        carrier_index=1,
        cutoff_frequency_bin=6,
        channel_names=["minE", "minD"],
        peak_method="normalized_amplitude",
        threshold_cutoffs={"normalized_amplitude": 0.02},
        fft_features_to_process=["z_score", "normalized_amplitude", "phase"],
        device=device,
        return_masks=True,
    )

    cells = df[df["cell_id"] > 0]
    freq_col = "minD_argmaxes_mean___thresh_queried_normalized_amplitude_at_0.02"
    lvl_d = "minD_levels_mean___thresh_queried_normalized_amplitude_at_0.02"
    lvl_e = "minE_levels_mean___thresh_queried_normalized_amplitude_at_0.02"

    # Build RGB FM barcode visualization (hue = dominant frequency, brightness = spectral SNR)
    f_map = np.asarray(feat["freq_mhz"], dtype=np.float32)
    z_map = np.asarray(feat["z_score"], dtype=np.float32)
    z_thr = float(feat["info"].get("z_thresh", 4.5))
    active = np.isfinite(f_map) & (z_map >= z_thr)
    vmin = float(np.percentile(f_map[active], 5)) if np.any(active) else 5.0
    vmax = float(np.percentile(f_map[active], 95)) if np.any(active) else 50.0
    z_hi = max(z_thr + 2.0, float(np.percentile(z_map[active], 95))) if np.any(active) else z_thr + 3.0
    f_norm = np.clip((f_map - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    alpha = np.clip((z_map - max(1.0, z_thr - 1.5)) / max(z_hi - max(1.0, z_thr - 1.5), 1e-6), 0.0, 1.0)[..., None]
    fm_rgb = np.clip(plt.cm.turbo(f_norm)[..., :3] * alpha, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].imshow(fm_rgb)
    axes[0].set_title("FM Barcode Map (Hue = Freq, Brightness = SNR)")
    axes[0].axis("off")

    axes[1].imshow(auto_masks.cpu().numpy() if hasattr(auto_masks, "cpu") else auto_masks, cmap="nipy_spectral", interpolation="nearest")
    axes[1].set_title(f"Mask-Free FM Auto-Masks ({int(auto_masks.max())} cells)")
    axes[1].axis("off")

    sc = axes[2].scatter(cells[lvl_d], cells[lvl_e], c=cells[freq_col], cmap="turbo", s=24, alpha=0.85)
    axes[2].set_xlabel("Mean MinD Fluorescence")
    axes[2].set_ylabel("Mean MinE Fluorescence")
    axes[2].set_title("Mask-Free Stoichiometry vs. Frequency")
    fig.colorbar(sc, ax=axes[2], label="Dominant FFT Bin")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mask-free FM-barcode auto-segmentation example")
    parser.add_argument("--save", type=str, default=None, help="Optional output PNG path")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive Matplotlib window")
    args = parser.parse_args()
    main(save_path=args.save, show=not args.no_show)
