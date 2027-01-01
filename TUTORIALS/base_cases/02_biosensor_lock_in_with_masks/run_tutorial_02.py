"""
Base Case Tutorial 02: Biosensor Lock-In with Attached Masks.

This script mirrors `pipeline.toml` step-by-step using the `cellstream` Python API:
  1. Load `example_timeseries_mini_0.tif` (`361 x 2 x 250 x 250`, `dt = 1.00 s`)
     and external segmentation masks `example_timeseries_mini_0_masks.tif`.
     Channel 1 is the MinD carrier; Channel 0 is the MinE / biosensor readout.
  2. Apply Fourier-domain inter-channel lag alignment with
     `cs.spectral.shift_channel_lag_fourier(...)` so sequential filter-turret or
     camera timing delays are removed before phase demodulation.
  3. Compute Phase Vocoder + Carrier-Weighted Spatial Lock-In single-cell profiles
     with `cs.fft.process_image_cellstreams(..., vocoder=True, lock_in=True)`.
  4. Save the active single-cell summary table and a 3-panel diagnostic figure
     (attached masks, Spatial Lock-In amplitude vs raw expression, and polar phase
     lag distribution) to `./outputs/`.

Run headless:
    python run_tutorial_02.py

Launch the interactive `napari-cellstream` GUI with movie and masks preloaded:
    python run_tutorial_02.py --gui
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

import cellstream as cs

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
MOVIE_PATH: Path = (TUTORIAL_DIR / "../../../examples/images/example_timeseries_mini_0.tif").resolve()
MASKS_PATH: Path = (TUTORIAL_DIR / "../../../examples/masks/example_timeseries_mini_0_masks.tif").resolve()
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"
CARRIER_CHANNEL: int = 1
BIOSENSOR_CHANNEL: int = 0
MIN_FREQ_MHZ: float = 16.0
MAX_FREQ_MHZ: float = 85.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for headless execution or GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 02: Biosensor Lock-In with Attached Masks."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch napari with SpectralWidget and preload both movie and masks.",
    )
    parser.add_argument(
        "--movie",
        type=Path,
        default=MOVIE_PATH,
        help="Path to the multi-channel time-series TIFF movie.",
    )
    parser.add_argument(
        "--masks",
        type=Path,
        default=MASKS_PATH,
        help="Path to the integer cell segmentation mask TIFF.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where diagnostic figures and tables are written.",
    )
    return parser.parse_args(argv)


def launch_gui(movie_path: Path, masks_path: Path) -> None:
    """Open napari with SpectralWidget docked, loading the movie and attaching masks."""
    import napari
    from napari_cellstream import SpectralWidget

    cs.patch_napari_for_torch()
    viewer = napari.Viewer(title="CellStream Tutorial 02: Biosensor Lock-In with Attached Masks")
    widget = SpectralWidget(viewer)
    viewer.window.add_dock_widget(widget, area="right", name="CellStream Spectral Analyzer")
    widget.load_image(str(movie_path.resolve()))
    if masks_path.exists():
        masks_np = cs.load_masks(masks_path).detach().cpu().numpy().astype(np.int32)
        n_cells = int(np.sum(np.unique(masks_np) > 0))
        widget.handle_image_tool_result(
            {
                "action": "attach_workspace_masks",
                "masks": masks_np,
                "mask_path": str(masks_path.resolve()),
                "layer_name": masks_path.stem,
                "n_cells": n_cells,
                "add_to_viewer": True,
            },
            "Attached Masks",
        )
    napari.run()


def _overlay_masks_on_image(mean_img: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Blend crisp mask outlines and subtle cell tints onto a grayscale fluorescence backdrop."""
    p_lo, p_hi = np.percentile(mean_img, [2.0, 99.5])
    norm = np.clip((mean_img - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)
    rgb = np.stack([norm, norm, norm], axis=-1)

    fg = masks > 0
    edge = np.zeros_like(fg)
    edge[:-1, :] |= masks[:-1, :] != masks[1:, :]
    edge[1:, :] |= masks[1:, :] != masks[:-1, :]
    edge[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    edge[:, 1:] |= masks[:, 1:] != masks[:, :-1]

    # Tint segmented interiors subtly cyan and draw bright gold boundaries.
    tint = np.array([0.12, 0.65, 0.85], dtype=np.float32)
    rgb[fg] = 0.78 * rgb[fg] + 0.22 * tint
    rgb[edge & fg] = np.array([1.0, 0.82, 0.20], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)


def save_diagnostic_figure(
    mean_biosensor: np.ndarray,
    masks: np.ndarray,
    cell_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate and save the 3-panel Tutorial 02 diagnostic figure."""
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(15.8, 4.9), dpi=160)
    fig.patch.set_facecolor("white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.0], wspace=0.28)

    # Panel A: Attached masks overlaid on mean biosensor fluorescence.
    ax_a = fig.add_subplot(gs[0, 0])
    n_cells = int(len(cell_df))
    ax_a.imshow(_overlay_masks_on_image(mean_biosensor, masks))
    ax_a.set_title(
        f"A. Attached Cell Masks on Ch{BIOSENSOR_CHANNEL} Mean (n = {n_cells})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_a.set_axis_off()

    # Panel B: Spatial Lock-In coupling amplitude vs raw mean expression.
    ax_b = fig.add_subplot(gs[0, 1])
    lvl_col = cs.resolve_column_alias(cell_df, "mean_adu", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    li_col = cs.resolve_column_alias(cell_df, "lock_in", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    liz_col = cs.resolve_column_alias(cell_df, "lock_in_z", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    phase_col = cs.resolve_column_alias(cell_df, "lock_in_phase_rad", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)

    raw_levels = cell_df[lvl_col].to_numpy(dtype=np.float64)
    lock_in_amp = cell_df[li_col].to_numpy(dtype=np.float64)
    lock_in_z = cell_df[liz_col].to_numpy(dtype=np.float64)
    z_clip = np.clip(lock_in_z, 0.0, float(np.percentile(lock_in_z, 95.0)))

    sc = ax_b.scatter(
        raw_levels,
        lock_in_amp,
        c=z_clip,
        cmap="viridis",
        s=28,
        alpha=0.88,
        edgecolors="#222222",
        linewidths=0.35,
    )
    cbar = fig.colorbar(sc, ax=ax_b, fraction=0.046, pad=0.04)
    cbar.set_label("Lock-In matched-filter Z-score", fontsize=9)

    corr_r = float(np.corrcoef(raw_levels, lock_in_amp)[0, 1]) if len(raw_levels) > 1 else 0.0
    n_coupled = int(np.sum(lock_in_z >= 5.0))
    med_amp = float(np.median(lock_in_amp))
    ax_b.text(
        0.96,
        0.96,
        f"Coupled (Z >= 5): {n_coupled}/{n_cells} cells\n"
        f"Median Lock-In amp: {med_amp:.1f} ADU\n"
        f"Pearson r (raw vs Lock-In): {corr_r:.2f}",
        transform=ax_b.transAxes,
        va="top",
        ha="right",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.90, "edgecolor": "#cccccc"},
    )
    ax_b.set_xlabel(f"Ch{BIOSENSOR_CHANNEL} raw mean fluorescence (ADU)", fontsize=9.5)
    ax_b.set_ylabel(f"Ch{BIOSENSOR_CHANNEL} Spatial Lock-In amplitude (ADU)", fontsize=9.5)
    ax_b.set_ylim(0.0, float(lock_in_amp.max()) * 1.18)
    ax_b.set_title("B. Spatial Lock-In Amplitude vs Raw Expression", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, linestyle="--", alpha=0.3)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel C: Polar phase-lag histogram relative to the MinD carrier (0 deg).
    ax_c = fig.add_subplot(gs[0, 2], projection="polar")
    phase_rad = cell_df[phase_col].to_numpy(dtype=np.float64)
    coupled_mask = lock_in_z >= 5.0
    ph_use = phase_rad[coupled_mask] if np.any(coupled_mask) else phase_rad

    bins = np.linspace(-np.pi, np.pi, 49)
    counts, edges = np.histogram(ph_use, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    ax_c.bar(
        centers,
        counts,
        width=widths * 0.92,
        color="#2c7fb8",
        alpha=0.82,
        edgecolor="#163c59",
        linewidth=0.6,
    )

    circ_mean = float(np.arctan2(np.mean(np.sin(ph_use)), np.mean(np.cos(ph_use))))
    r_max = max(float(counts.max()), 1.0)
    ax_c.plot([0.0, 0.0], [0.0, r_max * 1.12], color="#666666", linestyle="--", linewidth=1.2, label="MinD carrier (0 deg)")
    ax_c.annotate(
        "",
        xy=(circ_mean, r_max * 1.05),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 2.2},
    )
    ax_c.set_theta_zero_location("E")
    ax_c.set_theta_direction(1)
    ax_c.set_rlim(0.0, r_max * 1.20)
    ax_c.set_title(
        f"C. Phase Lag Polar Histogram\n(Circular mean = {np.rad2deg(circ_mean):.1f} deg)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_c.legend(loc="upper left", bbox_to_anchor=(-0.15, 1.02), fontsize=8, frameon=True)

    fig.suptitle(
        "Base Case 02: Biosensor Spatial Lock-In with Attached Masks",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.77, bottom=0.11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(
    movie_path: Path = MOVIE_PATH,
    masks_path: Path = MASKS_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute the complete Tutorial 02 workflow and return key outputs and summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load the 4D (T, C, Y, X) movie, acquisition metadata, and external cell masks.
    image, meta = cs.load_image(movie_path, return_metadata=True)
    masks = cs.load_masks(masks_path)
    masks_np = (
        masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    ).astype(np.int32)
    active_ids = np.unique(masks_np)
    active_ids = active_ids[active_ids > 0]
    dt_s = float(meta.get("dt_s") or 1.0)
    print(
        f"[Step 1] Loaded {movie_path.name}: shape={tuple(image.shape)}, dt={dt_s:.3f} s, "
        f"delays={meta.get('channel_delays_s')} | masks={masks_path.name} ({len(active_ids)} active cells)"
    )

    # Step 2: Compensate inter-channel hardware acquisition delays in Fourier space,
    # aligning all channels to the MinD carrier channel before phase demodulation.
    aligned_image = cs.spectral.shift_channel_lag_fourier(
        image,
        align_to_channel=CARRIER_CHANNEL,
        metadata=meta,
    )
    print(f"[Step 2] Fourier channel lag alignment complete (reference channel={CARRIER_CHANNEL})")

    # Step 3: Run Phase Vocoder + Carrier-Weighted Spatial Lock-In across the attached masks.
    # Spatial Lock-In weights every pixel's complex phasor (X, Y) by the local carrier wave
    # amplitude so oscillating membranes dominate over quiescent cytosolic background.
    raw_df = cs.fft.process_image_cellstreams(
        aligned_image,
        masks=masks,
        carrier_index=CARRIER_CHANNEL,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        vocoder=True,
        lock_in=True,
        image_filename=movie_path.name,
        masks_filename=masks_path.name,
    )
    cell_df = raw_df[raw_df["cell_id"].isin(active_ids)].copy().sort_values("cell_id").reset_index(drop=True)
    cell_df = cs.compute_mask_geometry(cell_df, masks_np)

    table_saved = cs.save_dataframe_safely(cell_df, output_dir / "tutorial_02_lock_in_cells.parquet")
    print(f"[Step 3] Extracted {len(cell_df)} active single-cell Lock-In profiles -> {table_saved.name}")

    # Step 4: Render the 3-panel diagnostic figure.
    mean_biosensor = aligned_image[:, BIOSENSOR_CHANNEL].float().mean(dim=0).detach().cpu().numpy()
    fig_path = save_diagnostic_figure(
        mean_biosensor=mean_biosensor,
        masks=masks_np,
        cell_df=cell_df,
        output_path=output_dir / "tutorial_02_lock_in_diagnostic.png",
    )

    freq_col = cs.resolve_column_alias(cell_df, "carrier_freq_mhz", raise_on_missing=True)
    li_col = cs.resolve_column_alias(cell_df, "lock_in", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    ph_col = cs.resolve_column_alias(cell_df, "lock_in_phase_rad", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    liz_col = cs.resolve_column_alias(cell_df, "lock_in_z", channel=BIOSENSOR_CHANNEL, raise_on_missing=True)
    freq_med = float(cell_df[freq_col].median())
    li_med = float(cell_df[li_col].median())
    ph_med_deg = float(np.rad2deg(cell_df[ph_col].median()))
    n_coupled = int((cell_df[liz_col] >= 5.0).sum())
    print(
        f"[Step 4] Saved diagnostic plot -> {fig_path.name}\n"
        f"         Summary: n={len(cell_df)} active cells ({n_coupled} with Lock-In Z >= 5), "
        f"median carrier freq={freq_med:.2f} mHz, median Ch{BIOSENSOR_CHANNEL} Lock-In={li_med:.1f} ADU, "
        f"median phase lag={ph_med_deg:.1f} deg"
    )

    return {
        "cell_df": cell_df,
        "masks": masks_np,
        "table_path": table_saved,
        "figure_path": fig_path,
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case Tutorial 02."""
    args = parse_args(argv)
    if args.gui:
        launch_gui(args.movie, args.masks)
        return
    run_tutorial(movie_path=args.movie, masks_path=args.masks, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
