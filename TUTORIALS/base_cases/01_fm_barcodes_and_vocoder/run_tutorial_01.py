"""
Base Case Tutorial 01: Mask-Free FM Barcodes and Phase Vocoder.

This script mirrors `pipeline.toml` step-by-step using the `cellstream` Python API:
  1. Load `example_timeseries_mini_0.tif` (`361 x 2 x 250 x 250`, `dt = 1.00 s`).
     Channel 0 is MinE; Channel 1 is the MinD wave carrier.
  2. Compute sub-bin Phase Vocoder frequency and CFAR SNR maps (`16-85 mHz`).
  3. Segment oscillating cells directly from the MinD carrier FM frequency field
     with `cs.segment_fm_barcodes(...)` (no Cellpose or external masks needed).
  4. Extract single-cell Phase Vocoder and Spatial Lock-In summaries with
     `cs.fft.process_image_cellstreams(..., vocoder=True, lock_in=True)`.
  5. Save the single-cell summary table, auto-segmented masks, and a 3-panel
     diagnostic figure to `./outputs/`.

Run headless:
    python run_tutorial_01.py

Launch the interactive `napari-cellstream` GUI with the demo movie preloaded:
    python run_tutorial_01.py --gui
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import tifffile
import torch

import cellstream as cs

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
MOVIE_PATH: Path = (TUTORIAL_DIR / "../../../examples/images/example_timeseries_mini_0.tif").resolve()
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"
CARRIER_CHANNEL: int = 1
RESPONDER_CHANNEL: int = 0
MIN_FREQ_MHZ: float = 16.0
MAX_FREQ_MHZ: float = 85.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for headless execution or GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 01: Mask-Free FM Barcodes + Phase Vocoder."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch napari with SpectralWidget and preload example_timeseries_mini_0.tif.",
    )
    parser.add_argument(
        "--movie",
        type=Path,
        default=MOVIE_PATH,
        help="Path to the multi-channel time-series TIFF movie.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where diagnostic figures, masks, and tables are written.",
    )
    return parser.parse_args(argv)


def launch_gui(movie_path: Path) -> None:
    """Open napari with SpectralWidget docked and preload the demo movie."""
    import napari
    from napari_cellstream import SpectralWidget

    cs.patch_napari_for_torch()
    viewer = napari.Viewer(title="CellStream Tutorial 01: Mask-Free FM Barcodes + Vocoder")
    widget = SpectralWidget(viewer)
    viewer.window.add_dock_widget(widget, area="right", name="CellStream Spectral Analyzer")
    widget.load_image(str(movie_path.resolve()))
    napari.run()


def _make_label_rgb(masks: np.ndarray) -> np.ndarray:
    """Render an integer label mask into a deterministic high-contrast RGB image."""
    h, w = masks.shape
    rgb = np.full((h, w, 3), 0.08, dtype=np.float32)
    max_id = int(masks.max())
    if max_id <= 0:
        return rgb

    rng = np.random.default_rng(seed=42)
    hues = rng.uniform(0.0, 1.0, size=max_id + 1)
    sats = rng.uniform(0.55, 0.90, size=max_id + 1)
    vals = rng.uniform(0.65, 0.98, size=max_id + 1)
    hsv = np.stack([hues, sats, vals], axis=-1)
    palette = matplotlib.colors.hsv_to_rgb(hsv).astype(np.float32)
    palette[0] = np.array([0.08, 0.09, 0.11], dtype=np.float32)

    fg = masks > 0
    rgb[fg] = palette[masks[fg]]

    # Highlight cell-to-cell boundaries so adjacent FM domains remain crisp.
    edge = np.zeros((h, w), dtype=bool)
    edge[:-1, :] |= masks[:-1, :] != masks[1:, :]
    edge[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    rgb[edge & fg] = 0.05
    return rgb


def save_diagnostic_figure(
    mean_carrier: np.ndarray,
    freq_mhz_map: np.ndarray,
    z_score_map: np.ndarray,
    fm_masks: np.ndarray,
    cell_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate and save the 3-panel Tutorial 01 diagnostic figure."""
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Phase Vocoder carrier frequency map over mean MinD backdrop.
    ax_a = axes[0]
    p_lo, p_hi = np.percentile(mean_carrier, [2.0, 99.5])
    backdrop = np.clip((mean_carrier - p_lo) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0)
    ax_a.imshow(backdrop, cmap="gray", vmin=0.0, vmax=1.2)
    osc_freq = np.where(z_score_map >= 4.5, freq_mhz_map, np.nan)
    im_a = ax_a.imshow(osc_freq, cmap="turbo", vmin=MIN_FREQ_MHZ, vmax=MAX_FREQ_MHZ, alpha=0.92)
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.04)
    cbar_a.set_label("Carrier frequency (mHz)", fontsize=9)
    ax_a.set_title("A. MinD Carrier Phase Vocoder Frequency", fontsize=10.5, fontweight="bold")
    ax_a.set_axis_off()

    # Panel B: Mask-free FM auto-segmented iso-frequency cell domains.
    ax_b = axes[1]
    n_domains = int(np.sum(np.unique(fm_masks) > 0))
    ax_b.imshow(_make_label_rgb(fm_masks))
    ax_b.set_title(
        f"B. Mask-Free FM Auto-Segmented Domains (n = {n_domains})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_b.set_axis_off()

    # Panel C: Per-cell carrier frequency vs spectral SNR colored by MinE phase lag.
    ax_c = axes[2]
    freq_col = cs.resolve_column_alias(cell_df, "carrier_freq_mhz", raise_on_missing=True)
    z_col = cs.resolve_column_alias(cell_df, "carrier_z_score", raise_on_missing=True)
    phase_col = cs.resolve_column_alias(cell_df, "lock_in_phase_rad", channel=RESPONDER_CHANNEL, raise_on_missing=True)

    phase_deg = np.rad2deg(cell_df[phase_col].to_numpy(dtype=np.float64))
    sc = ax_c.scatter(
        cell_df[freq_col].to_numpy(dtype=np.float64),
        cell_df[z_col].to_numpy(dtype=np.float64),
        c=phase_deg,
        cmap="coolwarm",
        vmin=-60.0,
        vmax=0.0,
        s=26,
        alpha=0.88,
        edgecolors="#222222",
        linewidths=0.35,
    )
    cbar_c = fig.colorbar(sc, ax=ax_c, fraction=0.046, pad=0.04)
    cbar_c.set_label("MinE vs MinD phase lag (deg)", fontsize=9)

    med_f = float(cell_df[freq_col].median())
    med_z = float(cell_df[z_col].median())
    med_phi = float(np.median(phase_deg))
    ax_c.axvline(med_f, color="#444444", linestyle="--", linewidth=0.9, alpha=0.75)
    ax_c.axhline(med_z, color="#444444", linestyle=":", linewidth=0.9, alpha=0.75)
    ax_c.text(
        0.03,
        0.96,
        f"Median freq: {med_f:.1f} mHz\nMedian SNR Z: {med_z:.1f}\nMedian MinE lag: {med_phi:.1f} deg",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
    )
    ax_c.set_xlabel("MinD carrier frequency (mHz)", fontsize=9.5)
    ax_c.set_ylabel("MinD spectral SNR (CFAR Z-score)", fontsize=9.5)
    ax_c.set_ylim(0.0, float(cell_df[z_col].max()) * 1.22)
    ax_c.set_title("C. Single-Cell FM Barcodes vs SNR", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, linestyle="--", alpha=0.3)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    fig.suptitle(
        "Base Case 01: Mask-Free FM Barcodes and Phase Vocoder (example_timeseries_mini_0.tif)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(movie_path: Path = MOVIE_PATH, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Execute the complete Tutorial 01 workflow and return key outputs and summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load the 4D (T, C, Y, X) movie and attached acquisition metadata (dt = 1.00 s).
    # Channel 0 is MinE; Channel 1 is the MinD carrier wave that encodes each cell's FM barcode.
    image, meta = cs.load_image(movie_path, return_metadata=True)
    dt_s = float(meta.get("dt_s") or 1.0)
    duration_s = float(meta.get("duration_s") or (max(int(image.shape[0]) - 1, 1) * dt_s))
    print(
        f"[Step 1] Loaded {movie_path.name}: shape={tuple(image.shape)} (T, C, Y, X), "
        f"dt={dt_s:.3f} s, duration={duration_s:.1f} s"
    )

    # Step 2: Run the 2-subwindow Hann Phase Vocoder across 16-85 mHz to obtain sub-bin
    # carrier frequency maps, main-lobe-excluded CFAR Z-scores, and lock-in phase coupling.
    vocoder_maps = cs.spectral.generate_vocoder_features(
        image,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        carrier_channel=CARRIER_CHANNEL,
        carrier_lock_outputs=True,
        metadata=meta,
    )
    freq_mhz_map = vocoder_maps["freq_mhz"][CARRIER_CHANNEL].detach().cpu().numpy()
    z_score_map = vocoder_maps["z_score"][CARRIER_CHANNEL].detach().cpu().numpy()
    osc_px = int(np.sum(z_score_map >= 4.5))
    print(
        f"[Step 2] Phase Vocoder complete ({MIN_FREQ_MHZ:.1f}-{MAX_FREQ_MHZ:.1f} mHz): "
        f"{osc_px} oscillating pixels with CFAR Z >= 4.5"
    )

    # Step 3: Segment individual oscillating cells directly from iso-frequency FM domains
    # reusing the Step 2 Phase Vocoder maps (avoiding redundant vocoder computation).
    fm_masks, fm_info = cs.segment_fm_barcodes(
        image,
        carrier_channel=CARRIER_CHANNEL,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        vocoder_features=vocoder_maps,
        metadata=meta,
        return_features=True,
    )
    fm_masks_np = (
        fm_masks.detach().cpu().numpy() if isinstance(fm_masks, torch.Tensor) else np.asarray(fm_masks)
    ).astype(np.int32)
    n_domains = int(np.sum(np.unique(fm_masks_np) > 0))
    masks_out_path = output_dir / "tutorial_01_fm_masks.tif"
    tifffile.imwrite(str(masks_out_path), fm_masks_np.astype(np.uint16))
    print(
        f"[Step 3] Auto-segmented {n_domains} FM domains "
        f"(z_thresh={fm_info['info']['z_thresh']:.2f}, "
        f"freq_cliff={fm_info['info']['freq_cliff_mhz']:.2f} mHz) -> {masks_out_path.name}"
    )

    # Step 4: Aggregate single-cell Phase Vocoder and Spatial Lock-In measurements inside
    # every auto-segmented domain, reusing Step 2 `vocoder_maps` directly.
    raw_df = cs.fft.process_image_cellstreams(
        image,
        masks=fm_masks_np,
        carrier_index=CARRIER_CHANNEL,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        vocoder=True,
        vocoder_features=vocoder_maps,
        lock_in=True,
        image_filename=movie_path.name,
        masks_filename=masks_out_path.name,
        metadata=meta,
    )
    cell_df = raw_df[raw_df["cell_id"] > 0].copy().reset_index(drop=True)
    cell_df = cs.compute_mask_geometry(cell_df, fm_masks_np)

    table_saved = cs.save_dataframe_safely(cell_df, output_dir / "tutorial_01_fm_cells.parquet")
    print(f"[Step 4] Extracted {len(cell_df)} single-cell profiles -> {table_saved.name}")

    # Step 5: Plot the 3-panel diagnostic figure (frequency map, FM masks, frequency vs SNR).
    mean_carrier = image[:, CARRIER_CHANNEL].float().mean(dim=0).detach().cpu().numpy()
    fig_path = save_diagnostic_figure(
        mean_carrier=mean_carrier,
        freq_mhz_map=freq_mhz_map,
        z_score_map=z_score_map,
        fm_masks=fm_masks_np,
        cell_df=cell_df,
        output_path=output_dir / "tutorial_01_fm_barcodes_diagnostic.png",
    )

    freq_col_s = cs.resolve_column_alias(cell_df, "carrier_freq_mhz", raise_on_missing=True)
    z_col_s = cs.resolve_column_alias(cell_df, "carrier_z_score", raise_on_missing=True)
    phase_col_s = cs.resolve_column_alias(cell_df, "lock_in_phase_rad", channel=RESPONDER_CHANNEL, raise_on_missing=True)
    freq_med = float(cell_df[freq_col_s].median())
    z_med = float(cell_df[z_col_s].median())
    mine_lag_deg = float(np.rad2deg(cell_df[phase_col_s].median()))
    print(
        f"[Step 5] Saved diagnostic plot -> {fig_path.name}\n"
        f"         Summary: n={len(cell_df)} FM domains, median freq={freq_med:.2f} mHz, "
        f"median CFAR Z={z_med:.2f}, median MinE lag={mine_lag_deg:.1f} deg"
    )

    return {
        "cell_df": cell_df,
        "fm_masks": fm_masks_np,
        "freq_mhz_map": freq_mhz_map,
        "z_score_map": z_score_map,
        "table_path": table_saved,
        "masks_path": masks_out_path,
        "figure_path": fig_path,
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case Tutorial 01."""
    args = parse_args(argv)
    if args.gui:
        launch_gui(args.movie)
        return
    run_tutorial(movie_path=args.movie, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
