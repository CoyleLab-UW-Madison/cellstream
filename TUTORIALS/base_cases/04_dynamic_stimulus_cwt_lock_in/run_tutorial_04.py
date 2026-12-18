#!/usr/bin/env python3
"""Base Case 04: Dynamic Stimulus Seam-Safe CWT and Spatial Lock-In.

Demonstrates how to measure time-resolved signaling dynamics during an acute
agonist stimulus (added at frame 61) in a 3-channel live-cell movie:
  - Channel 0: MinD oscillatory carrier (30 to 95 mHz)
  - Channel 1: Signaling reporter 1 (demodulated against Channel 0)
  - Channel 2: Signaling reporter 2 (demodulated against Channel 0)

Splitting the Continuous Wavelet Transform at ``split_at = 61`` runs the
wavelet bank and temporal lock-in smoothing independently on the pre-stimulus
and post-stimulus intervals, preventing post-stimulus activation from bleeding
backward across the stimulation seam.

Usage:
    python run_tutorial_04.py
    python run_tutorial_04.py --gui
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
IMAGE_PATH: Path = (TUTORIAL_DIR / "../../../examples/cwt/timeseries_for_cwt.tif").resolve()
MASKS_PATH: Path = (TUTORIAL_DIR / "../../../examples/cwt/timeseries_masks_for_cwt.tif").resolve()
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"

CARRIER_CHANNEL: int = 0
MIN_FREQ_MHZ: float = 30.0
MAX_FREQ_MHZ: float = 95.0
SPLIT_FRAME: int = 61


def _pivot_cell_feature(
    df: pd.DataFrame,
    channel: int,
    feature: str,
) -> pd.DataFrame:
    """Pivot a tidy CWT table into a `(cell_id x time_s)` matrix excluding background."""
    sub = df[
        (df["channel"] == channel)
        & (df["feature"] == feature)
        & (df["cell_id"] > 0)
    ]
    mat = sub.pivot(index="cell_id", columns="time_s", values="mean")
    return mat.sort_index()


def plot_stimulus_lock_in_summary(
    df: pd.DataFrame,
    dt_s: float,
    split_frame: int,
    output_path: Path,
) -> Path:
    """Render single-cell lock-in kymograph and pre/post population trajectories."""
    import matplotlib.pyplot as plt

    split_time_s = float(split_frame) * float(dt_s)

    ch0_freq = _pivot_cell_feature(df, channel=0, feature="freq")
    ch1_amp = _pivot_cell_feature(df, channel=1, feature="amp")
    ch1_li = _pivot_cell_feature(df, channel=1, feature="lock_in")
    ch2_amp = _pivot_cell_feature(df, channel=2, feature="amp")
    ch2_li = _pivot_cell_feature(df, channel=2, feature="lock_in")
    ch2_phase = _pivot_cell_feature(df, channel=2, feature="lock_in_phase")

    # Convert carrier frequency from Hz to mHz if the CWT returned Hz values
    if float(np.nanmedian(ch0_freq.to_numpy())) < 1.0:
        ch0_freq = ch0_freq * 1000.0

    # Sort cells by mean post-stimulus Channel 2 lock-in response for the kymograph
    post_cols = [c for c in ch2_li.columns if float(c) >= split_time_s]
    order = ch2_li[post_cols].mean(axis=1).sort_values(ascending=False).index
    kymo = ch2_li.loc[order]
    times_s = kymo.columns.to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Single-cell spatial lock-in kymograph (Channel 2)
    from matplotlib.colors import PowerNorm

    ax0 = axes[0]
    vmax = float(np.nanpercentile(kymo.to_numpy(), 99))
    im = ax0.imshow(
        np.clip(kymo.to_numpy(), 0.0, None),
        aspect="auto",
        cmap="magma",
        norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=max(vmax, 1e-3)),
        extent=[float(times_s[0]), float(times_s[-1]), len(order) + 0.5, 0.5],
        interpolation="nearest",
    )
    ax0.axvline(split_time_s, color="cyan", linestyle="--", linewidth=1.6, label=f"Stimulus (f={split_frame})")
    ax0.set_yticks(np.arange(1, len(order) + 1))
    ax0.set_yticklabels([f"Cell {int(cid)}" for cid in order])
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Tracked Cells (sorted by response)")
    ax0.set_title("A. Single-Cell Spatial Lock-In Kymograph (Ch2)")
    ax0.legend(loc="lower right", frameon=True, facecolor="black", labelcolor="white", fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label("Ch2 Lock-In Amplitude (AU, sqrt scale)")

    # Panel B: Population mean +/- SEM comparing Lock-In vs. raw CWT amplitude
    ax1 = axes[1]
    n_cells = max(1, ch2_li.shape[0])
    series_specs: list[tuple[pd.DataFrame, str, str, str]] = [
        (ch2_li, "Ch2 Lock-In", "#d62728", "-"),
        (ch2_amp, "Ch2 Raw CWT Amp", "#ff9896", "--"),
        (ch1_li, "Ch1 Lock-In", "#1f77b4", "-"),
        (ch1_amp, "Ch1 Raw CWT Amp", "#9ecae1", "--"),
    ]
    for mat, label, color, ls in series_specs:
        t_axis = mat.columns.to_numpy(dtype=np.float64)
        mean_v = np.nanmean(mat.to_numpy(), axis=0)
        sem_v = np.nanstd(mat.to_numpy(), axis=0) / np.sqrt(float(n_cells))
        ax1.plot(t_axis, mean_v, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax1.fill_between(t_axis, mean_v - sem_v, mean_v + sem_v, color=color, alpha=0.14)

    ax1.axvline(split_time_s, color="black", linestyle="--", linewidth=1.3)
    ax1.text(split_time_s + 12.0, ax1.get_ylim()[1] * 0.93, "Agonist added", fontsize=8.5, color="black")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("CWT Amplitude / Lock-In (AU)")
    ax1.set_title("B. Pre vs. Post Stimulus Population Trajectories")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel C: Carrier frequency (Ch0) and reporter lock-in phase (Ch2)
    ax2 = axes[2]
    t_f = ch0_freq.columns.to_numpy(dtype=np.float64)
    f_mean = np.nanmean(ch0_freq.to_numpy(), axis=0)
    f_sem = np.nanstd(ch0_freq.to_numpy(), axis=0) / np.sqrt(float(max(1, ch0_freq.shape[0])))
    ax2.plot(t_f, f_mean, color="#2ca02c", linewidth=2.0, label="Ch0 Carrier Freq (mHz)")
    ax2.fill_between(t_f, f_mean - f_sem, f_mean + f_sem, color="#2ca02c", alpha=0.18)
    ax2.axvline(split_time_s, color="black", linestyle="--", linewidth=1.3)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Carrier Frequency (mHz)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_title("C. Carrier Frequency and Ch2 Phase Coupling")
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    # Compute circular mean phase across cells at each timepoint
    ph_arr = ch2_phase.to_numpy()
    circ_mean_deg = np.degrees(
        np.arctan2(np.nanmean(np.sin(ph_arr), axis=0), np.nanmean(np.cos(ph_arr), axis=0))
    )
    ax2_r.plot(t_f, circ_mean_deg, color="#9467bd", linewidth=1.6, linestyle=":", label="Ch2 Lock-In Phase (deg)")
    ax2_r.set_ylabel("Ch2 Circular Mean Phase (deg)", color="#9467bd")
    ax2_r.tick_params(axis="y", labelcolor="#9467bd")
    ax2_r.set_ylim(-180.0, 180.0)

    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_l + lines_r, labels_l + labels_r, loc="lower right", fontsize=8.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(output_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, Path]:
    """Execute the step-by-step seam-safe CWT and Spatial Lock-In analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inspect hardware timing metadata before loading pixel arrays
    meta_info = cs.inspect_file_metadata(IMAGE_PATH)
    print(
        f"[Step 1] Inspected {IMAGE_PATH.name}: shape={meta_info.raw_shape}, "
        f"dt={meta_info.dt_s:.2f} s, duration={meta_info.duration_s:.1f} s"
    )

    # Step 2: Load the 3-channel movie and matching dynamic cell label masks
    image, meta_dict = cs.load_image(IMAGE_PATH, return_metadata=True)
    masks = cs.load_masks(MASKS_PATH)
    n_cells = int(torch.unique(masks[masks > 0]).numel())
    print(
        f"[Step 2] Loaded image {tuple(image.shape)} and tracked masks {tuple(masks.shape)} "
        f"({n_cells} cells)"
    )

    # Step 3: Run seam-safe split_at CWT with Carrier-Weighted Spatial Lock-In
    use_gpu = bool(torch.cuda.is_available())
    df_cwt = cs.cwt.process_cwt_image_cellstreams(
        image,
        masks=masks,
        carrier_channel=CARRIER_CHANNEL,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        split_at=SPLIT_FRAME,
        channel_outputs={
            0: ["amp", "freq", "z_score"],
            1: ["amp", "lock_in"],
            2: ["amp", "lock_in", "lock_in_phase"],
        },
        normalize_histogram=False,
        mean_center=True,
        freq_unit="mhz",
        use_gpu=use_gpu,
        metadata=meta_dict,
    )
    assert isinstance(df_cwt, pd.DataFrame)

    # Step 4: Save tidy single-cell trajectories and summarize pre vs. post gain
    table_path = cs.save_dataframe_safely(df_cwt, output_dir / "tutorial_04_cwt_trajectories.parquet")
    print(f"[Step 3] CWT completed on {'GPU' if use_gpu else 'CPU'}: {len(df_cwt)} rows -> {table_path}")

    cells_df = df_cwt[df_cwt["cell_id"] > 0]
    for ch in (1, 2):
        for feat in ("amp", "lock_in"):
            sub = cells_df[(cells_df["channel"] == ch) & (cells_df["feature"] == feat)]
            pre_m = float(sub[sub["frame"] < SPLIT_FRAME]["mean"].mean())
            post_m = float(sub[sub["frame"] >= SPLIT_FRAME]["mean"].mean())
            ratio = post_m / max(abs(pre_m), 1e-6)
            print(
                f"  Ch{ch} {feat:7s}: pre={pre_m:7.2f} AU -> post={post_m:7.2f} AU "
                f"(post/pre = {ratio:5.2f}x)"
            )

    # Step 5: Generate single-cell kymograph and population trajectory summary plot
    dt_s = float(meta_info.dt_s or 3.0)
    fig_path = plot_stimulus_lock_in_summary(
        df_cwt,
        dt_s=dt_s,
        split_frame=SPLIT_FRAME,
        output_path=output_dir / "tutorial_04_cwt_lock_in_summary.png",
    )
    print(f"[Step 4] Saved summary figure -> {fig_path}")
    return df_cwt, fig_path


def launch_gui() -> None:
    """Launch napari with the 3-channel movie, cell masks, and napari-cellstream widget."""
    import napari

    cs.patch_napari_for_torch()
    image, meta_dict = cs.load_image(IMAGE_PATH, return_metadata=True)
    masks = cs.load_masks(MASKS_PATH)

    viewer = napari.Viewer(title="CellStream Base Case 04: Dynamic Stimulus CWT + Lock-In")
    viewer.add_image(
        image.numpy(),
        name="timeseries_for_cwt",
        channel_axis=1,
        metadata={"acquisition": meta_dict},
    )
    viewer.add_labels(masks.numpy().astype(np.int32), name="timeseries_masks_for_cwt")

    try:
        from napari_cellstream._plugin import make_spectral_widget

        widget = make_spectral_widget(viewer)
        viewer.window.add_dock_widget(widget, name="cellstream spectral analyzer", area="right")
    except ImportError:
        print("napari-cellstream is not installed; opened raw movie and masks in napari.")

    napari.run()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags for headless execution or GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 04: Dynamic Stimulus split_at CWT and Spatial Lock-In."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the dataset and masks in napari with the napari-cellstream dock widget.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for output tables and plots.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case 04."""
    args = parse_args(argv)
    if args.gui:
        launch_gui()
        return
    matplotlib.use("Agg")
    run_tutorial(output_dir=args.output)


if __name__ == "__main__":
    main()
