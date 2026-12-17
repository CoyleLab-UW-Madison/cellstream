#!/usr/bin/env python3
"""Base Case 05: Long-Movie Lazy Streaming, STFT Frequency Drift, and FM Tracking.

Demonstrates bounded-memory analysis of a 22-hour live-cell recording
(`u2os_nls_minde_22h.ome.tif`, `9,901 x 240 x 240`, `dt = 8.0 s`, `0.46 um/px`)
of U2OS cells expressing `nls-MinDE`:
  1. Inspect hardware metadata and compute a bounded-memory plan before reading pixels.
  2. Open a zero-RAM `MovieStream` and `LazyMovieStream` to inspect pixel traces on disk.
  3. Compute rolling-window high-pass STFT frequency and Z-score maps across all 22 hours.
  4. Segment oscillating cells per temporal window (`segment_fm_barcodes_timeseries`) and
     link multi-hour cellular trajectories in `(y, x, f*)` space (`track_fm_barcodes`).

Usage:
    python run_tutorial_05.py
    python run_tutorial_05.py --gui
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

import cellstream as cs

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
MOVIE_PATH: Path = TUTORIAL_DIR / "u2os_nls_minde_22h.ome.tif"
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"

DOWNSAMPLE_BY: float = 0.5
MIN_FREQ_MHZ: float = 10.0
MAX_FREQ_MHZ: float = 62.0
STFT_N_FFT: int = 256
STFT_HOP_LENGTH: int = 16
DETREND_WINDOW: int = 15
WINDOW_S: float = 1440.0
STEP_S: float = 720.0
MIN_TRACK_WINDOWS: int = 5


def _extract_track_trajectories(
    tracked_masks: np.ndarray,
    freq_maps: np.ndarray,
    window_times_s: np.ndarray,
    track_ids: list[int],
    pixel_um: float,
) -> dict[int, dict[str, np.ndarray]]:
    """Collect per-window time, median frequency, and `(y, x)` centroid per track."""
    trajs: dict[int, dict[str, np.ndarray]] = {}
    n_win = int(tracked_masks.shape[0])
    for tid in track_ids:
        t_list: list[float] = []
        f_list: list[float] = []
        y_list: list[float] = []
        x_list: list[float] = []
        for wi in range(n_win):
            mask_w = tracked_masks[wi] == tid
            if not np.any(mask_w):
                continue
            ys, xs = np.nonzero(mask_w)
            f_vals = freq_maps[wi][mask_w]
            f_valid = f_vals[np.isfinite(f_vals) & (f_vals > 0.0)]
            if f_valid.size == 0:
                continue
            t_list.append(float(window_times_s[wi]) / 3600.0)
            f_list.append(float(np.median(f_valid)))
            y_list.append(float(np.mean(ys)) * pixel_um)
            x_list.append(float(np.mean(xs)) * pixel_um)
        if t_list:
            trajs[tid] = {
                "time_h": np.asarray(t_list, dtype=np.float64),
                "freq_mhz": np.asarray(f_list, dtype=np.float64),
                "y_um": np.asarray(y_list, dtype=np.float64),
                "x_um": np.asarray(x_list, dtype=np.float64),
            }
    return trajs


def plot_long_movie_summary(
    stft_freq: np.ndarray,
    stft_z: np.ndarray,
    stft_time_h: np.ndarray,
    tracked_masks: np.ndarray,
    w_info: dict[str, object],
    tracks_df: pd.DataFrame,
    pixel_um: float,
    output_path: Path,
) -> Path:
    """Render 22-hour STFT FM frequency drift and tracked FM lineage trajectories."""
    import matplotlib.pyplot as plt

    # Panel A data: active-pixel STFT frequency distribution over 22 hours (z_score >= 4.5 excludes background)
    n_t = int(stft_freq.shape[0])
    med_f = np.full(n_t, np.nan, dtype=np.float64)
    q25_f = np.full(n_t, np.nan, dtype=np.float64)
    q75_f = np.full(n_t, np.nan, dtype=np.float64)
    active_frac = np.zeros(n_t, dtype=np.float64)
    for ti in range(n_t):
        active = (stft_z[ti] >= 4.5) & np.isfinite(stft_freq[ti])
        active_frac[ti] = 100.0 * float(np.mean(active))
        if int(np.sum(active)) >= 10:
            vals = stft_freq[ti][active]
            q25_f[ti], med_f[ti], q75_f[ti] = np.percentile(vals, [25.0, 50.0, 75.0])

    # Panel B & C data: top longest-lived FM lineages across the 22-hour movie
    freq_maps_raw = w_info["freq_maps"]
    freq_maps = (
        freq_maps_raw.detach().cpu().numpy()
        if isinstance(freq_maps_raw, torch.Tensor)
        else np.asarray(freq_maps_raw)
    )
    z_maps_raw = w_info["z_maps"]
    z_maps = (
        z_maps_raw.detach().cpu().numpy()
        if isinstance(z_maps_raw, torch.Tensor)
        else np.asarray(z_maps_raw)
    )
    window_times_s = np.asarray(w_info["window_times_s"], dtype=np.float64)

    top_df = tracks_df.sort_values("n_windows", ascending=False).head(8)
    top_ids = [int(tid) for tid in top_df["track_id"].tolist()]
    trajs = _extract_track_trajectories(tracked_masks, freq_maps, window_times_s, top_ids, pixel_um)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

    # Panel A: 22-hour STFT frequency drift and active oscillating area
    ax0 = axes[0]
    ax0.plot(stft_time_h, med_f, color="#1f77b4", linewidth=2.0, label="Active-pixel median f* (mHz)")
    ax0.fill_between(stft_time_h, q25_f, q75_f, color="#1f77b4", alpha=0.22, label="IQR (25th-75th pct)")
    ax0.set_xlim(0.0, float(stft_time_h[-1]))
    ax0.set_ylim(MIN_FREQ_MHZ, MAX_FREQ_MHZ)
    ax0.set_xlabel("Elapsed Time (h)")
    ax0.set_ylabel("STFT Frequency (mHz)", color="#1f77b4")
    ax0.tick_params(axis="y", labelcolor="#1f77b4")
    ax0.set_title("A. 22-Hour STFT Frequency Drift (All Active Pixels)")
    ax0.grid(alpha=0.25)

    ax0_r = ax0.twinx()
    ax0_r.plot(stft_time_h, active_frac, color="#ff7f0e", linewidth=1.4, linestyle="--", label="Active area (%)")
    ax0_r.set_ylabel("Oscillating Area (% of FOV)", color="#ff7f0e")
    ax0_r.tick_params(axis="y", labelcolor="#ff7f0e")
    l0, lb0 = ax0.get_legend_handles_labels()
    l1, lb1 = ax0_r.get_legend_handles_labels()
    ax0.legend(l0 + l1, lb0 + lb1, loc="upper left", fontsize=8.0)

    # Panel B: Tracked FM lineage frequency trajectories over 22 hours
    ax1 = axes[1]
    cmap = plt.get_cmap("tab10")
    for idx, tid in enumerate(top_ids):
        if tid not in trajs:
            continue
        tr = trajs[tid]
        color = cmap(idx % 10)
        ax1.plot(
            tr["time_h"],
            tr["freq_mhz"],
            marker="o",
            markersize=3.2,
            linewidth=1.8,
            color=color,
            label=f"Track {tid} ({len(tr['time_h'])}w)",
        )
    ax1.set_xlim(0.0, float(window_times_s[-1]) / 3600.0)
    ax1.set_ylim(MIN_FREQ_MHZ, MAX_FREQ_MHZ)
    ax1.set_xlabel("Elapsed Time (h)")
    ax1.set_ylabel("Track Median Frequency (mHz)")
    ax1.set_title(f"B. Top {len(trajs)} Tracked FM Lineages (n={len(tracks_df)} total)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", ncol=2, fontsize=7.8)

    # Panel C: Spatial field-wide FM frequency map masked to segmented oscillating cells
    ax2 = axes[2]
    best_win = np.nanargmax(z_maps, axis=0)
    yy_idx, xx_idx = np.indices(best_win.shape)
    peak_freq_map = freq_maps[best_win, yy_idx, xx_idx]
    cell_footprint = np.any(tracked_masks > 0, axis=0)
    masked_freq = np.where(cell_footprint, peak_freq_map, np.nan)

    h_px, w_px = masked_freq.shape
    extent_um = [0.0, float(w_px) * pixel_um, float(h_px) * pixel_um, 0.0]
    ax2.set_facecolor("#121212")
    im = ax2.imshow(
        masked_freq,
        cmap="turbo",
        vmin=MIN_FREQ_MHZ,
        vmax=MAX_FREQ_MHZ,
        extent=extent_um,
        interpolation="nearest",
    )
    for idx, tid in enumerate(top_ids):
        if tid not in trajs:
            continue
        tr = trajs[tid]
        color = cmap(idx % 10)
        ax2.plot(tr["x_um"], tr["y_um"], color="white", linewidth=2.4, alpha=0.85)
        ax2.plot(tr["x_um"], tr["y_um"], color=color, linewidth=1.3)
        ax2.scatter(tr["x_um"][0], tr["y_um"][0], color=color, edgecolor="white", s=34, zorder=5)
    ax2.set_xlabel("X (um)")
    ax2.set_ylabel("Y (um)")
    ax2.set_title("C. Peak FM Frequency Map and Tracked Centroid Paths")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Peak FM Frequency (mHz)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(output_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, Path]:
    """Execute zero-RAM inspection, 22-hour STFT, and dynamic FM lineage tracking."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inspect hardware metadata and compute a bounded-memory plan first
    meta = cs.inspect_file_metadata(MOVIE_PATH)
    plan = cs.plan_memory_strategy(meta, downsample_by=DOWNSAMPLE_BY)
    print(
        f"[Step 1] Inspected {MOVIE_PATH.name}: shape={meta.raw_shape}, "
        f"dt={meta.dt_s:.1f} s, duration={meta.duration_s / 3600.0:.2f} h, "
        f"plan={plan.recommended_mode}"
    )

    # Step 2: Open a zero-RAM lazy stream and probe a single pixel trace directly from disk
    stream = cs.open_stream(MOVIE_PATH)
    try:
        lazy = cs.LazyMovieStream(stream)
        sample_trace = lazy.read_pixel_trace(row=92, col=99)
        print(
            f"[Step 2] Lazy stream opened: shape={lazy.shape}, "
            f"sampled pixel (92, 99) trace len={len(sample_trace)} "
            f"(min={float(sample_trace.min()):.0f}, max={float(sample_trace.max()):.0f})"
        )

        # Step 3: Materialize the 0.5x downsampled movie for fast full-duration STFT & tracking
        movie_ds = stream.to_tensor(downsample_by=DOWNSAMPLE_BY)
    finally:
        stream.close()

    meta_ds = meta.transformed(downsample_by=DOWNSAMPLE_BY)
    dt_s = float(meta_ds.dt_s or 8.0)
    pixel_um = float((meta_ds.voxel_um or {}).get("y") or 0.92)
    use_gpu = bool(torch.cuda.is_available())
    print(
        f"[Step 3] Downsampled tensor {tuple(movie_ds.shape)} "
        f"(pixel={pixel_um:.2f} um/px, backend={'CUDA GPU' if use_gpu else 'CPU'})"
    )

    # Step 4: Compute sliding-window STFT frequency & Z-score maps across all 22 hours
    stft_features = cs.stft.generate_stft_image_cellstreams(
        movie_ds,
        n_fft=STFT_N_FFT,
        hop_length=STFT_HOP_LENGTH,
        detrend_window=DETREND_WINDOW,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        carrier_channel=0,
        channel_outputs={0: ["amp", "freq", "z_score"]},
        normalize_histogram=False,
        mean_center=True,
        freq_unit="mhz",
        use_gpu=use_gpu,
        metadata=meta_ds,
    )
    stft_freq = stft_features[0]["freq"][:, 0].detach().cpu().numpy()
    stft_z = stft_features[0]["z_score"][:, 0].detach().cpu().numpy()
    eff_dt_s = float((stft_features.get("_attrs") or {}).get("effective_dt_s") or (dt_s * STFT_HOP_LENGTH))
    stft_time_h = np.arange(stft_freq.shape[0], dtype=np.float64) * eff_dt_s / 3600.0
    print(f"[Step 4] STFT feature maps computed: shape={stft_freq.shape}, step={eff_dt_s:.1f} s")

    # Step 5: Segment FM domains per rolling window and link cellular lineages over 22 hours
    device_str = "cuda" if use_gpu else "cpu"
    window_masks, w_info = cs.segment_fm_barcodes_timeseries(
        movie_ds,
        window_s=WINDOW_S,
        step_s=STEP_S,
        carrier_channel=0,
        dt_s=dt_s,
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        pixel_um=pixel_um,
        device=device_str,
        return_maps=True,
    )
    tracked_masks, tracks_df = cs.track_fm_barcodes(
        window_masks,
        w_info,
        pixel_um=pixel_um,
        min_track_windows=MIN_TRACK_WINDOWS,
    )
    table_path = cs.save_dataframe_safely(tracks_df, output_dir / "tutorial_05_fm_tracks.parquet")
    print(
        f"[Step 5] Segmented {int(window_masks.shape[0])} windows -> "
        f"{len(tracks_df)} tracked lineages (>= {MIN_TRACK_WINDOWS} windows) -> {table_path}"
    )

    # Step 6: Save summary figure of 22-hour STFT drift and tracked lineages
    fig_path = plot_long_movie_summary(
        stft_freq=stft_freq,
        stft_z=stft_z,
        stft_time_h=stft_time_h,
        tracked_masks=tracked_masks.detach().cpu().numpy(),
        w_info=w_info,
        tracks_df=tracks_df,
        pixel_um=pixel_um,
        output_path=output_dir / "tutorial_05_stft_fm_tracking.png",
    )
    print(f"[Step 6] Saved summary figure -> {fig_path}")
    return tracks_df, fig_path


def launch_gui() -> None:
    """Open the 22-hour movie lazily in napari with the napari-cellstream dock widget."""
    import napari

    cs.patch_napari_for_torch()
    meta = cs.inspect_file_metadata(MOVIE_PATH)
    stream = cs.open_stream(MOVIE_PATH)
    lazy = cs.LazyMovieStream(stream)

    viewer = napari.Viewer(title="CellStream Base Case 05: Long-Movie STFT & FM Tracking")
    viewer.add_image(
        lazy,
        name=MOVIE_PATH.name,
        metadata={"acquisition": meta.to_dict(), "lazy_stream": lazy},
    )

    try:
        from napari_cellstream._plugin import make_spectral_widget

        widget = make_spectral_widget(viewer)
        viewer.window.add_dock_widget(widget, name="cellstream spectral analyzer", area="right")
    except ImportError:
        print("napari-cellstream is not installed; opened lazy stream in napari.")

    try:
        napari.run()
    finally:
        stream.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for headless execution or lazy GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 05: Long-Movie Lazy Streaming, STFT Drift, and FM Tracking."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the 22-hour OME-TIFF as a zero-RAM lazy stream in napari.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for output tables and plots.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case 05."""
    args = parse_args(argv)
    if args.gui:
        launch_gui()
        return
    matplotlib.use("Agg")
    run_tutorial(output_dir=args.output)


if __name__ == "__main__":
    main()
