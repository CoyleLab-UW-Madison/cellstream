"""
Base Case Tutorial 03: Dual-Phase 2x2 Unmixing (Front Seat vs Back Seat).

This script mirrors `pipeline.toml` step-by-step on both datasets in `./data/` and
also demonstrates live 3-channel Ch2 MinE unmixing (`dual_phase_unmix_live_3ch`):
  - `front_seat_pka_2ch.ome.tif` (`241 x 2 x 240 x 240`, `dt = 2.00 s`,
    Ch0 = `MinD_555`, Ch1 = `PKA_GFP_475`, camera delays `[0.0, 0.0659]` s)
  - `back_seat_pka_3ch.ome.tif` (`193 x 3 x 240 x 240`, `dt = 2.50 s`,
    Ch0 = `MinD_555`, Ch1 = `PKA_GFP_475`, Ch2 = `MinE_DAPI`,
    camera delays `[0.0, 0.0659, 0.1569]` s)

Pipeline steps:
  1. Load each OME-TIFF movie and its attached mask (`cs.load_image`, `cs.load_masks`).
  2. Remove embedded sequential camera acquisition delays in Fourier space
     (`cs.spectral.shift_channel_lag_fourier`).
  3. Extract Phase Vocoder + Carrier-Weighted Spatial Lock-In Cartesian `(X, Y)`
     phasors across `15-65 mHz` (`cs.fft.process_image_cellstreams(..., vocoder=True, lock_in=True)`).
  4. Apply closed-form 2x2 oblique phase-division unmixing (`cs.unmix_dual_phase`)
     using the canonical fixed seat basis (`theta_1 = 0 deg`, `theta_2 = -34 deg`)
     to separate Front Seat and Back Seat payloads sharing the single GFP channel.
  5. Demonstrate live per-cell 3-channel unmixing on `back_seat_pka_3ch` using
     Ch2 (`MinE_DAPI`) as the live second carrier basis (`dual_phase_unmix_live_3ch`).
  6. Save combined unmixed tables and a 2-panel comparison figure (raw tilted
     Lock-In `(X, Y)` rays vs orthogonalized `(seat_1, seat_2)` coordinates) to `./outputs/`.

Run headless:
    python run_tutorial_03.py

Launch the interactive `napari-cellstream` GUI with both movies and masks preloaded:
    python run_tutorial_03.py --gui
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
DATA_DIR: Path = TUTORIAL_DIR / "data"
MASKS_DIR: Path = TUTORIAL_DIR / "masks"
OUTPUT_DIR: Path = TUTORIAL_DIR / "outputs"

FRONT_MOVIE: Path = DATA_DIR / "front_seat_pka_2ch.ome.tif"
FRONT_MASKS: Path = MASKS_DIR / "front_seat_pka_2ch_masks.tif"
BACK_MOVIE: Path = DATA_DIR / "back_seat_pka_3ch.ome.tif"
BACK_MASKS: Path = MASKS_DIR / "back_seat_pka_3ch_masks.tif"

CARRIER_CHANNEL: int = 0
READOUT_CHANNEL: int = 1
LIVE_SEAT2_CHANNEL: int = 2
MIN_FREQ_MHZ: float = 15.0
MAX_FREQ_MHZ: float = 65.0
SEAT_1_ANGLE_DEG: float = 0.0
SEAT_2_ANGLE_DEG: float = -34.0
MIN_SEP_DEG: float = 10.0
OSC_Z_THRESH: float = 10.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for headless execution or GUI launch."""
    parser = argparse.ArgumentParser(
        description="Base Case 03: Dual-Phase 2x2 Unmixing (Fixed -34 deg and Live 3ch Ch2)."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch napari with SpectralWidget and preload both Front Seat and Back Seat datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where diagnostic figures and unmixed tables are written.",
    )
    return parser.parse_args(argv)


def launch_gui(
    front_movie: Path = FRONT_MOVIE,
    front_masks: Path = FRONT_MASKS,
    back_movie: Path = BACK_MOVIE,
    back_masks: Path = BACK_MASKS,
) -> None:
    """Open napari with SpectralWidget docked and preload both movies with attached masks."""
    import napari
    from napari_cellstream import SpectralWidget

    cs.patch_napari_for_torch()
    viewer = napari.Viewer(title="CellStream Tutorial 03: Dual-Phase 2x2 Unmixing")
    widget = SpectralWidget(viewer)
    viewer.window.add_dock_widget(widget, area="right", name="CellStream Spectral Analyzer")

    for movie_path, mask_path in ((front_movie, front_masks), (back_movie, back_masks)):
        if not movie_path.exists():
            continue
        widget.load_image(str(movie_path.resolve()))
        if mask_path.exists():
            masks_np = cs.load_masks(mask_path).detach().cpu().numpy().astype(np.int32)
            n_cells = int(np.sum(np.unique(masks_np) > 0))
            widget.handle_image_tool_result(
                {
                    "action": "attach_workspace_masks",
                    "masks": masks_np,
                    "mask_path": str(mask_path.resolve()),
                    "layer_name": mask_path.stem,
                    "n_cells": n_cells,
                    "add_to_viewer": True,
                },
                "Attached Masks",
            )
    napari.run()


def process_single_dataset(
    movie_path: Path,
    masks_path: Path,
    condition_label: str,
) -> pd.DataFrame:
    """Run lag alignment, Phase Vocoder + Lock-In FFT, and fixed-basis 2x2 unmixing on one movie."""
    # Step A: Load OME-TIFF movie + embedded metadata (including camera delays) and cell masks.
    image, meta = cs.load_image(movie_path, return_metadata=True)
    masks = cs.load_masks(masks_path)
    masks_np = (
        masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    ).astype(np.int32)
    active_ids = np.unique(masks_np)
    active_ids = active_ids[active_ids > 0]
    dt_s = float(meta.get("dt_s") or 1.0)
    ch_names = list(meta.get("channel_names") or [])
    delays_s = list(meta.get("channel_delays_s") or [])
    print(
        f"  [{condition_label}] Loaded {movie_path.name}: shape={tuple(image.shape)}, "
        f"dt={dt_s:.3f} s, channels={ch_names}, OME delays_s={delays_s}, cells={len(active_ids)}"
    )

    # Step B: Compensate embedded sequential filter-turret / camera delays in Fourier space.
    # Removing 65.9 ms (GFP) and 156.9 ms (DAPI) prevents artificial phase shifts at ~20-40 mHz.
    aligned = cs.spectral.shift_channel_lag_fourier(
        image,
        align_to_channel=CARRIER_CHANNEL,
        metadata=meta,
    )

    # Step C: Compute Phase Vocoder + Carrier-Weighted Spatial Lock-In Cartesian (X, Y) phasors.
    raw_df = cs.fft.process_image_cellstreams(
        aligned,
        masks=masks,
        carrier_index=CARRIER_CHANNEL,
        channel_names="auto",
        min_freq_mhz=MIN_FREQ_MHZ,
        max_freq_mhz=MAX_FREQ_MHZ,
        vocoder=True,
        lock_in=True,
        image_filename=movie_path.name,
        masks_filename=masks_path.name,
    )
    cell_df = (
        raw_df[raw_df["cell_id"].isin(active_ids)]
        .copy()
        .sort_values("cell_id")
        .reset_index(drop=True)
    )
    cell_df = cs.compute_mask_geometry(cell_df, masks_np)

    # Step D: Closed-form 2x2 oblique phase-division unmixing (theta_1 = 0 deg, theta_2 = -34 deg).
    lx_col = cs.resolve_column_alias(cell_df, "lock_in_x", channel=READOUT_CHANNEL, raise_on_missing=True)
    ly_col = cs.resolve_column_alias(cell_df, "lock_in_y", channel=READOUT_CHANNEL, raise_on_missing=True)
    lvl_col = cs.resolve_column_alias(cell_df, "mean_adu", channel=READOUT_CHANNEL, raise_on_missing=True)
    lx = cell_df[lx_col].to_numpy(dtype=np.float32)
    ly = cell_df[ly_col].to_numpy(dtype=np.float32)
    lvl = np.maximum(np.abs(cell_df[lvl_col].to_numpy(dtype=np.float32)), 1e-6)

    unmixed = cs.unmix_dual_phase(
        lx,
        ly,
        theta_1_deg=SEAT_1_ANGLE_DEG,
        theta_2_deg=SEAT_2_ANGLE_DEG,
        min_sep_deg=MIN_SEP_DEG,
    )

    cell_df.insert(0, "condition", condition_label)
    cell_df["lock_in_x_dff_pct"] = (100.0 * lx / lvl).astype(np.float32)
    cell_df["lock_in_y_dff_pct"] = (100.0 * ly / lvl).astype(np.float32)
    cell_df["seat_1_amp"] = np.asarray(unmixed["seat_1"], dtype=np.float32)
    cell_df["seat_2_amp"] = np.asarray(unmixed["seat_2"], dtype=np.float32)
    cell_df["seat_1_dff_pct"] = (100.0 * cell_df["seat_1_amp"].to_numpy(dtype=np.float32) / lvl).astype(np.float32)
    cell_df["seat_2_dff_pct"] = (100.0 * cell_df["seat_2_amp"].to_numpy(dtype=np.float32) / lvl).astype(np.float32)
    cell_df["seat_1_angle_deg"] = np.full(len(cell_df), SEAT_1_ANGLE_DEG, dtype=np.float32)
    cell_df["seat_2_angle_deg"] = np.full(len(cell_df), SEAT_2_ANGLE_DEG, dtype=np.float32)
    cell_df["vif"] = np.broadcast_to(np.asarray(unmixed["vif"], dtype=np.float32), (len(cell_df),)).astype(np.float32)
    return cell_df


def apply_live_3ch_unmixing(back_df: pd.DataFrame) -> pd.DataFrame:
    """Demonstrate live per-cell 2x2 unmixing using Ch2 (MinE_DAPI) as the 2nd carrier basis."""
    out = back_df.copy()
    lx = out[cs.resolve_column_alias(out, "PKA_GFP_475_lock_in_x", raise_on_missing=True)].to_numpy(dtype=np.float32)
    ly = out[cs.resolve_column_alias(out, "PKA_GFP_475_lock_in_y", raise_on_missing=True)].to_numpy(dtype=np.float32)
    lvl = np.maximum(np.abs(out[cs.resolve_column_alias(out, "PKA_GFP_475_mean_adu", raise_on_missing=True)].to_numpy(dtype=np.float32)), 1e-6)
    live_theta2_deg = np.rad2deg(out[cs.resolve_column_alias(out, "MinE_DAPI_lock_in_phase_rad", raise_on_missing=True)].to_numpy(dtype=np.float32))

    # Default `dual_phase_unmix_live_3ch` preset uses live Ch2 phase directly (`seat_2_offset_deg = 0.0`).
    um_live = cs.unmix_dual_phase(
        lx,
        ly,
        theta_1_deg=SEAT_1_ANGLE_DEG,
        theta_2_deg=live_theta2_deg,
        min_sep_deg=MIN_SEP_DEG,
    )
    out["live_mine_theta_deg"] = live_theta2_deg.astype(np.float32)
    out["live_seat_1_amp"] = np.asarray(um_live["seat_1"], dtype=np.float32)
    out["live_seat_2_amp"] = np.asarray(um_live["seat_2"], dtype=np.float32)
    out["live_seat_1_dff_pct"] = (100.0 * out["live_seat_1_amp"].to_numpy(dtype=np.float32) / lvl).astype(np.float32)
    out["live_seat_2_dff_pct"] = (100.0 * out["live_seat_2_amp"].to_numpy(dtype=np.float32) / lvl).astype(np.float32)
    out["live_vif"] = np.asarray(um_live["vif"], dtype=np.float32)
    out["live_valid"] = np.asarray(um_live["valid"], dtype=bool)
    return out


def save_diagnostic_figure(
    front_df: pd.DataFrame,
    back_live_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate and save the 2-panel comparison: raw tilted (X, Y) rays vs orthogonalized (seat_1, seat_2)."""
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    z_f = cs.resolve_column_alias(front_df, "carrier_z_score", raise_on_missing=True)
    z_b = cs.resolve_column_alias(back_live_df, "carrier_z_score", raise_on_missing=True)
    f_osc = front_df[front_df[z_f] >= OSC_Z_THRESH].copy()
    f_low = front_df[front_df[z_f] < OSC_Z_THRESH].copy()
    b_osc = back_live_df[back_live_df[z_b] >= OSC_Z_THRESH].copy()
    b_low = back_live_df[back_live_df[z_b] < OSC_Z_THRESH].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)
    fig.patch.set_facecolor("white")

    col_front = "#1f78b4"
    col_back = "#d95f02"

    # Panel A: Raw Lock-In Cartesian (X, Y) plane showing tilted basis rays (0 deg vs -34 deg).
    ax_a = axes[0]
    ray_r = 14.5
    th2 = np.deg2rad(SEAT_2_ANGLE_DEG)
    ax_a.axhline(0.0, color="#aaaaaa", linewidth=0.8, zorder=1)
    ax_a.axvline(0.0, color="#aaaaaa", linewidth=0.8, zorder=1)
    ax_a.plot(
        [0.0, ray_r],
        [0.0, 0.0],
        color=col_front,
        linestyle="--",
        linewidth=1.5,
        label="Seat 1 basis (0 deg, MinD)",
        zorder=2,
    )
    ax_a.plot(
        [0.0, ray_r * np.cos(th2)],
        [0.0, ray_r * np.sin(th2)],
        color=col_back,
        linestyle="--",
        linewidth=1.5,
        label=f"Seat 2 basis ({SEAT_2_ANGLE_DEG:.0f} deg, Back Seat)",
        zorder=2,
    )

    # Low-SNR non-oscillating cells shown faintly for completeness.
    if len(f_low) > 0:
        ax_a.scatter(
            f_low["lock_in_x_dff_pct"],
            f_low["lock_in_y_dff_pct"],
            color=col_front,
            alpha=0.22,
            s=22,
            marker="o",
            zorder=3,
        )
    if len(b_low) > 0:
        ax_a.scatter(
            b_low["lock_in_x_dff_pct"],
            b_low["lock_in_y_dff_pct"],
            color=col_back,
            alpha=0.22,
            s=26,
            marker="^",
            zorder=3,
        )

    ax_a.scatter(
        f_osc["lock_in_x_dff_pct"],
        f_osc["lock_in_y_dff_pct"],
        color=col_front,
        edgecolors="#103954",
        linewidths=0.6,
        s=52,
        alpha=0.90,
        label=f"Front Seat PKA (Z >= 10, n = {len(f_osc)})",
        zorder=4,
    )
    ax_a.scatter(
        b_osc["lock_in_x_dff_pct"],
        b_osc["lock_in_y_dff_pct"],
        color=col_back,
        edgecolors="#6e2c00",
        linewidths=0.7,
        s=68,
        marker="^",
        alpha=0.95,
        label=f"Back Seat PKA (Z >= 10, n = {len(b_osc)})",
        zorder=5,
    )

    f_ph_med = float(np.rad2deg(f_osc["PKA_GFP_475_lock_in_phase_mean"].median()))
    b_ph_med = float(np.rad2deg(b_osc["PKA_GFP_475_lock_in_phase_mean"].median()))
    b_x_med = float(b_osc["lock_in_x_dff_pct"].median())
    ax_a.text(
        0.97,
        0.04,
        f"Oscillating median phase:\n"
        f"  Front Seat: {f_ph_med:.1f} deg\n"
        f"  Back Seat : {b_ph_med:.1f} deg\n"
        f"Back Seat raw X leakage: +{b_x_med:.2f}% dF/F",
        transform=ax_a.transAxes,
        va="bottom",
        ha="right",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )
    ax_a.set_xlabel("Raw Lock-In in-phase X (% dF/F)", fontsize=9.8)
    ax_a.set_ylabel("Raw Lock-In quadrature Y (% dF/F)", fontsize=9.8)
    ax_a.set_xlim(-2.0, 27.5)
    ax_a.set_ylim(-5.5, 4.5)
    ax_a.set_title("A. Raw Lock-In (X, Y) Tilted Oblique Rays", fontsize=10.8, fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.3)
    ax_a.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: Orthogonalized (seat_1, seat_2) unmixed space separating Front Seat and Back Seat.
    ax_b = axes[1]
    ax_b.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
    ax_b.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0, zorder=1)

    if len(f_low) > 0:
        ax_b.scatter(
            f_low["seat_1_dff_pct"],
            f_low["seat_2_dff_pct"],
            color=col_front,
            alpha=0.22,
            s=22,
            marker="o",
            zorder=2,
        )
    if len(b_low) > 0:
        ax_b.scatter(
            b_low["seat_1_dff_pct"],
            b_low["seat_2_dff_pct"],
            color=col_back,
            alpha=0.22,
            s=26,
            marker="^",
            zorder=2,
        )

    ax_b.scatter(
        f_osc["seat_1_dff_pct"],
        f_osc["seat_2_dff_pct"],
        color=col_front,
        edgecolors="#103954",
        linewidths=0.6,
        s=52,
        alpha=0.90,
        label=f"Front Seat (fixed -34 deg, n = {len(f_osc)})",
        zorder=4,
    )
    ax_b.scatter(
        b_osc["seat_1_dff_pct"],
        b_osc["seat_2_dff_pct"],
        color=col_back,
        edgecolors="#6e2c00",
        linewidths=0.7,
        s=68,
        marker="^",
        alpha=0.95,
        label=f"Back Seat (fixed -34 deg, n = {len(b_osc)})",
        zorder=5,
    )

    f_s1_med = float(f_osc["seat_1_dff_pct"].median())
    f_s2_med = float(f_osc["seat_2_dff_pct"].median())
    b_s1_med = float(b_osc["seat_1_dff_pct"].median())
    b_s2_med = float(b_osc["seat_2_dff_pct"].median())
    b_s1_adu = float(b_osc["seat_1_amp"].median())
    b_s2_adu = float(b_osc["seat_2_amp"].median())
    f_s1_adu = float(f_osc["seat_1_amp"].median())
    live_mine_med = float(b_osc["live_mine_theta_deg"].median())
    n_live_valid = int(back_live_df["live_valid"].sum())

    ax_b.text(
        0.97,
        0.96,
        f"Fixed 2x2 unmixed medians (Z >= 10, VIF = {float(f_osc['vif'].iloc[0]):.2f}):\n"
        f"  Front Seat: S1 = {f_s1_med:.2f}% ({f_s1_adu:.0f} ADU), S2 = {f_s2_med:.2f}%\n"
        f"  Back Seat : S1 = {b_s1_med:+.2f}% ({b_s1_adu:+.1f} ADU), S2 = {b_s2_med:.2f}% ({b_s2_adu:.1f} ADU)\n"
        f"Live 3ch Ch2 MinE_DAPI: {n_live_valid}/{len(back_live_df)} cells valid,\n"
        f"  oscillating MinE phase = {live_mine_med:.1f} deg",
        transform=ax_b.transAxes,
        va="top",
        ha="right",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )
    ax_b.set_xlabel("Unmixed Seat 1 (Front Seat, 0 deg) amplitude (% dF/F)", fontsize=9.8)
    ax_b.set_ylabel("Unmixed Seat 2 (Back Seat, -34 deg) amplitude (% dF/F)", fontsize=9.8)
    ax_b.set_xlim(-3.0, 26.5)
    ax_b.set_ylim(-2.0, 7.2)
    ax_b.set_title("B. Orthogonalized 2x2 Unmixed (Seat 1, Seat 2)", fontsize=10.8, fontweight="bold")
    ax_b.grid(True, linestyle="--", alpha=0.3)
    ax_b.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.suptitle(
        "Base Case 03: Dual-Phase 2x2 Unmixing Separates Front Seat and Back Seat PKA Reporters",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_tutorial(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Execute the complete Tutorial 03 workflow across both datasets and live 3-channel mode."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 1] Processing Front Seat (2-channel) and Back Seat (3-channel) OME-TIFF datasets...")
    front_df = process_single_dataset(FRONT_MOVIE, FRONT_MASKS, condition_label="front_seat_pka_2ch")
    back_df = process_single_dataset(BACK_MOVIE, BACK_MASKS, condition_label="back_seat_pka_3ch")

    # Step 2: Demonstrate live 3-channel Ch2 MinE unmixing on back_seat_pka_3ch.
    print("[Step 2] Running live 3-channel Ch2 (MinE_DAPI) dual-phase unmixing on back_seat_pka_3ch...")
    back_live_df = apply_live_3ch_unmixing(back_df)
    n_live_valid = int(back_live_df["live_valid"].sum())
    z_b = cs.resolve_column_alias(back_live_df, "carrier_z_score", raise_on_missing=True)
    z_f = cs.resolve_column_alias(front_df, "carrier_z_score", raise_on_missing=True)
    b_osc = back_live_df[back_live_df[z_b] >= OSC_Z_THRESH]
    f_osc = front_df[front_df[z_f] >= OSC_Z_THRESH]
    print(
        f"  Live 3ch Ch2 guard (min_sep={MIN_SEP_DEG:.0f} deg): {n_live_valid}/{len(back_live_df)} cells valid "
        f"(all {int(b_osc['live_valid'].sum())}/{len(b_osc)} oscillating cells pass)"
    )
    print(
        f"  Oscillating Back Seat Ch2 MinE_DAPI phase = {float(b_osc['live_mine_theta_deg'].median()):.1f} deg "
        f"(median live VIF = {float(b_osc['live_vif'].median()):.2f}, "
        f"median live Seat 2 = {float(b_osc['live_seat_2_amp'].median()):.1f} ADU)"
    )

    # Step 3: Save combined fixed-basis table and live 3-channel table.
    common_cols = [c for c in front_df.columns if c in back_df.columns]
    combined_df = pd.concat([front_df[common_cols], back_df[common_cols]], ignore_index=True)
    combined_path = cs.save_dataframe_safely(combined_df, output_dir / "tutorial_03_dual_phase_cells.parquet")
    live_path = cs.save_dataframe_safely(back_live_df, output_dir / "tutorial_03_back_seat_live_3ch.parquet")
    print(f"[Step 3] Saved tables -> {combined_path.name}, {live_path.name}")

    # Step 4: Render 2-panel comparison figure.
    fig_path = save_diagnostic_figure(
        front_df=front_df,
        back_live_df=back_live_df,
        output_path=output_dir / "tutorial_03_dual_phase_diagnostic.png",
    )
    ph_f = cs.resolve_column_alias(f_osc, "PKA_GFP_475_lock_in_phase_rad", raise_on_missing=True)
    ph_b = cs.resolve_column_alias(b_osc, "PKA_GFP_475_lock_in_phase_rad", raise_on_missing=True)
    print(
        f"[Step 4] Saved diagnostic plot -> {fig_path.name}\n"
        f"         Front Seat (Z >= 10, n={len(f_osc)}): median phase={float(np.rad2deg(f_osc[ph_f].median())):.1f} deg, "
        f"seat_1={float(f_osc['seat_1_amp'].median()):.1f} ADU ({float(f_osc['seat_1_dff_pct'].median()):.2f}%), "
        f"seat_2={float(f_osc['seat_2_amp'].median()):.1f} ADU ({float(f_osc['seat_2_dff_pct'].median()):.2f}%)\n"
        f"         Back Seat  (Z >= 10, n={len(b_osc)}): median phase={float(np.rad2deg(b_osc[ph_b].median())):.1f} deg, "
        f"seat_1={float(b_osc['seat_1_amp'].median()):.1f} ADU ({float(b_osc['seat_1_dff_pct'].median()):.2f}%), "
        f"seat_2={float(b_osc['seat_2_amp'].median()):.1f} ADU ({float(b_osc['seat_2_dff_pct'].median()):.2f}%)"
    )

    return {
        "front_df": front_df,
        "back_df": back_df,
        "back_live_df": back_live_df,
        "combined_df": combined_df,
        "combined_path": combined_path,
        "live_path": live_path,
        "figure_path": fig_path,
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point for Base Case Tutorial 03."""
    args = parse_args(argv)
    if args.gui:
        launch_gui()
        return
    run_tutorial(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
