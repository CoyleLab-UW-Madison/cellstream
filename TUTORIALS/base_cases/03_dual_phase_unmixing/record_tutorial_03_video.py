#!/usr/bin/env python3
"""
Record the 1920x1080 (30 fps, H.264 + subtle lo-fi AAC) GUI walkthrough screencast
for Base Case 03 (`03_dual_phase_unmixing`):

  Step 1 / 5: Load 3-channel `back_seat_pka_3ch.ome.tif` (`dt = 2.50 s`, OME delays
              `[0.0, 0.0659, 0.1569]` s), attach 28-cell masks, inspect a high-SNR
              oscillating cell in the Pixel Inspector, and click `Sync Band -> Transforms`.
  Step 2 / 5: Run `Preprocess -> Lag Align Channels` (`align_to_channel = 0`) and
              `Spectral -> FFT Features` (`15-65 mHz`, Phase Vocoder + Lock-In).
  Step 3 / 5: Run `Masks & Aggregate -> Extract Single-Cell Data` with closed-form
              2x2 Dual-Phase Unmixing (`readout_channel = 1`, `0 deg` vs `-34 deg`),
              opening directly in Single-Cell Explorer.
  Step 4 / 5: Inspect `seat_1_amp` vs `seat_2_amp` in Single-Cell Explorer on the left
              while selecting the top oscillating back-seat cell and switching to
              `Phase-Aligned (Continuous)` mode to update live 3-channel traces on the right.
  Step 5 / 5: Export the minimal reproducible `.toml` pipeline (`Export .toml`) and
              preview the matching built-in Starter Preset (`03 - Dual-Phase 2x2 Unmix`).

Usage:
    QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl XDG_CONFIG_HOME=/tmp/xdg_cfg \
        python record_tutorial_03_video.py
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("XDG_CONFIG_HOME", "/tmp/xdg_cfg")

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
TUTORIALS_ROOT: Path = TUTORIAL_DIR.parent.parent
if str(TUTORIALS_ROOT) not in sys.path:
    sys.path.insert(0, str(TUTORIALS_ROOT))

import napari
import numpy as np
import torch
from qtpy.QtCore import QPoint, Qt
from qtpy.QtWidgets import QSplitter, QTreeWidget, QTreeWidgetItem

from _screencast_studio import (
    FPS,
    TutorialRecorder,
    await_condition,
    build_napari_studio,
)
from cellstream.workflows.templates import get_gui_starter_presets
import napari_cellstream._3d_tools_widgets as _tools3d_mod
import napari_cellstream._aggregate_widgets as _agg_mod
import napari_cellstream._cwt_widget as _cwt_mod
import napari_cellstream._fft_widget as _fft_mod
import napari_cellstream._image_tools_widgets as _img_tools_mod
import napari_cellstream._long_movie_widgets as _long_mod
import napari_cellstream._stft_widget as _stft_mod
from napari_cellstream._image_tools_widgets import lag_align_channels_widget

MOVIE_PATH: Path = TUTORIAL_DIR / "data" / "back_seat_pka_3ch.ome.tif"
MASK_PATH: Path = TUTORIAL_DIR / "masks" / "back_seat_pka_3ch_masks.tif"
OUT_MP4: Path = TUTORIAL_DIR / "tutorial_03.mp4"
KEYFRAMES_DIR: Path = TUTORIAL_DIR / "outputs" / "keyframes"

TARGET_PRESET_LABEL: str = "03 - Dual-Phase 2x2 Unmix (Fixed -34 deg)"


def _bind_headless_viewer(vm: Any) -> None:
    """Route `current_viewer()` inside all `napari_cellstream` widget modules to `vm`."""

    def _get_vm() -> Any:
        return vm

    napari.current_viewer = _get_vm
    napari.viewer.current_viewer = _get_vm
    for mod in (_agg_mod, _fft_mod, _cwt_mod, _stft_mod, _img_tools_mod, _tools3d_mod, _long_mod):
        mod.current_viewer = _get_vm


def _find_tree_item_by_prefix(tree: QTreeWidget, prefix: str) -> Optional[QTreeWidgetItem]:
    """Recursively locate the first `QTreeWidgetItem` whose column-0 text starts with `prefix`."""

    def _walk(item: QTreeWidgetItem) -> Optional[QTreeWidgetItem]:
        if item.text(0).startswith(prefix):
            return item
        for idx in range(item.childCount()):
            found = _walk(item.child(idx))
            if found is not None:
                return found
        return None

    for top_i in range(tree.topLevelItemCount()):
        found = _walk(tree.topLevelItem(top_i))
        if found is not None:
            return found
    return None


def _find_best_oscillating_cell_pixel(
    movie_tcyx: np.ndarray,
    masks_yx: np.ndarray,
    dt_s: float,
    min_freq_mhz: float = 18.0,
    max_freq_mhz: float = 65.0,
) -> Tuple[int, int, int, float, float]:
    """Select the cell with strong Ch0 carrier Z-score and PKA signal above `min_freq_mhz`."""
    arr = np.asarray(movie_tcyx, dtype=np.float32)
    msk = np.asarray(masks_yx, dtype=np.int32)
    t_len = int(arr.shape[0])
    freqs_mhz = np.fft.rfftfreq(t_len, d=float(dt_s)) * 1000.0
    band_mask = (freqs_mhz >= float(min_freq_mhz)) & (freqs_mhz <= float(max_freq_mhz))
    win = np.hanning(t_len).astype(np.float32)

    best_score = -1.0
    best_cid = 1
    best_rc = (int(arr.shape[-2] // 2), int(arr.shape[-1] // 2))
    best_freq = 30.0
    best_z = 0.0

    for cid in sorted(int(x) for x in np.unique(msk) if int(x) > 0):
        ys, xs = np.where(msk == cid)
        if len(ys) < 80:
            continue
        ch0_pix = arr[:, 0, ys, xs]
        ch0_zero = ch0_pix - ch0_pix.mean(axis=0, keepdims=True)
        spec0 = np.abs(np.fft.rfft(ch0_zero * win[:, None], axis=0))
        spec0_band = spec0[band_mask]
        if spec0_band.size == 0:
            continue

        # Score each pixel by its peak-to-median Z-like SNR in the carrier band
        pk_idx_per_px = np.argmax(spec0_band, axis=0)
        pk_val_per_px = spec0_band[pk_idx_per_px, np.arange(len(ys))]
        med_bg = np.median(spec0[2:], axis=0) + 1e-6
        snr_per_px = pk_val_per_px / med_bg

        top_px = int(np.argmax(snr_per_px))
        cell_z = float(np.percentile(snr_per_px, 85))
        cell_freq = float(freqs_mhz[band_mask][int(pk_idx_per_px[top_px])])

        # Combine Ch0 carrier SNR with Ch1 oscillatory amplitude at the same carrier bin
        ch1_px = arr[:, 1, ys[top_px], xs[top_px]]
        ch1_spec = np.abs(np.fft.rfft((ch1_px - ch1_px.mean()) * win))
        band_indices = np.where(band_mask)[0]
        car_bin = int(band_indices[int(pk_idx_per_px[top_px])])
        ch1_snr = float(ch1_spec[car_bin] / (np.median(ch1_spec[2:]) + 1e-6))

        score = cell_z * (1.0 + 0.35 * ch1_snr)
        if score > best_score:
            best_score = score
            best_cid = cid
            best_rc = (int(ys[top_px]), int(xs[top_px]))
            best_freq = cell_freq
            best_z = cell_z

    return best_cid, best_rc[0], best_rc[1], best_freq, best_z


def _normalize_toml_for_display(raw_toml: str) -> str:
    """Shorten absolute paths in the exported TOML to clean tutorial-relative paths."""
    dir_prefix = str(TUTORIAL_DIR.resolve()) + "/"
    cleaned = raw_toml.replace(dir_prefix, "./")
    cleaned = cleaned.replace(str(MOVIE_PATH.resolve()), "./data/back_seat_pka_3ch.ome.tif")
    cleaned = cleaned.replace(str(MASK_PATH.resolve()), "./masks/back_seat_pka_3ch_masks.tif")
    cleaned = cleaned.replace(
        "# Tip: To batch-run an entire experiment folder, replace `images` with your folder path.",
        "# Tip: Batch-run a folder by setting images = \"./data\" and masks = \"./masks\".",
    )
    cleaned = re.sub(
        r'output\s*=\s*"[^"]*"',
        'output = "./outputs/dual_phase_unmix"',
        cleaned,
    )
    cleaned = re.sub(r"/home/[^/\"'\s]+/", "~/", cleaned)
    return cleaned


def _find_layer_by_suffix(layers: Any, suffix: str) -> Optional[Any]:
    """Return the most recently added layer whose name ends with `suffix`."""
    for lyr in reversed(list(layers)):
        if str(getattr(lyr, "name", "")).endswith(suffix):
            return lyr
    return None


def _find_layer_by_name(layers: Any, name: str) -> Optional[Any]:
    """Return the most recently added layer with exact `name`."""
    for lyr in reversed(list(layers)):
        if str(getattr(lyr, "name", "")) == name:
            return lyr
    return None


def _select_best_back_seat_cell_id(df: Any) -> int:
    """Pick the oscillating cell with strong `seat_2_amp` and near-zero `seat_1_amp`."""
    if df is None or len(df) == 0:
        return 1
    sub = df.copy()
    if "seat_2_amp" in sub.columns:
        z_col = next((c for c in sub.columns if "z_score" in c and "MinD" in c), None)
        if z_col is None:
            z_col = next((c for c in sub.columns if "z_score" in c), None)
        if z_col is not None:
            osc = sub[sub[z_col] >= 12.0]
            if len(osc) > 0:
                sub = osc
        row = sub.sort_values("seat_2_amp", ascending=False).iloc[0]
        return int(row["cell_id"])
    return int(sub.iloc[0]["cell_id"])


def record_tutorial_03() -> Path:
    """Run the full live `napari-cellstream` walkthrough for Base Case 03 and write `tutorial_03.mp4`."""
    if not MOVIE_PATH.exists():
        raise FileNotFoundError(f"Missing tutorial dataset: {MOVIE_PATH}")
    if not MASK_PATH.exists():
        raise FileNotFoundError(f"Missing tutorial masks: {MASK_PATH}")

    use_gpu = bool(torch.cuda.is_available())
    app, main_win, vm, canvas, sw = build_napari_studio(
        "CellStream Tutorial 03 — Dual-Phase 2x2 Unmixing",
        use_gpu=use_gpu,
    )
    _bind_headless_viewer(vm)
    app.processEvents()

    tmp_video = Path(tempfile.gettempdir()) / "tutorial_03_video_only.mp4"
    recorder = TutorialRecorder(app, main_win, tmp_video, total_steps=5)
    KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STEP 1 / 5: Open 3-channel OME-TIFF, attach masks, inspect cell, Sync Band
    # ------------------------------------------------------------------
    recorder.say(
        step_pill="STEP 1 / 5",
        section_label="Load 3-Channel OME-TIFF & Attach Masks",
        rich_text=(
            "Open {cyan:back_seat_pka_3ch.ome.tif} (**193 x 3 x 240 x 240**, dt = **2.50 s**) "
            "carrying **MinD_555**, **PKA_GFP_475**, **MinE_DAPI**, and embedded camera delays."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.open_movie_button,
    )
    sw.load_mode_combo.setCurrentText("In-Memory")
    recorder.move_to_widget(sw.open_movie_button, duration_s=0.55)
    recorder.click_pulse()
    sw.open_smart_movie(str(MOVIE_PATH), mode="In-Memory")
    app.processEvents()

    raw_layer = vm.layers[-1]
    raw_np = np.asarray(raw_layer.data, dtype=np.float32)
    acq_meta = (getattr(raw_layer, "metadata", None) or {}).get("acquisition") or {}
    dt_s = float(acq_meta.get("dt_s") or 2.501)

    # Tune contrast on Channel 0 (MinD_555) for crisp cell visibility and preview live waves
    ch0_p1, ch0_p99 = float(np.percentile(raw_np[:, 0], 2.0)), float(np.percentile(raw_np[:, 0], 99.6))
    raw_layer.contrast_limits = (ch0_p1, max(ch0_p1 + 1.0, ch0_p99))
    vm.dims.set_current_step(1, 0)
    canvas.set_camera(1.0, raw_np.shape[-2] * 0.5, raw_np.shape[-1] * 0.5)
    for t_frame in range(12, 54):
        vm.dims.set_current_step(0, t_frame)
        canvas.render_scene()
        recorder.emit(2)
    vm.dims.set_current_step(0, 24)
    canvas.render_scene()
    recorder.hold(1.0)

    # Attach 28-cell masks via Masks & Aggregate -> Attach Masks
    sw.select_tool("Masks & Aggregate", "Attach Masks")
    sw.attach_masks_gui.mask_source.value = "From File (TIFF / PNG / NPY)"
    sw.attach_masks_gui.mask_file.value = MASK_PATH
    sw.attach_masks_gui.add_to_viewer.value = True
    app.processEvents()

    recorder.say(
        step_pill="STEP 1 / 5",
        section_label="Attach Masks & Inspect Carrier",
        rich_text=(
            "Attach the 28-cell mask via {gold:Masks & Aggregate -> Attach Masks}, then "
            "**Shift+Click** a high-SNR oscillating cell to inspect all three channels live."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.attach_masks_gui.native,
    )
    recorder.move_to_widget(sw.attach_masks_gui.call_button.native, duration_s=0.55)
    recorder.click_pulse()
    sw.attach_masks_gui()
    app.processEvents()

    mask_layer = next((l for l in reversed(vm.layers) if isinstance(l, napari.layers.Labels)), None)
    if mask_layer is not None:
        mask_layer.opacity = 0.36
    masks_np = np.asarray(mask_layer.data, dtype=np.int32) if mask_layer is not None else np.zeros(raw_np.shape[-2:], dtype=np.int32)

    # Re-select movie layer before pixel inspection and downstream transforms
    vm.layers.selection.active = raw_layer
    app.processEvents()

    best_cid, best_r, best_c, best_freq, _ = _find_best_oscillating_cell_pixel(raw_np, masks_np, dt_s=dt_s)
    px_x, px_y = canvas.pixel_pos_in_parent(main_win, best_r, best_c)
    recorder.move_to(px_x, px_y, duration_s=0.65)
    canvas.crosshair_rc = (best_r, best_c)
    canvas.render_scene()
    recorder.click_pulse()
    sw.process_pixel(raw_layer, best_r, best_c)
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 1 / 5",
        section_label="Live 3-Channel Pixel Inspector",
        rich_text=(
            f"Cell **{best_cid}** oscillates cleanly at {{cyan:{best_freq:.1f} mHz}} across **MinD_555**, "
            "**PKA_GFP_475**, and **MinE_DAPI**. Click {green:Sync Band -> Transforms} next."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.plot_container,
        digest_s=2.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_01_inspector.png",
    )

    recorder.move_to_widget(sw.sync_band_button, duration_s=0.55)
    recorder.highlight_widget = sw.sync_band_button
    recorder.click_pulse()
    sw.sync_band_to_widgets()
    app.processEvents()
    recorder.hold(1.4)

    # ------------------------------------------------------------------
    # STEP 2 / 5: Lag Align Channels (Fourier) & Phase Vocoder + Lock-In
    # ------------------------------------------------------------------
    vm.layers.selection.active = raw_layer
    sw.select_tool("Preprocess", "Lag Align Channels")
    lag_align_channels_widget.channel_delays_s.value = "auto"
    lag_align_channels_widget.align_to_channel.value = 0
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 2 / 5",
        section_label="Preprocess -> Lag Align Channels",
        rich_text=(
            "Run {gold:Lag Align Channels} (**align_to_channel = 0**) to auto-compensate embedded "
            "OME exposure delays {cyan:[0.0, 0.0659, 0.1569] s} in Fourier space."
        ),
        pill_color=(251, 191, 36),
        highlight=lag_align_channels_widget.native,
        digest_s=2.0,
    )
    recorder.move_to_widget(lag_align_channels_widget.call_button.native, duration_s=0.55)
    recorder.click_pulse()
    lag_align_channels_widget()
    await_condition(app, lambda: _find_layer_by_suffix(vm.layers, "_lag_aligned") is not None, timeout_s=90.0)

    lag_layer = _find_layer_by_suffix(vm.layers, "_lag_aligned")
    assert lag_layer is not None
    lag_layer.contrast_limits = (ch0_p1, max(ch0_p1 + 1.0, ch0_p99))
    vm.layers.selection.active = lag_layer
    app.processEvents()
    recorder.hold(1.2)

    # Switch to Spectral -> FFT Features (Phase Vocoder + Lock-In over 15-65 mHz)
    sw.select_tool("Spectral", "FFT Features")
    sw.fft_gui.use_mhz_band.value = True
    sw.fft_gui.min_freq_mhz.value = 15.0
    sw.fft_gui.max_freq_mhz.value = 65.0
    sw.fft_gui.detrend_degree.value = 1
    sw.fft_gui.window.value = "hann"
    sw.fft_gui.normalize_histogram.value = False
    sw.fft_gui.carrier_channel.value = 0
    sw.fft_gui.use_vocoder.value = True
    sw.fft_gui.return_lock_in.value = True
    sw.fft_gui.use_gpu.value = use_gpu
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 2 / 5",
        section_label="Spectral -> FFT Features (Vocoder + Lock-In)",
        rich_text=(
            "Compute {cyan:Phase Vocoder + Spatial Lock-In} (**15-65 mHz**, carrier Ch0) on the "
            "lag-aligned movie to extract calibrated sub-bin frequency and Cartesian **(X, Y)** maps."
        ),
        pill_color=(251, 191, 36),
        highlight=sw.fft_gui.native,
        digest_s=2.0,
    )
    recorder.move_to_widget(sw.fft_gui.call_button.native, duration_s=0.55)
    recorder.click_pulse()
    sw.fft_gui()
    await_condition(app, lambda: _find_tree_item_by_prefix(sw.results_tree, "FFT_Vocoder_") is not None, timeout_s=120.0)
    app.processEvents()

    # Display FFT_lock_in on Ch1 (PKA_GFP_475) cleanly on the viewport
    lock_in_lyr = _find_layer_by_name(vm.layers, "FFT_lock_in")
    for lyr in vm.layers:
        if isinstance(lyr, napari.layers.Image):
            lyr.visible = (lyr is lock_in_lyr)
    if mask_layer is not None:
        mask_layer.visible = True
        mask_layer.opacity = 0.28
    if lock_in_lyr is not None:
        li_np = np.asarray(lock_in_lyr.data, dtype=np.float32)
        if li_np.ndim == 3 and li_np.shape[0] > 1:
            vm.dims.set_current_step(1, 1)
            li_hi = float(np.percentile(li_np[1], 99.5))
            lock_in_lyr.contrast_limits = (0.0, max(1.0, li_hi))
        lock_in_lyr.colormap = "magma"
        vm.layers.selection.active = lock_in_lyr
    # Restore full Nyquist max_bin so downstream Pixel Inspector plots display the full mHz axis
    nyq_bins = int(raw_np.shape[0] // 2 + 1)
    sw.fft_gui._syncing_band = True
    try:
        sw.fft_gui.max_bin.max = max(nyq_bins, int(sw.fft_gui.max_bin.max))
        sw.fft_gui.max_bin.value = nyq_bins
    finally:
        sw.fft_gui._syncing_band = False
    canvas.render_scene()
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 2 / 5",
        section_label="Phase Vocoder & Lock-In Ready",
        rich_text=(
            "{green:FFT_Vocoder_1} completed in Workspace Results History, showing the Ch1 "
            "**PKA_GFP_475** Lock-In coupling map across all 28 segmented cells."
        ),
        pill_color=(251, 191, 36),
        highlight=sw.results_panel,
        digest_s=2.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_02_fft_vocoder.png",
    )

    # ------------------------------------------------------------------
    # STEP 3 / 5: Extract Single-Cell Data with 2x2 Dual-Phase Unmixing
    # ------------------------------------------------------------------
    fft_item = _find_tree_item_by_prefix(sw.results_tree, "FFT_Vocoder_")
    if fft_item is not None:
        sw.results_tree.setCurrentItem(fft_item)
    sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
    sw.extract_cells_gui.source_mode.value = "Selected Results History"
    sw.extract_cells_gui.spatial_weight.value = "carrier"
    sw.extract_cells_gui.include_dual_phase_unmix.value = True
    sw.extract_cells_gui.readout_channel.value = 1
    sw.extract_cells_gui.seat_1_angle_deg.value = 0.0
    sw.extract_cells_gui.seat_2_source.value = "Fixed Angle"
    sw.extract_cells_gui.seat_2_angle_deg.value = -34.0
    sw.extract_cells_gui.show_summary_plot.value = False
    sw.extract_cells_gui.open_in_cell_explorer.value = True
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 3 / 5",
        section_label="Masks & Aggregate -> Dual-Phase Unmix (2x2)",
        rich_text=(
            "Enable {green:Dual-Phase Unmix (2x2)} on Ch1 (**0 deg** Front Seat vs **-34 deg** "
            "Back Seat) and extract single-cell amplitudes directly into **Single-Cell Explorer**."
        ),
        pill_color=(52, 211, 153),
        highlight=sw.extract_cells_gui.native,
        digest_s=2.2,
    )
    recorder.move_to_widget(sw.extract_cells_gui.call_button.native, duration_s=0.55)
    recorder.click_pulse()
    sw.extract_cells_gui()
    await_condition(
        app,
        lambda: sw.cell_explorer is not None and sw.cell_explorer.isVisible(),
        timeout_s=60.0,
    )
    app.processEvents()

    # ------------------------------------------------------------------
    # STEP 4 / 5: Single-Cell Explorer (`seat_1_amp` vs `seat_2_amp`) + Phase-Aligned Inspector
    # ------------------------------------------------------------------
    ce = sw.cell_explorer
    assert ce is not None
    # Collapse 1D histogram side panel so scatter plot and sidebar controls fit cleanly in 860x620
    if hasattr(ce, "show_hist_check"):
        ce.show_hist_check.setChecked(False)
    mg = main_win.mapToGlobal(QPoint(0, 0))
    ce.resize(860, 620)
    ce.move(mg.x() + 28, mg.y() + 48)
    for ce_sp in ce.findChildren(QSplitter):
        if ce_sp.orientation() == Qt.Horizontal:
            ce_sp.setSizes([540, 310])
    ce.raise_()
    app.processEvents()

    # Verify seat_1_amp vs seat_2_amp scatter axes
    if ce.x_combo.findText("seat_1_amp") >= 0:
        ce.x_combo.setCurrentText("seat_1_amp")
    if ce.y_combo.findText("seat_2_amp") >= 0:
        ce.y_combo.setCurrentText("seat_2_amp")
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 4 / 5",
        section_label="Single-Cell Explorer — Orthogonalized Seats",
        rich_text=(
            "Back-seat PKA cells rise cleanly along {cyan:seat_2_amp (-34 deg)} while Front-Seat "
            "crosstalk (**seat_1_amp**) collapses near **0** (VIF = 1.79)."
        ),
        pill_color=(56, 189, 248),
        highlight_rect=(26, 46, 890, 670),
        digest_s=2.6,
    )

    top_back_cid = _select_best_back_seat_cell_id(ce.df)
    # Ensure full frequency spectrum range before updating the Pixel Inspector
    sw.fft_gui._syncing_band = True
    try:
        sw.fft_gui.max_bin.max = max(nyq_bins, int(sw.fft_gui.max_bin.max))
        sw.fft_gui.max_bin.value = nyq_bins
    finally:
        sw.fft_gui._syncing_band = False

    # Move cursor onto the Explorer scatter area before selecting the top oscillating cell
    recorder.move_to(260.0, 195.0, duration_s=0.60)
    recorder.click_pulse()
    ce.select_cell(top_back_cid)
    app.processEvents()

    # Switch Inspector mode to Phase-Aligned (Continuous) to update live 3-channel traces on the right
    if ce.inspector_mode_combo.findText("Phase-Aligned (Continuous)") >= 0:
        ce.inspector_mode_combo.setCurrentText("Phase-Aligned (Continuous)")
    app.processEvents()
    # Restore full Nyquist frequency axis after Shapes highlight layer activation and refresh plots
    sw.fft_gui._syncing_band = True
    try:
        sw.fft_gui.max_bin.max = max(nyq_bins, int(sw.fft_gui.max_bin.max))
        sw.fft_gui.max_bin.value = nyq_bins
    finally:
        sw.fft_gui._syncing_band = False
    sw.refresh_plots()
    app.processEvents()
    recorder.hold(0.5)

    top_row = ce.df[ce.df["cell_id"].astype(int) == top_back_cid].iloc[0]
    s1_val = float(top_row.get("seat_1_amp", 0.0))
    s2_val = float(top_row.get("seat_2_amp", 0.0))

    recorder.explain_and_hold(
        step_pill="STEP 4 / 5",
        section_label="Phase-Aligned (Continuous) Cell Inspection",
        rich_text=(
            f"Selecting **Cell {top_back_cid}** (seat_1 = {s1_val:.1f}, seat_2 = {s2_val:.1f}) in "
            "{gold:Phase-Aligned (Continuous)} mode updates coherent 3-channel traces on the right."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.plot_container,
        digest_s=3.2,
        keyframe_path=KEYFRAMES_DIR / "keyframe_03_explorer_phase_aligned.png",
    )

    # ------------------------------------------------------------------
    # STEP 5 / 5: Export .toml & Built-In Starter Preset Preview
    # ------------------------------------------------------------------
    ce.close()
    app.processEvents()
    canvas.render_scene()

    # Select top-level Workspace item so Export .toml emits the complete chain
    if sw.results_tree.topLevelItemCount() > 0:
        ws_root = sw.results_tree.topLevelItem(0)
        sw.results_tree.setCurrentItem(ws_root)
    app.processEvents()

    recorder.move_to_widget(sw.export_toml_button, duration_s=0.60)
    recorder.highlight_widget = sw.export_toml_button
    recorder.highlight_rect = None
    recorder.click_pulse()

    raw_toml = sw.export_result_to_toml(show_dialog=False) or ""
    clean_toml = _normalize_toml_for_display(raw_toml)

    recorder.toml_overlay = (
        "Live Exported Pipeline  (Export .toml)",
        clean_toml,
        "cellstream run pipeline.toml",
    )
    recorder.explain_and_hold(
        step_pill="STEP 5 / 5",
        section_label="Reproducible CLI Pipeline Export",
        rich_text=(
            "{green:Export .toml} serializes **lag_align**, **fft**, and **dual_phase_unmix**. "
            "Setting {cyan:images = \"./data\"} batch-runs both Front-Seat and Back-Seat movies."
        ),
        pill_color=(52, 211, 153),
        highlight=sw.export_toml_button,
        digest_s=3.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_04_toml_export.png",
    )

    presets = get_gui_starter_presets()
    preset_labels: List[str] = [str(p["label"]) for p in presets]
    preset_idx = next(
        (i for i, lbl in enumerate(preset_labels) if lbl == TARGET_PRESET_LABEL),
        2,
    )
    recorder.move_to_widget(sw.apply_workflow_button, duration_s=0.55)
    recorder.click_pulse()
    recorder.preset_overlay = (
        "Load / Apply .toml  ->  Starter Presets (.toml)",
        preset_labels,
        preset_idx,
    )
    recorder.explain_and_hold(
        step_pill="STEP 5 / 5",
        section_label="One-Click Built-In Starter Preset",
        rich_text=(
            "Replay the same workflow anytime from {cyan:Load / Apply .toml -> Starter Presets} "
            "using {gold:03 - Dual-Phase 2x2 Unmix (Fixed -34 deg)}."
        ),
        pill_color=(52, 211, 153),
        highlight=sw.apply_workflow_button,
        digest_s=3.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_05_preset_menu.png",
    )

    recorder.preset_overlay = None
    recorder.toml_overlay = None
    recorder.hold(0.4)

    duration_s = recorder.frame_idx / float(FPS)
    out_path = recorder.finalize_with_audio(OUT_MP4)
    print(f"Wrote {out_path} ({duration_s:.1f}s, {out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return out_path


if __name__ == "__main__":
    record_tutorial_03()
