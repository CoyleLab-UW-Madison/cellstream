#!/usr/bin/env python3
"""
Record the 1920x1080 (30 fps, H.264 + subtle lo-fi AAC) GUI walkthrough screencast
for Base Case 04 (`04_dynamic_stimulus_cwt_lock_in`):

  Step 1 / 5: Load 3-channel agonist movie `timeseries_for_cwt.tif` (`261 x 3 x 192 x 183`,
              `dt = 3.00 s`, agonist at frame 61), attach `timeseries_masks_for_cwt.tif`,
              inspect a responder pixel showing the pre/post CWT jump at frame 61, and
              click `Sync Band -> Transforms`.
  Step 2 / 5: Configure and run `Spectral -> CWT Features` (`30-95 mHz`, carrier Ch0,
              `split_at_frame = 61`, `return_lock_in = True`, `normalize_histogram = False`,
              `mean_center = True`) until `CWT_Result_` finishes in Results History.
  Step 3 / 5: Display the time-resolved `CWT_lock_in` movie (`magma`, Channel 2) and scrub
              smoothly from pre-stimulus (`t = 25`) across the seam (`t = 61`) into
              post-stimulus (`t = 185`), showing ~38x responder activation with zero smear.
  Step 4 / 5: Re-click a responder pixel on the post-stimulus frame so the live Pixel
              Inspector displays the post-stimulus CWT ridge beside the canvas heatmap.
  Step 5 / 5: Export the minimal reproducible `.toml` pipeline (`split_at = 61`,
              `lock_in = true`) and preview the matching built-in Starter Preset
              (`04 - Dynamic Stimulus CWT + Lock-In`).

Usage:
    QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl XDG_CONFIG_HOME=/tmp/xdg_cfg \
        python record_tutorial_04_video.py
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
from qtpy.QtWidgets import QScrollArea, QTreeWidget, QTreeWidgetItem, QWidget

from _screencast_studio import (
    FPS,
    TutorialRecorder,
    await_condition,
    build_napari_studio,
    min_jerk,
)
from cellstream.workflows.templates import get_gui_starter_presets
import napari_cellstream._3d_tools_widgets as _tools3d_mod
import napari_cellstream._aggregate_widgets as _agg_mod
import napari_cellstream._cwt_widget as _cwt_mod
import napari_cellstream._fft_widget as _fft_mod
import napari_cellstream._image_tools_widgets as _img_tools_mod
import napari_cellstream._long_movie_widgets as _long_mod
import napari_cellstream._stft_widget as _stft_mod

MOVIE_PATH: Path = (TUTORIAL_DIR / "../../../examples/cwt/timeseries_for_cwt.tif").resolve()
MASK_PATH: Path = (TUTORIAL_DIR / "../../../examples/cwt/timeseries_masks_for_cwt.tif").resolve()
OUT_MP4: Path = TUTORIAL_DIR / "tutorial_04.mp4"
KEYFRAMES_DIR: Path = TUTORIAL_DIR / "outputs" / "keyframes"

SPLIT_FRAME: int = 61
PRE_FRAME: int = 25
POST_FRAME: int = 185
TARGET_PRESET_LABEL: str = "04 - Dynamic Stimulus CWT + Lock-In"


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


def _find_cwt_lock_in_layer(layers: Any) -> Optional[Any]:
    """Locate the time-resolved CWT `lock_in` Image layer added by `SpectralWidget`."""
    for lyr in reversed(list(layers)):
        if not isinstance(lyr, napari.layers.Image):
            continue
        meta = getattr(lyr, "metadata", None) or {}
        if meta.get("source") == "cwt" and meta.get("feature") == "lock_in":
            return lyr
    for lyr in reversed(list(layers)):
        if isinstance(lyr, napari.layers.Image) and "lock_in" in str(lyr.name).lower():
            return lyr
    return None


def _find_responder_pixel(
    movie_tcyx: np.ndarray,
    masks_tyx: np.ndarray,
    dt_s: float,
    split_frame: int = SPLIT_FRAME,
    min_freq_mhz: float = 30.0,
    max_freq_mhz: float = 95.0,
) -> Tuple[int, int, int]:
    """Pick a strong responder pixel inside the largest cell where Ch2 rises post-`split_frame`."""
    arr = np.asarray(movie_tcyx, dtype=np.float32)
    msk = np.asarray(masks_tyx, dtype=np.int32)
    msk_pre = msk[min(PRE_FRAME, msk.shape[0] - 1)] if msk.ndim == 3 else msk
    msk_post = msk[min(POST_FRAME, msk.shape[0] - 1)] if msk.ndim == 3 else msk

    # Identify the largest cell mask that persists across both pre- and post-stimulus frames
    best_cid = 0
    best_area = -1
    for cid in sorted(int(x) for x in np.unique(msk_post) if int(x) > 0):
        overlap = (msk_pre == cid) & (msk_post == cid)
        area = int(np.sum(overlap))
        if area > best_area:
            best_area = area
            best_cid = cid

    if best_cid == 0:
        return 0, int(arr.shape[-2] // 2), int(arr.shape[-1] // 2)

    ys, xs = np.where((msk_pre == best_cid) & (msk_post == best_cid))
    # Subsample large masks to keep responder pixel selection fast
    step = max(1, len(ys) // 900)
    ys_s = ys[::step]
    xs_s = xs[::step]

    ch0_post = arr[split_frame:, 0, ys_s, xs_s]
    ch2_pre = arr[:split_frame, 2, ys_s, xs_s]
    ch2_post = arr[split_frame:, 2, ys_s, xs_s]

    n_pre = ch2_pre.shape[0]
    n_post = ch2_post.shape[0]
    f_pre = np.fft.rfftfreq(n_pre, d=float(dt_s)) * 1000.0
    f_post = np.fft.rfftfreq(n_post, d=float(dt_s)) * 1000.0
    b_pre = (f_pre >= min_freq_mhz) & (f_pre <= max_freq_mhz)
    b_post = (f_post >= min_freq_mhz) & (f_post <= max_freq_mhz)

    w_pre = np.hanning(n_pre).astype(np.float32)[:, None]
    w_post = np.hanning(n_post).astype(np.float32)[:, None]

    p0_post = np.max(np.abs(np.fft.rfft((ch0_post - ch0_post.mean(axis=0, keepdims=True)) * w_post, axis=0))[b_post], axis=0)
    p2_pre = np.max(np.abs(np.fft.rfft((ch2_pre - ch2_pre.mean(axis=0, keepdims=True)) * w_pre, axis=0))[b_pre], axis=0)
    p2_post = np.max(np.abs(np.fft.rfft((ch2_post - ch2_post.mean(axis=0, keepdims=True)) * w_post, axis=0))[b_post], axis=0)

    # Prefer strong post-stimulus Ch2 coupling paired with steady Ch0 carrier and quiet pre-stimulus Ch2
    score = (p2_post / (p2_pre + np.median(p2_pre) + 1e-3)) * np.sqrt(np.maximum(p0_post, 0.0)) * np.sqrt(np.maximum(p2_post, 0.0))
    best_i = int(np.argmax(score))
    return best_cid, int(ys_s[best_i]), int(xs_s[best_i])


def _find_peak_lock_in_pixel(
    lock_in_tcyx: np.ndarray,
    masks_tyx: np.ndarray,
    cell_id: int,
    frame_idx: int = POST_FRAME,
) -> Tuple[int, int]:
    """Locate the highest-signal Ch2 `CWT_lock_in` pixel inside `cell_id` at `frame_idx`."""
    li_frame = np.asarray(lock_in_tcyx[frame_idx, 2], dtype=np.float32)
    msk = np.asarray(masks_tyx, dtype=np.int32)
    msk_f = msk[min(frame_idx, msk.shape[0] - 1)] if msk.ndim == 3 else msk
    ys, xs = np.where(msk_f == int(cell_id))
    if len(ys) == 0:
        flat_idx = int(np.argmax(li_frame))
        r, c = divmod(flat_idx, li_frame.shape[1])
        return int(r), int(c)
    vals = li_frame[ys, xs]
    best_k = int(np.argmax(vals))
    return int(ys[best_k]), int(xs[best_k])


def _scroll_widget_into_view(widget: QWidget) -> None:
    """Scroll the nearest enclosing `QScrollArea` so `widget` is comfortably visible."""
    anc = widget.parentWidget()
    while anc is not None:
        if isinstance(anc, QScrollArea):
            anc.ensureWidgetVisible(widget, 0, 36)
            return
        anc = anc.parentWidget()


def _normalize_toml_for_display(raw_toml: str) -> str:
    """Shorten absolute paths in the exported TOML to clean tutorial-relative paths."""
    dir_prefix = str(TUTORIAL_DIR.resolve()) + "/"
    cleaned = raw_toml.replace(dir_prefix, "./")
    cleaned = cleaned.replace(str(MOVIE_PATH.resolve()), "./timeseries_for_cwt.tif")
    cleaned = cleaned.replace(str(MASK_PATH.resolve()), "./timeseries_masks_for_cwt.tif")
    cleaned = cleaned.replace(
        "# Tip: To batch-run an entire experiment folder, replace `images` with your folder path.",
        "# Tip: To batch-run a folder of movies, replace `images` with your folder path.",
    )
    cleaned = re.sub(
        r'output\s*=\s*"[^"]*"',
        'output = "./outputs/dynamic_cwt"',
        cleaned,
    )
    cleaned = re.sub(r"/home/[^/\"'\s]+/", "~/", cleaned)
    return cleaned


def record_tutorial_04() -> Path:
    """Run the full live `napari-cellstream` walkthrough for Base Case 04 and write `tutorial_04.mp4`."""
    if not MOVIE_PATH.exists():
        raise FileNotFoundError(f"Missing tutorial dataset: {MOVIE_PATH}")
    if not MASK_PATH.exists():
        raise FileNotFoundError(f"Missing tutorial masks: {MASK_PATH}")

    use_gpu = bool(torch.cuda.is_available())
    app, main_win, vm, canvas, sw = build_napari_studio(
        "CellStream Tutorial 04 — Dynamic Stimulus CWT + Lock-In",
        use_gpu=use_gpu,
    )
    _bind_headless_viewer(vm)
    app.processEvents()

    tmp_video = Path(tempfile.gettempdir()) / "tutorial_04_video_only.mp4"
    recorder = TutorialRecorder(app, main_win, tmp_video, total_steps=5)
    KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STEP 1 / 5: Load movie, attach masks, inspect responder jump at frame 61, Sync Band
    # ------------------------------------------------------------------
    recorder.say(
        step_pill="STEP 1 / 5",
        section_label="Load Agonist Movie & Attach Masks",
        rich_text=(
            "Open {cyan:timeseries_for_cwt.tif} (**261 x 3 x 192 x 183**, dt = **3.00 s**): "
            "Ch0 MinD carrier plus Ch1/Ch2 reporters with agonist added at **frame 61**."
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
    dt_s = float(acq_meta.get("dt_s") or 3.0)

    ch0_p1, ch0_p99 = float(np.percentile(raw_np[:, 0], 1.5)), float(np.percentile(raw_np[:, 0], 99.6))
    raw_layer.contrast_limits = (ch0_p1, max(ch0_p1 + 1.0, ch0_p99))
    vm.dims.set_current_step(1, 0)
    canvas.set_camera(1.0, raw_np.shape[-2] * 0.5, raw_np.shape[-1] * 0.5)
    for t_frame in range(15, 55):
        vm.dims.set_current_step(0, t_frame)
        canvas.render_scene()
        recorder.emit(2)
    vm.dims.set_current_step(0, PRE_FRAME)
    canvas.render_scene()
    recorder.hold(1.0)

    # Attach tracked cell masks via Masks & Aggregate -> Attach Masks
    sw.select_tool("Masks & Aggregate", "Attach Masks")
    sw.attach_masks_gui.mask_source.value = "From File (TIFF / PNG / NPY)"
    sw.attach_masks_gui.mask_file.value = MASK_PATH
    sw.attach_masks_gui.add_to_viewer.value = True
    app.processEvents()

    recorder.say(
        step_pill="STEP 1 / 5",
        section_label="Attach Masks & Inspect Stimulus Jump",
        rich_text=(
            "Attach {gold:timeseries_masks_for_cwt.tif}, then **Shift+Click** a responder cell "
            "pixel to inspect the pre/post CWT spectrogram jump at **frame 61**."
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
        mask_layer.opacity = 0.30
    masks_np = np.asarray(mask_layer.data, dtype=np.int32) if mask_layer is not None else np.zeros((raw_np.shape[0], raw_np.shape[-2], raw_np.shape[-1]), dtype=np.int32)

    # Restore raw movie as active layer before inspecting pixel and running CWT
    vm.layers.selection.active = raw_layer
    app.processEvents()

    resp_cid, resp_r, resp_c = _find_responder_pixel(raw_np, masks_np, dt_s=dt_s)
    px_x, px_y = canvas.pixel_pos_in_parent(main_win, resp_r, resp_c)
    recorder.move_to(px_x, px_y, duration_s=0.65)
    canvas.crosshair_rc = (resp_r, resp_c)
    canvas.render_scene()
    recorder.click_pulse()
    sw.detrend_check.setChecked(True)
    sw.process_pixel(raw_layer, resp_r, resp_c)
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 1 / 5",
        section_label="Live Pixel Inspector — Pre/Post CWT Jump",
        rich_text=(
            f"Inside **Cell {resp_cid}**, Ch0 maintains a steady {{cyan:30-95 mHz}} carrier while "
            "Ch2 coupling jumps sharply at **frame 61** (~183 s). Click {green:Sync Band -> Transforms}."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.plot_container,
        digest_s=2.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_01_inspector_jump.png",
    )

    recorder.move_to_widget(sw.sync_band_button, duration_s=0.55)
    recorder.highlight_widget = sw.sync_band_button
    recorder.click_pulse()
    sw.sync_band_to_widgets()
    app.processEvents()
    recorder.hold(1.4)

    # ------------------------------------------------------------------
    # STEP 2 / 5: Configure & Run Seam-Safe `split_at = 61` CWT + Lock-In
    # ------------------------------------------------------------------
    vm.layers.selection.active = raw_layer
    sw.select_tool("Spectral", "CWT Features")
    sw.cwt_gui.use_mhz_band.value = True
    sw.cwt_gui.min_freq_mhz.value = 30.0
    sw.cwt_gui.max_freq_mhz.value = 95.0
    sw.cwt_gui.carrier_channel.value = 0
    sw.cwt_gui.split_at_frame.value = SPLIT_FRAME
    sw.cwt_gui.return_lock_in.value = True
    sw.cwt_gui.normalize_histogram.value = False
    sw.cwt_gui.mean_center.value = True
    sw.cwt_gui.use_gpu.value = use_gpu
    app.processEvents()
    _scroll_widget_into_view(sw.cwt_gui.return_lock_in.native)
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 2 / 5",
        section_label="Spectral -> CWT Features (split_at = 61)",
        rich_text=(
            "Configure {gold:CWT Features} (**30-95 mHz**, carrier Ch0, **return_lock_in = True**) "
            "with {cyan:split_at_frame = 61} to prevent backward wavelet smear across the agonist seam."
        ),
        pill_color=(251, 191, 36),
        highlight=sw.cwt_gui.native,
        digest_s=2.2,
    )

    _scroll_widget_into_view(sw.cwt_gui.call_button.native)
    app.processEvents()
    recorder.move_to_widget(sw.cwt_gui.call_button.native, duration_s=0.55)
    recorder.click_pulse()
    sw.cwt_gui()
    await_condition(app, lambda: _find_tree_item_by_prefix(sw.results_tree, "CWT_Result_") is not None, timeout_s=180.0)
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 2 / 5",
        section_label="CWT + Spatial Lock-In Complete",
        rich_text=(
            "{green:CWT_Result_1} finished in Workspace Results History with time-resolved "
            "amplitude, instantaneous frequency, Z-score, and **CWT_lock_in** movies."
        ),
        pill_color=(251, 191, 36),
        highlight=sw.results_panel,
        digest_s=2.0,
    )

    # ------------------------------------------------------------------
    # STEP 3 / 5: Scrub `CWT_lock_in` (magma, Ch2) from t = 25 -> 61 -> 185
    # ------------------------------------------------------------------
    lock_in_lyr = _find_cwt_lock_in_layer(vm.layers)
    assert lock_in_lyr is not None, "Expected CWT lock_in layer in viewer"

    li_np = np.asarray(lock_in_lyr.data, dtype=np.float32)
    # Compute crisp contrast limits from post-stimulus Ch2 lock-in across foreground cells
    ch2_post = li_np[SPLIT_FRAME:, 2]
    fg_post = ch2_post[ch2_post > 0]
    li_vmax = float(np.percentile(fg_post, 99.0)) if fg_post.size > 0 else float(np.percentile(ch2_post, 99.5))
    li_vmax = max(1.0, li_vmax)

    for lyr in vm.layers:
        lyr.visible = (lyr is lock_in_lyr)
    lock_in_lyr.colormap = "magma"
    lock_in_lyr.opacity = 1.0
    lock_in_lyr.contrast_limits = (0.0, li_vmax)
    vm.layers.selection.active = lock_in_lyr
    vm.dims.set_current_step(1, 2)
    vm.dims.set_current_step(0, PRE_FRAME)
    canvas.crosshair_rc = None
    canvas.render_scene()
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 3 / 5",
        section_label="CWT_lock_in (Ch2, magma) — Pre-Stimulus Baseline",
        rich_text=(
            "Display {coral:CWT_lock_in} (**magma**, Ch2) at pre-stimulus **t = 25** (~75 s): "
            "phase-locked demodulation suppresses baseline noise cleanly near zero."
        ),
        pill_color=(251, 146, 60),
        highlight=canvas,
        digest_s=2.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_02_cwt_pre.png",
    )

    # Smoothly scrub time slider from t = 25 across seam t = 61 into post-stimulus t = 185
    recorder.say(
        step_pill="STEP 3 / 5",
        section_label="Scrubbing Across Stimulus Seam (t = 25 -> 61 -> 185)",
        rich_text=(
            "Scrubbing across the agonist seam at {cyan:t = 61}: responder cells remain dark "
            "pre-stimulus and light up {gold:~38x} post-stimulus with zero boundary smear."
        ),
        pill_color=(251, 146, 60),
        highlight=canvas,
    )
    scrub_frames = 195
    for idx in range(scrub_frames + 1):
        u = min_jerk(idx / float(scrub_frames))
        cur_t = int(round(PRE_FRAME + u * (POST_FRAME - PRE_FRAME)))
        vm.dims.set_current_step(0, cur_t)
        canvas.render_scene()
        recorder.emit(1)

    vm.dims.set_current_step(0, POST_FRAME)
    canvas.render_scene()
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 3 / 5",
        section_label="CWT_lock_in (Ch2, magma) — Post-Stimulus Activation",
        rich_text=(
            "At **t = 185** (~555 s), agonist-responsive cells glow brightly (~38x population "
            "rise in Ch2 Lock-In) while pre-stimulus frames stay clean across the seam."
        ),
        pill_color=(251, 146, 60),
        highlight=canvas,
        digest_s=2.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_03_cwt_post.png",
    )

    # ------------------------------------------------------------------
    # STEP 4 / 5: Re-Click Responder Pixel on Post-Stimulus Frame
    # ------------------------------------------------------------------
    post_r, post_c = _find_peak_lock_in_pixel(li_np, masks_np, cell_id=resp_cid, frame_idx=POST_FRAME)
    post_x, post_y = canvas.pixel_pos_in_parent(main_win, post_r, post_c)
    recorder.move_to(post_x, post_y, duration_s=0.65)
    canvas.crosshair_rc = (post_r, post_c)
    canvas.render_scene()
    recorder.click_pulse()
    sw.process_pixel(raw_layer, post_r, post_c)
    sw.update_time_cursor()
    app.processEvents()

    recorder.explain_and_hold(
        step_pill="STEP 4 / 5",
        section_label="Post-Stimulus Pixel Inspector Ridge",
        rich_text=(
            f"Re-clicking responder **Cell {resp_cid}** at **t = 185** pins the live Pixel "
            "Inspector directly onto the high-SNR post-stimulus {cyan:CWT Lock-In ridge} beside the canvas."
        ),
        pill_color=(56, 189, 248),
        highlight=sw.plot_container,
        digest_s=3.2,
        keyframe_path=KEYFRAMES_DIR / "keyframe_04_post_inspector.png",
    )

    # ------------------------------------------------------------------
    # STEP 5 / 5: Export .toml & Built-In Starter Preset Preview
    # ------------------------------------------------------------------
    if sw.results_tree.topLevelItemCount() > 0:
        sw.results_tree.setCurrentItem(sw.results_tree.topLevelItem(0))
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
            "{green:Export .toml} captures the exact seam-safe CWT config ({cyan:split_at = 61}, "
            "{cyan:lock_in = true}) for headless runs via **cellstream run pipeline.toml**."
        ),
        pill_color=(52, 211, 153),
        highlight=sw.export_toml_button,
        digest_s=3.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_05_toml_export.png",
    )

    presets = get_gui_starter_presets()
    preset_labels: List[str] = [str(p["label"]) for p in presets]
    preset_idx = next(
        (i for i, lbl in enumerate(preset_labels) if lbl == TARGET_PRESET_LABEL),
        4,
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
            "Apply the same workflow in one click from {cyan:Load / Apply .toml -> Starter Presets} "
            "using {gold:04 - Dynamic Stimulus CWT + Lock-In}."
        ),
        pill_color=(52, 211, 153),
        highlight=sw.apply_workflow_button,
        digest_s=3.4,
        keyframe_path=KEYFRAMES_DIR / "keyframe_06_preset_menu.png",
    )

    recorder.preset_overlay = None
    recorder.toml_overlay = None
    recorder.hold(0.4)

    duration_s = recorder.frame_idx / float(FPS)
    out_path = recorder.finalize_with_audio(OUT_MP4)
    print(f"Wrote {out_path} ({duration_s:.1f}s, {out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return out_path


if __name__ == "__main__":
    record_tutorial_04()
