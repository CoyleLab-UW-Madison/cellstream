"""
Record the 1920x1080 offscreen GUI walkthrough video (`tutorial_01.mp4`) for
Base Case 01: Mask-Free FM Barcodes and Phase Vocoder in `napari-cellstream`.

Usage:
    QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl XDG_CONFIG_HOME=/tmp/xdg_cfg \
        python record_tutorial_01_video.py
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QMainWindow, QSplitter, QTreeWidgetItem, QWidget

TUTORIAL_DIR: Path = Path(__file__).resolve().parent
TUTORIALS_ROOT: Path = TUTORIAL_DIR.parent.parent
if str(TUTORIALS_ROOT) not in sys.path:
    sys.path.insert(0, str(TUTORIALS_ROOT))

from _screencast_studio import (
    FPS,
    SoftwareCanvasWidget,
    TutorialRecorder,
    await_condition,
    build_napari_studio,
    min_jerk,
)
from napari.components import ViewerModel
from napari_cellstream._workflow_replay import STARTER_WORKFLOW_PRESETS
from napari_cellstream.spectral_analyzer import SpectralWidget

DATA_PATH: Path = (TUTORIAL_DIR / "../../../examples/images/example_timeseries_mini_0.tif").resolve()
OUT_MP4: Path = TUTORIAL_DIR / "tutorial_01.mp4"
KEYFRAMES_DIR: Path = TUTORIAL_DIR / "outputs" / "video_keyframes"

CARRIER_CHANNEL: int = 1
MIN_FREQ_MHZ: float = 16.0
MAX_FREQ_MHZ: float = 85.0
SAMPLE_PIXEL_RC: Tuple[int, int] = (139, 117)


def bind_viewer_to_widgets(vm: ViewerModel) -> None:
    """Bind the offscreen ViewerModel to every imported napari_cellstream module."""
    def _get_vm() -> ViewerModel:
        return vm

    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.startswith("napari_cellstream") and hasattr(mod, "current_viewer"):
            setattr(mod, "current_viewer", _get_vm)


def find_tree_item_by_prefix(sw: SpectralWidget, prefix: str) -> Optional[QTreeWidgetItem]:
    """Search top-level and child items in Results History for the first matching prefix."""
    for i in range(sw.results_tree.topLevelItemCount()):
        top = sw.results_tree.topLevelItem(i)
        if top is None:
            continue
        if top.text(0).startswith(prefix):
            return top
        for j in range(top.childCount()):
            child = top.child(j)
            if child is not None and child.text(0).startswith(prefix):
                return child
    return None


def get_layer_by_name(vm: ViewerModel, exact_name: str) -> Optional[Any]:
    """Return the most recently added viewer layer with exact name `exact_name`."""
    for layer in reversed(list(vm.layers)):
        if str(layer.name) == exact_name:
            return layer
    return None


def get_layer_by_prefix(vm: ViewerModel, prefix: str) -> Optional[Any]:
    """Return the most recently added viewer layer whose name starts with `prefix`."""
    for layer in reversed(list(vm.layers)):
        if str(layer.name).startswith(prefix):
            return layer
    return None


def set_combo_by_text(combo: Any, target: str) -> bool:
    """Select an item in a QComboBox by exact text match if present."""
    idx = int(combo.findText(target))
    if idx >= 0:
        combo.setCurrentIndex(idx)
        return True
    return False


def pick_representative_cell_id(df: Any) -> int:
    """Choose a well-resolved oscillating cell with strong carrier SNR and clear area."""
    if df is None or len(df) == 0:
        return 1
    z_col = next((c for c in df.columns if "channel_1" in c and "z_score" in c), None)
    if z_col is None:
        z_col = next((c for c in df.columns if "z_score" in c), None)
    f_col = next((c for c in df.columns if "channel_1" in c and "frequencies_mhz" in c), None)

    subset = df.copy()
    if "area_px" in subset.columns:
        large = subset[subset["area_px"] >= 75]
        if len(large) > 0:
            subset = large
    if f_col is not None:
        mid_band = subset[(subset[f_col] >= 30.0) & (subset[f_col] <= 58.0)]
        if len(mid_band) > 0:
            subset = mid_band
    if z_col is not None and len(subset) > 0:
        best_row = subset.sort_values(z_col, ascending=False).iloc[0]
        return int(best_row["cell_id"])
    return int(df["cell_id"].iloc[0])


def normalize_exported_toml_for_display(toml_text: str) -> str:
    """Normalize local absolute paths and keep header comments within the overlay width."""
    normalized = re.sub(
        r'^images\s*=\s*"[^"]*"',
        'images = "./example_timeseries_mini_0.tif"',
        toml_text,
        flags=re.MULTILINE,
    )
    normalized = re.sub(
        r"^# Tip:.*$",
        "# Tip: Replace `images` with a folder path to batch-run an entire experiment.",
        normalized,
        flags=re.MULTILINE,
    )
    return normalized


def animate_movie_sweep(
    vm: ViewerModel,
    canvas: SoftwareCanvasWidget,
    recorder: TutorialRecorder,
    start_t: int,
    end_t: int,
    step_t: int = 2,
) -> None:
    """Step through movie frames on the live canvas to display traveling MinD waves."""
    for t_idx in range(start_t, end_t + 1, step_t):
        vm.dims.set_current_step(0, int(t_idx))
        canvas.render_scene()
        recorder.emit(1)


def position_and_balance_explorer(main_win: QMainWindow, ce: QWidget, x: int, y: int, w: int, h: int) -> None:
    """Place Single-Cell Explorer over the left viewport and balance splitters so no sidebar controls clip."""
    origin = main_win.mapToGlobal(QPoint(0, 0))
    ce.resize(int(w), int(h))
    ce.move(int(origin.x() + x), int(origin.y() + y))

    plot_splitter = getattr(ce, "plot_splitter", None)
    for sp in ce.findChildren(QSplitter):
        if sp is plot_splitter:
            sp.setSizes([230, 345])
        elif sp.count() == 2:
            sp.setSizes([575, 275])


def record_tutorial_01() -> Path:
    """Run the live `napari-cellstream` GUI walkthrough and encode `tutorial_01.mp4`."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Demo movie not found: {DATA_PATH}")

    KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)
    tmp_raw_mp4 = Path(tempfile.gettempdir()) / "tutorial_01_raw_video.mp4"

    app, main_win, vm, canvas, sw = build_napari_studio(
        title="CellStream Tutorial 01: Mask-Free FM Barcodes + Phase Vocoder",
        use_gpu=False,
    )
    bind_viewer_to_widgets(vm)
    recorder = TutorialRecorder(app, main_win, tmp_raw_mp4, total_steps=5)

    try:
        # ------------------------------------------------------------------
        # STEP 1 / 5: Load movie, inspect oscillating pixel, sync mHz band
        # ------------------------------------------------------------------
        raw_lyr = sw.open_smart_movie(str(DATA_PATH), mode="Load to RAM")
        vm.dims.set_current_step(0, 0)
        vm.dims.set_current_step(1, CARRIER_CHANNEL)
        raw_lyr.contrast_limits = (130.0, 860.0)
        vm.layers.selection.active = raw_lyr
        canvas.render_scene()
        app.processEvents()

        recorder.say(
            step_pill="STEP 1 / 5",
            section_label="Load Movie + Pixel Inspector",
            rich_text=(
                "Open {cyan:example_timeseries_mini_0.tif} (**dt = 1.00 s**, Ch1 = MinD carrier). "
                "Each cell establishes a stable traveling-wave oscillation frequency."
            ),
            pill_color=(56, 189, 248),
            highlight=canvas,
        )
        animate_movie_sweep(vm, canvas, recorder, start_t=0, end_t=84, step_t=2)
        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.hold(1.0)

        px_x, px_y = canvas.pixel_pos_in_parent(main_win, SAMPLE_PIXEL_RC[0], SAMPLE_PIXEL_RC[1])
        recorder.move_to(px_x, px_y, duration_s=0.70)
        canvas.crosshair_rc = SAMPLE_PIXEL_RC
        canvas.render_scene()
        recorder.click_pulse(0.16)
        sw.process_pixel(raw_lyr, SAMPLE_PIXEL_RC[0], SAMPLE_PIXEL_RC[1])
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 1 / 5",
            section_label="Load Movie + Pixel Inspector",
            rich_text=(
                "Shift+Click an oscillating cell at **(139, 117)** to populate the 3-row **Pixel Inspector** "
                "({cyan:Time}, {gold:mHz FFT}, and {green:CWT} spectrogram)."
            ),
            pill_color=(56, 189, 248),
            highlight=sw.plot_container,
            digest_s=2.4,
            keyframe_path=KEYFRAMES_DIR / "step1_pixel_inspector.png",
        )

        recorder.move_to_widget(sw.sync_band_button, duration_s=0.65)
        recorder.click_pulse(0.16)
        sw.sync_band_to_widgets()
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 1 / 5",
            section_label="Sync Band -> Transforms",
            rich_text=(
                "Click {cyan:Sync Band -> Transforms} to copy the detected carrier oscillation band "
                "into all downstream spectral and FM segmentation widgets."
            ),
            pill_color=(56, 189, 248),
            highlight=sw.sync_band_button,
            digest_s=1.8,
        )

        # ------------------------------------------------------------------
        # STEP 2 / 5: Spectral -> FFT Features (Phase Vocoder + Lock-In)
        # ------------------------------------------------------------------
        recorder.move_to_widget(sw.toolbox_tabs, duration_s=0.50)
        sw.select_tool("Spectral", "FFT Features")
        sw.fft_gui.use_mhz_band.value = True
        sw.fft_gui.min_freq_mhz.value = MIN_FREQ_MHZ
        sw.fft_gui.max_freq_mhz.value = MAX_FREQ_MHZ
        sw.fft_gui.normalize_histogram.value = False
        sw.fft_gui.query_carrier_peaks.value = True
        sw.fft_gui.carrier_channel.value = CARRIER_CHANNEL
        sw.fft_gui.use_vocoder.value = True
        sw.fft_gui.return_lock_in.value = True
        app.processEvents()

        recorder.move_to_widget(sw.fft_gui.call_button.native, duration_s=0.65)
        recorder.click_pulse(0.16)

        recorder.say(
            step_pill="STEP 2 / 5",
            section_label="Phase Vocoder + Spatial Lock-In FFT",
            rich_text=(
                "Run {gold:Spectral -> FFT Features} (**16-85 mHz**, carrier Ch1, **Phase Vocoder** + "
                "**Lock-In**) to resolve sub-bin pixelwise frequencies and CFAR SNR."
            ),
            pill_color=(251, 191, 36),
            highlight=sw.fft_gui.native,
        )
        recorder.emit(8)

        vm.layers.selection.active = raw_lyr
        sw.fft_gui()

        def _fft_finished() -> bool:
            return find_tree_item_by_prefix(sw, "FFT_Vocoder_") is not None

        await_condition(app, _fft_finished, timeout_s=120.0)

        freq_lyr = get_layer_by_name(vm, "FFT_frequencies_mhz")
        for lyr in vm.layers:
            if str(lyr.name).startswith("FFT_") and lyr is not freq_lyr:
                lyr.visible = False
        if freq_lyr is not None:
            freq_lyr.visible = True
            freq_lyr.colormap = "turbo"
            freq_lyr.contrast_limits = (16.0, 80.0)
            vm.layers.selection.active = freq_lyr
        vm.dims.set_current_step(1, CARRIER_CHANNEL)
        canvas.crosshair_rc = None
        canvas.render_scene()
        app.processEvents()

        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.hold(0.8)

        recorder.explain_and_hold(
            step_pill="STEP 2 / 5",
            section_label="Phase Vocoder FM Frequency Map",
            rich_text=(
                "**FFT_frequencies_mhz** ({gold:turbo}) reveals each cell's distinct FM frequency barcode "
                "while logging {cyan:FFT_Vocoder_1} in Workspace Results History."
            ),
            pill_color=(251, 191, 36),
            highlight=canvas,
            digest_s=2.6,
            keyframe_path=KEYFRAMES_DIR / "step2_vocoder_freq.png",
        )

        # ------------------------------------------------------------------
        # STEP 3 / 5: Masks & Aggregate -> FM Auto-Segment (2D)
        # ------------------------------------------------------------------
        vm.layers.selection.active = raw_lyr
        sw.fft_gui.sync_band_ui("freq")
        sw.select_tool("Masks & Aggregate", "FM Auto-Segment (2D)")
        sw.fm_segment_gui.carrier_channel.value = CARRIER_CHANNEL
        sw.fm_segment_gui.min_freq_mhz.value = MIN_FREQ_MHZ
        sw.fm_segment_gui.max_freq_mhz.value = MAX_FREQ_MHZ
        sw.fm_segment_gui.extract_cell_stats.value = True
        app.processEvents()

        recorder.move_to_widget(sw.fm_segment_gui.call_button.native, duration_s=0.65)
        recorder.click_pulse(0.16)

        recorder.say(
            step_pill="STEP 3 / 5",
            section_label="Mask-Free FM Auto-Segmentation",
            rich_text=(
                "Run {green:Masks & Aggregate -> FM Auto-Segment} on Ch1 (**16-85 mHz**) to partition "
                "iso-frequency cell domains directly from the carrier waves without Cellpose."
            ),
            pill_color=(52, 211, 153),
            highlight=sw.fm_segment_gui.native,
        )
        recorder.emit(8)

        sw.fm_segment_gui()

        def _fm_seg_finished() -> bool:
            return (
                get_layer_by_prefix(vm, "FM_Auto_Masks") is not None
                and find_tree_item_by_prefix(sw, "FM_Auto_Segment_") is not None
            )

        await_condition(app, _fm_seg_finished, timeout_s=120.0)

        fm_masks_lyr = get_layer_by_prefix(vm, "FM_Auto_Masks")
        fm_rgb_lyr = get_layer_by_prefix(vm, "FM_Barcode_RGB")
        for lyr in vm.layers:
            if str(lyr.name).startswith("FFT_"):
                lyr.visible = False
        raw_lyr.visible = True

        # Briefly preview the Z-modulated FM_Barcode_RGB landscape before displaying label masks
        if fm_rgb_lyr is not None:
            fm_rgb_lyr.visible = True
        if fm_masks_lyr is not None:
            fm_masks_lyr.visible = False
        vm.dims.set_current_step(1, CARRIER_CHANNEL)
        canvas.render_scene()
        app.processEvents()

        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.hold(1.6)

        if fm_rgb_lyr is not None:
            fm_rgb_lyr.visible = False
        if fm_masks_lyr is not None:
            fm_masks_lyr.visible = True
            fm_masks_lyr.opacity = 0.60
            vm.layers.selection.active = fm_masks_lyr
        canvas.render_scene()
        app.processEvents()

        n_cells = int(np.max(np.asarray(fm_masks_lyr.data))) if fm_masks_lyr is not None else 0
        recorder.explain_and_hold(
            step_pill="STEP 3 / 5",
            section_label="Mask-Free FM Auto-Segmentation",
            rich_text=(
                "**FM_Auto_Masks_1** segments {green:"
                f"{n_cells} oscillating cells"
                "} directly on the canvas and populates the single-cell feature table in Results History."
            ),
            pill_color=(52, 211, 153),
            highlight=canvas,
            digest_s=2.6,
            keyframe_path=KEYFRAMES_DIR / "step3_fm_masks.png",
        )

        # ------------------------------------------------------------------
        # STEP 4 / 5: Single-Cell Explorer + Phase-Aligned Inspector + 1D Gate
        # ------------------------------------------------------------------
        vm.layers.selection.active = raw_lyr
        sw.fft_gui.sync_band_ui("freq")
        if fm_masks_lyr is not None:
            vm.layers.selection.active = fm_masks_lyr

        fm_item = find_tree_item_by_prefix(sw, "FM_Auto_Segment_")
        if fm_item is not None:
            sw.results_tree.setCurrentItem(fm_item)
        recorder.move_to_widget(sw.explore_cells_button, duration_s=0.65)
        recorder.click_pulse(0.16)

        ce = sw.open_selected_in_cell_explorer()
        position_and_balance_explorer(main_win, ce, x=28, y=48, w=860, h=620)
        set_combo_by_text(ce.hist_col_combo, "channel_1_fft_frequencies_mhz_mean")
        set_combo_by_text(ce.x_combo, "channel_1_fft_frequencies_mhz_mean")
        set_combo_by_text(ce.y_combo, "channel_1_fft_queried_z_score_mean")
        set_combo_by_text(ce.color_combo, "channel_0_fft_lock_in_mean")
        set_combo_by_text(ce.cmap_combo, "magma")
        app.processEvents()

        best_cid = pick_representative_cell_id(ce.df)
        set_combo_by_text(ce.inspector_mode_combo, "Phase-Aligned (Continuous)")
        ce.select_cell(best_cid)
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 4 / 5",
            section_label="Single-Cell Explorer + Phase-Aligned Traces",
            rich_text=(
                "Open **Single-Cell Explorer**, select cell {cyan:"
                f"#{best_cid}"
                "}, and set Inspector mode to {gold:Phase-Aligned (Continuous)} for live whole-cell spectra."
            ),
            pill_color=(56, 189, 248),
            highlight=sw.plot_container,
            digest_s=2.4,
        )

        # Animate live 1D histogram range gate across the FM frequency distribution
        recorder.say(
            step_pill="STEP 4 / 5",
            section_label="Live 1D Frequency Barcode Gating",
            rich_text=(
                "Drag the {cyan:1D histogram range gate} (**32-56 mHz**) to isolate an FM frequency "
                "subpopulation in real time across the scatter plot and FOV."
            ),
            pill_color=(56, 189, 248),
            highlight=None,
        )
        gate_lo, gate_hi = 32.0, 56.0
        n_sweep = 24
        for s_i in range(1, n_sweep + 1):
            frac = min_jerk(s_i / float(n_sweep))
            cur_hi = gate_lo + 4.0 + (gate_hi - (gate_lo + 4.0)) * frac
            ce._on_hist_span_move(gate_lo, cur_hi)
            if ce._hist_span is not None:
                ce._hist_span.extents = (gate_lo, cur_hi)
                ce._hist_span.set_visible(True)
            ce.hist_canvas.draw()
            ce.canvas.draw()
            app.processEvents()
            recorder.emit(1)

        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.save_keyframe(KEYFRAMES_DIR / "step4_cell_explorer.png")
        recorder.hold(2.4)

        # ------------------------------------------------------------------
        # STEP 5 / 5: Export minimal .toml + Starter Presets
        # ------------------------------------------------------------------
        ce.close()
        app.processEvents()
        canvas.render_scene()

        ws_root = sw.results_tree.topLevelItem(0)
        if ws_root is not None:
            sw.results_tree.setCurrentItem(ws_root)
        app.processEvents()

        recorder.move_to_widget(sw.export_toml_button, duration_s=0.65)
        recorder.click_pulse(0.16)
        exported_toml = sw.export_result_to_toml(show_dialog=False) or ""
        display_toml = normalize_exported_toml_for_display(exported_toml)

        recorder.toml_overlay = (
            "Exported Minimal Pipeline  —  pipeline.toml",
            display_toml,
            "cellstream run pipeline.toml",
        )
        recorder.explain_and_hold(
            step_pill="STEP 5 / 5",
            section_label="Export Reproducible .toml Pipeline",
            rich_text=(
                "Click {coral:Export .toml} to write the exact minimal **fft + segment_domains** config "
                "for headless batch replay via {green:cellstream run pipeline.toml}."
            ),
            pill_color=(251, 146, 60),
            highlight=sw.export_toml_button,
            digest_s=3.0,
            keyframe_path=KEYFRAMES_DIR / "step5_toml_export.png",
        )

        recorder.move_to_widget(sw.apply_workflow_button, duration_s=0.65)
        recorder.click_pulse(0.16)
        preset_labels: List[str] = [str(p["label"]) for p in STARTER_WORKFLOW_PRESETS]
        target_preset = "01 - Mask-Free FM Barcodes + Phase Vocoder"
        preset_idx = preset_labels.index(target_preset) if target_preset in preset_labels else 0
        recorder.preset_overlay = (
            "Load / Apply .toml  ->  Starter Presets (.toml)",
            preset_labels,
            preset_idx,
        )
        recorder.explain_and_hold(
            step_pill="STEP 5 / 5",
            section_label="Built-In Starter Presets",
            rich_text=(
                "Or replay the same workflow in one click on any new movie via "
                "{cyan:Load / Apply .toml -> Starter Presets -> 01 - Mask-Free FM Barcodes + Phase Vocoder}."
            ),
            pill_color=(251, 146, 60),
            highlight=sw.apply_workflow_button,
            digest_s=3.2,
            keyframe_path=KEYFRAMES_DIR / "step5_starter_preset.png",
        )

        final_path = recorder.finalize_with_audio(OUT_MP4)
        duration_s = recorder.frame_idx / float(FPS)
        print(f"Saved {final_path} ({duration_s:.2f} s, {recorder.frame_idx} frames)")
        return final_path
    finally:
        main_win.close()
        app.processEvents()


if __name__ == "__main__":
    record_tutorial_01()
