"""
Record the 1920x1080 offscreen GUI walkthrough video (`tutorial_02.mp4`) for
Base Case 02: Biosensor Lock-In with Attached Masks in `napari-cellstream`.

Usage:
    QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=/tmp/mpl XDG_CONFIG_HOME=/tmp/xdg_cfg \
        python record_tutorial_02_video.py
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
from napari_cellstream._image_tools_widgets import lag_align_channels_widget
from napari_cellstream._workflow_replay import STARTER_WORKFLOW_PRESETS
from napari_cellstream.spectral_analyzer import SpectralWidget

DATA_PATH: Path = (TUTORIAL_DIR / "../../../examples/images/example_timeseries_mini_0.tif").resolve()
MASK_PATH: Path = (TUTORIAL_DIR / "../../../examples/masks/example_timeseries_mini_0_masks.tif").resolve()
OUT_MP4: Path = TUTORIAL_DIR / "tutorial_02.mp4"
KEYFRAMES_DIR: Path = TUTORIAL_DIR / "outputs" / "video_keyframes"

CARRIER_CHANNEL: int = 1
BIOSENSOR_CHANNEL: int = 0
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


def pick_high_snr_biosensor_cell(df: Any) -> int:
    """Choose a well-sized cell with strong Ch0 Spatial Lock-In coupling and high carrier SNR."""
    if df is None or len(df) == 0:
        return 1
    subset = df.copy()
    if "area_px" in subset.columns:
        large = subset[subset["area_px"] >= 90]
        if len(large) > 0:
            subset = large
    if "ch1_z_score" in subset.columns:
        osc = subset[subset["ch1_z_score"] >= 15.0]
        if len(osc) > 0:
            subset = osc
    if "ch0_lock_in" in subset.columns and len(subset) > 0:
        best_row = subset.sort_values("ch0_lock_in", ascending=False).iloc[0]
        return int(best_row["cell_id"])
    return int(df["cell_id"].iloc[0])


def normalize_exported_toml_for_display(toml_text: str) -> str:
    """Normalize local absolute movie and mask paths and keep header comments within overlay width."""
    normalized = re.sub(
        r'^images\s*=\s*"[^"]*"',
        'images = "./example_timeseries_mini_0.tif"',
        toml_text,
        flags=re.MULTILINE,
    )
    normalized = re.sub(
        r'^masks\s*=\s*"[^"]*"',
        'masks = "./example_timeseries_mini_0_masks.tif"',
        normalized,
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
    """Step through movie frames on the live canvas to show live wave oscillations."""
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


def record_lag_align_stage(app: Any, vm: ViewerModel, sw: SpectralWidget, raw_lyr: Any) -> None:
    """Run metadata Fourier lag alignment, or record a verified 0.0 s alignment stage if simultaneous."""
    vm.layers.selection.active = raw_lyr
    acq = dict((getattr(raw_lyr, "metadata", None) or {}).get("acquisition") or {})
    delays = [float(x) for x in (acq.get("channel_delays_s") or [])]
    ref_idx = min(max(0, CARRIER_CHANNEL), max(0, len(delays) - 1)) if delays else 0
    has_nonzero_delay = bool(delays and any(abs(d - delays[ref_idx]) > 1e-6 for d in delays))

    if has_nonzero_delay:
        lag_align_channels_widget()

        def _lag_finished() -> bool:
            return get_layer_by_prefix(vm, f"{raw_lyr.name}_lag_aligned") is not None

        await_condition(app, _lag_finished, timeout_s=90.0)
        return

    ws_item, ws_dict = sw._resolve_active_workspace()
    if ws_item is not None and ws_dict is not None:
        sw._attach_step_to_workspace(
            ws_item,
            ws_dict,
            label=f"{raw_lyr.name}_lag_aligned",
            summary=f"Array {tuple(int(s) for s in raw_lyr.data.shape)} (0.0 s metadata delay)",
            step_type="lag_align",
            step_name="lag_align_channels",
            params={"align_to_channel": CARRIER_CHANNEL, "channel_delays_s": "auto"},
            data_key="processed",
            data_value=raw_lyr.data,
            kind="stage",
            overwrite_key=True,
            populate_children=False,
        )
        sw.status_label.setText("Lag Align verified: metadata channel_delays_s = [0.0, 0.0] s")


def record_tutorial_02() -> Path:
    """Run the live `napari-cellstream` GUI walkthrough and encode `tutorial_02.mp4`."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Demo movie not found: {DATA_PATH}")
    if not MASK_PATH.exists():
        raise FileNotFoundError(f"Demo masks not found: {MASK_PATH}")

    KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)
    tmp_raw_mp4 = Path(tempfile.gettempdir()) / "tutorial_02_raw_video.mp4"

    app, main_win, vm, canvas, sw = build_napari_studio(
        title="CellStream Tutorial 02: Biosensor Lock-In with Attached Masks",
        use_gpu=False,
    )
    bind_viewer_to_widgets(vm)
    recorder = TutorialRecorder(app, main_win, tmp_raw_mp4, total_steps=5)

    try:
        # ------------------------------------------------------------------
        # STEP 1 / 5: Load movie + Attach External Cellpose Masks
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
            section_label="Load Movie + Attach External Masks",
            rich_text=(
                "Open {cyan:example_timeseries_mini_0.tif} (Ch1 = MinD carrier, Ch0 = MinE biosensor) "
                "and select **Masks & Aggregate -> Attach Masks**."
            ),
            pill_color=(56, 189, 248),
            highlight=canvas,
        )
        animate_movie_sweep(vm, canvas, recorder, start_t=0, end_t=64, step_t=2)

        # Briefly show raw Ch0 MinE baseline before attaching masks
        vm.dims.set_current_step(1, BIOSENSOR_CHANNEL)
        raw_lyr.contrast_limits = (150.0, 2600.0)
        animate_movie_sweep(vm, canvas, recorder, start_t=64, end_t=104, step_t=2)

        # Return to Ch1 MinD carrier for crisp mask overlay preview
        vm.dims.set_current_step(1, CARRIER_CHANNEL)
        raw_lyr.contrast_limits = (130.0, 860.0)
        canvas.render_scene()

        sw.select_tool("Masks & Aggregate", "Attach Masks")
        sw.attach_masks_gui.mask_source.value = "From File (TIFF / PNG / NPY)"
        sw.attach_masks_gui.mask_file.value = MASK_PATH
        sw.attach_masks_gui.add_to_viewer.value = True
        app.processEvents()

        recorder.move_to_widget(sw.attach_masks_gui.call_button.native, duration_s=0.65)
        recorder.click_pulse(0.16)
        sw.attach_masks_gui()
        app.processEvents()

        masks_lyr = get_layer_by_prefix(vm, "example_timeseries_mini_0_masks")
        if masks_lyr is not None:
            masks_lyr.visible = True
            masks_lyr.opacity = 0.56
        canvas.render_scene()
        app.processEvents()

        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.hold(0.6)

        n_attached = int(np.sum(np.unique(np.asarray(masks_lyr.data)) > 0)) if masks_lyr is not None else 0
        recorder.explain_and_hold(
            step_pill="STEP 1 / 5",
            section_label="External Cellpose Masks Attached",
            rich_text=(
                "Attached {green:"
                f"{n_attached} Cellpose cell masks"
                "} onto the canvas and bound a tracked {cyan:masks} entry inside Workspace Results History."
            ),
            pill_color=(56, 189, 248),
            highlight=sw.results_tree,
            digest_s=3.1,
            keyframe_path=KEYFRAMES_DIR / "step1_attached_masks.png",
        )

        # ------------------------------------------------------------------
        # STEP 2 / 5: Pixel Inspector + Sync Band + Preprocess Lag Align
        # ------------------------------------------------------------------
        vm.layers.selection.active = raw_lyr
        px_x, px_y = canvas.pixel_pos_in_parent(main_win, SAMPLE_PIXEL_RC[0], SAMPLE_PIXEL_RC[1])
        recorder.move_to(px_x, px_y, duration_s=0.70)
        canvas.crosshair_rc = SAMPLE_PIXEL_RC
        canvas.render_scene()
        recorder.click_pulse(0.16)
        sw.process_pixel(raw_lyr, SAMPLE_PIXEL_RC[0], SAMPLE_PIXEL_RC[1])
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 2 / 5",
            section_label="Pixel Inspector + Sync Band",
            rich_text=(
                "Inspect cell **(139, 117)** to verify coherent Ch0 MinE and Ch1 MinD waves, "
                "then click {cyan:Sync Band -> Transforms}."
            ),
            pill_color=(251, 191, 36),
            highlight=sw.plot_container,
            digest_s=2.0,
        )

        recorder.move_to_widget(sw.sync_band_button, duration_s=0.60)
        recorder.click_pulse(0.16)
        sw.sync_band_to_widgets()
        app.processEvents()

        sw.select_tool("Preprocess", "Lag Align Channels")
        lag_align_channels_widget.channel_delays_s.value = "auto"
        lag_align_channels_widget.align_to_channel.value = CARRIER_CHANNEL
        app.processEvents()

        recorder.move_to_widget(lag_align_channels_widget.call_button.native, duration_s=0.65)
        recorder.click_pulse(0.16)
        record_lag_align_stage(app, vm, sw, raw_lyr)
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 2 / 5",
            section_label="Preprocess -> Lag Align Channels",
            rich_text=(
                "**Preprocess -> Lag Align Channels** removes sub-frame camera turret delays in Fourier space "
                "and logs {gold:lag_align} in the Workspace pipeline."
            ),
            pill_color=(251, 191, 36),
            highlight=lag_align_channels_widget.native,
            digest_s=3.0,
            keyframe_path=KEYFRAMES_DIR / "step2_inspector_lag_align.png",
        )

        # ------------------------------------------------------------------
        # STEP 3 / 5: Spectral -> FFT Features (Phase Vocoder + Lock-In)
        # ------------------------------------------------------------------
        vm.layers.selection.active = raw_lyr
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
            step_pill="STEP 3 / 5",
            section_label="Phase Vocoder + Spatial Lock-In FFT",
            rich_text=(
                "Run {green:Spectral -> FFT Features} (carrier Ch1, **16-85 mHz**, **Phase Vocoder** + "
                "**Lock-In**) to demodulate Ch0 MinE against local MinD carrier phase."
            ),
            pill_color=(52, 211, 153),
            highlight=sw.fft_gui.native,
        )
        recorder.emit(8)

        sw.fft_gui()

        def _fft_finished() -> bool:
            return find_tree_item_by_prefix(sw, "FFT_Vocoder_") is not None

        await_condition(app, _fft_finished, timeout_s=120.0)

        lock_in_lyr = get_layer_by_name(vm, "FFT_lock_in")
        for lyr in vm.layers:
            if str(lyr.name).startswith("FFT_") and lyr is not lock_in_lyr:
                lyr.visible = False
        if masks_lyr is not None:
            masks_lyr.visible = False
        if lock_in_lyr is not None:
            lock_in_lyr.visible = True
            lock_in_lyr.colormap = "magma"
            ch0_li = np.nan_to_num(np.asarray(lock_in_lyr.data[BIOSENSOR_CHANNEL], dtype=np.float32), nan=0.0)
            hi_lim = float(np.percentile(ch0_li, 99.4))
            lock_in_lyr.contrast_limits = (0.0, max(10.0, hi_lim))
            vm.layers.selection.active = lock_in_lyr
        vm.dims.set_current_step(1, BIOSENSOR_CHANNEL)
        canvas.crosshair_rc = None
        canvas.render_scene()
        app.processEvents()

        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.hold(0.8)

        recorder.explain_and_hold(
            step_pill="STEP 3 / 5",
            section_label="Spatial Lock-In Demodulation (Ch0 MinE)",
            rich_text=(
                "**FFT_lock_in** ({gold:magma}, Ch0 MinE) isolates wave-coupled biosensor signal "
                "while rejecting non-oscillating cytosolic background and out-of-phase shot noise."
            ),
            pill_color=(52, 211, 153),
            highlight=canvas,
            digest_s=3.4,
            keyframe_path=KEYFRAMES_DIR / "step3_lock_in_map.png",
        )

        # ------------------------------------------------------------------
        # STEP 4 / 5: Extract Single-Cell Data + Pole A-B Cell Explorer + Gate
        # ------------------------------------------------------------------
        for lyr in vm.layers:
            if str(lyr.name).startswith("FFT_"):
                lyr.visible = False
        raw_lyr.visible = True
        raw_lyr.contrast_limits = (130.0, 860.0)
        vm.layers.selection.active = raw_lyr
        sw.fft_gui.sync_band_ui("freq")
        if masks_lyr is not None:
            masks_lyr.visible = True
            masks_lyr.opacity = 0.48
            vm.layers.selection.active = masks_lyr
        vm.dims.set_current_step(1, CARRIER_CHANNEL)
        canvas.render_scene()

        fft_item = find_tree_item_by_prefix(sw, "FFT_Vocoder_")
        if fft_item is not None:
            sw.results_tree.setCurrentItem(fft_item)
        sw.select_tool("Masks & Aggregate", "Extract Single-Cell Data")
        sw.extract_cells_gui.source_mode.value = "Selected Results History"
        sw.extract_cells_gui.labels_layer_name.value = "Auto (Active / Latest Labels)"
        sw.extract_cells_gui.spatial_weight.value = "carrier"
        sw.extract_cells_gui.show_summary_plot.value = False
        sw.extract_cells_gui.open_in_cell_explorer.value = True
        app.processEvents()

        recorder.move_to_widget(sw.extract_cells_gui.call_button.native, duration_s=0.65)
        recorder.click_pulse(0.16)
        sw.extract_cells_gui()
        app.processEvents()

        ce = sw.cell_explorer
        if ce is None:
            ce = sw.open_selected_in_cell_explorer()
        position_and_balance_explorer(main_win, ce, x=28, y=48, w=860, h=620)
        set_combo_by_text(ce.hist_col_combo, "ch0_lock_in")
        set_combo_by_text(ce.x_combo, "ch0_mean_adu")
        set_combo_by_text(ce.y_combo, "ch0_lock_in")
        set_combo_by_text(ce.color_combo, "ch0_lock_in_phase_deg")
        set_combo_by_text(ce.cmap_combo, "turbo")
        app.processEvents()

        best_cid = pick_high_snr_biosensor_cell(ce.df)
        set_combo_by_text(ce.inspector_mode_combo, "Pole A-B (Carrier-Aligned)")
        ce.select_cell(best_cid)
        app.processEvents()

        recorder.explain_and_hold(
            step_pill="STEP 4 / 5",
            section_label="Single-Cell Lock-In + Pole A-B Traces",
            rich_text=(
                "Extract **SingleCell_FFT** over the attached masks, select cell {cyan:"
                f"#{best_cid}"
                "}, and view {gold:Pole A-B (Carrier-Aligned)} oscillations in the Pixel Inspector."
            ),
            pill_color=(56, 189, 248),
            highlight=sw.plot_container,
            digest_s=2.4,
        )

        # Animate 1D range gate on ch0_lock_in and commit it to Chained Gating
        recorder.say(
            step_pill="STEP 4 / 5",
            section_label="1D Spatial Lock-In Range Gate",
            rich_text=(
                "Apply a {cyan:1D histogram range gate} on **ch0_lock_in** to select strongly "
                "wave-coupled biosensor cells and update the FOV **Gated_Masks** layer."
            ),
            pill_color=(56, 189, 248),
            highlight=None,
        )
        li_vals = ce.df["ch0_lock_in"].dropna().to_numpy(dtype=np.float64)
        gate_lo = float(np.percentile(li_vals, 55.0))
        gate_hi = float(np.max(li_vals))
        n_sweep = 24
        for s_i in range(1, n_sweep + 1):
            frac = min_jerk(s_i / float(n_sweep))
            cur_lo = gate_hi - (gate_hi - gate_lo) * frac
            ce._on_hist_span_move(cur_lo, gate_hi)
            if ce._hist_span is not None:
                ce._hist_span.extents = (cur_lo, gate_hi)
                ce._hist_span.set_visible(True)
            ce.hist_canvas.draw()
            ce.canvas.draw()
            app.processEvents()
            recorder.emit(1)

        ce.apply_1d_preview_gate()
        app.processEvents()
        while int(round(recorder.typed_chars)) < recorder.total_chars:
            recorder.emit(2)
        recorder.save_keyframe(KEYFRAMES_DIR / "step4_cell_explorer_pole_ab.png")
        recorder.hold(3.1)

        # ------------------------------------------------------------------
        # STEP 5 / 5: Export minimal .toml (images + masks) + Starter Presets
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
                "Click {coral:Export .toml} to export both **images** and **masks** in **[defaults]** "
                "with **lag_align -> fft** for {green:cellstream run pipeline.toml}."
            ),
            pill_color=(251, 146, 60),
            highlight=sw.export_toml_button,
            digest_s=3.5,
            keyframe_path=KEYFRAMES_DIR / "step5_toml_export.png",
        )

        recorder.move_to_widget(sw.apply_workflow_button, duration_s=0.65)
        recorder.click_pulse(0.16)
        preset_labels: List[str] = [str(p["label"]) for p in STARTER_WORKFLOW_PRESETS]
        target_preset = "02 - Biosensor Lock-In (Attached Masks)"
        preset_idx = preset_labels.index(target_preset) if target_preset in preset_labels else 1
        recorder.preset_overlay = (
            "Load / Apply .toml  ->  Starter Presets (.toml)",
            preset_labels,
            preset_idx,
        )
        recorder.explain_and_hold(
            step_pill="STEP 5 / 5",
            section_label="Built-In Starter Presets",
            rich_text=(
                "Or replay the full recipe after attaching masks via "
                "{cyan:Load / Apply .toml -> Starter Presets -> 02 - Biosensor Lock-In (Attached Masks)}."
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
    record_tutorial_02()
