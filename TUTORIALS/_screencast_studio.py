"""
Reusable 1920x1080 (30 fps, H.264 + subtle lo-fi AAC) offscreen screencast studio
for recording authentic `napari-cellstream` Base-Case tutorial walkthroughs.

Renders:
  - Live `SpectralWidget`, `QtLayerControlsContainer`, `QtLayerList`, `QtDims`,
    and any floating top-level Qt dialogs (`CellExplorerWidget`, `QMenu` dropdowns).
  - High-contrast `Image` + colored `Labels` layer compositing with cell contours.
  - Smooth minimum-jerk pointer trajectories, click feedback, and region highlights.
  - Bottom typewriter caption card with step indicator pills.
  - Syntax-highlighted `Export .toml` preview card showing the exact exported TOML
    and its matching `cellstream run` CLI command.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CONFIG_HOME", "/tmp/xdg_config")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Qt5Agg", force=True)
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Nimbus Sans", "Liberation Sans"]

from matplotlib import colormaps as mpl_cmaps
import napari
import napari.viewer
import numpy as np
from PIL import Image as PilImage, ImageDraw, ImageFont
from scipy import signal as sp_signal
from qtpy.QtCore import QPoint, Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from napari.components import ViewerModel
from napari._qt.containers import QtLayerList
from napari._qt.layer_controls.qt_layer_controls_container import QtLayerControlsContainer
from napari._qt.qt_resources import get_stylesheet
from napari._qt.widgets.qt_dims import QtDims

from napari_cellstream.spectral_analyzer import SpectralWidget

WIN_W, GUI_H = 1920, 968
BAR_H = 112
VID_W, VID_H = 1920, 1080
FPS = 30

FFMPEG_BIN = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")

FONT_REG_PATH = (
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"
    if Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf").exists()
    else "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"
)
FONT_BOLD_PATH = (
    "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"
    if Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf").exists()
    else "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"
)
FONT_MONO_PATH = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf").exists()
    else FONT_REG_PATH
)

RICH_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "plain": (208, 219, 234),
    "bold": (255, 255, 255),
    "cyan": (56, 189, 248),
    "gold": (251, 191, 36),
    "green": (52, 211, 153),
    "coral": (251, 146, 60),
}
_RICH_RE = re.compile(r"\{(cyan|gold|green|coral):([^}]+)\}|\*\*([^*]+)\*\*")


def min_jerk(u: float) -> float:
    """Smooth fifth-order minimum-jerk easing curve on [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _clamp_camera(zoom: float, crow: float, ccol: float, h: int, w: int) -> Tuple[float, float, float]:
    z = max(1.0, float(zoom))
    half_h = (0.5 * h) / z
    half_w = (0.5 * w) / z
    crow_c = max(half_h, min(h - half_h, float(crow)))
    ccol_c = max(half_w, min(w - half_w, float(ccol)))
    return z, crow_c, ccol_c


def parse_rich_spans(markup: str) -> List[Tuple[str, bool, str]]:
    """Parse `{color:text}` and `**bold**` spans into `(style, is_bold, text)` tuples."""
    spans: List[Tuple[str, bool, str]] = []
    pos = 0
    for m in _RICH_RE.finditer(markup):
        if m.start() > pos:
            spans.append(("plain", False, markup[pos : m.start()]))
        if m.group(1):
            spans.append((m.group(1), True, m.group(2)))
        else:
            spans.append(("bold", True, m.group(3)))
        pos = m.end()
    if pos < len(markup):
        spans.append(("plain", False, markup[pos:]))
    return spans


def layout_rich_lines(
    draw: ImageDraw.ImageDraw,
    markup: str,
    f_reg: ImageFont.FreeTypeFont,
    f_bold: ImageFont.FreeTypeFont,
    max_width: float,
) -> Tuple[List[List[Tuple[str, bool, str, float]]], int]:
    """Wrap inline-styled markup once onto fixed lines so typed text never reflows mid-animation."""
    words: List[Tuple[str, bool, str]] = []
    for style, is_bold, chunk in parse_rich_spans(markup):
        for piece in re.findall(r"\S+\s*|\s+", chunk):
            words.append((style, is_bold, piece))

    lines: List[List[Tuple[str, bool, str, float]]] = [[]]
    cur_w = 0.0
    for style, is_bold, piece in words:
        font = f_bold if is_bold else f_reg
        piece_clean = piece.lstrip(" ") if cur_w == 0.0 else piece
        w_trimmed = draw.textlength(piece_clean.rstrip(" "), font=font)
        w_full = draw.textlength(piece_clean, font=font)
        if lines[-1] and cur_w + w_trimmed > max_width:
            piece_clean = piece.lstrip(" ")
            w_full = draw.textlength(piece_clean, font=font)
            lines.append([])
            cur_w = 0.0
        if piece_clean:
            lines[-1].append((style, is_bold, piece_clean, w_full))
            cur_w += w_full

    total_chars = sum(len(tok[2]) for line in lines for tok in line)
    return lines, total_chars


def synthesize_lofi_wav(
    wav_path: Path,
    duration_s: float,
    sr: int = 44100,
    master_volume: float = 0.045,
) -> None:
    """Synthesize a calm, low-volume instrumental bed matched to the exact video duration."""
    rng = np.random.default_rng(42)
    n_samples = max(sr, int(round((duration_s + 0.35) * sr)))
    l_buf = np.zeros(n_samples, dtype=np.float64)
    r_buf = np.zeros(n_samples, dtype=np.float64)

    bpm = 76.0
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s

    def midi_to_hz(m: float) -> float:
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    progression = [
        ([53, 57, 60, 64, 67], 41),
        ([52, 55, 59, 62, 66], 40),
        ([50, 53, 57, 60, 64], 38),
        ([46, 53, 57, 60, 62], 34),
    ]

    def add_rhodes_chord(t0: float, dur: float, notes: List[int], amp: float = 0.22) -> None:
        i0 = int(round(t0 * sr))
        ln = int(round(min(dur + 0.55, (n_samples - i0) / float(sr)) * sr))
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        attack = 1.0 - np.exp(-tt / 0.018)
        env = attack * np.exp(-tt / (dur * 0.85))
        tine_env = attack * np.exp(-tt / 0.14)
        sig = np.zeros(ln, dtype=np.float64)
        for idx, m in enumerate(notes):
            f = midi_to_hz(m)
            det = 1.0 + (idx - 2) * 0.00045
            w = 2.0 * math.pi * f * det * tt
            sig += 0.72 * np.sin(w) + 0.20 * np.sin(2.0 * w) * tine_env / np.maximum(env, 1e-6) + 0.07 * np.sin(3.0 * w)
        sig = np.tanh(0.85 * sig / max(1, len(notes))) * env * amp
        l_buf[i0 : i0 + ln] += sig * (0.88 + 0.12 * np.sin(2.0 * math.pi * 1.9 * tt))
        r_buf[i0 : i0 + ln] += sig * (0.88 + 0.12 * np.sin(2.0 * math.pi * 1.9 * tt + 0.85))

    def add_bass(t0: float, dur: float, midi_note: int, amp: float = 0.24) -> None:
        i0 = int(round(t0 * sr))
        ln = min(int(round((dur + 0.15) * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-tt / 0.014)) * np.exp(-tt / (dur * 0.78))
        f = midi_to_hz(midi_note)
        sig = np.tanh(1.1 * (0.85 * np.sin(2.0 * math.pi * f * tt) + 0.25 * np.sin(4.0 * math.pi * f * tt))) * env * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_kick(t0: float, amp: float = 0.30) -> None:
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.28 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        f_inst = 46.0 + 72.0 * np.exp(-tt / 0.028)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
        env = (1.0 - np.exp(-tt / 0.003)) * np.exp(-tt / 0.095)
        sig = np.tanh(1.3 * np.sin(phase) * env) * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_snare(t0: float, amp: float = 0.15) -> None:
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.18 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        body = np.sin(2.0 * math.pi * (185.0 * np.exp(-tt / 0.05) + 125.0) * tt) * np.exp(-tt / 0.045)
        noise = rng.standard_normal(ln) * np.exp(-tt / 0.065)
        sos_sn = sp_signal.butter(2, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos")
        noise = sp_signal.sosfilt(sos_sn, noise)
        sig = (0.45 * body + 0.75 * noise) * amp
        l_buf[i0 : i0 + ln] += sig * 0.94
        r_buf[i0 : i0 + ln] += sig * 1.06

    total_bars = int(math.ceil(n_samples / (bar_s * sr))) + 1
    swing_off = 0.08 * beat_s
    for bar_idx in range(total_bars):
        bar_t = bar_idx * bar_s
        chord, bass_root = progression[bar_idx % len(progression)]
        add_rhodes_chord(bar_t, beat_s * 2.4, chord, amp=0.22)
        add_rhodes_chord(bar_t + 2.5 * beat_s + swing_off, beat_s * 1.5, chord, amp=0.14)
        add_bass(bar_t, beat_s * 1.3, bass_root, amp=0.24)
        add_bass(bar_t + 2.5 * beat_s + swing_off, beat_s * 1.0, bass_root, amp=0.20)
        add_kick(bar_t, amp=0.30)
        add_kick(bar_t + 2.5 * beat_s + swing_off, amp=0.25)
        add_snare(bar_t + 1.0 * beat_s, amp=0.15)
        add_snare(bar_t + 3.0 * beat_s, amp=0.16)

    sos_master = sp_signal.butter(3, 3400.0, btype="lowpass", fs=sr, output="sos")
    l_buf = sp_signal.sosfilt(sos_master, l_buf)
    r_buf = sp_signal.sosfilt(sos_master, r_buf)
    peak = max(1e-6, float(max(np.max(np.abs(l_buf)), np.max(np.abs(r_buf)))))
    gain = float(master_volume) / peak
    l_buf *= gain
    r_buf *= gain
    # Smooth fade in/out
    fade_n = min(n_samples // 6, int(1.2 * sr))
    if fade_n > 10:
        ramp = np.linspace(0.0, 1.0, fade_n)
        l_buf[:fade_n] *= ramp
        r_buf[:fade_n] *= ramp
        l_buf[-fade_n:] *= ramp[::-1]
        r_buf[-fade_n:] *= ramp[::-1]

    stereo = np.stack([l_buf, r_buf], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class SoftwareCanvasWidget(QLabel):
    """Software-composited napari 2D viewport supporting both Image and Labels layers."""

    def __init__(self, vm: ViewerModel, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.vm = vm
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #0b0e14;")
        self.setMinimumSize(420, 420)
        self.zoom = 1.0
        self.center_rc = (120.0, 120.0)
        self.src_hw = (240, 240)
        self.crosshair_rc: Optional[Tuple[int, int]] = None
        self._image_rect_in_self = (0, 0, 100, 100)
        self._crop_bounds = (0.0, 240.0, 0.0, 240.0)
        self._f_hud = ImageFont.truetype(FONT_BOLD_PATH, 14)
        # Precompute deterministic vibrant label palette (ID 0 -> transparent)
        rng = np.random.default_rng(12345)
        self._lbl_lut = rng.uniform(0.28, 0.98, size=(4096, 3)).astype(np.float32)
        self._lbl_lut[0] = 0.0

        self.vm.dims.events.current_step.connect(self.render_scene)
        self.vm.layers.events.inserted.connect(self._bind_new_layer)
        self.vm.layers.events.removed.connect(self.render_scene)
        self.vm.layers.selection.events.active.connect(self.render_scene)

    def set_camera(self, zoom: float, center_row: float, center_col: float) -> None:
        h, w = self.src_hw
        z, r_c, c_c = _clamp_camera(zoom, center_row, center_col, h, w)
        self.zoom = z
        self.center_rc = (r_c, c_c)
        self.render_scene()

    def _bind_new_layer(self, event: Any = None) -> None:
        layer = getattr(event, "value", None)
        if layer is not None:
            for ev_name in ("visible", "colormap", "contrast_limits", "opacity", "blending", "data"):
                ev = getattr(layer.events, ev_name, None)
                if ev is not None:
                    ev.connect(self.render_scene)
        self.render_scene()

    @staticmethod
    def _slice_layer(layer: Any, current_step: Tuple[int, ...]) -> Optional[np.ndarray]:
        arr = np.asarray(layer.data)
        is_rgb = bool(getattr(layer, "rgb", False))
        n_non_rgb = arr.ndim - 1 if is_rgb else arr.ndim
        if n_non_rgb <= 2:
            return arr
        n_lead = n_non_rgb - 2
        lead_steps = current_step[-n_non_rgb:-2] if len(current_step) >= n_non_rgb else (0,) * n_lead
        idx = []
        for ax_i, st_val in enumerate(lead_steps):
            dim_sz = max(1, arr.shape[ax_i])
            idx.append(min(max(0, int(st_val)), dim_sz - 1))
        return np.asarray(arr[tuple(idx)])

    @staticmethod
    def _colormap_lookup(norm: np.ndarray, cmap_name: str) -> np.ndarray:
        name = str(cmap_name).lower().replace("_", " ")
        mapping = {
            "gray": "gray",
            "viridis": "viridis",
            "magma": "magma",
            "inferno": "inferno",
            "turbo": "turbo",
            "plasma": "plasma",
            "cividis": "cividis",
            "twilight": "twilight",
            "coolwarm": "coolwarm",
        }
        mpl_name = mapping.get(name, "gray")
        try:
            cm = mpl_cmaps.get_cmap(mpl_name)
        except Exception:
            cm = mpl_cmaps.get_cmap("gray")
        return np.asarray(cm(np.clip(norm, 0.0, 1.0))[..., :3], dtype=np.float32)

    def render_scene(self, event: Any = None) -> None:
        vw = max(2, self.width())
        vh = max(2, self.height())
        step = tuple(int(x) for x in self.vm.dims.current_step)

        canvas_rgb: Optional[np.ndarray] = None
        src_h, src_w = self.src_hw
        for layer in self.vm.layers:
            if not getattr(layer, "visible", True):
                continue
            if isinstance(layer, napari.layers.Image):
                slc = self._slice_layer(layer, step)
                if slc is None or slc.ndim < 2:
                    continue
                src_h, src_w = int(slc.shape[0]), int(slc.shape[1])
                self.src_hw = (src_h, src_w)
                op = float(getattr(layer, "opacity", 1.0))
                blend = str(getattr(layer, "blending", "translucent_no_depth")).lower()

                if getattr(layer, "rgb", False) and slc.ndim == 3 and slc.shape[-1] in (3, 4):
                    layer_rgb = np.clip(slc[..., :3].astype(np.float32), 0.0, 1.0)
                    if layer_rgb.max() > 1.5:
                        layer_rgb = np.clip(layer_rgb / 255.0, 0.0, 1.0)
                else:
                    arr2 = np.nan_to_num(slc.astype(np.float32), nan=0.0)
                    cl = getattr(layer, "contrast_limits", None)
                    if cl is not None and len(cl) == 2 and float(cl[1]) > float(cl[0]):
                        lo, hi = float(cl[0]), float(cl[1])
                    else:
                        lo, hi = float(np.percentile(arr2, 1.0)), float(np.percentile(arr2, 99.6))
                        if hi <= lo:
                            hi = lo + 1.0
                    norm = np.clip((arr2 - lo) / (hi - lo), 0.0, 1.0)
                    cmap_obj = getattr(layer, "colormap", None)
                    cmap_name = getattr(cmap_obj, "name", str(cmap_obj or "gray"))
                    layer_rgb = self._colormap_lookup(norm, cmap_name)

                if canvas_rgb is None or canvas_rgb.shape[:2] != layer_rgb.shape[:2]:
                    canvas_rgb = layer_rgb * (1.0 if blend == "opaque" else op)
                elif blend == "opaque":
                    canvas_rgb = layer_rgb
                elif blend == "additive":
                    canvas_rgb = np.clip(canvas_rgb + layer_rgb * op, 0.0, 1.0)
                else:
                    canvas_rgb = np.clip(canvas_rgb * (1.0 - op) + layer_rgb * op, 0.0, 1.0)

            elif isinstance(layer, napari.layers.Labels):
                slc = self._slice_layer(layer, step)
                if slc is None or slc.ndim != 2:
                    continue
                lbl_i = np.asarray(slc, dtype=np.int64)
                if canvas_rgb is None:
                    src_h, src_w = int(lbl_i.shape[0]), int(lbl_i.shape[1])
                    self.src_hw = (src_h, src_w)
                    canvas_rgb = np.full((src_h, src_w, 3), 0.05, dtype=np.float32)
                if lbl_i.shape[:2] != canvas_rgb.shape[:2]:
                    continue
                fg = lbl_i > 0
                if not np.any(fg):
                    continue
                op = min(0.72, float(getattr(layer, "opacity", 0.55)))
                is_highlight = "highlight" in str(layer.name).lower()
                if is_highlight:
                    col = np.array([0.0, 0.92, 1.0], dtype=np.float32)
                    # Draw bright ring contour for highlighted cell
                    edge = fg & (
                        (np.roll(lbl_i, 1, axis=0) != lbl_i)
                        | (np.roll(lbl_i, -1, axis=0) != lbl_i)
                        | (np.roll(lbl_i, 1, axis=1) != lbl_i)
                        | (np.roll(lbl_i, -1, axis=1) != lbl_i)
                    )
                    canvas_rgb[fg] = np.clip(canvas_rgb[fg] * 0.65 + col * 0.35, 0.0, 1.0)
                    canvas_rgb[edge] = col
                else:
                    cols = self._lbl_lut[lbl_i % len(self._lbl_lut)]
                    canvas_rgb[fg] = np.clip(canvas_rgb[fg] * (1.0 - op) + cols[fg] * op, 0.0, 1.0)

        if canvas_rgb is None:
            canvas_rgb = np.full((src_h, src_w, 3), 0.05, dtype=np.float32)

        z, crow, ccol = _clamp_camera(self.zoom, self.center_rc[0], self.center_rc[1], src_h, src_w)
        half_h = (0.5 * src_h) / z
        half_w = (0.5 * src_w) / z
        r0, r1 = crow - half_h, crow + half_h
        c0, c1 = ccol - half_w, ccol + half_w
        self._crop_bounds = (r0, r1, c0, c1)

        pil_img = PilImage.fromarray((np.clip(canvas_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        pad = 24
        side = max(128, min(vw - 2 * pad, vh - 2 * pad))
        resamp = PilImage.Resampling.NEAREST if z >= 2.2 else PilImage.Resampling.BILINEAR
        pil_scaled = pil_img.resize((side, side), resample=resamp, box=(c0, r0, c1, r1))

        bg = PilImage.new("RGB", (vw, vh), (11, 14, 20))
        ox = (vw - side) // 2
        oy = (vh - side) // 2
        bg.paste(pil_scaled, (ox, oy))
        self._image_rect_in_self = (ox, oy, side, side)

        draw = ImageDraw.Draw(bg)
        draw.rectangle([ox - 1, oy - 1, ox + side + 1, oy + side + 1], outline=(56, 72, 98), width=2)

        if self.crosshair_rc is not None:
            r_px, c_px = self.crosshair_rc
            if c0 <= c_px + 0.5 <= c1 and r0 <= r_px + 0.5 <= r1:
                cx = ox + int(round(((c_px + 0.5) - c0) / (c1 - c0) * side))
                cy = oy + int(round(((r_px + 0.5) - r0) / (r1 - r0) * side))
                draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(0, 229, 255), width=2)
                draw.line([cx - 19, cy, cx - 6, cy], fill=(0, 229, 255), width=2)
                draw.line([cx + 6, cy, cx + 19, cy], fill=(0, 229, 255), width=2)
                draw.line([cx, cy - 19, cx, cy - 6], fill=(0, 229, 255), width=2)
                draw.line([cx, cy + 6, cx, cy + 19], fill=(0, 229, 255), width=2)

        active = self.vm.layers.selection.active
        lbl_str = f"Layer: {active.name}" if active is not None else "No active layer"
        step_str = f"Step: {step}"
        zoom_str = f"   |   Zoom: {z:.1f}x" if z > 1.05 else ""
        hud_txt = f"{lbl_str}   |   {step_str}{zoom_str}"
        tw = draw.textlength(hud_txt, font=self._f_hud)
        draw.rounded_rectangle([14, 12, int(36 + tw), 39], radius=6, fill=(18, 24, 36))
        draw.text((25, 17), hud_txt, font=self._f_hud, fill=(214, 226, 242))

        buf = np.asarray(bg, dtype=np.uint8)
        qimg = QImage(buf.data, vw, vh, 3 * vw, QImage.Format_RGB888).copy()
        self.setPixmap(QPixmap.fromImage(qimg))

    def pixel_pos_in_parent(self, parent_widget: QWidget, row: float, col: float) -> Tuple[float, float]:
        """Map an image pixel `(row, col)` to coordinates in `parent_widget`."""
        ox, oy, side, _ = self._image_rect_in_self
        r0, r1, c0, c1 = self._crop_bounds
        lx = ox + ((col + 0.5) - c0) / max(1e-6, (c1 - c0)) * side
        ly = oy + ((row + 0.5) - r0) / max(1e-6, (r1 - r0)) * side
        pt = self.mapTo(parent_widget, self.rect().topLeft())
        return float(pt.x() + lx), float(pt.y() + ly)


class TutorialRecorder:
    """Offscreen 1920x1080 Qt frame capture, cursor animation, typewriter captioning, and TOML card overlay."""

    def __init__(self, app: QApplication, main_win: QMainWindow, out_video_mp4: Path, total_steps: int = 5) -> None:
        self.app = app
        self.main_win = main_win
        self.out_video_mp4 = out_video_mp4
        self.total_steps = max(1, int(total_steps))
        self.cursor_xy = [880.0, 480.0]
        self.cursor_kind = "arrow"
        self.cursor_pressed = False
        self.cursor_badge: Optional[str] = None
        self.frame_idx = 0

        self.step_pill = f"STEP 1 / {self.total_steps}"
        self.section_label = ""
        self.pill_color = (56, 189, 248)
        self.highlight_widget: Optional[QWidget] = None
        self.highlight_rect: Optional[Tuple[int, int, int, int]] = None
        self.toml_overlay: Optional[Tuple[str, str, str]] = None
        self.preset_overlay: Optional[Tuple[str, List[str], int]] = None

        self.f_pill = ImageFont.truetype(FONT_BOLD_PATH, 13)
        self.f_sec = ImageFont.truetype(FONT_BOLD_PATH, 14)
        self.f_body = ImageFont.truetype(FONT_REG_PATH, 21)
        self.f_body_b = ImageFont.truetype(FONT_BOLD_PATH, 21)
        self.f_tag = ImageFont.truetype(FONT_BOLD_PATH, 13)
        self.f_mono = ImageFont.truetype(FONT_MONO_PATH, 15)
        self.f_card_hdr = ImageFont.truetype(FONT_BOLD_PATH, 16)

        self.rich_markup = ""
        self.wrapped_lines: List[List[Tuple[str, bool, str, float]]] = []
        self.total_chars = 0
        self.typed_chars = 0.0
        self.pause_frames = 0
        self.chars_per_frame = 2.4

        self._measure_draw = ImageDraw.Draw(PilImage.new("RGB", (64, 64)))
        self.arrow_rgba = self._build_arrow_sprite()
        self.last_composed: Optional[PilImage.Image] = None

        cmd = [
            FFMPEG_BIN,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{VID_W}x{VID_H}",
            "-r", str(FPS),
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "19",
            "-pix_fmt", "yuv420p",
            str(self.out_video_mp4),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    @staticmethod
    def _build_arrow_sprite() -> PilImage.Image:
        s = 2
        w, h = 28 * s, 36 * s
        canvas = PilImage.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        pts = [(2, 2), (2, 24), (7, 19), (12, 29), (15, 27), (10, 17), (17, 17)]
        pts_s = [(x * s, y * s) for x, y in pts]
        pts_sh = [(x * s + 3, y * s + 4) for x, y in pts]
        d.polygon(pts_sh, fill=(0, 0, 0, 115))
        d.polygon(pts_s, fill=(255, 255, 255, 255))
        for i in range(len(pts_s)):
            p0 = pts_s[i]
            p1 = pts_s[(i + 1) % len(pts_s)]
            d.line([p0, p1], fill=(15, 23, 42, 255), width=2 * s - 1)
        d.polygon(pts_s, fill=(255, 255, 255, 255))
        return canvas.resize((28, 36), resample=PilImage.Resampling.LANCZOS)

    def say(
        self,
        step_pill: str,
        section_label: str,
        rich_text: str,
        pill_color: Tuple[int, int, int] = (56, 189, 248),
        highlight: Optional[QWidget] = None,
        highlight_rect: Optional[Tuple[int, int, int, int]] = None,
        cursor_badge: Optional[str] = None,
    ) -> None:
        self.step_pill = step_pill
        self.section_label = section_label
        self.pill_color = pill_color
        self.highlight_widget = highlight
        self.highlight_rect = highlight_rect
        self.cursor_badge = cursor_badge
        self.rich_markup = rich_text
        self.wrapped_lines, self.total_chars = layout_rich_lines(
            self._measure_draw, rich_text, self.f_body, self.f_body_b, max_width=VID_W - 76
        )
        self.typed_chars = 0.0
        self.pause_frames = 0

    def explain_and_hold(
        self,
        step_pill: str,
        section_label: str,
        rich_text: str,
        pill_color: Tuple[int, int, int] = (56, 189, 248),
        highlight: Optional[QWidget] = None,
        highlight_rect: Optional[Tuple[int, int, int, int]] = None,
        digest_s: float = 1.6,
        keyframe_path: Optional[Path] = None,
    ) -> None:
        self.say(
            step_pill=step_pill,
            section_label=section_label,
            rich_text=rich_text,
            pill_color=pill_color,
            highlight=highlight,
            highlight_rect=highlight_rect,
        )
        while int(round(self.typed_chars)) < self.total_chars:
            self.emit(2)
        if keyframe_path is not None and self.last_composed is not None:
            keyframe_path.parent.mkdir(parents=True, exist_ok=True)
            self.last_composed.save(str(keyframe_path))
        self.hold(digest_s)

    def widget_center(self, w: QWidget) -> Tuple[float, float]:
        tl = w.mapTo(self.main_win, w.rect().topLeft())
        return float(tl.x() + w.width() * 0.5), float(tl.y() + w.height() * 0.5)

    def move_to(self, x: float, y: float, duration_s: float = 0.55) -> None:
        n = max(4, int(round(duration_s * FPS)))
        x0, y0 = self.cursor_xy
        for i in range(1, n + 1):
            t = min_jerk(i / float(n))
            self.cursor_xy = [x0 + (x - x0) * t, y0 + (y - y0) * t]
            self.emit(1)

    def move_to_widget(self, w: QWidget, duration_s: float = 0.55) -> None:
        tx, ty = self.widget_center(w)
        self.move_to(tx, ty, duration_s=duration_s)

    def click_pulse(self, hold_s: float = 0.14) -> None:
        self.cursor_pressed = True
        self.emit(max(2, int(round(hold_s * FPS))))
        self.cursor_pressed = False
        self.emit(2)

    def hold(self, seconds: float) -> None:
        self.emit(max(1, int(round(seconds * FPS))))

    def save_keyframe(self, out_path: Path) -> None:
        if self.last_composed is None:
            self.emit(1)
        assert self.last_composed is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_composed.save(str(out_path))

    @staticmethod
    def _qimage_to_pil(qimg: QImage) -> PilImage.Image:
        img = qimg.convertToFormat(QImage.Format_RGBA8888)
        w, h = img.width(), img.height()
        ptr = img.bits()
        nbytes = img.sizeInBytes() if hasattr(img, "sizeInBytes") else img.byteCount()
        if hasattr(ptr, "setsize"):
            ptr.setsize(nbytes)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))[..., :3]
        return PilImage.fromarray(arr.copy(), mode="RGB")

    def _grab_gui_pil(self) -> PilImage.Image:
        self.app.processEvents()
        gui_img = self._qimage_to_pil(self.main_win.grab().toImage())
        if gui_img.size != (WIN_W, GUI_H):
            gui_img = gui_img.resize((WIN_W, GUI_H), resample=PilImage.Resampling.BILINEAR)

        main_g = self.main_win.mapToGlobal(QPoint(0, 0))
        for w in self.app.topLevelWidgets():
            if w is self.main_win or not w.isVisible():
                continue
            if w.width() < 20 or w.height() < 20:
                continue
            try:
                pop_pil = self._qimage_to_pil(w.grab().toImage())
                wg = w.mapToGlobal(QPoint(0, 0))
                px = max(8, min(WIN_W - pop_pil.width - 8, int(wg.x() - main_g.x())))
                py = max(8, min(GUI_H - pop_pil.height - 8, int(wg.y() - main_g.y())))
                gui_img.paste(pop_pil, (px, py))
                d = ImageDraw.Draw(gui_img)
                d.rectangle([px, py, px + pop_pil.width - 1, py + pop_pil.height - 1], outline=(82, 108, 148), width=2)
            except Exception:
                pass
        return gui_img

    def _draw_toml_overlay(self, frame: PilImage.Image) -> None:
        if self.toml_overlay is None:
            return
        title, toml_text, cli_cmd = self.toml_overlay
        draw = ImageDraw.Draw(frame)
        x0, y0, x1, y1 = 28, 56, 860, 880
        draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(13, 19, 31), outline=(56, 189, 248), width=2)
        draw.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y0 + 42], radius=10, fill=(22, 33, 52))
        draw.text((x0 + 18, y0 + 11), title, font=self.f_card_hdr, fill=(241, 245, 249))

        cur_y = y0 + 56
        for raw_ln in toml_text.splitlines()[:32]:
            ln = raw_ln[:86]
            s = ln.strip()
            if s.startswith("#"):
                col = (130, 152, 178)
            elif s.startswith("["):
                col = (56, 189, 248)
            elif "=" in ln:
                k_part, v_part = ln.split("=", 1)
                draw.text((x0 + 20, cur_y), k_part + "=", font=self.f_mono, fill=(186, 230, 253))
                kw = draw.textlength(k_part + "=", font=self.f_mono)
                v_col = (52, 211, 153) if '"' in v_part else (251, 191, 36)
                draw.text((x0 + 20 + kw, cur_y), v_part, font=self.f_mono, fill=v_col)
                cur_y += 22
                continue
            else:
                col = (203, 213, 225)
            draw.text((x0 + 20, cur_y), ln, font=self.f_mono, fill=col)
            cur_y += 22

        # Bottom CLI execution bar
        bar_y0 = y1 - 68
        draw.rounded_rectangle([x0 + 14, bar_y0, x1 - 14, y1 - 14], radius=8, fill=(19, 34, 54), outline=(52, 211, 153), width=1)
        draw.text((x0 + 28, bar_y0 + 10), "CLI batch execution (identical workflow):", font=self.f_pill, fill=(148, 163, 184))
        draw.text((x0 + 28, bar_y0 + 29), f"$  {cli_cmd}", font=self.f_mono, fill=(52, 211, 153))

    def _draw_preset_overlay(self, frame: PilImage.Image) -> None:
        if self.preset_overlay is None:
            return
        header_txt, items, selected_idx = self.preset_overlay
        draw = ImageDraw.Draw(frame)
        x0, y0, x1, y1 = 1040, 520, 1590, 560 + len(items) * 34 + 20
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(16, 24, 38), outline=(56, 189, 248), width=2)
        draw.text((x0 + 16, y0 + 12), header_txt, font=self.f_sec, fill=(148, 163, 184))
        for i, label in enumerate(items):
            ry0 = y0 + 42 + i * 34
            if i == selected_idx:
                draw.rounded_rectangle([x0 + 8, ry0 - 3, x1 - 8, ry0 + 27], radius=6, fill=(30, 58, 92), outline=(56, 189, 248), width=1)
                col = (255, 255, 255)
            else:
                col = (203, 213, 225)
            draw.text((x0 + 20, ry0 + 3), label, font=self.f_sec, fill=col)

    def _draw_overlays_and_dialogue(self, frame: PilImage.Image) -> None:
        self._draw_toml_overlay(frame)
        self._draw_preset_overlay(frame)
        draw = ImageDraw.Draw(frame)

        if self.highlight_rect is not None:
            x0, y0, x1, y1 = self.highlight_rect
            draw.rounded_rectangle([max(2, x0), max(2, y0), min(WIN_W - 3, x1), min(GUI_H - 3, y1)], radius=8, outline=self.pill_color, width=3)
        elif self.highlight_widget is not None and self.highlight_widget.isVisible():
            tl = self.highlight_widget.mapTo(self.main_win, self.highlight_widget.rect().topLeft())
            x0, y0 = max(2, tl.x() - 3), max(2, tl.y() - 3)
            x1 = min(WIN_W - 3, tl.x() + self.highlight_widget.width() + 3)
            y1 = min(GUI_H - 3, tl.y() + self.highlight_widget.height() + 3)
            anc = self.highlight_widget.parentWidget()
            while anc is not None:
                if isinstance(anc, QScrollArea):
                    vp = anc.viewport()
                    vtl = vp.mapTo(self.main_win, vp.rect().topLeft())
                    x0 = max(x0, vtl.x())
                    y0 = max(y0, vtl.y())
                    x1 = min(x1, vtl.x() + vp.width())
                    y1 = min(y1, vtl.y() + vp.height())
                anc = anc.parentWidget()
            if x1 > x0 + 8 and y1 > y0 + 8:
                draw.rounded_rectangle([x0, y0, x1, y1], radius=8, outline=self.pill_color, width=3)

        cx = int(round(self.cursor_xy[0])) + (1 if self.cursor_pressed else 0)
        cy = int(round(self.cursor_xy[1])) + (1 if self.cursor_pressed else 0)
        frame.paste(self.arrow_rgba, (cx - 2, cy - 2), self.arrow_rgba)

        # Bottom dialogue panel
        fy = GUI_H
        draw.rectangle([0, fy, VID_W, VID_H], fill=(10, 15, 25))
        box_x0, box_y0, box_x1, box_y1 = 18, fy + 8, VID_W - 18, VID_H - 8
        draw.rounded_rectangle([box_x0, box_y0, box_x1, box_y1], radius=10, fill=(16, 24, 39), outline=(48, 68, 98), width=2)

        pw = int(draw.textlength(self.step_pill, font=self.f_pill)) + 24
        draw.rounded_rectangle([box_x0 + 18, box_y0 + 10, box_x0 + 18 + pw, box_y0 + 34], radius=5, fill=self.pill_color)
        draw.text((box_x0 + 30, box_y0 + 14), self.step_pill, font=self.f_pill, fill=(10, 14, 22))
        if self.section_label:
            draw.text((box_x0 + 18 + pw + 14, box_y0 + 14), self.section_label, font=self.f_sec, fill=(148, 163, 184))

        cur_step = 0
        if "STEP " in self.step_pill:
            try:
                cur_step = int(self.step_pill.split()[1].split("/")[0])
            except Exception:
                cur_step = 0
        if cur_step > 0:
            for d_i in range(1, self.total_steps + 1):
                dcx = box_x1 - (self.total_steps - d_i + 1) * 22 - 14
                dcy = box_y0 + 22
                col_d = (56, 189, 248) if d_i < cur_step else (self.pill_color if d_i == cur_step else (44, 58, 82))
                draw.ellipse([dcx - 4, dcy - 4, dcx + 4, dcy + 4], fill=col_d)

        chars_left = int(round(self.typed_chars))
        last_xy = (float(box_x0 + 18), float(box_y0 + 43))
        for row_i, line_toks in enumerate(self.wrapped_lines[:2]):
            lx = float(box_x0 + 18)
            ly = float(box_y0 + 42 + row_i * 27)
            for style, is_bold, tok_txt, _ in line_toks:
                if chars_left <= 0:
                    break
                shown = tok_txt[:chars_left]
                chars_left -= len(shown)
                fn = self.f_body_b if is_bold else self.f_body
                draw.text((lx, ly), shown, font=fn, fill=RICH_PALETTE[style])
                adv = draw.textlength(shown, font=fn)
                if shown.strip():
                    last_xy = (lx + draw.textlength(shown.rstrip(" "), font=fn), ly)
                lx += adv

        if int(round(self.typed_chars)) < self.total_chars:
            if (self.frame_idx // 4) % 2 == 0:
                draw.rectangle([last_xy[0] + 3, last_xy[1] + 4, last_xy[0] + 5, last_xy[1] + 22], fill=self.pill_color)

    def _advance_typewriter(self) -> None:
        if int(round(self.typed_chars)) >= self.total_chars:
            return
        if self.pause_frames > 0:
            self.pause_frames -= 1
            return
        prev_idx = int(round(self.typed_chars))
        self.typed_chars = min(float(self.total_chars), self.typed_chars + self.chars_per_frame)
        new_idx = int(round(self.typed_chars))
        flat_txt = "".join(tok[2] for ln in self.wrapped_lines for tok in ln)
        seg = flat_txt[prev_idx:new_idx]
        if any(ch in seg for ch in (":", ".", ",")):
            self.pause_frames = 2

    def emit(self, n_frames: int = 1) -> None:
        assert self.proc.stdin is not None
        for _ in range(max(1, int(n_frames))):
            self._advance_typewriter()
            gui_pil = self._grab_gui_pil()
            frame = PilImage.new("RGB", (VID_W, VID_H), (10, 15, 25))
            frame.paste(gui_pil, (0, 0))
            self._draw_overlays_and_dialogue(frame)
            self.last_composed = frame
            self.proc.stdin.write(frame.tobytes())
            self.frame_idx += 1

    def finalize_with_audio(self, final_mp4: Path) -> Path:
        """Close the ffmpeg video pipe and mux a quiet instrumental audio track into `final_mp4`."""
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            err = self.proc.stderr.read().decode("utf-8", errors="ignore") if self.proc.stderr else ""
            raise RuntimeError(f"ffmpeg encoding failed (code {ret}): {err[:400]}")

        duration_s = max(1.0, self.frame_idx / float(FPS))
        wav_p = Path(tempfile.gettempdir()) / f"{final_mp4.stem}_lofi.wav"
        synthesize_lofi_wav(wav_p, duration_s=duration_s)
        final_mp4.parent.mkdir(parents=True, exist_ok=True)
        mux_cmd = [
            FFMPEG_BIN,
            "-y",
            "-i", str(self.out_video_mp4),
            "-i", str(wav_p),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            str(final_mp4),
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.out_video_mp4.unlink(missing_ok=True)
            wav_p.unlink(missing_ok=True)
        except Exception:
            pass
        return final_mp4


def build_napari_studio(
    title: str,
    use_gpu: bool = False,
) -> Tuple[QApplication, QMainWindow, ViewerModel, SoftwareCanvasWidget, SpectralWidget]:
    """Create a headless 1920x968 napari-like main window hosting a live `SpectralWidget`."""
    app = QApplication.instance() or QApplication(sys.argv)
    try:
        app.setStyleSheet(get_stylesheet("dark"))
    except Exception:
        pass

    vm = ViewerModel()
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm

    main_win = QMainWindow()
    main_win.setWindowTitle(title)
    main_win.setFixedSize(WIN_W, GUI_H)

    root = QWidget()
    root_lay = QHBoxLayout(root)
    root_lay.setContentsMargins(6, 6, 6, 6)
    root_lay.setSpacing(6)

    # Left napari panel (layer controls + layer list)
    left_panel = QWidget()
    left_panel.setFixedWidth(250)
    left_lay = QVBoxLayout(left_panel)
    left_lay.setContentsMargins(0, 0, 0, 0)
    left_lay.setSpacing(6)
    try:
        lc = QtLayerControlsContainer(vm)
        lc.setMaximumHeight(290)
        left_lay.addWidget(lc)
    except Exception:
        pass
    ll = QtLayerList(vm.layers)
    left_lay.addWidget(ll, 1)

    # Center viewport + dims sliders
    center_panel = QWidget()
    center_lay = QVBoxLayout(center_panel)
    center_lay.setContentsMargins(0, 0, 0, 0)
    center_lay.setSpacing(4)
    canvas = SoftwareCanvasWidget(vm)
    center_lay.addWidget(canvas, 1)
    dims_w = QtDims(vm.dims)
    center_lay.addWidget(dims_w, 0)

    # Right dock: live SpectralWidget
    sw = SpectralWidget(vm, use_gpu=use_gpu)
    sw.setMinimumWidth(860)

    splitter = QSplitter(Qt.Horizontal)
    splitter.addWidget(left_panel)
    splitter.addWidget(center_panel)
    splitter.addWidget(sw)
    splitter.setSizes([250, 740, 910])

    root_lay.addWidget(splitter)
    main_win.setCentralWidget(root)
    main_win.show()
    app.processEvents()
    return app, main_win, vm, canvas, sw


def await_condition(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 120.0) -> None:
    """Spin Qt events cleanly until an asynchronous `@thread_worker` completes."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents()
        if predicate():
            app.processEvents()
            return
        time.sleep(0.025)
    raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for GUI worker completion")
