"""
Record a 1920x1080 (30 fps, H.264 + 5% lo-fi hip-hop AAC) Call-and-Response
screencast tutorial driving the real napari-cellstream GUI on the registered
stimulus-response dataset `timeseries_for_cwt.tif`:

  Step 1: Load 3-channel dataset -> compare constitutive Channel 0 (minD carrier)
          vs. quiescent-then-activated Channel 2 (PKA data line) in grayscale.
  Step 2: Shift+Click clean pixel (131, 98) in Cell 6 -> inspect Time, FFT
          (~70 mHz shared peak), and default CWT (gmw, beta=60) onset smearing.
  Step 3: Lower wavelet beta (60 -> 6) in Spectrum Settings to sharpen temporal
          responsiveness right at agonist addition (~frame 61).
  Step 4: Run GPU carrier-locked CWT (carrier_channel=0, scales 30–90, beta=6).
  Step 5: Inspect constitutive carrier vs. agonist-induced PKA power, then build
          an additive cyan (minD) + magenta (PKA) dual-channel movie via Results History.
  Step 6: Export CWT_Result_1 via Write to Zarr for downstream single-cell analysis.
"""

from __future__ import annotations

import gc
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import warnings

os.environ["SSQ_GPU"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("XDG_CONFIG_HOME", "/tmp/xdg_config")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

warnings.filterwarnings("ignore")

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO_CS = TUTORIAL_DIR.parent.parent
REPO_NAP = REPO_CS.parent / "napari-cellstream"
for p in (REPO_CS, REPO_NAP):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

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
import torch
from qtpy.QtCore import QPoint, Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from napari.components import ViewerModel
from napari._qt.containers import QtLayerList
from napari._qt.layer_controls.qt_layer_controls_container import QtLayerControlsContainer
from napari._qt.qt_resources import get_stylesheet
from napari._qt.widgets.qt_dims import QtDims
from napari._qt.widgets.qt_viewer_buttons import QtLayerButtons

import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._stft_widget as stft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
import napari_cellstream.spectral_analyzer as spectral_mod
from napari_cellstream.spectral_analyzer import SpectralWidget

DATA_PATH = str(
    (TUTORIAL_DIR / "timeseries_for_cwt.tif")
    if (TUTORIAL_DIR / "timeseries_for_cwt.tif").exists()
    else (REPO_CS / "examples/cwt/timeseries_for_cwt.tif")
)
OUT_DIR = TUTORIAL_DIR / "outputs"
SCRATCH_DIR = OUT_DIR / "keyframes"
ZARR_OUT_PATH = OUT_DIR / "cwt_stimulus_result.zarr"
OUT_MP4 = TUTORIAL_DIR / "tutorial_02_stimulus_coupled_cwt.mp4"

TMP_DIR = Path(tempfile.gettempdir())
TMP_VIDEO_MP4 = TMP_DIR / "tutorial_02_video_only.mp4"
TMP_AUDIO_WAV = TMP_DIR / "tutorial_02_lofi.wav"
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

WIN_W, GUI_H = 1920, 968
BAR_H = 112
VID_W, VID_H = 1920, 1080
FPS = 30

# Verified spike-free agonist responder pixel in Cell 6 (20.1x PKA jump at frame ~61, steady 70.3 mHz minD carrier)
TARGET_ROW, TARGET_COL = 131, 98
ZOOM_CENTER_ROW, ZOOM_CENTER_COL = 118.0, 92.0
FULL_CENTER_ROW, FULL_CENTER_COL = 96.0, 91.5

RICH_PALETTE = {
    "plain": (208, 219, 234),
    "bold": (255, 255, 255),
    "cyan": (56, 189, 248),
    "gold": (251, 191, 36),
    "green": (52, 211, 153),
    "coral": (251, 146, 60),
}
_RICH_RE = re.compile(r"\{(cyan|gold|green|coral):([^}]+)\}|\*\*([^*]+)\*\*")


def min_jerk(u: float) -> float:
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
    spans: List[Tuple[str, bool, str]] = []
    pos = 0
    for m in _RICH_RE.finditer(markup):
        if m.start() > pos:
            spans.append(("plain", False, markup[pos:m.start()]))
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
    """Wrap inline-styled markup once onto fixed lines so typed characters never reflow mid-animation."""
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


def synthesize_lofi_hiphop_wav(
    wav_path: Path,
    duration_s: float,
    sr: int = 44100,
    master_volume: float = 0.05,
):
    """
    Generate an original, royalty-free chill lo-fi hip-hop instrumental bed (74 BPM swung Rhodes
    chords in Eb major / C minor, warm sub bass, soft dusty boom-bap drums) at 5% volume.
    """
    rng = np.random.default_rng(108)
    n_samples = max(sr, int(round((duration_s + 0.35) * sr)))
    l_buf = np.zeros(n_samples, dtype=np.float64)
    r_buf = np.zeros(n_samples, dtype=np.float64)

    bpm = 74.0
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s

    def midi_to_hz(m: float) -> float:
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    # Warm late-night Eb major / C minor 9th loop: Ebmaj9 -> Dm7 -> Cm9 -> Abmaj9
    progression = [
        ([51, 55, 58, 62, 65], 39),  # Ebmaj9, bass Eb2
        ([50, 53, 57, 60, 64], 38),  # Dm9, bass D2
        ([48, 55, 58, 62, 63], 36),  # Cm9, bass C2
        ([44, 51, 55, 58, 60], 32),  # Abmaj9, bass Ab1
    ]

    def add_rhodes_chord(t0: float, dur: float, notes: List[int], amp: float = 0.22):
        i0 = int(round(t0 * sr))
        ln = int(round(min(dur + 0.55, (n_samples - i0) / float(sr)) * sr))
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        attack = 1.0 - np.exp(-tt / 0.020)
        env = attack * np.exp(-tt / (dur * 0.88))
        tine_env = attack * np.exp(-tt / 0.14)
        sig = np.zeros(ln, dtype=np.float64)
        for idx, m in enumerate(notes):
            f = midi_to_hz(m)
            det = 1.0 + (idx - 2) * 0.00045
            w = 2.0 * math.pi * f * det * tt
            sig += (0.72 * np.sin(w) + 0.19 * np.sin(2.0 * w) * tine_env / np.maximum(env, 1e-6) + 0.07 * np.sin(3.0 * w))
        sig = np.tanh(0.85 * sig / max(1, len(notes))) * env * amp
        lfo_l = 0.88 + 0.12 * np.sin(2.0 * math.pi * 1.7 * tt)
        lfo_r = 0.88 + 0.12 * np.sin(2.0 * math.pi * 1.7 * tt + 0.85)
        l_buf[i0 : i0 + ln] += sig * lfo_l
        r_buf[i0 : i0 + ln] += sig * lfo_r

    def add_bell_note(t0: float, midi_note: float, amp: float = 0.08):
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.65 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-tt / 0.012)) * np.exp(-tt / 0.28)
        f = midi_to_hz(midi_note)
        sig = (np.sin(2.0 * math.pi * f * tt) + 0.16 * np.sin(4.0 * math.pi * f * tt)) * env * amp
        l_buf[i0 : i0 + ln] += sig * 0.85
        r_buf[i0 : i0 + ln] += sig * 1.15

    def add_bass(t0: float, dur: float, midi_note: int, amp: float = 0.25):
        i0 = int(round(t0 * sr))
        ln = min(int(round((dur + 0.15) * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-tt / 0.015)) * np.exp(-tt / (dur * 0.80))
        f = midi_to_hz(midi_note)
        sig = np.tanh(1.1 * (0.85 * np.sin(2.0 * math.pi * f * tt) + 0.24 * np.sin(4.0 * math.pi * f * tt))) * env * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_kick(t0: float, amp: float = 0.33):
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.28 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        f_inst = 45.0 + 70.0 * np.exp(-tt / 0.028)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
        env = (1.0 - np.exp(-tt / 0.003)) * np.exp(-tt / 0.095)
        sig = np.tanh(1.25 * np.sin(phase) * env) * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_snare(t0: float, amp: float = 0.16):
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.18 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        body = np.sin(2.0 * math.pi * (180.0 * np.exp(-tt / 0.05) + 120.0) * tt) * np.exp(-tt / 0.045)
        noise = rng.standard_normal(ln) * np.exp(-tt / 0.065)
        sos_sn = sp_signal.butter(2, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos")
        noise = sp_signal.sosfilt(sos_sn, noise)
        sig = (0.45 * body + 0.72 * noise) * amp
        l_buf[i0 : i0 + ln] += sig * 0.94
        r_buf[i0 : i0 + ln] += sig * 1.06

    def add_hat(t0: float, amp: float = 0.05):
        i0 = int(round(t0 * sr))
        ln = min(int(round(0.06 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        noise = rng.standard_normal(ln) * np.exp(-tt / 0.018)
        sos_h = sp_signal.butter(2, [3400.0, 7000.0], btype="bandpass", fs=sr, output="sos")
        sig = sp_signal.sosfilt(sos_h, noise) * amp
        pan = rng.uniform(0.85, 1.15)
        l_buf[i0 : i0 + ln] += sig * (2.0 - pan) * 0.5
        r_buf[i0 : i0 + ln] += sig * pan * 0.5

    total_bars = int(math.ceil(n_samples / (bar_s * sr))) + 1
    swing_off = 0.08 * beat_s

    for bar_idx in range(total_bars):
        bar_t = bar_idx * bar_s
        chord, bass_root = progression[bar_idx % len(progression)]
        next_bass = progression[(bar_idx + 1) % len(progression)][1]

        add_rhodes_chord(bar_t + rng.uniform(-0.004, 0.004), beat_s * 2.4, chord, amp=0.22)
        add_rhodes_chord(bar_t + 2.5 * beat_s + swing_off, beat_s * 1.5, chord, amp=0.14)

        if bar_idx % 2 == 1:
            add_bell_note(bar_t + 1.5 * beat_s + swing_off, chord[-1] + 5, amp=0.060)
            add_bell_note(bar_t + 3.5 * beat_s + swing_off, chord[-2], amp=0.050)

        add_bass(bar_t, beat_s * 1.3, bass_root, amp=0.24)
        add_bass(bar_t + 1.5 * beat_s + swing_off, beat_s * 0.7, bass_root + 7, amp=0.17)
        add_bass(bar_t + 2.5 * beat_s + swing_off, beat_s * 1.0, bass_root, amp=0.21)
        if bar_idx % 2 == 1:
            add_bass(bar_t + 3.5 * beat_s + swing_off, beat_s * 0.45, next_bass + 2, amp=0.14)

        add_kick(bar_t, amp=0.31)
        add_kick(bar_t + 2.5 * beat_s + swing_off, amp=0.26)
        if bar_idx % 2 == 1:
            add_kick(bar_t + 2.0 * beat_s, amp=0.15)
        add_snare(bar_t + 1.0 * beat_s + rng.uniform(-0.004, 0.005), amp=0.15)
        add_snare(bar_t + 3.0 * beat_s + rng.uniform(-0.004, 0.005), amp=0.16)

        for eighth in range(8):
            ht = bar_t + 0.5 * eighth * beat_s + (swing_off if eighth % 2 == 1 else 0.0)
            vel = 0.045 if eighth % 2 == 0 else 0.030
            add_hat(ht + rng.uniform(-0.003, 0.004), amp=vel)

    vinyl = sp_signal.sosfilt(
        sp_signal.butter(2, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos"),
        rng.standard_normal(n_samples),
    ) * 0.0045
    l_buf += vinyl
    r_buf += vinyl * 0.85

    sos_master = sp_signal.butter(3, 3400.0, btype="lowpass", fs=sr, output="sos")
    l_filt = sp_signal.sosfilt(sos_master, l_buf)
    r_filt = sp_signal.sosfilt(sos_master, r_buf)

    stereo = np.stack([l_filt, r_filt], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-12
    stereo = stereo / peak * 0.90

    fi = min(n_samples // 4, int(round(2.0 * sr)))
    fo = min(n_samples // 4, int(round(2.8 * sr)))
    if fi > 1:
        stereo[:fi] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi)))[:, None]
    if fo > 1:
        stereo[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fo)))[:, None]

    stereo = np.clip(stereo * float(master_volume), -1.0, 1.0)
    pcm = (stereo * 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class NapariCanvasProxy(QLabel):
    """Qt microscopy viewport reflecting ViewerModel layers, blending, camera zoom/pan & dims in offscreen Qt."""

    def __init__(self, vm: ViewerModel, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.vm = vm
        self.crosshair_rc: Optional[Tuple[int, int]] = None
        self.zoom: float = 1.0
        self.src_hw: Tuple[int, int] = (192, 183)
        self.center_rc: Tuple[float, float] = (FULL_CENTER_ROW, FULL_CENTER_COL)

        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #0b0e14; border: 1px solid #262e3d;")
        self.setMinimumSize(500, 500)
        self._image_rect_in_self: Tuple[int, int, int, int] = (0, 0, 500, 500)
        self._crop_bounds: Tuple[float, float, float, float] = (0.0, 192.0, 0.0, 183.0)
        self._f_hud = ImageFont.truetype(FONT_REG_PATH, 14)

        self.vm.dims.events.current_step.connect(self.render_scene)
        self.vm.layers.events.inserted.connect(self._bind_new_layer)
        self.vm.layers.events.removed.connect(self.render_scene)
        self.vm.layers.events.reordered.connect(self.render_scene)
        self.vm.layers.selection.events.changed.connect(self.render_scene)

    def set_camera(self, zoom: float, center_row: float, center_col: float):
        h, w = self.src_hw
        z, r_c, c_c = _clamp_camera(zoom, center_row, center_col, h, w)
        self.zoom = z
        self.center_rc = (r_c, c_c)
        self.render_scene()

    def _bind_new_layer(self, event=None):
        layer = getattr(event, "value", None)
        if layer is not None:
            for ev_name in ("visible", "colormap", "contrast_limits", "opacity", "blending", "data"):
                ev = getattr(layer.events, ev_name, None)
                if ev is not None:
                    ev.connect(self.render_scene)
        self.render_scene()

    @staticmethod
    def _slice_layer(layer, current_step: Tuple[int, ...]) -> Optional[np.ndarray]:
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
        name = str(cmap_name).lower().replace("_", " ").strip()
        z_arr = np.zeros_like(norm, dtype=np.float32)
        c_arr = np.clip(norm.astype(np.float32, copy=False), 0.0, 1.0)
        if name == "cyan":
            return np.stack([z_arr, c_arr, c_arr], axis=-1)
        if name == "magenta":
            return np.stack([c_arr, z_arr, c_arr], axis=-1)
        if name == "green":
            return np.stack([z_arr, c_arr, z_arr], axis=-1)
        if name == "yellow":
            return np.stack([c_arr, c_arr, z_arr], axis=-1)
        mapping = {
            "gray": "gray",
            "gray r": "gray_r",
            "viridis": "viridis",
            "magma": "magma",
            "inferno": "inferno",
            "turbo": "turbo",
            "plasma": "plasma",
            "cividis": "cividis",
            "fire": "afmhot",
        }
        mpl_name = mapping.get(name, "gray")
        try:
            cm = mpl_cmaps.get_cmap(mpl_name)
        except Exception:
            cm = mpl_cmaps.get_cmap("gray")
        return np.asarray(cm(c_arr)[..., :3], dtype=np.float32)

    def render_scene(self, event=None):
        vw = max(2, self.width())
        vh = max(2, self.height())
        step = tuple(int(x) for x in self.vm.dims.current_step)

        canvas_rgb: Optional[np.ndarray] = None
        src_h, src_w = self.src_hw
        for layer in self.vm.layers:
            if not isinstance(layer, napari.layers.Image):
                continue
            if not getattr(layer, "visible", True):
                continue
            slc = self._slice_layer(layer, step)
            if slc is None:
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
                    lo, hi = float(np.percentile(arr2, 1.0)), float(np.percentile(arr2, 99.7))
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
            elif blend == "multiplicative":
                canvas_rgb = np.clip(canvas_rgb * (1.0 - op) + (canvas_rgb * layer_rgb) * op, 0.0, 1.0)
            elif blend == "minimum":
                canvas_rgb = np.minimum(canvas_rgb, layer_rgb)
            else:
                canvas_rgb = np.clip(canvas_rgb * (1.0 - op) + layer_rgb * op, 0.0, 1.0)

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
        max_w = max(128, vw - 2 * pad)
        max_h = max(128, vh - 2 * pad)
        aspect = max(1e-6, (c1 - c0) / max(1e-6, (r1 - r0)))
        if (max_w / max_h) >= aspect:
            disp_h = max_h
            disp_w = max(128, int(round(disp_h * aspect)))
        else:
            disp_w = max_w
            disp_h = max(128, int(round(disp_w / aspect)))

        resamp = PilImage.Resampling.NEAREST if z >= 2.2 else PilImage.Resampling.BILINEAR
        pil_scaled = pil_img.resize((disp_w, disp_h), resample=resamp, box=(c0, r0, c1, r1))

        bg = PilImage.new("RGB", (vw, vh), (11, 14, 20))
        ox = (vw - disp_w) // 2
        oy = (vh - disp_h) // 2
        bg.paste(pil_scaled, (ox, oy))
        self._image_rect_in_self = (ox, oy, disp_w, disp_h)

        draw = ImageDraw.Draw(bg)
        draw.rectangle([ox - 1, oy - 1, ox + disp_w + 1, oy + disp_h + 1], outline=(56, 72, 98), width=2)

        if self.crosshair_rc is not None:
            r_px, c_px = self.crosshair_rc
            if c0 <= c_px + 0.5 <= c1 and r0 <= r_px + 0.5 <= r1:
                cx = ox + int(round(((c_px + 0.5) - c0) / (c1 - c0) * disp_w))
                cy = oy + int(round(((r_px + 0.5) - r0) / (r1 - r0) * disp_h))
                draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(0, 229, 255), width=2)
                draw.line([cx - 19, cy, cx - 6, cy], fill=(0, 229, 255), width=2)
                draw.line([cx + 6, cy, cx + 19, cy], fill=(0, 229, 255), width=2)
                draw.line([cx, cy - 19, cx, cy - 6], fill=(0, 229, 255), width=2)
                draw.line([cx, cy + 6, cx, cy + 19], fill=(0, 229, 255), width=2)

        vis_names = [l.name for l in self.vm.layers if getattr(l, "visible", True)]
        if len(vis_names) >= 2:
            lbl_str = f"Layers: {' + '.join(vis_names[:2])}"
        elif len(vis_names) == 1:
            lbl_str = f"Layer: {vis_names[0]}"
        else:
            active = self.vm.layers.selection.active
            lbl_str = f"Layer: {active.name}" if active is not None else "No active layer"
        step_str = f"Step: {step}"
        zoom_str = f"   |   Zoom: {z:.1f}x" if z > 1.05 else ""
        hud_txt = f"{lbl_str}   |   {step_str}{zoom_str}"
        tw = draw.textlength(hud_txt, font=self._f_hud)
        draw.rounded_rectangle([14, 12, min(vw - 14, int(36 + tw)), 39], radius=6, fill=(18, 24, 36))
        draw.text((25, 17), hud_txt, font=self._f_hud, fill=(214, 226, 242))

        buf = np.asarray(bg, dtype=np.uint8)
        qimg = QImage(buf.data, vw, vh, 3 * vw, QImage.Format_RGB888).copy()
        self.setPixmap(QPixmap.fromImage(qimg))

    def pixel_pos_in_parent(self, parent_widget: QWidget, row: float, col: float) -> Tuple[float, float]:
        ox, oy, dw, dh = self._image_rect_in_self
        r0, r1, c0, c1 = self._crop_bounds
        lx = ox + ((col + 0.5) - c0) / max(1e-6, (c1 - c0)) * dw
        ly = oy + ((row + 0.5) - r0) / max(1e-6, (r1 - r0)) * dh
        pt = self.mapTo(parent_widget, self.rect().topLeft())
        return float(pt.x() + lx), float(pt.y() + ly)


class TutorialRecorder:
    """
    Captures live Qt GUI + popups + desktop cursor and renders an Ace Attorney-inspired
    typewriter dialogue panel enforcing Call-and-Response and Point-then-Explain pacing.
    """

    def __init__(self, app: QApplication, main_win: QMainWindow, out_video_mp4: Path):
        self.app = app
        self.main_win = main_win
        self.out_video_mp4 = out_video_mp4
        self.cursor_xy = [880.0, 480.0]
        self.cursor_kind = "arrow"
        self.cursor_pressed = False
        self.cursor_badge: Optional[str] = None
        self.frame_idx = 0

        self.step_pill = "STEP 1 / 6"
        self.section_label = ""
        self.pill_color = (56, 189, 248)
        self.highlight_widget: Optional[QWidget] = None
        self.highlight_rect: Optional[Tuple[int, int, int, int]] = None

        self.f_pill = ImageFont.truetype(FONT_BOLD_PATH, 13)
        self.f_sec = ImageFont.truetype(FONT_BOLD_PATH, 14)
        self.f_body = ImageFont.truetype(FONT_REG_PATH, 21)
        self.f_body_b = ImageFont.truetype(FONT_BOLD_PATH, 21)
        self.f_tag = ImageFont.truetype(FONT_BOLD_PATH, 13)

        self.rich_markup = ""
        self.wrapped_lines: List[List[Tuple[str, bool, str, float]]] = []
        self.total_chars = 0
        self.typed_chars = 0.0
        self.pause_frames = 0
        self.chars_per_frame = 2.15

        self._measure_draw = ImageDraw.Draw(PilImage.new("RGB", (64, 64)))
        self.arrow_rgba = self._build_arrow_sprite()
        self.ibeam_rgba = self._build_ibeam_sprite()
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
            "-crf", "18",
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

    @staticmethod
    def _build_ibeam_sprite() -> PilImage.Image:
        canvas = PilImage.new("RGBA", (18, 28), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        for dx, dy, col in ((1, 1, (0, 0, 0, 150)), (0, 0, (248, 250, 255, 255))):
            d.line([8 + dx, 4 + dy, 8 + dx, 22 + dy], fill=col, width=2)
            d.line([4 + dx, 3 + dy, 12 + dx, 3 + dy], fill=col, width=2)
            d.line([4 + dx, 23 + dy, 12 + dx, 23 + dy], fill=col, width=2)
        return canvas

    def say(
        self,
        step_pill: str,
        section_label: str,
        rich_text: str,
        pill_color: Tuple[int, int, int] = (56, 189, 248),
        highlight: Optional[QWidget] = None,
        highlight_rect: Optional[Tuple[int, int, int, int]] = None,
        cursor_badge: Optional[str] = None,
    ):
        self.step_pill = step_pill
        self.section_label = section_label
        self.pill_color = pill_color
        self.highlight_widget = highlight
        self.highlight_rect = highlight_rect
        self.cursor_badge = cursor_badge
        if rich_text != self.rich_markup:
            self.rich_markup = rich_text
            self.wrapped_lines, self.total_chars = layout_rich_lines(
                self._measure_draw, rich_text, self.f_body, self.f_body_b, max_width=1820.0
            )
            assert len(self.wrapped_lines) <= 2, (
                f"Caption exceeded 2 lines ({len(self.wrapped_lines)}): {rich_text}"
            )
            self.typed_chars = 0.0
            self.pause_frames = 0

    def _print_and_digest(self, digest_s: Optional[float] = None, mid_keyframe: Optional[str] = None):
        """Print 100% of current dialogue while GUI & cursor stay still, then pause for reading."""
        saved_mid = False
        while int(round(self.typed_chars)) < self.total_chars:
            self.hold(0.10)
            if mid_keyframe and not saved_mid and self.typed_chars >= 0.55 * max(1, self.total_chars):
                self.save_keyframe(mid_keyframe)
                saved_mid = True
        if digest_s is None:
            flat_txt = "".join(tok[2] for ln in self.wrapped_lines for tok in ln)
            n_words = max(1, len(flat_txt.split()))
            digest_s = max(1.15, min(1.75, 0.55 + 0.055 * n_words))
        if digest_s > 0:
            self.hold(digest_s)

    def call_then_act(
        self,
        step_pill: str,
        section_label: str,
        rich_text: str,
        pill_color: Tuple[int, int, int] = (56, 189, 248),
        highlight: Optional[QWidget] = None,
        highlight_rect: Optional[Tuple[int, int, int, int]] = None,
        cursor_badge: Optional[str] = None,
        digest_s: Optional[float] = None,
        mid_keyframe: Optional[str] = None,
    ):
        """Mode A: Scroll highlight into view -> print prompt -> pause for reading -> then cursor moves."""
        if highlight is not None and highlight.isVisible():
            self._ensure_scroll_visible(highlight)
        self.say(
            step_pill=step_pill,
            section_label=section_label,
            rich_text=rich_text,
            pill_color=pill_color,
            highlight=highlight,
            highlight_rect=highlight_rect,
            cursor_badge=cursor_badge,
        )
        self._print_and_digest(digest_s=digest_s, mid_keyframe=mid_keyframe)

    def point_then_explain(
        self,
        step_pill: str,
        section_label: str,
        rich_text: str,
        pill_color: Tuple[int, int, int] = (56, 189, 248),
        move_fn: Optional[Callable] = None,
        highlight: Optional[QWidget] = None,
        highlight_rect: Optional[Tuple[int, int, int, int]] = None,
        settle_s: float = 0.25,
        admire_s: float = 2.1,
    ):
        """Mode B: Move pointer / highlight target first -> settle -> print commentary -> hold to inspect."""
        if move_fn is not None:
            move_fn()
        self.highlight_widget = highlight
        self.highlight_rect = highlight_rect
        if settle_s > 0:
            self.hold(settle_s)
        self.say(
            step_pill=step_pill,
            section_label=section_label,
            rich_text=rich_text,
            pill_color=pill_color,
            highlight=highlight,
            highlight_rect=highlight_rect,
        )
        self._print_and_digest(digest_s=admire_s)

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
            if w.width() < 8 or w.height() < 8:
                continue
            try:
                pop_pil = self._qimage_to_pil(w.grab().toImage())
                wg = w.mapToGlobal(QPoint(0, 0))
                px = max(4, min(WIN_W - pop_pil.width - 4, int(wg.x() - main_g.x())))
                py = max(4, min(GUI_H - pop_pil.height - 4, int(wg.y() - main_g.y())))
                gui_img.paste(pop_pil, (px, py))
                d = ImageDraw.Draw(gui_img)
                d.rectangle([px, py, px + pop_pil.width - 1, py + pop_pil.height - 1], outline=(75, 92, 120), width=1)
            except Exception:
                pass
        return gui_img

    def _draw_overlays_and_dialogue(self, frame: PilImage.Image):
        draw = ImageDraw.Draw(frame)

        # Target region highlight (scroll-clipped)
        if self.highlight_rect is not None:
            x0, y0, x1, y1 = self.highlight_rect
            draw.rounded_rectangle(
                [max(2, x0), max(2, y0), min(WIN_W - 3, x1), min(GUI_H - 3, y1)],
                radius=8,
                outline=self.pill_color,
                width=3,
            )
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

        # Desktop cursor
        cx = int(round(self.cursor_xy[0])) + (1 if self.cursor_pressed else 0)
        cy = int(round(self.cursor_xy[1])) + (1 if self.cursor_pressed else 0)
        if self.cursor_kind == "ibeam":
            frame.paste(self.ibeam_rgba, (cx - 8, cy - 13), self.ibeam_rgba)
        else:
            frame.paste(self.arrow_rgba, (cx - 2, cy - 2), self.arrow_rgba)

        if self.cursor_badge:
            tw = draw.textlength(self.cursor_badge, font=self.f_tag)
            bx = min(WIN_W - int(tw) - 28, cx + 22)
            by = max(12, cy - 10)
            draw.rounded_rectangle([bx, by, bx + int(tw) + 18, by + 26], radius=5, fill=(20, 30, 48), outline=self.pill_color, width=2)
            draw.text((bx + 9, by + 5), self.cursor_badge, font=self.f_tag, fill=(240, 248, 255))

        # Dialogue box panel (Ace Attorney style)
        fy = GUI_H
        draw.rectangle([0, fy, VID_W, VID_H], fill=(10, 15, 25))
        box_x0, box_y0, box_x1, box_y1 = 18, fy + 8, VID_W - 18, VID_H - 8
        draw.rounded_rectangle([box_x0, box_y0, box_x1, box_y1], radius=10, fill=(16, 24, 39), outline=(48, 68, 98), width=2)

        pw = int(draw.textlength(self.step_pill, font=self.f_pill)) + 24
        draw.rounded_rectangle([box_x0 + 18, box_y0 + 10, box_x0 + 18 + pw, box_y0 + 34], radius=5, fill=self.pill_color)
        draw.text((box_x0 + 30, box_y0 + 14), self.step_pill, font=self.f_pill, fill=(10, 14, 22))
        if self.section_label:
            draw.text((box_x0 + 18 + pw + 14, box_y0 + 14), self.section_label, font=self.f_sec, fill=(148, 163, 184))

        # Dynamic step indicator dots parsed from self.step_pill (e.g. "STEP 2 / 6")
        cur_step, total_steps = 0, 0
        if "STEP " in self.step_pill and "/" in self.step_pill:
            try:
                parts = self.step_pill.replace("STEP", "").strip().split("/")
                cur_step = int(parts[0].strip())
                total_steps = int(parts[1].strip())
            except Exception:
                cur_step, total_steps = 0, 0
        if cur_step > 0 and total_steps > 0:
            x_start_dots = box_x1 - 24 - (total_steps - 1) * 22
            for d_i in range(1, total_steps + 1):
                dcx = x_start_dots + (d_i - 1) * 22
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
        else:
            dots = "." * (((self.frame_idx // 9) % 3) + 1)
            draw.text((last_xy[0] + 2, last_xy[1]), dots, font=self.f_body_b, fill=self.pill_color)

    def _advance_typewriter(self):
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
        if any(ch in seg for ch in ("—", ":", ".", ",")):
            self.pause_frames = 3

    def emit(self, n_frames: int = 1):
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

    def hold(self, seconds: float):
        n = max(1, int(round(seconds * FPS)))
        gui_pil = self._grab_gui_pil()
        base_gui = PilImage.new("RGB", (VID_W, VID_H), (10, 15, 25))
        base_gui.paste(gui_pil, (0, 0))
        assert self.proc.stdin is not None
        for _ in range(n):
            self._advance_typewriter()
            frame = base_gui.copy()
            self._draw_overlays_and_dialogue(frame)
            self.last_composed = frame
            self.proc.stdin.write(frame.tobytes())
            self.frame_idx += 1

    def _ensure_scroll_visible(self, w: QWidget):
        curr = w.parentWidget()
        while curr is not None:
            if isinstance(curr, QScrollArea):
                sb = curr.verticalScrollBar()
                old_v = sb.value()
                curr.ensureWidgetVisible(w, 28, 36)
                new_v = sb.value()
                if abs(new_v - old_v) > 6:
                    sb.setValue(old_v)
                    for k in range(1, 9):
                        sb.setValue(int(round(old_v + (new_v - old_v) * min_jerk(k / 8.0))))
                        self.emit(1)
            curr = curr.parentWidget()
        self.app.processEvents()

    def widget_center(self, w: QWidget, dx: int = 0, dy: int = 0) -> Tuple[float, float]:
        self._ensure_scroll_visible(w)
        c = w.mapTo(self.main_win, w.rect().center())
        return float(c.x() + dx), float(c.y() + dy)

    def move_cursor(self, tx: float, ty: float, duration_s: float = 0.65, curve: float = 0.06):
        if self.total_chars > 0 and int(round(self.typed_chars)) < self.total_chars:
            raise AssertionError(
                f"Call-and-Response violation: cursor moved while typing ({self.typed_chars:.1f}/{self.total_chars}) on '{self.section_label}'"
            )
        sx, sy = self.cursor_xy
        dx, dy = tx - sx, ty - sy
        dist = math.hypot(dx, dy)
        if dist < 2.0:
            self.cursor_xy = [float(tx), float(ty)]
            self.hold(min(duration_s, 0.15))
            return
        nx, ny = -dy / dist, dx / dist
        offset = curve * dist * (1.0 if dy >= 0 else -1.0)
        cx1 = sx + 0.33 * dx + 0.8 * offset * nx
        cy1 = sy + 0.33 * dy + 0.8 * offset * ny
        cx2 = sx + 0.68 * dx + 0.4 * offset * nx
        cy2 = sy + 0.68 * dy + 0.4 * offset * ny

        n = max(4, int(round(duration_s * FPS)))
        for k in range(1, n + 1):
            t = min_jerk(k / float(n))
            omt = 1.0 - t
            self.cursor_xy[0] = (omt ** 3) * sx + 3 * (omt ** 2) * t * cx1 + 3 * omt * (t ** 2) * cx2 + (t ** 3) * tx
            self.cursor_xy[1] = (omt ** 3) * sy + 3 * (omt ** 2) * t * cy1 + 3 * omt * (t ** 2) * cy2 + (t ** 3) * ty
            self.emit(1)

    def move_to_widget(self, w: QWidget, duration_s: float = 0.65, dx: int = 0, dy: int = 0):
        tx, ty = self.widget_center(w, dx=dx, dy=dy)
        self.move_cursor(tx, ty, duration_s=duration_s)

    def press_pulse(self, frames: int = 4):
        self.cursor_pressed = True
        self.emit(frames)
        self.cursor_pressed = False

    def click_button(
        self,
        btn,
        move_s: float = 0.60,
        hover_s: float = 0.16,
        post_s: float = 0.30,
        trigger_fn: Optional[Callable] = None,
    ):
        self.move_to_widget(btn, duration_s=move_s)
        self.hold(hover_s)
        if hasattr(btn, "setDown"):
            btn.setDown(True)
        self.cursor_pressed = True
        self.emit(4)
        if hasattr(btn, "setDown"):
            btn.setDown(False)
        self.cursor_pressed = False
        if trigger_fn is not None:
            trigger_fn()
        elif hasattr(btn, "click"):
            btn.click()
        self.app.processEvents()
        if post_s > 0:
            self.hold(post_s)

    def toggle_groupbox(self, gb: QGroupBox, checked: bool, move_s: float = 0.55):
        self._ensure_scroll_visible(gb)
        tl = gb.mapTo(self.main_win, gb.rect().topLeft())
        self.move_cursor(float(tl.x() + 18), float(tl.y() + 13), duration_s=move_s)
        self.hold(0.16)
        self.press_pulse(4)
        gb.setChecked(checked)
        self.app.processEvents()
        self.hold(0.35)

    def select_combobox_item(
        self,
        combo: QComboBox,
        target_text: str,
        move_s: float = 0.60,
        post_s: float = 0.30,
    ):
        self.move_to_widget(combo, duration_s=move_s)
        self.hold(0.16)
        self.press_pulse(3)
        combo.showPopup()
        self.app.processEvents()
        self.hold(0.24)

        idx = combo.findText(target_text)
        if idx < 0:
            for i in range(combo.count()):
                if target_text.lower() in combo.itemText(i).lower():
                    idx = i
                    break

        view = combo.view()
        win_pop = view.window() if view is not None else None
        if idx >= 0 and view is not None and win_pop is not None and win_pop.isVisible():
            m_idx = combo.model().index(idx, 0)
            view.scrollTo(m_idx)
            self.app.processEvents()
            vrect = view.visualRect(m_idx)
            main_g = self.main_win.mapToGlobal(QPoint(0, 0))
            pop_g = win_pop.mapToGlobal(QPoint(0, 0))
            px_win = max(4, min(WIN_W - win_pop.width() - 4, pop_g.x() - main_g.x()))
            py_win = max(4, min(GUI_H - win_pop.height() - 4, pop_g.y() - main_g.y()))
            view_off = view.mapTo(win_pop, QPoint(0, 0))
            tx = float(px_win + view_off.x() + min(120, max(36, vrect.width() // 2)))
            ty = float(py_win + view_off.y() + vrect.center().y())

            cur_row = max(0, combo.currentIndex())
            mid_idx = combo.model().index(max(0, min(combo.count() - 1, (cur_row + idx) // 2)), 0)
            view.setCurrentIndex(mid_idx)
            self.move_cursor(tx, ty, duration_s=0.48, curve=0.02)
            view.setCurrentIndex(m_idx)
            self.app.processEvents()
            self.hold(0.22)
            self.press_pulse(3)
            combo.setCurrentIndex(idx)
        elif idx >= 0:
            combo.setCurrentIndex(idx)

        combo.hidePopup()
        self.app.processEvents()
        self.hold(post_s)

    def type_into_spinbox(
        self,
        mg_or_sb,
        final_val,
        typed_str: Optional[str] = None,
        move_s: float = 0.50,
    ):
        nat = getattr(mg_or_sb, "native", mg_or_sb)
        self._ensure_scroll_visible(nat)
        le = nat.findChild(QLineEdit) or nat
        c = le.mapTo(self.main_win, le.rect().center())
        self.move_cursor(float(c.x() - 10), float(c.y()), duration_s=move_s)
        self.cursor_kind = "ibeam"
        self.hold(0.14)
        self.press_pulse(3)
        if isinstance(le, QLineEdit):
            le.setFocus()
            le.selectAll()
            self.app.processEvents()
            self.hold(0.22)
            text_seq = str(final_val) if typed_str is None else typed_str
            for i in range(1, len(text_seq) + 1):
                le.setText(text_seq[:i])
                self.app.processEvents()
                self.emit(3)
            self.hold(0.16)
        if hasattr(mg_or_sb, "value") and not callable(mg_or_sb.value):
            mg_or_sb.value = final_val
        elif hasattr(nat, "setValue"):
            nat.setValue(final_val)
        if isinstance(le, QLineEdit):
            le.deselect()
            le.clearFocus()
        self.app.processEvents()
        self.cursor_kind = "arrow"
        self.hold(0.24)

    def click_tree_item(
        self,
        tree: QTreeWidget,
        item: QTreeWidgetItem,
        sw: Optional[SpectralWidget] = None,
        double: bool = False,
        move_s: float = 0.52,
        post_s: float = 0.32,
    ):
        tree.scrollToItem(item)
        self.app.processEvents()
        vrect = tree.visualItemRect(item)
        pt = tree.viewport().mapTo(self.main_win, QPoint(min(vrect.left() + 56, vrect.center().x()), vrect.center().y()))
        self.move_cursor(float(pt.x()), float(pt.y()), duration_s=move_s)
        self.hold(0.16)
        self.press_pulse(3)
        tree.setCurrentItem(item)
        if double:
            self.cursor_badge = "Double-Click"
            self.emit(4)
            self.press_pulse(3)
            self.cursor_badge = None
            if sw is not None:
                sw.on_tree_item_double_clicked(item, 0)
        self.app.processEvents()
        if post_s > 0:
            self.hold(post_s)

    @staticmethod
    def _layer_row_rect_in_win(layer_list: QtLayerList, vm: ViewerModel, layer, main_win: QMainWindow):
        idx_in_vm = list(vm.layers).index(layer)
        model_row = len(vm.layers) - 1 - idx_in_vm
        m_idx = layer_list.model().index(model_row, 0)
        layer_list.scrollTo(m_idx)
        vrect = layer_list.visualRect(m_idx)
        tl = layer_list.viewport().mapTo(main_win, vrect.topLeft())
        return tl.x(), tl.y(), vrect.width(), vrect.height()

    def click_layer_eye(self, layer_list: QtLayerList, vm: ViewerModel, layer, visible: bool, move_s: float = 0.45):
        x, y, _, h = self._layer_row_rect_in_win(layer_list, vm, layer, self.main_win)
        self.move_cursor(float(x + 43), float(y + h * 0.5), duration_s=move_s)
        self.hold(0.14)
        self.press_pulse(3)
        layer.visible = bool(visible)
        self.app.processEvents()
        self.hold(0.22)

    def click_layer_row(self, layer_list: QtLayerList, vm: ViewerModel, layer, move_s: float = 0.45):
        x, y, _, h = self._layer_row_rect_in_win(layer_list, vm, layer, self.main_win)
        self.move_cursor(float(x + 150), float(y + h * 0.5), duration_s=move_s)
        self.hold(0.14)
        self.press_pulse(3)
        vm.layers.selection.active = layer
        self.app.processEvents()
        self.hold(0.24)

    def drag_contrast_limits(
        self,
        layer_controls: QtLayerControlsContainer,
        layer,
        end_limits: Tuple[float, float],
        drag_upper: bool = True,
        duration_s: float = 1.4,
    ):
        self.app.processEvents()
        ctrl = layer_controls.currentWidget()
        slider = ctrl._contrast_limits_control.contrast_limits_slider
        smin = float(slider.minimum())
        smax = float(slider.maximum())
        # Ensure slider range encompasses desired bounds before dragging
        end_lo, end_hi = float(end_limits[0]), float(end_limits[1])
        if end_lo < smin or end_hi > smax:
            layer.contrast_limits_range = (min(smin, end_lo * 0.9), max(smax, end_hi * 1.15))
            self.app.processEvents()
            smin = float(slider.minimum())
            smax = float(slider.maximum())
        span = max(1e-9, smax - smin)
        start_lo, start_hi = [float(x) for x in layer.contrast_limits]

        tl = slider.mapTo(self.main_win, slider.rect().topLeft())
        w_s = max(40, slider.width() - 14)
        x0_track = float(tl.x() + 7)
        y_track = float(tl.y() + slider.height() * 0.5)

        start_val = start_hi if drag_upper else start_lo
        end_val = end_hi if drag_upper else end_lo
        sx = x0_track + max(0.0, min(1.0, (start_val - smin) / span)) * w_s
        ex = x0_track + max(0.0, min(1.0, (end_val - smin) / span)) * w_s

        self.move_cursor(sx, y_track, duration_s=0.65)
        self.hold(0.20)
        self.cursor_pressed = True
        self.emit(4)

        n = max(10, int(round(duration_s * FPS)))
        for k in range(1, n + 1):
            u = min_jerk(k / float(n))
            cx = sx + (ex - sx) * u
            self.cursor_xy = [cx, y_track]
            layer.contrast_limits = (start_lo + (end_lo - start_lo) * u, start_hi + (end_hi - start_hi) * u)
            self.app.processEvents()
            self.emit(1)

        self.emit(3)
        self.cursor_pressed = False
        self.hold(0.40)

    def drag_dim_slider(
        self,
        qt_dims: QtDims,
        vm: ViewerModel,
        axis: int,
        start_val: int,
        end_val: int,
        duration_s: float = 2.0,
        pause_fracs: Optional[List[Tuple[float, float]]] = None,
        sync_sw: Optional[SpectralWidget] = None,
    ):
        swid = qt_dims.slider_widgets[axis]
        sl = swid.slider
        rng = vm.dims.range[axis]
        vmax = max(1, int(round(rng.stop)))
        tl = sl.mapTo(self.main_win, sl.rect().topLeft())
        x0 = float(tl.x() + 18)
        w_tr = max(30.0, float(sl.width() - 36))
        y_m = float(tl.y() + sl.height() * 0.5)

        sx = x0 + (start_val / vmax) * w_tr
        self.move_cursor(sx, y_m, duration_s=0.55)
        self.hold(0.18)
        self.cursor_pressed = True
        self.emit(4)

        n = max(8, int(round(duration_s * FPS)))
        prev_v = start_val
        paused_indices = {max(1, min(n, int(round(f * n)))): sec for f, sec in (pause_fracs or [])}
        for k in range(1, n + 1):
            u = min_jerk(k / float(n))
            cur_f = start_val + (end_val - start_val) * u
            val = int(round(cur_f))
            self.cursor_xy = [x0 + (cur_f / vmax) * w_tr, y_m]
            if val != prev_v:
                if sync_sw is not None:
                    sync_sw.last_update_time = 0.0
                vm.dims.set_current_step(axis, val)
                self.app.processEvents()
                prev_v = val
            self.emit(1)
            if k in paused_indices:
                self.hold(paused_indices[k])

        self.emit(3)
        self.cursor_pressed = False
        self.hold(0.30)

    def configure_and_play_dims(
        self,
        qt_dims: QtDims,
        vm: ViewerModel,
        axis: int,
        fps_movie: int,
        t_start: int,
        duration_s: float,
        set_fps_via_popup: bool = False,
        sync_sw: Optional[SpectralWidget] = None,
        zoom_event: Optional[Tuple[NapariCanvasProxy, float, float, float, float, float, float]] = None,
        keyframe_at_step: Optional[dict] = None,
        stop_at_end: bool = True,
    ) -> int:
        swid = qt_dims.slider_widgets[axis]
        pb = swid.play_button

        if set_fps_via_popup:
            self.cursor_badge = "Right-Click"
            self.move_to_widget(pb, duration_s=0.60)
            self.hold(0.22)
            self.press_pulse(4)
            self.cursor_badge = None
            pb.popup.show()
            pb.popup.move(pb.mapToGlobal(QPoint(-60, -pb.popup.height() - 8)))
            self.app.processEvents()
            self.hold(0.55)
            self.type_into_spinbox(pb.fpsspin, float(fps_movie), typed_str=str(int(fps_movie)), move_s=0.50)
            swid.fps = float(fps_movie)
            self.hold(0.30)
            pb.popup.hide()
            self.app.processEvents()
            self.hold(0.28)

        self.move_to_widget(pb, duration_s=0.55)
        self.hold(0.18)
        self.press_pulse(4)
        pb._handle_start()
        self.app.processEvents()

        if zoom_event is not None:
            canvas_proxy, _, _, _, _, _, _ = zoom_event
            tx, ty = canvas_proxy.pixel_pos_in_parent(self.main_win, TARGET_ROW, TARGET_COL)
            self.move_cursor(tx, ty, duration_s=0.60)

        total_vid_frames = max(6, int(round(duration_s * FPS)))
        cur_t = t_start
        rng_max = int(round(vm.dims.range[axis].stop))
        step_every = max(1, int(round(FPS / float(max(1, fps_movie)))))
        saved_steps = set()

        for f_i in range(total_vid_frames):
            t_sec = f_i / float(FPS)
            if zoom_event is not None:
                canvas_proxy, t_z0, t_z1, z0, z1, cr, cc = zoom_event
                if t_z0 < t_sec <= t_z1:
                    u = min_jerk((t_sec - t_z0) / max(1e-6, t_z1 - t_z0))
                    self.cursor_badge = "Scroll Wheel" if (t_sec - t_z0) < 0.8 else None
                    z_now = z0 + (z1 - z0) * u
                    c_r = FULL_CENTER_ROW + (cr - FULL_CENTER_ROW) * u if z1 > z0 else cr + (FULL_CENTER_ROW - cr) * u
                    c_c = FULL_CENTER_COL + (cc - FULL_CENTER_COL) * u if z1 > z0 else cc + (FULL_CENTER_COL - cc) * u
                    canvas_proxy.set_camera(z_now, c_r, c_c)
                elif t_sec > t_z1:
                    self.cursor_badge = None

            if f_i % step_every == 0:
                cur_t = (cur_t + 1) % (rng_max + 1)
                if sync_sw is not None:
                    sync_sw.last_update_time = 0.0
                vm.dims.set_current_step(axis, cur_t)
                self.app.processEvents()
            self.emit(1)
            if keyframe_at_step:
                for trig_t, kname in keyframe_at_step.items():
                    if kname not in saved_steps and cur_t >= trig_t:
                        self.save_keyframe(kname)
                        saved_steps.add(kname)

        self.cursor_badge = None
        if stop_at_end:
            self.move_to_widget(pb, duration_s=0.55)
            self.hold(0.16)
            self.press_pulse(4)
            pb._handle_stop()
            self.app.processEvents()
            self.hold(0.35)
        return cur_t

    def animate_zoom(
        self,
        canvas_proxy: NapariCanvasProxy,
        z_start: float,
        z_end: float,
        cr_start: float,
        cc_start: float,
        cr_end: float,
        cc_end: float,
        duration_s: float = 1.25,
    ):
        self.cursor_badge = "Scroll Wheel"
        n = max(6, int(round(duration_s * FPS)))
        for k in range(1, n + 1):
            u = min_jerk(k / float(n))
            canvas_proxy.set_camera(
                z_start + (z_end - z_start) * u,
                cr_start + (cr_end - cr_start) * u,
                cc_start + (cc_end - cc_start) * u,
            )
            self.emit(1)
        self.cursor_badge = None
        self.hold(0.30)

    def save_keyframe(self, filename: str):
        if self.last_composed is not None:
            self.last_composed.save(str(SCRATCH_DIR / filename))

    def finish(self):
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        stderr = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg video pass exited with {ret}: {stderr}")


def trigger_worker_button(
    app: QApplication,
    rec: TutorialRecorder,
    btn,
    launch_fn: Callable,
    ready_fn: Callable[[], bool],
    min_hold_s: float = 0.85,
    max_wait_s: float = 20.0,
    emit_every: int = 1,
    move_s: float = 0.60,
):
    """Click a compute button and synchronously await @thread_worker completion with zero race window."""
    state = {"done": False, "worker": None}

    def _on_trigger():
        w = launch_fn()
        state["worker"] = w
        if w is None or not hasattr(w, "finished"):
            state["done"] = True
            return
        w.finished.connect(lambda: state.__setitem__("done", True))
        if ready_fn():
            state["done"] = True

    rec.click_button(btn, move_s=move_s, post_s=0.0, trigger_fn=_on_trigger)

    min_frames = max(1, int(round(min_hold_s * FPS)))
    max_ticks = max(min_frames + 10, int(round(max_wait_s * FPS * 4)))
    emitted = 0
    tick = 0
    while tick < max_ticks:
        app.processEvents()
        w = state["worker"]
        finished_now = state["done"] or ready_fn() or (
            tick > 6 and w is not None and not getattr(w, "is_running", False)
        )
        if finished_now and emitted >= min_frames:
            break
        if tick % emit_every == 0 or finished_now:
            rec.emit(1)
            emitted += 1
        tick += 1
    for _ in range(5):
        app.processEvents()


def find_groupbox(sw: SpectralWidget, substr: str) -> QGroupBox:
    for gb in sw.findChildren(QGroupBox):
        if substr in gb.title():
            return gb
    raise KeyError(f"GroupBox '{substr}' not found")


def axes_row_rect_in_win(sw: SpectralWidget, main_win: QMainWindow, row_idx: int) -> Optional[Tuple[int, int, int, int]]:
    if sw.canvas is None or sw._axes is None:
        return None
    n_cols = sw._axes.shape[1]
    bb0 = sw._axes[row_idx, 0].get_window_extent()
    bb1 = sw._axes[row_idx, n_cols - 1].get_window_extent()
    ch = sw.canvas.height()
    tl = sw.canvas.mapTo(main_win, QPoint(0, 0))
    x0 = tl.x() + int(round(min(bb0.x0, bb1.x0))) - 46
    x1 = tl.x() + int(round(max(bb0.x1, bb1.x1))) + 14
    y0 = tl.y() + int(round(ch - max(bb0.y1, bb1.y1))) - 28
    y1 = tl.y() + int(round(ch - min(bb0.y0, bb1.y0))) + 38
    return (x0, y0, x1, y1)


def log_step(rec: TutorialRecorder, name: str):
    print(f"[TIMING] {name}: frame={rec.frame_idx} (t={rec.frame_idx / FPS:.2f}s)", flush=True)


def main():
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ZARR_OUT_PATH.exists():
        shutil.rmtree(ZARR_OUT_PATH)

    from napari._qt.qt_event_loop import get_qapp

    app = get_qapp()
    vm = ViewerModel(title="napari — cellstream stimulus CWT analyzer")
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    tools3d_mod.current_viewer = lambda: vm
    long_mod.current_viewer = lambda: vm

    main_win = QMainWindow()
    main_win.setWindowTitle("napari — cellstream stimulus CWT analyzer")
    main_win.setStyleSheet(
        get_stylesheet("dark") + '\nQWidget { font-family: "Arial", "Nimbus Sans", sans-serif; }'
    )
    mb = main_win.menuBar()
    for m_name in ("File", "Edit", "View", "Plugins", "Window", "Help"):
        mb.addMenu(m_name)

    central = QWidget()
    root_lay = QHBoxLayout(central)
    root_lay.setContentsMargins(6, 6, 6, 6)
    root_lay.setSpacing(6)

    left_col = QWidget()
    left_col.setFixedWidth(295)
    l_lay = QVBoxLayout(left_col)
    l_lay.setContentsMargins(2, 2, 2, 2)
    l_lay.setSpacing(6)
    layer_controls = QtLayerControlsContainer(vm)
    layer_buttons = QtLayerButtons(vm)
    layer_list = QtLayerList(vm.layers)
    l_lay.addWidget(layer_controls, 0)
    l_lay.addWidget(layer_buttons, 0)
    l_lay.addWidget(layer_list, 1)

    center_col = QWidget()
    center_col.setFixedWidth(660)
    c_lay = QVBoxLayout(center_col)
    c_lay.setContentsMargins(2, 2, 2, 2)
    c_lay.setSpacing(6)
    canvas_proxy = NapariCanvasProxy(vm)
    qt_dims = QtDims(vm.dims)
    c_lay.addWidget(canvas_proxy, 1)
    c_lay.addWidget(qt_dims, 0)

    sw = SpectralWidget(vm, use_gpu=True)
    sw.setFixedWidth(945)
    for sp in sw.findChildren(QSplitter):
        if sp.orientation() == Qt.Horizontal:
            sp.setSizes([385, 540])
        else:
            sp.setSizes([610, 310])

    root_lay.addWidget(left_col)
    root_lay.addWidget(center_col)
    root_lay.addWidget(sw)
    main_win.setCentralWidget(central)
    main_win.resize(WIN_W, GUI_H)
    main_win.show()
    app.processEvents()

    cwt_group = find_groupbox(sw, "Generate CWT features")
    rec = TutorialRecorder(app, main_win, TMP_VIDEO_MP4)
    log_step(rec, "START")

    # =====================================================================
    # STEP 1: LOAD & COMPARE CONSTITUTIVE CARRIER VS STIMULUS DATA-LINE
    # =====================================================================
    rec.call_then_act(
        "STEP 1 / 6",
        "Load Agonist-Stimulus Dataset",
        "Let's open {cyan:timeseries_for_cwt.tif} via {cyan:Open Movie} ({gold:Auto} mode, {gold:dt = 3.00 s}) — a {gold:261-frame}, **3-channel** movie ({green:minD}, {coral:PKC}, {coral:PKA})",
        pill_color=(56, 189, 248),
        highlight=sw.open_movie_button,
    )
    rec.click_button(sw.open_movie_button, move_s=0.65, post_s=0.35, trigger_fn=lambda: sw.open_smart_movie(DATA_PATH))
    img_layer = vm.layers[0]
    img_layer.colormap = "gray"
    vm.layers.selection.active = img_layer
    vm.dims.set_current_step(0, 0)
    vm.dims.set_current_step(1, 0)
    canvas_proxy.render_scene()
    rec.hold(0.45)

    rec.call_then_act(
        "STEP 1 / 6",
        "Constitutive Carrier Signal (Channel 0)",
        "Start on {green:Channel 0 (minD)}, adjust grayscale contrast to {gold:(150, 1550)}, and play at {gold:16 fps} while zooming ({gold:2.1x}) — waves pulse all experiment",
        pill_color=(56, 189, 248),
        highlight=layer_controls,
    )
    rec.drag_contrast_limits(layer_controls, img_layer, (150.0, 1550.0), drag_upper=True, duration_s=1.25)
    rec.highlight_widget = qt_dims
    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=16,
        t_start=0,
        duration_s=5.4,
        set_fps_via_popup=True,
        zoom_event=(canvas_proxy, 0.4, 2.0, 1.0, 2.1, ZOOM_CENTER_ROW, ZOOM_CENTER_COL),
        stop_at_end=True,
    )
    rec.hold(0.45)

    rec.call_then_act(
        "STEP 1 / 6",
        "Switch to Responder Data-Line (Channel 2)",
        "Now switch to {coral:Channel 2 (PKA activity)} at {gold:(11500, 31000)} — quiet at first, then rhythmic co-oscillations erupt after **agonist addition** ({gold:frame ~61})",
        pill_color=(56, 189, 248),
        highlight=qt_dims,
    )
    rec.drag_dim_slider(qt_dims, vm, axis=1, start_val=0, end_val=2, duration_s=0.65)
    rec.drag_contrast_limits(layer_controls, img_layer, (11500.0, 31000.0), drag_upper=True, duration_s=1.15)
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=cur_t, end_val=15, duration_s=0.80)
    rec.highlight_widget = canvas_proxy
    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=16,
        t_start=15,
        duration_s=7.2,
        set_fps_via_popup=False,
        keyframe_at_step={112: "keyframe_t2_01_grayscale_channels.png"},
        stop_at_end=True,
    )
    rec.hold(0.45)
    log_step(rec, "END_STEP_1")

    # =====================================================================
    # STEP 2: PIXEL INSPECTOR — TIME, FFT, AND CWT (DEFAULT BETA=60)
    # =====================================================================
    rec.call_then_act(
        "STEP 2 / 6",
        "Single-Pixel Stimulus Inspection",
        "Hold {cyan:Shift + Click} inside a responding cell ({gold:pixel 131, 98}) to inspect its live **Time**, **FFT**, and **CWT** signatures",
        pill_color=(34, 211, 238),
        highlight=canvas_proxy,
        cursor_badge="Shift + Click",
    )
    px_x, px_y = canvas_proxy.pixel_pos_in_parent(main_win, TARGET_ROW, TARGET_COL)
    rec.move_cursor(px_x, px_y, duration_s=0.65)
    rec.hold(0.22)
    rec.press_pulse(4)
    canvas_proxy.crosshair_rc = (TARGET_ROW, TARGET_COL)
    sw.last_layer = img_layer
    sw.last_x = TARGET_ROW
    sw.last_y = TARGET_COL
    sw.current_time_index = int(vm.dims.current_step[0])
    sw.process_pixel(img_layer, TARGET_ROW, TARGET_COL)
    canvas_proxy.render_scene()
    rec.cursor_badge = None
    rec.hold(0.45)

    r0_box = axes_row_rect_in_win(sw, main_win, 0)
    rec.point_then_explain(
        "STEP 2 / 6",
        "Time Domain — Agonist Turn-On",
        "**Time Domain:** {green:Channel 0 (minD)} oscillates non-stop, whereas {coral:Channel 2 (PKA)} stays flat until **agonist** turns on co-oscillation at {gold:frame ~61}",
        pill_color=(34, 211, 238),
        move_fn=(lambda: rec.move_cursor(float(r0_box[0] + 0.78 * (r0_box[2] - r0_box[0])), float((r0_box[1] + r0_box[3]) * 0.5), duration_s=0.65)) if r0_box else None,
        highlight_rect=r0_box,
        settle_s=0.25,
        admire_s=2.2,
    )

    r1_box = axes_row_rect_in_win(sw, main_win, 1)
    rec.point_then_explain(
        "STEP 2 / 6",
        "FFT Spectrum — Frequency Locking",
        "**FFT Spectrum:** {green:minD} and {coral:PKA} share an identical {gold:~70 mHz} peak — confirming tight coupling, but **FFT** averages away *when* it starts",
        pill_color=(34, 211, 238),
        move_fn=(lambda: rec.move_cursor(float(r1_box[0] + 0.80 * (r1_box[2] - r1_box[0])), float((r1_box[1] + r1_box[3]) * 0.5), duration_s=0.58)) if r1_box else None,
        highlight_rect=r1_box,
        settle_s=0.25,
        admire_s=2.2,
    )

    r2_box = axes_row_rect_in_win(sw, main_win, 2)
    rec.point_then_explain(
        "STEP 2 / 6",
        "CWT Scalogram (Default beta = 60)",
        "**CWT (beta = 60):** {green:minD} power stays constant while {coral:PKA} lights up post-agonist — though high {gold:beta} smears the sharp onset across time",
        pill_color=(34, 211, 238),
        move_fn=(lambda: rec.move_cursor(float(r2_box[0] + 0.74 * (r2_box[2] - r2_box[0])), float(r2_box[1] + 0.65 * (r2_box[3] - r2_box[1])), duration_s=0.60)) if r2_box else None,
        highlight_rect=r2_box,
        settle_s=0.25,
        admire_s=2.2,
    )
    rec.save_keyframe("keyframe_t2_02_pixel_beta60.png")
    log_step(rec, "END_STEP_2")

    # =====================================================================
    # STEP 3: TUNE WAVELET BETA (60 -> 6) FOR TEMPORAL RESPONSIVENESS
    # =====================================================================
    beta_spin = sw.wavelet_params["beta"]
    rec.call_then_act(
        "STEP 3 / 6",
        "Tune Wavelet Beta for Time Resolution",
        "In {cyan:Spectrum Settings}, lower Morse wavelet {gold:beta} from {gold:60} to {gold:6} — a shorter wavelet trades slight scale width for **crisp timing**",
        pill_color=(167, 139, 250),
        highlight=sw.controls_group,
    )
    rec.type_into_spinbox(beta_spin, 6, typed_str="6", move_s=0.60)
    app.processEvents()
    assert sw.cwt_gui.wavelet_parameters.value == {"gamma": 3, "beta": 6}, (
        f"Unexpected propagated wavelet params: {sw.cwt_gui.wavelet_parameters.value}"
    )
    rec.hold(0.45)

    r2_box = axes_row_rect_in_win(sw, main_win, 2)
    rec.point_then_explain(
        "STEP 3 / 6",
        "Sharper Stimulus Onset in CWT",
        "With {gold:beta = 6}, the {coral:PKA} CWT ridge snaps on cleanly right at {gold:frame 61} across wavelet scales {gold:35–90} — matching agonist arrival",
        pill_color=(167, 139, 250),
        move_fn=(lambda: rec.move_cursor(float(r2_box[0] + 0.73 * (r2_box[2] - r2_box[0])), float(r2_box[1] + 0.62 * (r2_box[3] - r2_box[1])), duration_s=0.62)) if r2_box else None,
        highlight_rect=r2_box,
        settle_s=0.25,
        admire_s=2.3,
    )
    rec.save_keyframe("keyframe_t2_03_wavelet_beta6.png")

    rec.call_then_act(
        "STEP 3 / 6",
        "Return to Full Field View",
        "Zoom back to {gold:1.0x} before extracting whole-field **carrier-locked CWT** features with {gold:beta = 6}",
        pill_color=(167, 139, 250),
        highlight=canvas_proxy,
    )
    rec.move_to_widget(canvas_proxy, duration_s=0.55)
    rec.animate_zoom(canvas_proxy, 2.1, 1.0, ZOOM_CENTER_ROW, ZOOM_CENTER_COL, FULL_CENTER_ROW, FULL_CENTER_COL, duration_s=1.05)
    log_step(rec, "END_STEP_3")

    # =====================================================================
    # STEP 4: CARRIER-QUERIED WHOLE-FIELD CWT (CHANNEL 0 = MIND, BETA = 6)
    # =====================================================================
    rec.call_then_act(
        "STEP 4 / 6",
        "Lock CWT onto Carrier Channel 0 (minD)",
        "Expand {cyan:Generate CWT features}, set scales {gold:30–90}, and lock onto {green:carrier_channel = 0 (minD)} to extract coupled data-line power",
        pill_color=(251, 146, 60),
        highlight=cwt_group,
    )
    rec.toggle_groupbox(sw.controls_group, False, move_s=0.52)
    rec.toggle_groupbox(cwt_group, True, move_s=0.52)
    rec.type_into_spinbox(sw.cwt_gui.min_scale, 30, typed_str="30", move_s=0.45)
    rec.type_into_spinbox(sw.cwt_gui.max_scale, 90, typed_str="90", move_s=0.45)
    rec.type_into_spinbox(sw.cwt_gui.carrier_channel, 0, typed_str="0", move_s=0.45)
    sw.cwt_gui.blocks.value = "64"
    sw.cwt_gui.use_gpu.value = True
    sw.cwt_gui.downsample_by.value = 1.0
    app.processEvents()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rec.hold(0.40)

    cwt_btn = sw.cwt_gui.call_button.native
    rec.call_then_act(
        "STEP 4 / 6",
        "Compute Time-Resolved Coupled Power",
        "Click {cyan:Generate CWT Features} to query {coral:PKC} & {coral:PKA} along {green:minD}'s instantaneous carrier ridge using {gold:beta = 6} on **CUDA**",
        pill_color=(251, 146, 60),
        highlight=cwt_btn,
        mid_keyframe="keyframe_t2_04a_mid_typing_still.png",
    )
    trigger_worker_button(
        app,
        rec,
        cwt_btn,
        launch_fn=lambda: sw.cwt_gui(),
        ready_fn=lambda: any(l.name == "freq" for l in vm.layers),
        min_hold_s=1.4,
        max_wait_s=25.0,
        emit_every=2,
    )

    amp_layer = [l for l in vm.layers if l.name == "amp"][0]
    freq_layer = [l for l in vm.layers if l.name == "freq"][0]
    zsc_layer = [l for l in vm.layers if l.name == "z_score"][0]
    cwt_root_item = sw.results_tree.topLevelItem(0)
    if cwt_root_item is not None:
        cwt_root_item.setExpanded(True)
    app.processEvents()
    rec.hold(0.45)
    log_step(rec, "END_STEP_4")

    # =====================================================================
    # STEP 5: INSPECT POWER ONSET & BUILD CYAN+MAGENTA ADDITIVE COMPOSITE
    # =====================================================================
    rec.call_then_act(
        "STEP 5 / 6",
        "Constitutive Carrier Power Over Time",
        "Isolate grayscale {coral:amp} on {green:Channel 0 (minD)} at {gold:(0.08, 1.45)} and press **Play** — carrier power stays active pre- and post-stimulus",
        pill_color=(52, 211, 153),
        highlight=layer_list,
    )
    rec.click_layer_eye(layer_list, vm, img_layer, False, move_s=0.45)
    rec.click_layer_eye(layer_list, vm, zsc_layer, False, move_s=0.42)
    rec.click_layer_eye(layer_list, vm, freq_layer, False, move_s=0.42)
    rec.click_layer_row(layer_list, vm, amp_layer, move_s=0.42)
    amp_layer.colormap = "gray"
    vm.dims.set_current_step(0, 20)
    vm.dims.set_current_step(1, 0)
    app.processEvents()
    rec.drag_contrast_limits(layer_controls, amp_layer, (0.08, 1.45), drag_upper=True, duration_s=1.05)

    rec.highlight_widget = canvas_proxy
    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=16,
        t_start=20,
        duration_s=5.0,
        set_fps_via_popup=False,
        sync_sw=sw,
        stop_at_end=True,
    )
    rec.hold(0.40)

    rec.call_then_act(
        "STEP 5 / 6",
        "Sudden Stimulus Power Appearance",
        "Switch {coral:amp} to {coral:Channel 2 (PKA)} at {gold:(0.022, 0.195)} and scrub across {gold:frame 61} — cells abruptly ignite upon **agonist stimulation**",
        pill_color=(52, 211, 153),
        highlight=qt_dims,
    )
    rec.drag_dim_slider(qt_dims, vm, axis=1, start_val=0, end_val=2, duration_s=0.60, sync_sw=sw)
    rec.drag_contrast_limits(layer_controls, amp_layer, (0.022, 0.195), drag_upper=True, duration_s=1.05)
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=cur_t, end_val=20, duration_s=0.75, sync_sw=sw)
    rec.highlight_widget = canvas_proxy
    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=16,
        t_start=20,
        duration_s=6.5,
        set_fps_via_popup=False,
        sync_sw=sw,
        keyframe_at_step={112: "keyframe_t2_05_pka_power_onset.png"},
        stop_at_end=True,
    )
    rec.hold(0.45)

    # Clear multi-channel CWT layers via QtLayerButtons delete button so independent single-channel amps composite cleanly
    rec.call_then_act(
        "STEP 5 / 6",
        "Overlay Carrier & Responder Power",
        "Now **clear** the 4D CWT layers and **double-click** {green:channel 0} and {coral:channel 2} **amp** in {cyan:Results History} to composite them in dual colors",
        pill_color=(52, 211, 153),
        highlight=sw.results_panel,
    )
    vm.layers.selection = {amp_layer, freq_layer, zsc_layer}
    app.processEvents()
    rec.click_button(layer_buttons.deleteButton, move_s=0.55, post_s=0.30, trigger_fn=lambda: vm.layers.remove_selected())

    ch0_item = ch2_item = None
    amp0_item = amp2_item = None
    if cwt_root_item is not None:
        cwt_root_item.setExpanded(True)
        for ci in range(cwt_root_item.childCount()):
            child = cwt_root_item.child(ci)
            if child.text(0) == "0":
                ch0_item = child
            elif child.text(0) == "2":
                ch2_item = child
    if ch0_item is not None:
        ch0_item.setExpanded(True)
        for j in range(ch0_item.childCount()):
            if ch0_item.child(j).text(0) == "amp":
                amp0_item = ch0_item.child(j)
    if ch2_item is not None:
        ch2_item.setExpanded(True)
        for j in range(ch2_item.childCount()):
            if ch2_item.child(j).text(0) == "amp":
                amp2_item = ch2_item.child(j)
    assert amp0_item is not None and amp2_item is not None, "Could not locate 0/amp and 2/amp in Results History"

    rec.click_tree_item(sw.results_tree, amp0_item, sw=sw, double=True, move_s=0.55, post_s=0.35)
    rec.click_tree_item(sw.results_tree, amp2_item, sw=sw, double=True, move_s=0.50, post_s=0.35)

    car_amp_layer = [l for l in vm.layers if l.name.endswith("_0_amp")][0]
    pka_amp_layer = [l for l in vm.layers if l.name.endswith("_2_amp")][0]

    rec.call_then_act(
        "STEP 5 / 6",
        "Additive Cyan + Magenta Overlay",
        "Color {green:minD (0_amp)} in {cyan:cyan}, style {coral:PKA (2_amp)} in {coral:magenta} with {cyan:additive} blending, and play across **stimulus onset**",
        pill_color=(52, 211, 153),
        highlight=layer_controls,
    )
    rec.click_layer_row(layer_list, vm, car_amp_layer, move_s=0.45)
    ctrl_car = layer_controls.currentWidget()
    rec.select_combobox_item(ctrl_car._colormap_control.colormap_combobox, "cyan", move_s=0.50, post_s=0.22)
    rec.drag_contrast_limits(layer_controls, car_amp_layer, (0.08, 1.45), drag_upper=True, duration_s=0.95)

    rec.click_layer_row(layer_list, vm, pka_amp_layer, move_s=0.45)
    ctrl_pka = layer_controls.currentWidget()
    rec.select_combobox_item(ctrl_pka._colormap_control.colormap_combobox, "magenta", move_s=0.50, post_s=0.22)
    rec.select_combobox_item(ctrl_pka._opacity_blending_controls.blend_combobox, "additive", move_s=0.48, post_s=0.22)
    rec.drag_contrast_limits(layer_controls, pka_amp_layer, (0.025, 0.19), drag_upper=True, duration_s=0.95)

    canvas_proxy.crosshair_rc = None
    vm.dims.set_current_step(0, 20)
    canvas_proxy.render_scene()
    rec.highlight_widget = canvas_proxy

    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=16,
        t_start=20,
        duration_s=7.8,
        set_fps_via_popup=False,
        sync_sw=sw,
        zoom_event=(canvas_proxy, 2.4, 3.8, 1.0, 1.85, ZOOM_CENTER_ROW, ZOOM_CENTER_COL),
        keyframe_at_step={
            35: "keyframe_t2_06a_pre_stim_cyan.png",
            115: "keyframe_t2_06b_post_stim_coupled.png",
        },
        stop_at_end=False,
    )
    rec.animate_zoom(canvas_proxy, 1.85, 1.0, ZOOM_CENTER_ROW, ZOOM_CENTER_COL, FULL_CENTER_ROW, FULL_CENTER_COL, duration_s=0.95)
    pb_t = qt_dims.slider_widgets[0].play_button
    rec.move_to_widget(pb_t, duration_s=0.50)
    rec.press_pulse(4)
    pb_t._handle_stop()
    app.processEvents()
    rec.hold(0.45)
    log_step(rec, "END_STEP_5")

    # =====================================================================
    # STEP 6: EXPORT RESULTS TO ZARR & .TOML FOR DOWNSTREAM SINGLE-CELL RUNS
    # =====================================================================
    TOML_GUI_OUT = OUT_DIR / "tutorial_02_gui_export.toml"
    if TOML_GUI_OUT.exists():
        TOML_GUI_OUT.unlink()

    rec.call_then_act(
        "STEP 6 / 6",
        "Export CWT Store (.zarr) & Pipeline (.toml)",
        "Select {coral:CWT_Result_1} in {cyan:Results History} and click {cyan:Write to Zarr} + {green:Export .toml} for downstream single-cell & CLI runs",
        pill_color=(56, 189, 248),
        highlight=sw.results_panel,
    )
    rec.click_tree_item(sw.results_tree, cwt_root_item, sw=sw, double=False, move_s=0.52, post_s=0.25)

    # Patch blocking Qt dialogs so save_result_to_zarr and export_result_to_toml write genuinely to disk
    orig_get_save = spectral_mod.QFileDialog.getSaveFileName
    orig_msg_info = QMessageBox.information

    def _patched_save_name(*args, **kwargs):
        flt = str(args[3]) if len(args) > 3 else str(kwargs.get("filter", ""))
        if ".toml" in flt.lower():
            return (str(TOML_GUI_OUT), "TOML Pipeline (*.toml)")
        return (str(ZARR_OUT_PATH), "Zarr Store (*.zarr)")

    def _patched_msg_info(parent, title, text, *args, **kwargs):
        box = QMessageBox(QMessageBox.Information, title, text, QMessageBox.Ok, parent)
        main_g = main_win.mapToGlobal(QPoint(0, 0))
        box.adjustSize()
        box.move(main_g + QPoint(1160, 620))
        box.show()
        app.processEvents()
        rec.hold(0.85)
        ok_btn = box.button(QMessageBox.Ok)
        if ok_btn is not None:
            ok_g = ok_btn.mapToGlobal(ok_btn.rect().center())
            rec.move_cursor(float(ok_g.x() - main_g.x()), float(ok_g.y() - main_g.y()), duration_s=0.42)
            rec.hold(0.14)
            rec.press_pulse(3)
        box.accept()
        box.deleteLater()
        app.processEvents()
        return QMessageBox.Ok

    spectral_mod.QFileDialog.getSaveFileName = staticmethod(_patched_save_name)
    QMessageBox.information = staticmethod(_patched_msg_info)
    try:
        rec.click_button(sw.write_zarr_button, move_s=0.52, post_s=0.22)
        rec.click_button(sw.export_toml_button, move_s=0.50, post_s=0.22)
    finally:
        spectral_mod.QFileDialog.getSaveFileName = orig_get_save
        QMessageBox.information = orig_msg_info

    assert ZARR_OUT_PATH.exists(), f"Expected Zarr export at {ZARR_OUT_PATH}"
    assert TOML_GUI_OUT.exists(), f"Expected exported .toml at {TOML_GUI_OUT}"

    rec.point_then_explain(
        "STEP 6 / 6",
        "Ready for Single-Cell Trajectory Extraction",
        "Pair the exported {coral:.zarr} store with {cyan:extract_cwt_cellstreams} or run the exported {green:.toml} pipeline via {cyan:cellstream run} on full cohorts",
        pill_color=(56, 189, 248),
        move_fn=lambda: rec.move_to_widget(sw.results_panel, duration_s=0.55),
        highlight=sw.results_panel,
        settle_s=0.25,
        admire_s=2.4,
    )
    rec.save_keyframe("keyframe_t2_07_write_zarr.png")

    log_step(rec, "FINISH")
    total_dur_s = rec.frame_idx / float(FPS)
    rec.finish()

    print(f"Synthesizing {total_dur_s:.2f}s lo-fi hip-hop track at 5% volume...", flush=True)
    synthesize_lofi_hiphop_wav(TMP_AUDIO_WAV, duration_s=total_dur_s, sr=44100, master_volume=0.05)

    mux_cmd = [
        FFMPEG_BIN,
        "-y",
        "-i", str(TMP_VIDEO_MP4),
        "-i", str(TMP_AUDIO_WAV),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-shortest",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    res = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr}")

    print(
        f"WROTE_TUTORIAL_02: {OUT_MP4} frames={rec.frame_idx} duration_s={total_dur_s:.2f} "
        f"size_mb={OUT_MP4.stat().st_size / (1024**2):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
