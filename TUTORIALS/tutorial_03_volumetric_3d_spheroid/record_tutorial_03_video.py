#!/usr/bin/env python3
"""
Record a 1920x1080 (30 fps, H.264 + 5% lo-fi hip-hop AAC) Call-and-Response
screencast tutorial driving the real napari-cellstream 5D & 3D Tools GUI on
a Day-10 MCF10A spheroid (`d10_s2_starved_EGF_spim`: `C01=ERK-KTR`, `C02=MinD carrier`):

  Step 1: Smart memory-bounded SPIM load -> cortical MinD waves in Channel 1 (2D slice & 3D Volume view
          with real surface propagation), then Shift+Click spike-free voxel (Z=7, Y=46, X=88).
  Step 2: Scrubbing the Time trackbar back and forth reveals severe 3D (Z, Y, X) drift.
  Step 3: 3D Tools -> 3D Z-Stack Registration (dZ, dY, dX) locks the spheroid rock-steady across
          the 2-hour movie, dramatically purifying single-voxel MinD + ERK co-oscillation spectra.
  Step 4: 3D Tools -> Z-slabbed memory-safe 3D Volumetric FM Barcode (15–52 mHz, Z-thresh 4.5).
  Step 5: Scrub 2D optical Z-slices to reveal distinct depth-resolved cellular FM barcodes.
  Step 6: 3D Tools -> Built-in 3D Beer-Lambert Cutaway Turntable Renderer + Write to Zarr / .toml.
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
import time
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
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
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTabWidget,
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
from napari._qt.widgets.qt_viewer_buttons import QtLayerButtons, QtViewerButtons

import napari_cellstream._3d_tools_widgets as tools3d_mod
import napari_cellstream._fft_widget as fft_mod
import napari_cellstream._cwt_widget as cwt_mod
import napari_cellstream._stft_widget as stft_mod
import napari_cellstream._image_tools_widgets as tools_mod
import napari_cellstream._long_movie_widgets as long_mod
import napari_cellstream.spectral_analyzer as spectral_mod
from napari_cellstream.spectral_analyzer import SpectralWidget
from cellstream.viz3d import render_volumetric_raycast

DATA_PATH = str(TUTORIAL_DIR / "d10_s2_starved_EGF_spim")
OUT_DIR = TUTORIAL_DIR / "outputs"
SCRATCH_DIR = OUT_DIR / "keyframes"
ZARR_OUT_PATH = OUT_DIR / "d10_s2_vocoder_3d.zarr"
OUT_MP4 = TUTORIAL_DIR / "tutorial_03_volumetric_3d_spheroid.mp4"

TMP_DIR = Path(tempfile.gettempdir())
TMP_VIDEO_MP4 = TMP_DIR / "tutorial_03_video_only.mp4"
TMP_AUDIO_WAV = TMP_DIR / "tutorial_03_lofi.wav"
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

# Programmatically verified spike-free joint MinD+ERK voxel after 3D registration (41.52 mHz)
TARGET_Z = 7
TARGET_ROW, TARGET_COL = 46, 88
ZOOM_CENTER_ROW, ZOOM_CENTER_COL = 56.0, 76.0
FULL_CENTER_ROW, FULL_CENTER_COL = 70.0, 70.0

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
    Generate an original, royalty-free chill lo-fi hip-hop bed (72 BPM swung Rhodes
    chords in F major / D minor 9th, warm sub bass, dusty boom-bap drums) at 5% volume.
    """
    rng = np.random.default_rng(303)
    n_samples = max(sr, int(round((duration_s + 0.35) * sr)))
    l_buf = np.zeros(n_samples, dtype=np.float64)
    r_buf = np.zeros(n_samples, dtype=np.float64)

    bpm = 72.0
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s

    def midi_to_hz(m: float) -> float:
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    # Fmaj9 -> Em7 -> Dm9 -> Bbmaj9
    progression = [
        ([53, 57, 60, 64, 67], 41),  # Fmaj9
        ([52, 55, 59, 62, 67], 40),  # Em7
        ([50, 57, 60, 64, 65], 38),  # Dm9
        ([46, 53, 57, 60, 62], 34),  # Bbmaj9
    ]

    def add_rhodes_chord(t0: float, dur: float, notes: List[int], amp: float = 0.22):
        i0 = max(0, int(round(t0 * sr)))
        ln = int(round(min(dur + 0.55, (n_samples - i0) / float(sr)) * sr))
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        attack = 1.0 - np.exp(-tt / 0.022)
        env = attack * np.exp(-tt / (dur * 0.88))
        tine_env = attack * np.exp(-tt / 0.14)
        sig = np.zeros(ln, dtype=np.float64)
        for idx, m in enumerate(notes):
            f = midi_to_hz(m)
            det = 1.0 + (idx - 2) * 0.00042
            w = 2.0 * math.pi * f * det * tt
            sig += (0.72 * np.sin(w) + 0.19 * np.sin(2.0 * w) * tine_env / np.maximum(env, 1e-6) + 0.07 * np.sin(3.0 * w))
        sig = np.tanh(0.85 * sig / max(1, len(notes))) * env * amp
        lfo_l = 0.88 + 0.12 * np.sin(2.0 * math.pi * 1.6 * tt)
        lfo_r = 0.88 + 0.12 * np.sin(2.0 * math.pi * 1.6 * tt + 0.85)
        l_buf[i0 : i0 + ln] += sig * lfo_l
        r_buf[i0 : i0 + ln] += sig * lfo_r

    def add_bell_note(t0: float, midi_note: float, amp: float = 0.075):
        i0 = max(0, int(round(t0 * sr)))
        ln = min(int(round(0.65 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-tt / 0.012)) * np.exp(-tt / 0.28)
        f = midi_to_hz(midi_note)
        sig = (np.sin(2.0 * math.pi * f * tt) + 0.15 * np.sin(4.0 * math.pi * f * tt)) * env * amp
        l_buf[i0 : i0 + ln] += sig * 0.86
        r_buf[i0 : i0 + ln] += sig * 1.14

    def add_bass(t0: float, dur: float, midi_note: int, amp: float = 0.24):
        i0 = max(0, int(round(t0 * sr)))
        ln = min(int(round((dur + 0.15) * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-tt / 0.015)) * np.exp(-tt / (dur * 0.82))
        f = midi_to_hz(midi_note)
        sig = np.tanh(1.1 * (0.85 * np.sin(2.0 * math.pi * f * tt) + 0.24 * np.sin(4.0 * math.pi * f * tt))) * env * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_kick(t0: float, amp: float = 0.30):
        i0 = max(0, int(round(t0 * sr)))
        ln = min(int(round(0.28 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        f_inst = 44.0 + 68.0 * np.exp(-tt / 0.028)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
        env = (1.0 - np.exp(-tt / 0.003)) * np.exp(-tt / 0.095)
        sig = np.tanh(1.25 * np.sin(phase) * env) * amp
        l_buf[i0 : i0 + ln] += sig
        r_buf[i0 : i0 + ln] += sig

    def add_snare(t0: float, amp: float = 0.15):
        i0 = max(0, int(round(t0 * sr)))
        ln = min(int(round(0.18 * sr)), n_samples - i0)
        if i0 >= n_samples or ln <= 8:
            return
        tt = np.arange(ln, dtype=np.float64) / float(sr)
        body = np.sin(2.0 * math.pi * (175.0 * np.exp(-tt / 0.05) + 115.0) * tt) * np.exp(-tt / 0.045)
        noise = rng.standard_normal(ln) * np.exp(-tt / 0.065)
        sos_sn = sp_signal.butter(2, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos")
        noise = sp_signal.sosfilt(sos_sn, noise)
        sig = (0.45 * body + 0.72 * noise) * amp
        l_buf[i0 : i0 + ln] += sig * 0.94
        r_buf[i0 : i0 + ln] += sig * 1.06

    def add_hat(t0: float, amp: float = 0.048):
        i0 = max(0, int(round(t0 * sr)))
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
            add_bell_note(bar_t + 1.5 * beat_s + swing_off, chord[-1] + 5, amp=0.058)
            add_bell_note(bar_t + 3.5 * beat_s + swing_off, chord[-2], amp=0.048)

        add_bass(bar_t, beat_s * 1.3, bass_root, amp=0.23)
        add_bass(bar_t + 1.5 * beat_s + swing_off, beat_s * 0.7, bass_root + 7, amp=0.16)
        add_bass(bar_t + 2.5 * beat_s + swing_off, beat_s * 1.0, bass_root, amp=0.20)
        if bar_idx % 2 == 1:
            add_bass(bar_t + 3.5 * beat_s + swing_off, beat_s * 0.45, next_bass + 2, amp=0.14)

        add_kick(bar_t, amp=0.30)
        add_kick(bar_t + 2.5 * beat_s + swing_off, amp=0.25)
        if bar_idx % 2 == 1:
            add_kick(bar_t + 2.0 * beat_s, amp=0.14)
        add_snare(bar_t + 1.0 * beat_s + rng.uniform(-0.004, 0.005), amp=0.14)
        add_snare(bar_t + 3.0 * beat_s + rng.uniform(-0.004, 0.005), amp=0.15)

        for eighth in range(8):
            ht = bar_t + 0.5 * eighth * beat_s + (swing_off if eighth % 2 == 1 else 0.0)
            vel = 0.042 if eighth % 2 == 0 else 0.028
            add_hat(ht + rng.uniform(-0.003, 0.004), amp=vel)

    vinyl = sp_signal.sosfilt(
        sp_signal.butter(2, [450.0, 2600.0], btype="bandpass", fs=sr, output="sos"),
        rng.standard_normal(n_samples),
    ) * 0.0042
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
    """
    Qt microscopy viewport reflecting ViewerModel layers, blending, 2D slice dims,
    and true 3D Volume rendering (when `vm.dims.ndisplay == 3`) in offscreen Qt.
    """

    def __init__(self, vm: ViewerModel, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.vm = vm
        self.crosshair_rc: Optional[Tuple[int, int]] = None
        self.zoom: float = 1.0
        self.src_hw: Tuple[int, int] = (140, 140)
        self.center_rc: Tuple[float, float] = (FULL_CENTER_ROW, FULL_CENTER_COL)
        self.cam_azim: float = -35.0
        self.cam_elev: float = 22.0
        self._vol3d_cache: Dict[Tuple, np.ndarray] = {}

        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #0b0e14; border: 1px solid #262e3d;")
        self.setMinimumSize(500, 500)
        self._image_rect_in_self: Tuple[int, int, int, int] = (0, 0, 500, 500)
        self._crop_bounds: Tuple[float, float, float, float] = (0.0, 140.0, 0.0, 140.0)
        self._f_hud = ImageFont.truetype(FONT_REG_PATH, 14)

        self.vm.dims.events.current_step.connect(self.render_scene)
        self.vm.dims.events.ndisplay.connect(self.render_scene)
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

    def set_3d_camera(self, azim_deg: float, elev_deg: float = 22.0):
        self.cam_azim = float(azim_deg)
        self.cam_elev = float(elev_deg)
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
        arr = layer.data
        is_rgb = bool(getattr(layer, "rgb", False))
        n_non_rgb = arr.ndim - 1 if is_rgb else arr.ndim
        if n_non_rgb <= 2:
            return np.asarray(arr)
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

    def _render_3d_mode(self, step: Tuple[int, ...]) -> np.ndarray:
        vis_layers = [l for l in self.vm.layers if getattr(l, "visible", True) and not getattr(l, "rgb", False)]
        target = self.vm.layers.selection.active
        if target not in vis_layers:
            target = vis_layers[-1] if vis_layers else None
        if target is None or target.data.ndim < 3:
            return np.full((128, 128, 3), 0.05, dtype=np.float32)

        arr = target.data
        t_cur = int(step[0]) if len(step) > 0 else 0
        c_cur = int(step[2]) if len(step) > 2 else 0
        cl = getattr(target, "contrast_limits", (0.0, 1000.0))
        cl_key = (round(float(cl[0]), 2), round(float(cl[1]), 2))
        az_k = round(self.cam_azim, 1)
        el_k = round(self.cam_elev, 1)
        ckey = (id(target), arr.ndim, t_cur if arr.ndim >= 4 else 0, c_cur if arr.ndim == 5 else 0, az_k, el_k, cl_key)
        if ckey in self._vol3d_cache:
            return self._vol3d_cache[ckey]

        if arr.ndim == 5:
            vol_3d = np.asarray(arr[min(t_cur, arr.shape[0] - 1), :, min(c_cur, arr.shape[2] - 1)], dtype=np.float32)
            sc = tuple(float(x) for x in target.scale)
            vox = (sc[1], sc[3], sc[4]) if len(sc) == 5 else (2.5, 0.8125, 0.8125)
        elif arr.ndim == 4:
            vol_3d = np.asarray(arr[min(t_cur, arr.shape[0] - 1)], dtype=np.float32)
            vox = tuple(float(x) for x in target.scale[-3:])
        else:
            vol_3d = np.asarray(arr, dtype=np.float32)
            vox = tuple(float(x) for x in target.scale[-3:])

        lo, hi = cl_key
        wt_thr = lo + 0.20 * max(1.0, hi - lo)
        rgb_3d = render_volumetric_raycast(
            scalar_zyx=vol_3d,
            weight_zyx=vol_3d,
            structural_zyx=vol_3d,
            voxel_um=vox,
            azimuth_deg=self.cam_azim,
            elevation_deg=self.cam_elev,
            mode="smoked_glass",
            cmap="gray",
            vmin=lo,
            vmax=hi,
            weight_thresh=wt_thr,
            extinction=0.34,
            max_grid_size=128,
            bg_rgb=(0.043, 0.055, 0.078),
        )
        if len(self._vol3d_cache) > 128:
            self._vol3d_cache.clear()
        self._vol3d_cache[ckey] = rgb_3d
        return rgb_3d

    def render_scene(self, event=None):
        vw = max(2, self.width())
        vh = max(2, self.height())
        step = tuple(int(x) for x in self.vm.dims.current_step)
        is_3d = int(getattr(self.vm.dims, "ndisplay", 2)) == 3

        canvas_rgb: Optional[np.ndarray] = None
        src_h, src_w = self.src_hw

        if is_3d:
            canvas_rgb = self._render_3d_mode(step)
            src_h, src_w = int(canvas_rgb.shape[0]), int(canvas_rgb.shape[1])
            self.src_hw = (src_h, src_w)
            z, crow, ccol = 1.0, 0.5 * src_h, 0.5 * src_w
        else:
            for layer in self.vm.layers:
                if not isinstance(layer, napari.layers.Image):
                    continue
                if not getattr(layer, "visible", True):
                    continue
                slc = self._slice_layer(layer, step)
                if slc is None or slc.ndim < 2:
                    continue
                src_h, src_w = int(slc.shape[0]), int(slc.shape[1])
                self.src_hw = (src_h, src_w)
                op = float(getattr(layer, "opacity", 1.0))
                blend = str(getattr(layer, "blending", "translucent_no_depth")).lower()

                if getattr(layer, "rgb", False) and slc.ndim == 3 and slc.shape[-1] in (3, 4):
                    raw_rgb = slc[..., :3]
                    layer_rgb = raw_rgb.astype(np.float32)
                    if np.issubdtype(np.asarray(raw_rgb).dtype, np.integer) or float(np.nanmax(layer_rgb)) > 1.5:
                        layer_rgb = layer_rgb / 255.0
                    layer_rgb = np.clip(layer_rgb, 0.0, 1.0)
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

        resamp = PilImage.Resampling.NEAREST if (not is_3d and z >= 2.2) else PilImage.Resampling.BILINEAR
        pil_scaled = pil_img.resize((disp_w, disp_h), resample=resamp, box=(c0, r0, c1, r1))

        bg = PilImage.new("RGB", (vw, vh), (11, 14, 20))
        ox = (vw - disp_w) // 2
        oy = (vh - disp_h) // 2
        bg.paste(pil_scaled, (ox, oy))
        self._image_rect_in_self = (ox, oy, disp_w, disp_h)

        draw = ImageDraw.Draw(bg)
        draw.rectangle([ox - 1, oy - 1, ox + disp_w + 1, oy + disp_h + 1], outline=(56, 72, 98), width=2)

        if not is_3d and self.crosshair_rc is not None:
            r_px, c_px = self.crosshair_rc
            if c0 <= c_px + 0.5 <= c1 and r0 <= r_px + 0.5 <= r1:
                cx = ox + int(round(((c_px + 0.5) - c0) / (c1 - c0) * disp_w))
                cy = oy + int(round(((r_px + 0.5) - r0) / (r1 - r0) * disp_h))
                draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(0, 229, 255), width=2)
                draw.line([cx - 19, cy, cx - 6, cy], fill=(0, 229, 255), width=2)
                draw.line([cx + 6, cy, cx + 19, cy], fill=(0, 229, 255), width=2)
                draw.line([cx, cy - 19, cx, cy - 6], fill=(0, 229, 255), width=2)
                draw.line([cx, cy + 6, cx, cy + 19], fill=(0, 229, 255), width=2)

        if is_3d:
            # Subtle 3D axis orientation triad in bottom-left viewport corner
            tx0, ty0 = ox + 36, oy + disp_h - 36
            az = math.radians(self.cam_azim)
            el = math.radians(self.cam_elev)
            draw.line([tx0, ty0, tx0 + int(22 * math.cos(az)), ty0 - int(10 * math.sin(az) * math.sin(el))], fill=(248, 113, 113), width=2)
            draw.line([tx0, ty0, tx0 - int(22 * math.sin(az)), ty0 - int(10 * math.cos(az) * math.sin(el))], fill=(74, 222, 128), width=2)
            draw.line([tx0, ty0, tx0, ty0 - int(24 * math.cos(el))], fill=(96, 165, 250), width=2)

        vis_names = [l.name for l in self.vm.layers if getattr(l, "visible", True)]
        if len(vis_names) >= 2:
            lbl_str = f"Layers: {' + '.join(vis_names[:2])}"
        elif len(vis_names) == 1:
            lbl_str = f"Layer: {vis_names[0]}"
        else:
            active = self.vm.layers.selection.active
            lbl_str = f"Layer: {active.name}" if active is not None else "No active layer"

        if is_3d:
            mode_str = f"3D Volume (Az={self.cam_azim:+.0f}°)"
        else:
            mode_str = f"Step: {step}" + (f" | Zoom: {z:.1f}x" if z > 1.05 else "")
        hud_txt = f"{lbl_str}   |   {mode_str}"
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
    """Call-and-Response / Point-then-Explain screen recorder enforcing zero simultaneous text+cursor overlap."""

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
            d.line([pts_s[i], pts_s[(i + 1) % len(pts_s)]], fill=(15, 23, 42, 255), width=2 * s - 1)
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

        fy = GUI_H
        draw.rectangle([0, fy, VID_W, VID_H], fill=(10, 15, 25))
        box_x0, box_y0, box_x1, box_y1 = 18, fy + 8, VID_W - 18, VID_H - 8
        draw.rounded_rectangle([box_x0, box_y0, box_x1, box_y1], radius=10, fill=(16, 24, 39), outline=(48, 68, 98), width=2)

        pw = int(draw.textlength(self.step_pill, font=self.f_pill)) + 24
        draw.rounded_rectangle([box_x0 + 18, box_y0 + 10, box_x0 + 18 + pw, box_y0 + 34], radius=5, fill=self.pill_color)
        draw.text((box_x0 + 30, box_y0 + 14), self.step_pill, font=self.f_pill, fill=(10, 14, 22))
        if self.section_label:
            draw.text((box_x0 + 18 + pw + 14, box_y0 + 14), self.section_label, font=self.f_sec, fill=(148, 163, 184))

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

    def click_tab(self, tab_widget: QTabWidget, index: int, move_s: float = 0.58, post_s: float = 0.35):
        bar = tab_widget.tabBar()
        tr = bar.tabRect(index)
        c = bar.mapTo(self.main_win, tr.center())
        self.move_cursor(float(c.x()), float(c.y()), duration_s=move_s)
        self.hold(0.16)
        self.press_pulse(4)
        tab_widget.setCurrentIndex(index)
        self.app.processEvents()
        if post_s > 0:
            self.hold(post_s)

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

    def type_into_spinbox(self, mg_or_sb, final_val, typed_str: Optional[str] = None, move_s: float = 0.50):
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
            self.hold(0.20)
            text_seq = str(final_val) if typed_str is None else typed_str
            for i in range(1, len(text_seq) + 1):
                le.setText(text_seq[:i])
                self.app.processEvents()
                self.emit(3)
            self.hold(0.14)
        if hasattr(mg_or_sb, "value") and not callable(mg_or_sb.value):
            mg_or_sb.value = final_val
        elif hasattr(nat, "setValue"):
            nat.setValue(final_val)
        if isinstance(le, QLineEdit):
            le.deselect()
            le.clearFocus()
        self.app.processEvents()
        self.cursor_kind = "arrow"
        self.hold(0.22)

    def click_tree_item(self, tree: QTreeWidget, item: QTreeWidgetItem, move_s: float = 0.52, post_s: float = 0.30):
        tree.scrollToItem(item)
        self.app.processEvents()
        vrect = tree.visualItemRect(item)
        pt = tree.viewport().mapTo(self.main_win, QPoint(min(vrect.left() + 56, vrect.center().x()), vrect.center().y()))
        self.move_cursor(float(pt.x()), float(pt.y()), duration_s=move_s)
        self.hold(0.16)
        self.press_pulse(3)
        tree.setCurrentItem(item)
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
        duration_s: float = 1.25,
    ):
        self.app.processEvents()
        ctrl = layer_controls.currentWidget()
        slider = ctrl._contrast_limits_control.contrast_limits_slider
        smin = float(slider.minimum())
        smax = float(slider.maximum())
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

        self.move_cursor(sx, y_track, duration_s=0.60)
        self.hold(0.18)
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
        self.hold(0.35)

    def drag_dim_slider(
        self,
        qt_dims: QtDims,
        vm: ViewerModel,
        axis: int,
        start_val: int,
        end_val: int,
        duration_s: float = 2.0,
        pause_at_end_s: float = 0.0,
        sync_sw: Optional[SpectralWidget] = None,
        keyframe_at_end: Optional[str] = None,
    ):
        swid = qt_dims.slider_widgets[axis]
        sl = swid.slider
        rng = vm.dims.range[axis]
        vmax = max(1, int(round((rng.stop - rng.start) / max(1e-6, rng.step))))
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

        if keyframe_at_end:
            self.save_keyframe(keyframe_at_end)
        if pause_at_end_s > 0:
            self.hold(pause_at_end_s)
        self.emit(3)
        self.cursor_pressed = False
        self.hold(0.28)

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
        canvas_proxy: Optional[NapariCanvasProxy] = None,
        orbit_3d: Optional[Tuple[float, float]] = None,
        t_stride_per_step: int = 1,
        keyframe_at_end: Optional[str] = None,
        stop_at_end: bool = True,
    ) -> int:
        swid = qt_dims.slider_widgets[axis]
        pb = swid.play_button

        if set_fps_via_popup:
            self.cursor_badge = "Right-Click"
            self.move_to_widget(pb, duration_s=0.58)
            self.hold(0.20)
            self.press_pulse(4)
            self.cursor_badge = None
            pb.popup.show()
            pb.popup.move(pb.mapToGlobal(QPoint(-60, -pb.popup.height() - 8)))
            self.app.processEvents()
            self.hold(0.50)
            self.type_into_spinbox(pb.fpsspin, float(fps_movie), typed_str=str(int(fps_movie)), move_s=0.48)
            swid.fps = float(fps_movie)
            self.hold(0.28)
            pb.popup.hide()
            self.app.processEvents()
            self.hold(0.24)

        self.move_to_widget(pb, duration_s=0.55)
        self.hold(0.18)
        self.press_pulse(4)
        pb._handle_start()
        self.app.processEvents()

        if orbit_3d is not None and canvas_proxy is not None:
            cx, cy = self.widget_center(canvas_proxy)
            self.move_cursor(cx, cy, duration_s=0.55)
            self.cursor_badge = "Drag 3D Orbit"
            self.cursor_pressed = True

        total_vid_frames = max(6, int(round(duration_s * FPS)))
        cur_t = t_start
        d_rng = vm.dims.range[axis]
        rng_max = max(1, int(round((d_rng.stop - d_rng.start) / max(1e-6, d_rng.step))))
        step_every = max(1, int(round(FPS / float(max(1, fps_movie)))))

        for f_i in range(total_vid_frames):
            u = f_i / float(max(1, total_vid_frames - 1))
            if orbit_3d is not None and canvas_proxy is not None:
                az0, az1 = orbit_3d
                canvas_proxy.cam_azim = az0 + (az1 - az0) * min_jerk(u)
            if f_i % step_every == 0:
                cur_t = (cur_t + t_stride_per_step) % (rng_max + 1)
                if sync_sw is not None:
                    sync_sw.last_update_time = 0.0
                vm.dims.set_current_step(axis, cur_t)
                self.app.processEvents()
            self.emit(1)
            if keyframe_at_end and f_i == total_vid_frames // 2:
                self.save_keyframe(keyframe_at_end)

        self.cursor_pressed = False
        self.cursor_badge = None
        if stop_at_end:
            self.move_to_widget(pb, duration_s=0.52)
            self.hold(0.16)
            self.press_pulse(4)
            pb._handle_stop()
            self.app.processEvents()
            self.hold(0.32)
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
        duration_s: float = 1.15,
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
        self.hold(0.28)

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
    min_hold_s: float = 1.2,
    max_emit_frames: int = 54,
    max_wait_s: float = 95.0,
    move_s: float = 0.60,
):
    """Click a worker button, animate bounded spinner/progress, and await real GPU completion."""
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
    t_wall0 = time.time()
    last_emit_t = time.time() - 0.25
    emitted = 0

    while time.time() - t_wall0 < max_wait_s:
        app.processEvents()
        w = state["worker"]
        finished_now = state["done"] or ready_fn() or (
            time.time() - t_wall0 > 0.35 and w is not None and not getattr(w, "is_running", False)
        )
        if finished_now:
            while emitted < min_frames:
                rec.emit(1)
                emitted += 1
            break
        now = time.time()
        if emitted < max_emit_frames and (now - last_emit_t >= 0.08):
            rec.emit(1)
            emitted += 1
            last_emit_t = now
        time.sleep(0.025)
    else:
        raise TimeoutError(f"Timed out after {max_wait_s}s awaiting worker completion")

    for _ in range(5):
        app.processEvents()
    rec.emit(4)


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
    vm = ViewerModel(title="napari — cellstream 3D volumetric spheroid analyzer")
    napari.current_viewer = lambda: vm
    napari.viewer.current_viewer = lambda: vm
    fft_mod.current_viewer = lambda: vm
    cwt_mod.current_viewer = lambda: vm
    stft_mod.current_viewer = lambda: vm
    tools_mod.current_viewer = lambda: vm
    tools3d_mod.current_viewer = lambda: vm
    long_mod.current_viewer = lambda: vm

    main_win = QMainWindow()
    main_win.setWindowTitle("napari — cellstream 3D volumetric spheroid analyzer")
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
    viewer_buttons = QtViewerButtons(vm)
    btn_row = QWidget()
    br_lay = QHBoxLayout(btn_row)
    br_lay.setContentsMargins(0, 0, 0, 0)
    br_lay.setSpacing(4)
    br_lay.addWidget(viewer_buttons)
    br_lay.addWidget(layer_buttons)
    layer_list = QtLayerList(vm.layers)
    l_lay.addWidget(layer_controls, 0)
    l_lay.addWidget(btn_row, 0)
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
            sp.setSizes([600, 320])

    root_lay.addWidget(left_col)
    root_lay.addWidget(center_col)
    root_lay.addWidget(sw)
    main_win.setCentralWidget(central)
    main_win.resize(WIN_W, GUI_H)
    main_win.show()
    app.processEvents()

    rec = TutorialRecorder(app, main_win, TMP_VIDEO_MP4)
    log_step(rec, "START")

    # =====================================================================
    # STEP 1: SMART 3D SPIM LOAD, 3D VOLUME VIEW & SINGLE-VOXEL SPECTRUM
    # =====================================================================
    rec.call_then_act(
        "STEP 1 / 6",
        "Smart 3D SPIM Streaming & Tissue Crop",
        "Click {cyan:Open Movie} ({gold:Auto -> 3D / SPIM}, {gold:dt = 8.98 s}) to stream an {gold:802-frame, 34-Z} live spheroid ({green:d10_s2}) with **tissue cropping**",
        pill_color=(56, 189, 248),
        highlight=sw.open_movie_button,
    )
    rec.click_button(
        sw.open_movie_button,
        move_s=0.65,
        post_s=0.35,
        trigger_fn=lambda: sw.open_smart_movie(DATA_PATH, auto_crop_tissue=True, pool_xy=1),
    )
    raw_layer = vm.layers[0]
    raw_layer.colormap = "gray"
    vm.layers.selection.active = raw_layer
    vm.dims.set_current_step(0, 0)
    vm.dims.set_current_step(1, 15)
    vm.dims.set_current_step(2, 0)
    canvas_proxy.render_scene()
    rec.hold(0.45)

    rec.call_then_act(
        "STEP 1 / 6",
        "Watch Propagating MinD Waves in 2D Slice",
        "Switch to {green:Channel 1 (MinD carrier)}, tune contrast to {gold:(35, 420)}, and press **Play** ({gold:7 fps}) to watch cortical **MinD waves** sweep around cells",
        pill_color=(56, 189, 248),
        highlight=layer_controls,
    )
    rec.drag_dim_slider(qt_dims, vm, axis=2, start_val=0, end_val=1, duration_s=0.65)
    rec.drag_contrast_limits(layer_controls, raw_layer, (35.0, 420.0), drag_upper=True, duration_s=1.05)
    cur_t = rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=7,
        t_start=0,
        duration_s=3.2,
        set_fps_via_popup=True,
        t_stride_per_step=1,
        stop_at_end=True,
    )

    rec.call_then_act(
        "STEP 1 / 6",
        "Live MinD Surface Waves in 3D Volume View",
        "Toggle {cyan:3D Volume view} and orbit the intact spheroid while **MinD waves** propagate live across its **3D surface**",
        pill_color=(56, 189, 248),
        highlight=viewer_buttons.ndisplayButton,
    )
    rec.highlight_widget = viewer_buttons.ndisplayButton
    rec.click_button(
        viewer_buttons.ndisplayButton,
        move_s=0.60,
        post_s=0.30,
        trigger_fn=lambda: setattr(vm.dims, "ndisplay", 3),
    )
    canvas_proxy.cam_azim = -32.0
    canvas_proxy.render_scene()
    rec.highlight_widget = canvas_proxy
    rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=7,
        t_start=cur_t,
        duration_s=5.0,
        set_fps_via_popup=False,
        canvas_proxy=canvas_proxy,
        orbit_3d=(-32.0, 28.0),
        t_stride_per_step=1,
        keyframe_at_end="keyframe_t3_01_3d_volume_waves.png",
        stop_at_end=True,
    )
    rec.hold(0.35)

    rec.call_then_act(
        "STEP 1 / 6",
        "Single-Voxel 5D Spectrum Inspection",
        "Return to **2D slices**, move to {gold:Z = 7}, zoom in, and {cyan:Shift + Click} a wave-active cell ({gold:Z=7, Y=46, X=88}) for **Time / FFT / CWT**",
        pill_color=(56, 189, 248),
        highlight=viewer_buttons.ndisplayButton,
    )
    rec.click_button(
        viewer_buttons.ndisplayButton,
        move_s=0.55,
        post_s=0.25,
        trigger_fn=lambda: setattr(vm.dims, "ndisplay", 2),
    )
    rec.drag_dim_slider(qt_dims, vm, axis=1, start_val=15, end_val=TARGET_Z, duration_s=0.75)
    rec.move_to_widget(canvas_proxy, duration_s=0.45)
    rec.animate_zoom(canvas_proxy, 1.0, 1.85, FULL_CENTER_ROW, FULL_CENTER_COL, ZOOM_CENTER_ROW, ZOOM_CENTER_COL, duration_s=1.0)
    rec.cursor_badge = "Shift + Click"
    px_x, px_y = canvas_proxy.pixel_pos_in_parent(main_win, TARGET_ROW, TARGET_COL)
    rec.move_cursor(px_x, px_y, duration_s=0.55)
    rec.hold(0.18)
    rec.press_pulse(4)
    canvas_proxy.crosshair_rc = (TARGET_ROW, TARGET_COL)
    sw.last_layer = raw_layer
    sw.last_x = TARGET_ROW
    sw.last_y = TARGET_COL
    sw.last_z = TARGET_Z
    sw.current_time_index = int(vm.dims.current_step[0])
    sw.process_pixel(raw_layer, TARGET_ROW, TARGET_COL, z=TARGET_Z)
    canvas_proxy.render_scene()
    rec.cursor_badge = None
    rec.hold(0.45)

    r1_box = axes_row_rect_in_win(sw, main_win, 1)
    rec.point_then_explain(
        "STEP 1 / 6",
        "Unregistered Voxel Spectrum Baseline",
        "Even before drift correction you can see {gold:~41 mHz} {coral:Ch 0 (ERK-KTR)} & {green:Ch 1 (MinD)} peaks — but specimen motion makes the voxel leave the cell late in time",
        pill_color=(56, 189, 248),
        move_fn=(lambda: rec.move_cursor(float(r1_box[0] + 0.72 * (r1_box[2] - r1_box[0])), float((r1_box[1] + r1_box[3]) * 0.5), duration_s=0.58)) if r1_box else None,
        highlight_rect=r1_box,
        settle_s=0.25,
        admire_s=2.2,
    )
    rec.save_keyframe("keyframe_t3_02_unregistered_voxel.png")
    rec.move_to_widget(canvas_proxy, duration_s=0.45)
    rec.animate_zoom(canvas_proxy, 1.85, 1.0, ZOOM_CENTER_ROW, ZOOM_CENTER_COL, FULL_CENTER_ROW, FULL_CENTER_COL, duration_s=0.90)
    log_step(rec, "END_STEP_1")

    # =====================================================================
    # STEP 2: SCRUBBING TIME REVEALS SEVERE 3D (Z, Y, X) DRIFT
    # =====================================================================
    rec.call_then_act(
        "STEP 2 / 6",
        "Spot Severe 3D Drift by Scrubbing Time",
        "Grab the {cyan:Time} slider and scrub {gold:frame 0 → 801 → 0} at fixed {gold:Z = 7} — notice the crosshair stays put as the whole spheroid drifts away",
        pill_color=(251, 146, 60),
        highlight=qt_dims,
    )
    cur_t = int(vm.dims.current_step[0])
    rec.drag_dim_slider(
        qt_dims,
        vm,
        axis=0,
        start_val=cur_t,
        end_val=801,
        duration_s=2.6,
        pause_at_end_s=0.55,
        sync_sw=sw,
        keyframe_at_end="keyframe_t3_03_severe_3d_drift.png",
    )
    rec.point_then_explain(
        "STEP 2 / 6",
        "Lateral + Axial Focus Drift Across 2 Hours",
        "Over {gold:120 min}, the spheroid translates {coral:~12 px (10 um)} sideways **and** sinks nearly {coral:2 Z-planes} out of focus — distorting single-voxel traces",
        pill_color=(251, 146, 60),
        move_fn=lambda: rec.move_cursor(*canvas_proxy.pixel_pos_in_parent(main_win, TARGET_ROW, TARGET_COL - 12), duration_s=0.60),
        highlight=canvas_proxy,
        settle_s=0.25,
        admire_s=2.3,
    )
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=801, end_val=0, duration_s=1.8, sync_sw=sw)
    log_step(rec, "END_STEP_2")

    # =====================================================================
    # STEP 3: HARDCORE 3D (dZ, dY, dX) Z-STACK REGISTRATION VIA 3D TOOLS
    # =====================================================================
    rec.call_then_act(
        "STEP 3 / 6",
        "Open 3D Tools -> 3D Z-Stack Registration",
        "Switch to the new {cyan:3D Tools} tab — wave-safe **3D registration** averages blocks over {gold:30 s} to ignore traveling waves and lock {gold:(dZ, dY, dX)}",
        pill_color=(167, 139, 250),
        highlight=sw.toolbox_tabs,
    )
    rec.click_tab(sw.toolbox_tabs, 1, move_s=0.58, post_s=0.35)
    tools3d_mod.register_3d_widget.reg_channel.value = 0
    tools3d_mod.register_3d_widget.temporal_block_s.value = 30.0
    tools3d_mod.register_3d_widget.upsample_factor.value = 6
    tools3d_mod.register_3d_widget.align_channel_lag.value = True
    tools3d_mod.register_3d_widget.use_gpu.value = True
    app.processEvents()

    reg_btn = tools3d_mod.register_3d_widget.call_button.native
    rec.call_then_act(
        "STEP 3 / 6",
        "Run GPU 3D Registration + Lag Compensation",
        "Click {cyan:Register 3D Z-Stack (dZ, dY, dX)} to align all {gold:802 × 34} planes on GPU and compensate the {gold:3.87 s} SPIM sweep lag",
        pill_color=(167, 139, 250),
        highlight=reg_btn,
    )
    trigger_worker_button(
        app,
        rec,
        reg_btn,
        launch_fn=lambda: tools3d_mod.register_3d_widget(),
        ready_fn=lambda: any(l.name.endswith("_reg3d") for l in vm.layers),
        min_hold_s=1.6,
        max_wait_s=95.0,
    )
    reg_layer = [l for l in vm.layers if l.name.endswith("_reg3d")][0]
    reg_layer.contrast_limits = (35.0, 420.0)
    vm.dims.set_current_step(2, 1)

    rec.call_then_act(
        "STEP 3 / 6",
        "Scrubback Verification After 3D Registration",
        "Hide the raw movie and scrub {cyan:Time} {gold:0 → 801 → 0} again — the entire 3D spheroid stays **rock-steady** under the crosshair across every Z plane",
        pill_color=(167, 139, 250),
        highlight=layer_list,
    )
    rec.click_layer_eye(layer_list, vm, raw_layer, False, move_s=0.45)
    rec.click_layer_row(layer_list, vm, reg_layer, move_s=0.42)
    vm.dims.set_current_step(2, 1)
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=0, end_val=801, duration_s=2.4, pause_at_end_s=0.40, sync_sw=sw)
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=801, end_val=0, duration_s=1.6, sync_sw=sw)

    rec.cursor_badge = "Shift + Click"
    px_x, px_y = canvas_proxy.pixel_pos_in_parent(main_win, TARGET_ROW, TARGET_COL)
    rec.move_cursor(px_x, px_y, duration_s=0.52)
    rec.hold(0.16)
    rec.press_pulse(4)
    sw.last_layer = reg_layer
    sw.last_x = TARGET_ROW
    sw.last_y = TARGET_COL
    sw.last_z = TARGET_Z
    sw.process_pixel(reg_layer, TARGET_ROW, TARGET_COL, z=TARGET_Z)
    rec.cursor_badge = None
    rec.hold(0.35)

    r0_box = axes_row_rect_in_win(sw, main_win, 0)
    rec.point_then_explain(
        "STEP 3 / 6",
        "Stabilized 2-Hour Single-Voxel Co-Oscillation",
        "With 3D drift removed, {coral:Ch 0 (ERK-KTR)} & {green:Ch 1 (MinD)} lock steadily onto our {gold:41.5 mHz} target voxel for the full {gold:120-min} experiment",
        pill_color=(167, 139, 250),
        move_fn=(lambda: rec.move_cursor(float(r0_box[0] + 0.65 * (r0_box[2] - r0_box[0])), float((r0_box[1] + r0_box[3]) * 0.5), duration_s=0.55)) if r0_box else None,
        highlight_rect=r0_box,
        settle_s=0.25,
        admire_s=2.3,
    )
    rec.save_keyframe("keyframe_t3_04_registered_locked.png")
    log_step(rec, "END_STEP_3")

    # =====================================================================
    # STEP 4: MEMORY-BOUNDED 3D VOLUMETRIC FM BARCODE
    # =====================================================================
    rec.call_then_act(
        "STEP 4 / 6",
        "Select 3D Volumetric FM Barcode",
        "Switch {cyan:3D Tools} to {cyan:3D Volumetric FM Barcode} — target {green:Ch 1 (MinD carrier)} ({gold:33–46.5 mHz}) in {gold:6 Z-slices/batch} so memory stays bounded",
        pill_color=(52, 211, 153),
        highlight=sw.tools_3d_combo,
    )
    rec.select_combobox_item(sw.tools_3d_combo, "3D Volumetric FM Barcode", move_s=0.58, post_s=0.28)
    rec.type_into_spinbox(tools3d_mod.volumetric_vocoder_3d_widget.carrier_channel, 1, typed_str="1", move_s=0.40)
    rec.type_into_spinbox(tools3d_mod.volumetric_vocoder_3d_widget.min_freq_mhz, 33.0, typed_str="33", move_s=0.42)
    rec.type_into_spinbox(tools3d_mod.volumetric_vocoder_3d_widget.max_freq_mhz, 46.5, typed_str="46.5", move_s=0.42)
    rec.type_into_spinbox(tools3d_mod.volumetric_vocoder_3d_widget.z_thresh, 4.5, typed_str="4.5", move_s=0.42)
    tools3d_mod.volumetric_vocoder_3d_widget.z_slab_size.value = 6
    tools3d_mod.volumetric_vocoder_3d_widget.segment_3d_domains.value = True
    tools3d_mod.volumetric_vocoder_3d_widget.use_gpu.value = True
    app.processEvents()

    voc_btn = tools3d_mod.volumetric_vocoder_3d_widget.call_button.native
    rec.call_then_act(
        "STEP 4 / 6",
        "Extract Memory-Safe 3D Spectral Maps",
        "Click {cyan:Generate 3D FM Barcodes} — {green:4.5 s} on GPU extracts {coral:3D_freq_mhz}, {coral:3D_z_score}, {coral:3D_domains}, and crackle-free {coral:3D_FM_slices}",
        pill_color=(52, 211, 153),
        highlight=voc_btn,
        mid_keyframe="keyframe_t3_05_mid_typing_still.png",
    )
    trigger_worker_button(
        app,
        rec,
        voc_btn,
        launch_fn=lambda: tools3d_mod.volumetric_vocoder_3d_widget(),
        ready_fn=lambda: any(l.name == "3D_FM_slices" for l in vm.layers),
        min_hold_s=1.4,
        max_wait_s=45.0,
    )
    log_step(rec, "END_STEP_4")

    # =====================================================================
    # STEP 5: EXPLORE 2D OPTICAL Z-SLICES OF 3D FM BARCODES
    # =====================================================================
    rec.call_then_act(
        "STEP 5 / 6",
        "Explore 2D Optical Z-Slices Across Depth",
        "Remove the 5D stacks to align axes onto {gold:Z}, zoom gently onto {coral:3D_FM_slices}, and scrub **top → bottom** to resolve distinct FM barcodes per plane",
        pill_color=(34, 211, 238),
        highlight=layer_list,
    )
    vm.layers.selection = {raw_layer, reg_layer}
    app.processEvents()
    rec.click_button(layer_buttons.deleteButton, move_s=0.52, post_s=0.30, trigger_fn=lambda: vm.layers.remove_selected())
    fm_slice_lyr = vm.layers["3D_FM_slices"]
    rec.click_layer_row(layer_list, vm, fm_slice_lyr, move_s=0.45)
    canvas_proxy.crosshair_rc = None
    vm.dims.set_current_step(0, 4)
    rec.move_to_widget(canvas_proxy, duration_s=0.45)
    rec.animate_zoom(canvas_proxy, 1.0, 1.45, FULL_CENTER_ROW, FULL_CENTER_COL, 64.0, 72.0, duration_s=0.85)

    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=4, end_val=15, duration_s=1.4, pause_at_end_s=0.55)
    rec.save_keyframe("keyframe_t3_06_optical_z_slices.png")
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=15, end_val=30, duration_s=1.6, pause_at_end_s=0.45)
    rec.drag_dim_slider(qt_dims, vm, axis=0, start_val=30, end_val=7, duration_s=1.8, pause_at_end_s=0.35)
    rec.animate_zoom(canvas_proxy, 1.45, 1.0, 64.0, 72.0, FULL_CENTER_ROW, FULL_CENTER_COL, duration_s=0.80)

    rec.point_then_explain(
        "STEP 5 / 6",
        "Why 2D Optical Slicing Motivates 3D Raycasting",
        "Each optical plane resolves {green:unique frequency-barcoded cells} without MIP cancellation — now let's render the **entire 3D volume** via built-in raycasting",
        pill_color=(34, 211, 238),
        move_fn=lambda: rec.move_to_widget(canvas_proxy, duration_s=0.50),
        highlight=canvas_proxy,
        settle_s=0.25,
        admire_s=2.2,
    )
    log_step(rec, "END_STEP_5")

    # =====================================================================
    # STEP 6: BUILT-IN 3D RAYCAST TURNTABLE + ZARR / TOML HANDOFF
    # =====================================================================
    rec.call_then_act(
        "STEP 6 / 6",
        "3D Tools -> Built-in Beer-Lambert Raycaster",
        "Select {cyan:3D Raycast & Turntable}, choose {gold:cutaway_turntable} ({gold:90° wedge, turbo}), and click {cyan:Render 3D Raycast} for an interactive 3D spin",
        pill_color=(251, 191, 36),
        highlight=sw.tools_3d_combo,
    )
    rec.select_combobox_item(sw.tools_3d_combo, "3D Raycast & Turntable", move_s=0.55, post_s=0.25)
    tools3d_mod.raycast_3d_widget.render_mode.value = "cutaway_turntable"
    tools3d_mod.raycast_3d_widget.cmap.value = "turbo"
    tools3d_mod.raycast_3d_widget.elevation_deg.value = 20.0
    tools3d_mod.raycast_3d_widget.cutaway_deg.value = 90.0
    tools3d_mod.raycast_3d_widget.z_min.value = 4.5
    tools3d_mod.raycast_3d_widget.turntable_frames.value = 36
    tools3d_mod.raycast_3d_widget.max_grid_size.value = 160
    app.processEvents()

    ray_btn = tools3d_mod.raycast_3d_widget.call_button.native
    trigger_worker_button(
        app,
        rec,
        ray_btn,
        launch_fn=lambda: tools3d_mod.raycast_3d_widget(),
        ready_fn=lambda: any(l.name.startswith("3D_Raycast_") for l in vm.layers),
        min_hold_s=1.4,
        max_wait_s=45.0,
    )
    ray_lyr = [l for l in vm.layers if l.name.startswith("3D_Raycast_")][0]
    other_layers = [l for l in vm.layers if l is not ray_lyr]
    if other_layers:
        vm.layers.selection = set(other_layers)
        app.processEvents()
        rec.click_button(layer_buttons.deleteButton, move_s=0.45, post_s=0.25, trigger_fn=lambda: vm.layers.remove_selected())
    vm.dims.set_range(0, (0.0, float(max(1, len(ray_lyr.data) - 1)), 1.0))
    app.processEvents()
    rec.click_layer_row(layer_list, vm, ray_lyr, move_s=0.40)
    vm.dims.set_current_step(0, 0)
    canvas_proxy.render_scene()

    rec.point_then_explain(
        "STEP 6 / 6",
        "Interactive 90° Cutaway 3D FM Turntable",
        "Press **Play** on {coral:3D_Raycast_cutaway_turntable} — carving a {gold:90° wedge} exposes both exterior shell domains and interior **spheroid architecture**",
        pill_color=(251, 191, 36),
        move_fn=lambda: rec.move_to_widget(canvas_proxy, duration_s=0.48),
        highlight=canvas_proxy,
        settle_s=0.20,
        admire_s=1.5,
    )
    rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=12,
        t_start=0,
        duration_s=3.4,
        set_fps_via_popup=True,
        keyframe_at_end="keyframe_t3_07_3d_raycast_turntable.png",
        stop_at_end=True,
    )

    # 6b: Interactive 3D Cutaway Wave Playback — FM Barcode + Translucent MinD Waves
    wave_w = tools3d_mod.wave_cutaway_3d_widget
    rec.call_then_act(
        "STEP 6 / 6",
        "3D Tools -> 3D Cutaway Wave Playback (MinD)",
        "Switch to {cyan:3D Cutaway Wave Playback} ({gold:fm_wave_cutaway, Ch 1}) to project translucent {green:MinD waves} onto the 90° FM cutaway",
        pill_color=(34, 211, 238),
        highlight=sw.tools_3d_combo,
    )
    rec.select_combobox_item(sw.tools_3d_combo, "3D Cutaway Wave Playback", move_s=0.55, post_s=0.25)
    rec.select_combobox_item(wave_w.wave_mode.native, "fm_wave_cutaway", move_s=0.45, post_s=0.18)
    wave_w.wave_mode.value = "fm_wave_cutaway"
    rec.type_into_spinbox(wave_w.wave_channel, 1, typed_str="1", move_s=0.40)
    rec.type_into_spinbox(wave_w.start_frame, 600, typed_str="600", move_s=0.42)
    rec.type_into_spinbox(wave_w.num_frames, 24, typed_str="24", move_s=0.42)
    wave_w.frame_stride.value = 1
    wave_w.subframe_interp.value = 2
    wave_w.cutaway_deg.value = 90.0
    wave_w.elevation_deg.value = 20.0
    wave_w.rock_angle_deg.value = 20.0
    wave_w.z_min.value = 4.5
    wave_w.max_grid_size.value = 144
    wave_w.use_gpu.value = True
    app.processEvents()

    wave_btn = wave_w.call_button.native
    trigger_worker_button(
        app,
        rec,
        wave_btn,
        launch_fn=lambda: wave_w(),
        ready_fn=lambda: any(l.name == "3D_Cutaway_FM_MinD_Waves" for l in vm.layers),
        min_hold_s=1.2,
        max_wait_s=60.0,
    )
    fm_wave_lyr = vm.layers["3D_Cutaway_FM_MinD_Waves"]
    rec.click_layer_eye(layer_list, vm, ray_lyr, False, move_s=0.40)
    rec.click_layer_row(layer_list, vm, fm_wave_lyr, move_s=0.40)
    vm.dims.set_range(0, (0.0, float(max(1, len(fm_wave_lyr.data) - 1)), 1.0))
    vm.dims.set_current_step(0, 0)
    canvas_proxy.render_scene()

    rec.point_then_explain(
        "STEP 6 / 6",
        "Live Translucent MinD Waves Over 3D FM Scaffold",
        "Play {coral:3D_Cutaway_FM_MinD_Waves} — luminous **MinD wave crests** sweep in real time over both exterior barcodes and carved 90° interior walls",
        pill_color=(34, 211, 238),
        move_fn=lambda: rec.move_to_widget(canvas_proxy, duration_s=0.48),
        highlight=canvas_proxy,
        settle_s=0.20,
        admire_s=1.4,
    )
    rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=15,
        t_start=0,
        duration_s=4.8,
        set_fps_via_popup=False,
        keyframe_at_end="keyframe_t3_07b_fm_mind_wave_cutaway.png",
        stop_at_end=True,
    )

    # 6c: Cool-Warm Heated ERK Signaling Waves Inside the Cutaway Sphere
    rec.call_then_act(
        "STEP 6 / 6",
        "Cutaway Sphere + Cool-Warm Heated ERK Waves",
        "Switch to {gold:responder_wave_cutaway} ({coral:Ch 0 ERK-KTR}, {gold:coolwarm_heated}, {gold:stride=3}) to watch multicellular **ERK waves** fire inside the 3D cutout",
        pill_color=(251, 113, 133),
        highlight=wave_w.wave_mode.native,
    )
    rec.select_combobox_item(wave_w.wave_mode.native, "responder_wave_cutaway", move_s=0.45, post_s=0.18)
    wave_w.wave_mode.value = "responder_wave_cutaway"
    rec.type_into_spinbox(wave_w.wave_channel, 0, typed_str="0", move_s=0.40)
    rec.select_combobox_item(wave_w.wave_cmap.native, "coolwarm_heated", move_s=0.45, post_s=0.18)
    wave_w.wave_cmap.value = "coolwarm_heated"
    rec.type_into_spinbox(wave_w.start_frame, 570, typed_str="570", move_s=0.42)
    rec.type_into_spinbox(wave_w.num_frames, 36, typed_str="36", move_s=0.42)
    rec.type_into_spinbox(wave_w.frame_stride, 3, typed_str="3", move_s=0.40)
    wave_w.subframe_interp.value = 1
    app.processEvents()

    trigger_worker_button(
        app,
        rec,
        wave_btn,
        launch_fn=lambda: wave_w(),
        ready_fn=lambda: any(l.name == "3D_Cutaway_ERK_Waves" for l in vm.layers),
        min_hold_s=1.2,
        max_wait_s=60.0,
    )
    erk_wave_lyr = vm.layers["3D_Cutaway_ERK_Waves"]
    rec.click_layer_eye(layer_list, vm, fm_wave_lyr, False, move_s=0.40)
    rec.click_layer_row(layer_list, vm, erk_wave_lyr, move_s=0.40)
    vm.dims.set_range(0, (0.0, float(max(1, len(erk_wave_lyr.data) - 1)), 1.0))
    vm.dims.set_current_step(0, 0)
    canvas_proxy.render_scene()

    rec.point_then_explain(
        "STEP 6 / 6",
        "Interactive Cool-Warm Heated 3D ERK Playback",
        "Play {coral:3D_Cutaway_ERK_Waves} — icy sapphire troughs flip to fiery crimson & gold as coordinated **ERK-KTR waves** ignite across the spheroid",
        pill_color=(251, 113, 133),
        move_fn=lambda: rec.move_to_widget(canvas_proxy, duration_s=0.48),
        highlight=canvas_proxy,
        settle_s=0.20,
        admire_s=1.4,
    )
    rec.configure_and_play_dims(
        qt_dims,
        vm,
        axis=0,
        fps_movie=12,
        t_start=0,
        duration_s=5.0,
        set_fps_via_popup=False,
        keyframe_at_end="keyframe_t3_07c_erk_heated_wave_cutaway.png",
        stop_at_end=True,
    )

    TOML_GUI_OUT = OUT_DIR / "tutorial_03_gui_export.toml"
    if TOML_GUI_OUT.exists():
        TOML_GUI_OUT.unlink()

    rec.call_then_act(
        "STEP 6 / 6",
        "Export 3D Store (.zarr) & Pipeline (.toml)",
        "Select {coral:Vocoder_3D_Result_1} and click {cyan:Write to Zarr} + {green:Export .toml} — everything scales cleanly across cohorts via {green:tutorial_03_pipeline.toml}",
        pill_color=(56, 189, 248),
        highlight=sw.results_panel,
    )
    voc_item = None
    for ti in range(sw.results_tree.topLevelItemCount()):
        it = sw.results_tree.topLevelItem(ti)
        if it is not None and "Vocoder_3D" in it.text(0):
            voc_item = it
            break
    assert voc_item is not None, "Vocoder_3D_Result_1 missing in Results History"
    rec.click_tree_item(sw.results_tree, voc_item, move_s=0.52, post_s=0.25)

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
            rec.move_cursor(float(ok_g.x() - main_g.x()), float(ok_g.y() - main_g.y()), duration_s=0.45)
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

    assert ZARR_OUT_PATH.exists(), f"Expected exported Zarr at {ZARR_OUT_PATH}"
    assert TOML_GUI_OUT.exists(), f"Expected exported .toml at {TOML_GUI_OUT}"
    rec.point_then_explain(
        "STEP 6 / 6",
        "From Interactive 3D Prototyping to Cohort Runs",
        "Run {cyan:cellstream run tutorial_03_pipeline.toml} outside the GUI to automate 3D registration, Vocoder, burst calling & showcase cards across spheroids",
        pill_color=(56, 189, 248),
        move_fn=lambda: rec.move_to_widget(sw.results_panel, duration_s=0.52),
        highlight=sw.results_panel,
        settle_s=0.22,
        admire_s=2.4,
    )
    rec.save_keyframe("keyframe_t3_08_write_zarr_toml.png")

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
        f"WROTE_TUTORIAL_03: {OUT_MP4} frames={rec.frame_idx} duration_s={total_dur_s:.2f} "
        f"size_mb={OUT_MP4.stat().st_size / (1024**2):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
