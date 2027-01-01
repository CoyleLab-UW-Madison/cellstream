"""
cellstream.metadata

Hardware-aware acquisition metadata inspection (.nd2, .tif/.tiff, .zarr),
stimulation epoch partitioning, Nikon DMD ROI rasterization, physical frequency
unit conversions, and read-only folder manifest generation.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SHAPE_CODE_MAP = {
    3: "Rectangle",
    4: "Polygon",
    5: "Bezier",
    8: "Ellipse",
    9: "Circle",
    10: "Square",
    11: "Ring",
}


def sanitize_metadata(val: Any) -> Any:
    """Recursively convert metadata values to JSON/Zarr-safe Python builtins."""
    if isinstance(val, dict):
        return {str(k): sanitize_metadata(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_metadata(item) for item in val]
    if isinstance(val, np.ndarray):
        return sanitize_metadata(val.tolist())
    if isinstance(val, np.generic):
        return sanitize_metadata(val.item())
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if val is None or isinstance(val, str):
        return val
    return str(val)


@dataclass
class EpochSpec:
    """Contiguous constant-state temporal epoch within a movie."""

    name: str
    state: str  # "CLEAN", "PRE", "ON", "POST"
    i0: int
    i1: int  # exclusive frame index
    t0_s: float
    t1_s: float
    power_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EpochSpec":
        return cls(
            name=str(d["name"]),
            state=str(d["state"]),
            i0=int(d["i0"]),
            i1=int(d["i1"]),
            t0_s=float(d["t0_s"]),
            t1_s=float(d["t1_s"]),
            power_pct=float(d.get("power_pct", 0.0)),
        )


def build_epochs_from_pulses(
    stim_pulses: Sequence[Union[Tuple[float, float, float], Dict[str, Any]]],
    timestamps_s: Sequence[float],
    merge_gap_s: float = 2.5,
    min_segment_s: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    Merge adjacent stimulation pulses separated by `< merge_gap_s` at equal power,
    and partition `[0, T)` into contiguous `PRE`, `ON_k`, and `POST_k` EpochSpec dicts.
    """
    t_arr = np.asarray(timestamps_s, dtype=np.float64)
    n_t = int(len(t_arr))
    if n_t == 0:
        return []

    t_min = float(t_arr[0])
    t_max = float(t_arr[-1])

    norm_pulses: List[Tuple[float, float, float]] = []
    for p in stim_pulses or []:
        if isinstance(p, dict):
            t_on = float(p.get("t_on_s", p.get("t_on", 0.0)))
            t_off = float(p.get("t_off_s", p.get("t_off", t_on)))
            pwr = float(p.get("power_pct", p.get("power_475_pct", 0.0)))
        else:
            t_on, t_off, pwr = float(p[0]), float(p[1]), float(p[2])
        norm_pulses.append((t_on, t_off, pwr))

    if not norm_pulses:
        return [
            EpochSpec(
                name="FULL",
                state="CLEAN",
                i0=0,
                i1=n_t,
                t0_s=t_min,
                t1_s=t_max,
                power_pct=0.0,
            ).to_dict()
        ]

    merged: List[List[float]] = []
    for t_on, t_off, pwr in sorted(norm_pulses, key=lambda x: x[0]):
        if merged and (t_on - merged[-1][1]) < merge_gap_s and abs(pwr - merged[-1][2]) < 1e-3:
            merged[-1][1] = max(merged[-1][1], t_off)
        else:
            merged.append([t_on, t_off, pwr])

    raw_segs: List[Dict[str, Any]] = []
    cursor_t = t_min
    on_idx = 0
    post_idx = 0
    for t_on, t_off, pwr in merged:
        t_on_c = max(t_min, min(t_max, t_on))
        t_off_c = max(t_on_c, min(t_max, t_off))
        if t_on_c - cursor_t > min_segment_s:
            state = "PRE" if on_idx == 0 else "POST"
            if state == "POST":
                post_idx += 1
                name = f"POST_{post_idx}"
            else:
                name = "PRE"
            raw_segs.append({"name": name, "state": state, "t0": cursor_t, "t1": t_on_c, "power": 0.0})
        if t_off_c - t_on_c > 0.5:
            on_idx += 1
            raw_segs.append({"name": f"ON_{on_idx}", "state": "ON", "t0": t_on_c, "t1": t_off_c, "power": pwr})
        cursor_t = t_off_c

    if t_max - cursor_t > min_segment_s:
        state = "PRE" if on_idx == 0 else "POST"
        if state == "POST":
            post_idx += 1
            name = f"POST_{post_idx}"
        else:
            name = "PRE"
        raw_segs.append({"name": name, "state": state, "t0": cursor_t, "t1": t_max, "power": 0.0})

    clean_epochs: List[Dict[str, Any]] = []
    for sg in raw_segs:
        idx = np.where((t_arr >= sg["t0"] - 1e-6) & (t_arr <= sg["t1"] + 1e-6))[0]
        if len(idx) >= 2:
            clean_epochs.append(
                EpochSpec(
                    name=sg["name"],
                    state=sg["state"],
                    i0=int(idx[0]),
                    i1=int(idx[-1]) + 1,
                    t0_s=float(t_arr[int(idx[0])]),
                    t1_s=float(t_arr[int(idx[-1])]),
                    power_pct=float(sg["power"]),
                ).to_dict()
            )

    if not clean_epochs:
        clean_epochs.append(
            EpochSpec(
                name="FULL",
                state="CLEAN",
                i0=0,
                i1=n_t,
                t0_s=t_min,
                t1_s=t_max,
                power_pct=0.0,
            ).to_dict()
        )
    return clean_epochs


def rasterize_dmd_rois(dmd_rois: Sequence[Dict[str, Any]], height: int, width: int) -> np.ndarray:
    """Compatibility wrapper forwarding to `cellstream.workflows.opto_triage.rasterize_dmd_rois`."""
    from .workflows.opto_triage import rasterize_dmd_rois as _impl

    return _impl(dmd_rois=dmd_rois, height=height, width=width)


@dataclass
class AcquisitionMetadata:
    """Structured hardware and acquisition metadata extracted without pixel loading."""

    source_path: str
    format: str
    raw_axes: str
    raw_shape: Tuple[int, ...]
    sizes: Dict[str, int]
    dtype: str
    file_size_bytes: int = 0
    dt_s: Optional[float] = None
    fs_hz: Optional[float] = None
    duration_s: float = 0.0
    timestamps_s: List[float] = field(default_factory=list)
    voxel_um: Dict[str, Optional[float]] = field(default_factory=lambda: {"z": None, "y": None, "x": None})
    channel_names: List[str] = field(default_factory=list)
    channel_delays_s: List[float] = field(default_factory=list)
    turret_info: List[Dict[str, Any]] = field(default_factory=list)
    objective_mag: Optional[float] = None
    objective_na: Optional[float] = None
    camera_name: str = ""
    position_index: Optional[int] = None
    stage_telemetry: Dict[str, Any] = field(default_factory=dict)
    stim_pulses: List[Dict[str, Any]] = field(default_factory=list)
    epochs: List[Dict[str, Any]] = field(default_factory=list)
    dmd_rois: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def axes(self) -> str:
        """Read-only shorthand alias for `raw_axes`."""
        return self.raw_axes

    @property
    def shape(self) -> Tuple[int, ...]:
        """Read-only shorthand alias for `raw_shape`."""
        return self.raw_shape

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_metadata(asdict(self))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AcquisitionMetadata":
        return cls(
            source_path=str(d.get("source_path", "")),
            format=str(d.get("format", "unknown")),
            raw_axes=str(d.get("raw_axes", "")),
            raw_shape=tuple(int(x) for x in d.get("raw_shape", ())),
            sizes={str(k): int(v) for k, v in d.get("sizes", {}).items()},
            dtype=str(d.get("dtype", "float32")),
            file_size_bytes=int(d.get("file_size_bytes", 0)),
            dt_s=float(d["dt_s"]) if d.get("dt_s") is not None else None,
            fs_hz=float(d["fs_hz"]) if d.get("fs_hz") is not None else None,
            duration_s=float(d.get("duration_s", 0.0) or 0.0),
            timestamps_s=[float(x) for x in d.get("timestamps_s", [])],
            voxel_um={
                "z": float(d["voxel_um"]["z"]) if d.get("voxel_um", {}).get("z") is not None else None,
                "y": float(d["voxel_um"]["y"]) if d.get("voxel_um", {}).get("y") is not None else None,
                "x": float(d["voxel_um"]["x"]) if d.get("voxel_um", {}).get("x") is not None else None,
            },
            channel_names=[str(x) for x in d.get("channel_names", [])],
            channel_delays_s=[float(x) for x in d.get("channel_delays_s", [])],
            turret_info=list(d.get("turret_info", [])),
            objective_mag=float(d["objective_mag"]) if d.get("objective_mag") is not None else None,
            objective_na=float(d["objective_na"]) if d.get("objective_na") is not None else None,
            camera_name=str(d.get("camera_name", "")),
            position_index=int(d["position_index"]) if d.get("position_index") is not None else None,
            stage_telemetry=dict(d.get("stage_telemetry", {})),
            stim_pulses=list(d.get("stim_pulses", [])),
            epochs=list(d.get("epochs", [])),
            dmd_rois=list(d.get("dmd_rois", [])),
            warnings=[str(w) for w in d.get("warnings", [])],
        )

    def transformed(
        self,
        downsample_by: Optional[float] = None,
        t_stride: int = 1,
        t_slice: Optional[slice] = None,
        channels: Optional[Sequence[int]] = None,
        z_reduced: bool = True,
        z_policy: Optional[str] = None,
    ) -> "AcquisitionMetadata":
        """Return a derived metadata copy reflecting downsampling, slicing, striding, or Z-reduction."""
        out = copy.deepcopy(self)
        T = int(self.sizes.get("T", 1))

        if downsample_by is not None and downsample_by > 0 and abs(downsample_by - 1.0) > 1e-6:
            out.sizes["Y"] = max(1, int(round(out.sizes.get("Y", 1) * downsample_by)))
            out.sizes["X"] = max(1, int(round(out.sizes.get("X", 1) * downsample_by)))
            for ax_k in ("x", "y"):
                if out.voxel_um.get(ax_k) is not None:
                    out.voxel_um[ax_k] = float(out.voxel_um[ax_k]) / float(downsample_by)

        if z_reduced:
            out.sizes["Z"] = 1

        if channels is not None:
            ch_idx = [int(c) for c in channels]
            out.sizes["C"] = len(ch_idx)
            if out.channel_names:
                out.channel_names = [out.channel_names[c] if c < len(out.channel_names) else f"ch_{c}" for c in ch_idx]
            if out.channel_delays_s:
                out.channel_delays_s = [out.channel_delays_s[c] if c < len(out.channel_delays_s) else 0.0 for c in ch_idx]
            if out.turret_info:
                out.turret_info = [out.turret_info[c] for c in ch_idx if c < len(out.turret_info)]

        # Temporal indexing
        indices = np.arange(T, dtype=np.int64)
        if t_slice is not None:
            indices = indices[t_slice]
        if t_stride is not None and int(t_stride) > 1:
            indices = indices[:: int(t_stride)]

        out.sizes["T"] = int(len(indices))
        if len(self.timestamps_s) == T and len(indices) > 0:
            ts = np.asarray(self.timestamps_s, dtype=np.float64)[indices]
            ts = ts - ts[0]
            out.timestamps_s = [float(v) for v in ts]
            if len(ts) > 1:
                diffs = np.diff(ts)
                pos = diffs[diffs > 0]
                dt_eff = float(np.median(pos)) if len(pos) > 0 else out.dt_s
                out.dt_s = dt_eff
                out.fs_hz = (1.0 / dt_eff) if dt_eff and dt_eff > 0 else None
                out.duration_s = float(ts[-1] - ts[0])
            else:
                out.duration_s = 0.0
        elif self.dt_s is not None and self.dt_s > 0:
            step = int(t_slice.step or 1) if (t_slice is not None and t_slice.step) else 1
            eff_stride = step * max(1, int(t_stride or 1))
            dt_eff = float(self.dt_s) * eff_stride
            out.dt_s = dt_eff
            out.fs_hz = 1.0 / dt_eff
            out.timestamps_s = [float(i * dt_eff) for i in range(len(indices))]
            out.duration_s = float(max(0, len(indices) - 1) * dt_eff)

        if len(out.timestamps_s) == len(indices) and len(indices) > 0:
            if out.stim_pulses and len(self.timestamps_s) == T:
                t_shift = float(self.timestamps_s[int(indices[0])])
                shifted_pulses = [
                    {
                        **p,
                        "t_on_s": float(p.get("t_on_s", 0.0)) - t_shift,
                        "t_off_s": float(p.get("t_off_s", 0.0)) - t_shift,
                    }
                    for p in out.stim_pulses
                ]
                out.stim_pulses = shifted_pulses
                out.epochs = build_epochs_from_pulses(shifted_pulses, out.timestamps_s)
            elif not out.stim_pulses:
                out.epochs = build_epochs_from_pulses([], out.timestamps_s)

        if z_policy is not None:
            out.stage_telemetry = dict(out.stage_telemetry)
            out.stage_telemetry["applied_z_policy"] = str(z_policy)

        if "z_trace_um" in out.stage_telemetry and isinstance(out.stage_telemetry["z_trace_um"], list):
            zt_orig = out.stage_telemetry["z_trace_um"]
            if len(zt_orig) == T:
                out.stage_telemetry = dict(out.stage_telemetry)
                out.stage_telemetry["z_trace_um"] = [float(zt_orig[int(i)]) for i in indices]

        return out


def apply_metadata_overrides(
    meta: AcquisitionMetadata,
    *,
    dt_s: Optional[float] = None,
    voxel_um: Optional[Union[float, int, Sequence[Optional[float]], Dict[str, Any]]] = None,
    channel_names: Optional[Sequence[str]] = None,
    n_channels: Optional[int] = None,
) -> AcquisitionMetadata:
    """
    Apply explicit `[defaults]` / caller metadata overrides (`dt_s`, `voxel_um`, `channel_names`)
    onto a copy of `AcquisitionMetadata` (e.g., for stripped-header TIFFs or mixed cohorts).

    Raises `ValueError` if `channel_names` length does not match dataset channel count `C`.
    """
    out = copy.deepcopy(meta)

    if dt_s is not None:
        dt_val = float(dt_s)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt_s override must be a positive finite number, got {dt_s!r}.")
        out.dt_s = dt_val
        out.fs_hz = 1.0 / dt_val
        T = max(1, int(out.sizes.get("T", 1)))
        out.timestamps_s = [float(i * dt_val) for i in range(T)]
        out.duration_s = float(out.timestamps_s[-1]) if T > 1 else 0.0

    if voxel_um is not None:
        if isinstance(voxel_um, dict):
            for ax in ("z", "y", "x"):
                if ax in voxel_um and voxel_um[ax] is not None:
                    v = float(voxel_um[ax])
                    if not math.isfinite(v) or v <= 0.0:
                        raise ValueError(f"voxel_um['{ax}'] override must be positive, got {voxel_um[ax]!r}.")
                    out.voxel_um[ax] = v
        elif isinstance(voxel_um, (int, float)) and not isinstance(voxel_um, bool):
            v = float(voxel_um)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"voxel_um override must be positive, got {voxel_um!r}.")
            out.voxel_um["y"] = v
            out.voxel_um["x"] = v
        elif isinstance(voxel_um, (list, tuple)):
            vals = list(voxel_um)
            if len(vals) == 2:
                axes_map = (("y", vals[0]), ("x", vals[1]))
            elif len(vals) == 3:
                axes_map = (("z", vals[0]), ("y", vals[1]), ("x", vals[2]))
            else:
                raise ValueError(
                    f"voxel_um sequence override must have length 2 ([y, x]) or 3 ([z, y, x]), got {vals!r}."
                )
            for ax, raw_v in axes_map:
                if raw_v is not None:
                    v = float(raw_v)
                    if not math.isfinite(v) or v <= 0.0:
                        raise ValueError(f"voxel_um['{ax}'] override must be positive, got {raw_v!r}.")
                    out.voxel_um[ax] = v
        else:
            raise ValueError(
                f"Unsupported voxel_um override type {type(voxel_um).__name__}: expected float, [y, x], [z, y, x], or dict."
            )

    if channel_names is not None:
        if isinstance(channel_names, str):
            raise ValueError(
                f"channel_names override must be a list/sequence of channel names, not a bare string ({channel_names!r})."
            )
        names = [str(c).strip() for c in channel_names]
        C_actual = int(n_channels if n_channels is not None else out.sizes.get("C", 1))
        if len(names) != C_actual:
            src_name = Path(out.source_path).name if out.source_path else "<dataset>"
            raise ValueError(
                f"channel_names override has length {len(names)} ({names}), "
                f"but dataset '{src_name}' has C={C_actual} channel(s)."
            )
        out.channel_names = names

    return out


def _extract_nd2_stim_rois(f: Any) -> List[Dict[str, Any]]:
    """Extract Nikon StimulationROI dicts, preferring raw RoiMetadata_v1 to preserve InnerToOuterRatio."""
    rois_out: List[Dict[str, Any]] = []
    raw_meta = None
    try:
        rdr = getattr(f, "_rdr", None)
        if rdr is not None and hasattr(rdr, "chunkmap") and b"CustomData|RoiMetadata_v1!" in rdr.chunkmap:
            raw_meta = rdr._decode_chunk(b"CustomData|RoiMetadata_v1!")
    except Exception:
        raw_meta = None

    f_rois = getattr(f, "rois", None)

    if raw_meta and isinstance(raw_meta, dict) and "RoiMetadata_v1" in raw_meta:
        rm = raw_meta["RoiMetadata_v1"]
        g_size = int(rm.get("Global_Size", 0))
        for i in range(g_size):
            entry = rm.get(f"Global_{i}")
            if not entry:
                continue
            info = entry.get("Info", {})
            interp_type = int(info.get("InterpType", 0))
            shape_code = int(info.get("ShapeType", 0))
            shape_name = SHAPE_CODE_MAP.get(shape_code, f"Shape_{shape_code}")
            rid = int(entry.get("Id", i + 1))
            if f_rois and rid in f_rois:
                shape_name = f_rois[rid].info.shapeType.name
                interp_name = f_rois[rid].info.interpType.name
            else:
                interp_name = "StimulationROI" if interp_type == 4 else f"Interp_{interp_type}"

            if "Stim" not in interp_name and interp_type != 4:
                continue

            ap = entry.get("AnimParams_0", {})
            if not ap.get("Enabled", True):
                continue
            box = ap.get("BoxShape", {})
            ext = ap.get("ExtrudedShape", {})
            bp_raw = ext.get("BasePoints", [])
            base_pts = (
                [[float(p.get("X", 0.0)), float(p.get("Y", 0.0))] for p in bp_raw]
                if isinstance(bp_raw, list)
                else []
            )
            rois_out.append(
                {
                    "id": rid,
                    "shapeType": shape_name,
                    "interpType": interp_name,
                    "stimConfig": str(info.get("StimulationConfigurationUniqueName", "")),
                    "centerX": float(ap.get("CenterX", 0.0)),
                    "centerY": float(ap.get("CenterY", 0.0)),
                    "sizeX": float(box.get("SizeX", 0.0)),
                    "sizeY": float(box.get("SizeY", 0.0)),
                    "rotationZ": float(ap.get("RotationZ", 0.0)),
                    "innerToOuterRatio": float(ap["InnerToOuterRatio"]) if "InnerToOuterRatio" in ap else None,
                    "basePoints": base_pts,
                }
            )
        return rois_out

    if f_rois:
        for rid, r in f_rois.items():
            if "Stim" not in r.info.interpType.name:
                continue
            ap = r.animParams[0] if getattr(r, "animParams", None) else None
            if ap is None or not ap.enabled:
                continue
            bp = (
                [[float(p.x), float(p.y)] for p in ap.extrudedShape.basePoints]
                if getattr(ap, "extrudedShape", None) and getattr(ap.extrudedShape, "basePoints", None)
                else []
            )
            rois_out.append(
                {
                    "id": int(rid),
                    "shapeType": r.info.shapeType.name,
                    "interpType": r.info.interpType.name,
                    "stimConfig": "",
                    "centerX": float(ap.centerX),
                    "centerY": float(ap.centerY),
                    "sizeX": float(ap.boxShape.sizeX),
                    "sizeY": float(ap.boxShape.sizeY),
                    "rotationZ": float(ap.rotationZ),
                    "innerToOuterRatio": None,
                    "basePoints": bp,
                }
            )
    return rois_out


def _parse_nd2_duration_s(raw: str) -> Optional[float]:
    """Parse Nikon Elements duration text such as '50 ms', '0.1 s', or '500 us' into seconds."""
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|msec|s|sec|us|usec|µs|μs)\b", str(raw or ""), flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("ms", "msec"):
        return val * 1e-3
    if unit in ("us", "usec", "µs", "μs"):
        return val * 1e-6
    return val


def _parse_nd2_readout_mhz(raw: str) -> Optional[float]:
    """Parse Nikon Elements readout speed such as '100.0MHz' or '500 kHz' into MHz."""
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(mhz|khz)\b", str(raw or ""), flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return val * 1e-3 if m.group(2).lower() == "khz" else val


def _parse_nd2_turret_planes(desc: str) -> List[Dict[str, Any]]:
    """Extract per-plane optical, exposure, readout, and turret settings from ND2 text_info description."""
    planes: List[Dict[str, Any]] = []
    if not desc:
        return planes
    current: Optional[Dict[str, Any]] = None
    for raw_line in desc.splitlines():
        line = raw_line.strip()
        m = re.match(r"Plane\s*#(\d+)\s*:?", line, flags=re.IGNORECASE)
        if m:
            if current is not None:
                planes.append(current)
            current = {
                "plane_idx": int(m.group(1)),
                "header": line,
                "name": None,
                "exposure_s": None,
                "readout_mhz": None,
                "binning": None,
                "component_count": 1,
                "turret_up": None,
                "turret_lo": None,
            }
            continue
        if current is not None:
            if line.startswith("Name:") and current["name"] is None:
                current["name"] = line.split("Name:", 1)[1].strip()
            elif "Component Count:" in line:
                try:
                    current["component_count"] = int(line.split("Component Count:", 1)[1].strip().split()[0])
                except Exception:
                    pass
            elif "Exposure:" in line and current["exposure_s"] is None:
                current["exposure_s"] = _parse_nd2_duration_s(line.split("Exposure:", 1)[1])
            elif "Readout Speed:" in line and current["readout_mhz"] is None:
                current["readout_mhz"] = _parse_nd2_readout_mhz(line.split("Readout Speed:", 1)[1])
            elif "Binning:" in line and current["binning"] is None:
                current["binning"] = line.split("Binning:", 1)[1].strip().split()[0]
            elif re.search(r"Turret-Up\)?\s*:", line, flags=re.IGNORECASE):
                current["turret_up"] = re.split(r"Turret-Up\)?\s*:", line, maxsplit=1, flags=re.IGNORECASE)[1].strip()
            elif re.search(r"Turret-Lo\)?\s*:", line, flags=re.IGNORECASE):
                current["turret_lo"] = re.split(r"Turret-Lo\)?\s*:", line, maxsplit=1, flags=re.IGNORECASE)[1].strip()
    if current is not None:
        planes.append(current)
    return planes


_SCMOS_CAMERA_KEYWORDS = (
    "prime",
    "orca",
    "kinetix",
    "zyla",
    "neo",
    "sona",
    "fusion",
    "flash",
    "iris",
    "moment",
    "pco",
    "edge",
    "cmos",
)


def _estimate_nd2_exposure_delays_s(
    planes: List[Dict[str, Any]],
    height_px: int,
    width_px: int,
    camera_name: str = "",
) -> Tuple[List[float], List[float], bool]:
    """
    Estimate sequential per-channel exposure-midpoint delays when ND2 stamps identical
    per-channel timestamps (typical of triggered fast-lambda LED switching on Nikon Ti2).

    Returns `(rel_delays_s, midpoints_s, has_turret_switch)` where `rel_delays_s[0] == 0.0`
    and `midpoints_s[k]` is the estimated exposure midpoint (seconds from frame start).
    """
    if len(planes) < 2:
        return [], [], False
    if any(int(p.get("component_count") or 1) > 1 for p in planes):
        return [], [], False
    if any(p.get("exposure_s") is None or float(p["exposure_s"]) <= 0.0 for p in planes):
        return [], [], False

    cam_lo = str(camera_name or "").lower()
    is_scmos_cam = any(tok in cam_lo for tok in _SCMOS_CAMERA_KEYWORDS)
    n_pix = max(0, int(height_px)) * max(0, int(width_px))

    # Model sequential camera exposure + sensor readout blocks across triggered multi-channel
    # planes (accounting for dual-tap sCMOS readout speed) to locate each channel's exposure midpoint.
    midpoints_s: List[float] = []
    t_cursor = 0.0
    for p in planes:
        exp_s = float(p["exposure_s"])
        ro_mhz = p.get("readout_mhz")
        if ro_mhz is not None and float(ro_mhz) > 0.0 and n_pix > 0:
            taps = 2.0 if (is_scmos_cam or float(ro_mhz) >= 50.0) else 1.0
            readout_s = (float(n_pix) / (taps * float(ro_mhz) * 1e6)) + 0.003
            readout_s = min(0.5, max(0.003, readout_s))
        else:
            readout_s = 0.015

        mid_s = t_cursor + 0.5 * exp_s
        midpoints_s.append(round(mid_s, 5))
        p["midpoint_s"] = round(mid_s, 5)
        p["readout_s"] = round(readout_s, 5)
        t_cursor += exp_s + readout_s

    t0 = midpoints_s[0]
    rel_delays_s = [round(m - t0, 4) for m in midpoints_s]

    has_turret_switch = False
    for prev_p, cur_p in zip(planes[:-1], planes[1:]):
        for key in ("turret_up", "turret_lo"):
            a, b = prev_p.get(key), cur_p.get(key)
            if a and b and str(a).strip() != str(b).strip():
                has_turret_switch = True
                break
        if has_turret_switch:
            break

    return rel_delays_s, midpoints_s, has_turret_switch


def _inspect_nd2(path: Path, file_size_bytes: int) -> AcquisitionMetadata:
    import nd2

    with nd2.ND2File(str(path)) as f:
        raw_sizes = {str(k): int(v) for k, v in (getattr(f, "sizes", {}) or {}).items()}
        if not raw_sizes:
            shp = tuple(int(x) for x in f.shape)
            axes = "TZCYX"[-len(shp) :]
            raw_sizes = {ax: s for ax, s in zip(axes, shp)}

        raw_axes = "".join(raw_sizes.keys())
        raw_shape = tuple(raw_sizes.values())
        sizes = {
            "T": int(raw_sizes.get("T", 1)),
            "Z": int(raw_sizes.get("Z", 1)),
            "C": int(raw_sizes.get("C", 1)),
            "Y": int(raw_sizes.get("Y", raw_shape[-2] if len(raw_shape) >= 2 else 1)),
            "X": int(raw_sizes.get("X", raw_shape[-1] if len(raw_shape) >= 1 else 1)),
            "P": int(raw_sizes.get("P", 1)),
        }
        T = sizes["T"]
        C = sizes["C"]
        Z = sizes["Z"]
        dtype_str = str(getattr(f, "dtype", "uint16"))

        voxel_um: Dict[str, Optional[float]] = {"z": None, "y": None, "x": None}
        try:
            vx = f.voxel_size()
            if vx is not None:
                voxel_um["x"] = float(vx.x) if getattr(vx, "x", None) else None
                voxel_um["y"] = float(vx.y) if getattr(vx, "y", None) else None
                voxel_um["z"] = float(vx.z) if getattr(vx, "z", None) else None
        except Exception:
            pass

        channel_names: List[str] = []
        objective_mag: Optional[float] = None
        objective_na: Optional[float] = None
        try:
            meta = getattr(f, "metadata", None)
            if meta is not None and getattr(meta, "channels", None):
                for ch in meta.channels:
                    ch_obj = getattr(ch, "channel", None)
                    channel_names.append(str(getattr(ch_obj, "name", f"ch_{len(channel_names)}")).strip())
                m0 = getattr(meta.channels[0], "microscope", None)
                if m0 is not None:
                    mag = getattr(m0, "objectiveMagnification", None)
                    na = getattr(m0, "objectiveNumericalAperture", None)
                    objective_mag = float(mag) if mag else None
                    objective_na = float(na) if na else None
        except Exception:
            pass
        if not channel_names:
            channel_names = [f"channel_{i}" for i in range(C)]

        ti = getattr(f, "text_info", None) or {}
        if not isinstance(ti, dict):
            ti = {}
        desc = str(ti.get("description", "") or "")
        camera_name = ""
        for ln in desc.splitlines():
            if "Camera Name:" in ln:
                camera_name = ln.split("Camera Name:", 1)[1].strip()
                break
        turret_info = _parse_nd2_turret_planes(desc)

        # Inter-channel acquisition timestamps / turret switching delays at T=0
        channel_delays_s: List[float] = [0.0] * C
        channel_delays_source: str = "none"
        channel_midpoint_times_s: List[float] = []
        turret_switch_unmeasured: bool = False
        try:
            fm0 = f.frame_metadata(0)
            if fm0 is not None and getattr(fm0, "channels", None):
                ch_times = []
                for ch in fm0.channels:
                    tm = getattr(ch, "time", None)
                    rel_ms = getattr(tm, "relativeTimeMs", None) if tm is not None else None
                    ch_times.append(float(rel_ms) / 1000.0 if rel_ms is not None else None)
                if len(ch_times) >= C and ch_times[0] is not None:
                    t0_c = ch_times[0]
                    channel_delays_s = [float(t - t0_c) if t is not None else 0.0 for t in ch_times[:C]]
                    if any(abs(d) > 1e-6 for d in channel_delays_s):
                        channel_delays_source = "nd2_frame_timestamps"
        except Exception:
            pass

        if C > 1 and channel_delays_source == "none" and len(turret_info) >= C:
            est_delays, est_mids, has_turret_sw = _estimate_nd2_exposure_delays_s(
                turret_info[:C],
                height_px=sizes["Y"],
                width_px=sizes["X"],
                camera_name=camera_name,
            )
            if len(est_delays) == C and any(abs(d) > 1e-6 for d in est_delays):
                channel_delays_s = est_delays
                channel_midpoint_times_s = [round(m, 4) for m in est_mids]
                channel_delays_source = "nd2_plane_exposure_estimate"
                turret_switch_unmeasured = bool(has_turret_sw)

        # Timeline timestamps & dt_s without reading pixels
        timestamps_s: List[float] = []
        dt_s: Optional[float] = None
        duration_s: float = 0.0
        ev: List[Dict[str, Any]] = []
        try:
            ev = f.events(orient="records") or []
        except Exception:
            ev = []

        if T > 1 and T <= 2048:
            try:
                loop_indices = getattr(f, "loop_indices", None)
                t_frame_indices: List[int] = []
                if loop_indices:
                    t_map: Dict[int, int] = {}
                    for f_i, entry in enumerate(loop_indices):
                        if (
                            int(entry.get("P", 0)) == 0
                            and int(entry.get("Z", 0)) == 0
                            and int(entry.get("C", 0)) == 0
                        ):
                            t_k = int(entry.get("T", 0))
                            if t_k not in t_map:
                                t_map[t_k] = f_i
                    t_frame_indices = [t_map[t_idx] for t_idx in range(T) if t_idx in t_map]
                else:
                    t_frame_indices = list(range(T))
                t_vals = []
                for f_idx in t_frame_indices:
                    fm = f.frame_metadata(f_idx)
                    t_vals.append(float(fm.channels[0].time.relativeTimeMs) / 1000.0)
                if len(t_vals) >= 2:
                    t0 = t_vals[0]
                    timestamps_s = [float(v - t0) for v in t_vals]
                    diffs = np.diff(np.asarray(timestamps_s, dtype=np.float64))
                    pos = diffs[diffs > 0]
                    if len(pos) > 0:
                        dt_s = float(np.median(pos))
                        duration_s = float(timestamps_s[-1])
            except Exception:
                timestamps_s = []

        if T > 1 and not timestamps_s:
            try:
                t_ev = [
                    float(e["Time [s]"])
                    for e in ev
                    if "Time [s]" in e and "T Index" in e and e["T Index"] == e["T Index"]
                ]
                if len(t_ev) >= T:
                    t0 = t_ev[0]
                    timestamps_s = [float(v - t0) for v in t_ev[:T]]
                    diffs = np.diff(np.asarray(timestamps_s, dtype=np.float64))
                    pos = diffs[diffs > 0]
                    if len(pos) > 0:
                        dt_s = float(np.median(pos))
                        duration_s = float(timestamps_s[-1])
            except Exception:
                pass

        if T > 1 and (dt_s is None or dt_s <= 0.0):
            try:
                t0 = float(f.frame_metadata(0).channels[0].time.relativeTimeMs) / 1000.0
                tlast = float(f.frame_metadata(T - 1).channels[0].time.relativeTimeMs) / 1000.0
                if tlast > t0:
                    duration_s = float(tlast - t0)
                    dt_s = float(duration_s / (T - 1))
            except Exception:
                pass

        if T > 1 and (dt_s is None or dt_s <= 0.0):
            try:
                exp = getattr(f, "experiment", None)
                if exp:
                    p0 = getattr(exp[0], "parameters", None)
                    if p0 is not None:
                        period_ms = float(getattr(p0, "periodMs", 0.0) or 0.0)
                        dur_ms = float(getattr(p0, "durationMs", 0.0) or 0.0)
                        if period_ms > 0.0:
                            dt_s = period_ms / 1000.0
                            duration_s = dt_s * (T - 1)
                        elif dur_ms > 0.0:
                            duration_s = dur_ms / 1000.0
                            dt_s = duration_s / max(1, T - 1)
            except Exception:
                pass

        if not timestamps_s:
            if T > 1 and dt_s and dt_s > 0:
                timestamps_s = [float(i * dt_s) for i in range(T)]
                duration_s = float(timestamps_s[-1])
            elif T >= 1:
                timestamps_s = [0.0] * T

        fs_hz = (1.0 / dt_s) if (dt_s is not None and dt_s > 0.0) else None

        # Stimulation pulses
        stim_ev = [e for e in ev if isinstance(e.get("Events"), str) and "Stimulation" in e["Events"]]
        begins = [e for e in stim_ev if "Begin" in e["Events"]]
        ends = [e for e in stim_ev if "End" in e["Events"]]
        if len(ends) < len(begins) and duration_s > 0:
            ends_eff = ends + [{"Time [s]": duration_s}] * (len(begins) - len(ends))
        else:
            ends_eff = ends

        stim_pulses: List[Dict[str, Any]] = []
        for b, e in zip(begins, ends_eff):
            t_on = float(b["Time [s]"])
            t_off = float(e["Time [s]"])
            m475 = re.search(r"475 nm\s*:\s*([0-9.]+)%", b["Events"])
            m390 = re.search(r"390 nm\s*:\s*([0-9.]+)%", b["Events"])
            p475 = float(m475.group(1)) if m475 else 0.0
            p390 = float(m390.group(1)) if m390 else 0.0
            stim_pulses.append(
                {
                    "t_on_s": round(t_on, 4),
                    "t_off_s": round(max(t_on, t_off), 4),
                    "power_475_pct": p475,
                    "power_390_pct": p390,
                    "power_pct": max(p475, p390),
                }
            )

        # Stage & PFS telemetry
        z_ev_key: Optional[str] = None
        if ev:
            sample_keys = list(ev[0].keys())
            z_ev_key = next((k for k in sample_keys if "Z Coord" in k or "ZDrive" in k or k == "Z"), None)
        xs_um = [float(e["X Coord [µm]"]) for e in ev if "X Coord [µm]" in e and e["X Coord [µm]"] == e["X Coord [µm]"]]
        ys_um = [float(e["Y Coord [µm]"]) for e in ev if "Y Coord [µm]" in e and e["Y Coord [µm]"] == e["Y Coord [µm]"]]
        zs_um = (
            [float(e[z_ev_key]) for e in ev if z_ev_key in e and e[z_ev_key] == e[z_ev_key]]
            if z_ev_key is not None
            else []
        )
        pfs_vals = [int(e["PFS Status"]) for e in ev if "PFS Status" in e and e["PFS Status"] == e["PFS Status"]]

        z_trace_t: List[float] = []
        if Z == 1 and T > 1 and len(zs_um) >= T:
            stride_z = max(1, len(zs_um) // T)
            z_trace_t = [round(float(v), 3) for v in zs_um[::stride_z][:T]]

        if len(xs_um) > 1 and len(ys_um) > 1:
            x0, y0 = xs_um[0], ys_um[0]
            stage_xy_max_disp_um = float(max(math.hypot(x - x0, y - y0) for x, y in zip(xs_um, ys_um)))
        else:
            stage_xy_max_disp_um = 0.0
        stage_z_range_um = float(max(zs_um) - min(zs_um)) if len(zs_um) > 1 else 0.0
        pfs_locked_frac = float(sum(1 for p in pfs_vals if p == 1) / len(pfs_vals)) if pfs_vals else None

        stage_telemetry = {
            "x_um": xs_um[0] if xs_um else None,
            "y_um": ys_um[0] if ys_um else None,
            "z_um": zs_um[0] if zs_um else None,
            "stage_xy_max_disp_um": round(stage_xy_max_disp_um, 4),
            "stage_z_range_um": round(stage_z_range_um, 4),
            "pfs_locked_frac": round(pfs_locked_frac, 4) if pfs_locked_frac is not None else None,
            "channel_delays_source": channel_delays_source,
        }
        if len(z_trace_t) == T and (stage_z_range_um >= 0.25 or T <= 4096):
            stage_telemetry["z_trace_um"] = z_trace_t
        if channel_midpoint_times_s:
            stage_telemetry["channel_midpoint_times_s"] = channel_midpoint_times_s

        dmd_rois = _extract_nd2_stim_rois(f)
        epochs = build_epochs_from_pulses(stim_pulses, timestamps_s)

        warnings_list: List[str] = []
        if channel_delays_s and max(abs(d) for d in channel_delays_s) > 0.15:
            lag_desc = ", ".join(
                f"ch{idx} ({channel_names[idx] if idx < len(channel_names) else idx}): {d:+.3f}s"
                for idx, d in enumerate(channel_delays_s)
                if abs(d) > 0.15
            )
            warnings_list.append(
                f"Inter-channel acquisition delay detected [{lag_desc}] (turret/plane switch); enable phase compensation."
            )
        if turret_switch_unmeasured:
            warnings_list.append(
                "Filter turret changed between ND2 planes while per-channel timestamps were identical; "
                "auto channel_delays_s reflects exposure+readout only (verify turret switch time if needed)."
            )
        if Z > 1:
            warnings_list.append(
                f"Volumetric Z-stack detected (Z={Z}); specify z_policy ('max', 'best_focus', 'focus_weighted', 'keep', etc.)."
            )
        if Z == 1 and stage_z_range_um >= 2.0:
            warnings_list.append(
                f"Axial PFS/meniscus Z-slew of {stage_z_range_um:.2f} um detected; split/seam-aware transforms recommended."
            )
        if pfs_locked_frac is not None and pfs_locked_frac < 0.95:
            warnings_list.append(f"PFS lock dropped below 95% (locked={pfs_locked_frac * 100:.1f}%).")
        if stage_xy_max_disp_um > 5.0:
            warnings_list.append(f"Stage XY displacement {stage_xy_max_disp_um:.2f} um > 5 um; registration recommended.")
        if stim_pulses:
            warnings_list.append(f"Detected {len(stim_pulses)} stimulation pulse(s); split/epoch-aware transforms recommended.")
        if file_size_bytes > 4 * 1024**3:
            warnings_list.append(
                f"Large file ({file_size_bytes / (1024**3):.2f} GB); streaming ring-buffer or T-chunked Zarr recommended."
            )

        return AcquisitionMetadata(
            source_path=str(path),
            format="nd2",
            raw_axes=raw_axes,
            raw_shape=raw_shape,
            sizes=sizes,
            dtype=dtype_str,
            file_size_bytes=file_size_bytes,
            dt_s=dt_s,
            fs_hz=fs_hz,
            duration_s=duration_s,
            timestamps_s=timestamps_s,
            voxel_um=voxel_um,
            channel_names=channel_names,
            channel_delays_s=channel_delays_s,
            turret_info=turret_info,
            objective_mag=objective_mag,
            objective_na=objective_na,
            camera_name=camera_name,
            stage_telemetry=stage_telemetry,
            stim_pulses=stim_pulses,
            epochs=epochs,
            dmd_rois=dmd_rois,
            warnings=warnings_list,
        )


def _canonical_axes_from_tiff(raw_axes: str, raw_shape: Tuple[int, ...]) -> Tuple[str, Dict[str, int]]:
    ax = str(raw_axes or "").upper().replace("S", "C")
    # Remap tifffile generic axes ('Q', 'I', 'R') deterministically if present
    if len(ax) != len(raw_shape):
        ax = "TZCYX"[-len(raw_shape) :]
    else:
        # Replace unrecognized leading dimensions (not in TZCYX)
        chars = list(ax)
        if "Y" not in chars and len(chars) >= 2:
            chars[-2] = "Y"
        if "X" not in chars and len(chars) >= 1:
            chars[-1] = "X"
        for i, ch in enumerate(chars):
            if ch not in ("T", "Z", "C", "Y", "X"):
                for cand in ("T", "Z", "C"):
                    if cand not in chars:
                        chars[i] = cand
                        break
        ax = "".join(chars)

    sizes = {"T": 1, "Z": 1, "C": 1, "Y": 1, "X": 1, "P": 1}
    for ch, s in zip(ax, raw_shape):
        if ch in sizes:
            sizes[ch] = int(s)
    return ax, sizes


def _unit_to_um(val: Optional[str], unit: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    u = (unit or "um").strip().lower()
    if u in ("nm", "nanometer", "nanometers"):
        return v * 1e-3
    if u in ("mm", "millimeter", "millimeters"):
        return v * 1e3
    if u in ("m", "meter", "meters"):
        return v * 1e6
    return v


def _unit_to_sec(val: Optional[str], unit: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    u = (unit or "s").strip().lower()
    if u in ("ms", "millisecond", "milliseconds"):
        return v * 1e-3
    if u in ("us", "µs", "microsecond", "microseconds"):
        return v * 1e-6
    if u in ("min", "minute", "minutes"):
        return v * 60.0
    if u in ("h", "hr", "hour", "hours"):
        return v * 3600.0
    return v


def _inspect_tiff(path: Path, file_size_bytes: int) -> AcquisitionMetadata:
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        raw_shape = tuple(int(x) for x in series.shape)
        raw_axes, sizes = _canonical_axes_from_tiff(getattr(series, "axes", ""), raw_shape)
        dtype_str = str(series.dtype)

        voxel_um: Dict[str, Optional[float]] = {"z": None, "y": None, "x": None}
        dt_s: Optional[float] = None
        channel_names: List[str] = []
        channel_delays_opt: Optional[List[float]] = None

        ij_meta = getattr(tf, "imagej_metadata", None) or {}
        if isinstance(ij_meta, dict):
            if ij_meta.get("finterval") is not None:
                try:
                    fi = float(ij_meta["finterval"])
                    unit = str(ij_meta.get("tunit", "sec")).lower()
                    dt_s = fi / 1000.0 if "ms" in unit else fi
                except (TypeError, ValueError):
                    pass
            if ij_meta.get("spacing") is not None:
                try:
                    voxel_um["z"] = float(ij_meta["spacing"])
                except (TypeError, ValueError):
                    pass

        ome_xml = getattr(tf, "ome_metadata", None)
        if ome_xml:
            try:
                root = ET.fromstring(ome_xml)
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "Pixels":
                        vx_x = _unit_to_um(elem.attrib.get("PhysicalSizeX"), elem.attrib.get("PhysicalSizeXUnit"))
                        vx_y = _unit_to_um(elem.attrib.get("PhysicalSizeY"), elem.attrib.get("PhysicalSizeYUnit"))
                        vx_z = _unit_to_um(elem.attrib.get("PhysicalSizeZ"), elem.attrib.get("PhysicalSizeZUnit"))
                        if vx_x is not None:
                            voxel_um["x"] = vx_x
                        if vx_y is not None:
                            voxel_um["y"] = vx_y
                        if vx_z is not None:
                            voxel_um["z"] = vx_z
                        if dt_s is None and elem.attrib.get("TimeIncrement") is not None:
                            dt_s = _unit_to_sec(elem.attrib.get("TimeIncrement"), elem.attrib.get("TimeIncrementUnit"))
                    elif tag == "Channel":
                        cname = elem.attrib.get("Name") or elem.attrib.get("ID")
                        if cname:
                            channel_names.append(str(cname))
                    elif tag == "Description" and elem.text and "channel_delays_s" in elem.text:
                        try:
                            desc_j = json.loads(elem.text.strip())
                            if isinstance(desc_j, dict) and isinstance(desc_j.get("channel_delays_s"), list):
                                channel_delays_opt = [float(x) for x in desc_j["channel_delays_s"]]
                        except Exception:
                            pass
            except Exception:
                pass

        T = sizes["T"]
        C = sizes["C"]
        Z = sizes["Z"]
        if len(channel_names) != C:
            channel_names = [f"channel_{i}" for i in range(C)]
        if channel_delays_opt is not None and len(channel_delays_opt) == C:
            channel_delays_s = channel_delays_opt
        else:
            channel_delays_s = [0.0] * C

        if dt_s is not None and dt_s > 0:
            fs_hz = 1.0 / dt_s
            timestamps_s = [float(i * dt_s) for i in range(T)]
            duration_s = float(max(0, T - 1) * dt_s)
        else:
            dt_s = None
            fs_hz = None
            timestamps_s = [0.0] * T if T > 0 else []
            duration_s = 0.0

        epochs = build_epochs_from_pulses([], timestamps_s)
        warnings_list: List[str] = []
        if Z > 1:
            warnings_list.append(
                f"Volumetric Z-stack detected (Z={Z}); specify z_policy ('max', 'best_focus', 'focus_weighted', 'keep', etc.)."
            )
        if file_size_bytes > 4 * 1024**3:
            warnings_list.append(
                f"Large file ({file_size_bytes / (1024**3):.2f} GB); streaming ring-buffer or T-chunked Zarr recommended."
            )

        return AcquisitionMetadata(
            source_path=str(path),
            format="tiff",
            raw_axes=raw_axes,
            raw_shape=raw_shape,
            sizes=sizes,
            dtype=dtype_str,
            file_size_bytes=file_size_bytes,
            dt_s=dt_s,
            fs_hz=fs_hz,
            duration_s=duration_s,
            timestamps_s=timestamps_s,
            voxel_um=voxel_um,
            channel_names=channel_names,
            channel_delays_s=channel_delays_s,
            epochs=epochs,
            warnings=warnings_list,
        )


_SPIM_TC_RE_T = re.compile(r"_t(\d+)")
_SPIM_TC_RE_C = re.compile(r"_C(\d+)")


def is_spim_sequence_dir(path: Union[str, Path]) -> bool:
    """
    Return True if `path` is a non-Zarr directory containing Flamingo/SPIM
    metadata (`Workflow.txt` / `FlamingoMetaData.txt`) with time-indexed TIFFs
    or at least 2 `_t..._C...` light-sheet TIFF stacks.
    """
    p = Path(path)
    if not p.exists() or not p.is_dir() or p.suffix.lower() == ".zarr":
        return False
    if (p / ".zarray").exists() or (p / ".zgroup").exists() or (p / "zarr.json").exists():
        return False

    has_meta_txt = (p / "Workflow.txt").exists() or (p / "FlamingoMetaData.txt").exists()
    spim_tifs = 0
    try:
        for child in p.iterdir():
            if not child.is_file() or child.name.startswith("._"):
                continue
            nl = child.name.lower()
            if "_masks" in nl or child.suffix.lower() not in (".tif", ".tiff"):
                continue
            if _SPIM_TC_RE_T.search(child.name) and _SPIM_TC_RE_C.search(child.name):
                spim_tifs += 1
                if (has_meta_txt and spim_tifs >= 1) or spim_tifs >= 2:
                    return True
    except OSError:
        return False
    return False


def discover_spim_timepoints(
    path: Union[str, Path],
) -> Tuple[List[int], List[str], List[List[Path]], int]:
    """
    Scan a Flamingo/SPIM sequence directory for `_t<idx>_..._C<ch>.tif` volumes.
    Skips incomplete timepoints where any expected channel is missing.

    Returns
    -------
    (valid_t_ids, c_tags, frame_paths_T_by_C, n_incomplete_skipped)
    """
    p = Path(path)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"SPIM directory not found: {p}")

    data_map: Dict[int, Dict[str, Path]] = {}
    all_c_tags = set()
    for fp in sorted(p.iterdir()):
        if not fp.is_file() or fp.name.startswith("._"):
            continue
        if "_masks" in fp.name.lower() or fp.suffix.lower() not in (".tif", ".tiff"):
            continue
        mt = _SPIM_TC_RE_T.search(fp.name)
        mc = _SPIM_TC_RE_C.search(fp.name)
        if not (mt and mc):
            continue
        t_val = int(mt.group(1))
        c_tag = f"C{mc.group(1)}"
        data_map.setdefault(t_val, {})[c_tag] = fp
        all_c_tags.add(c_tag)

    c_tags = sorted(all_c_tags)
    if not c_tags or not data_map:
        raise FileNotFoundError(f"No valid SPIM `_t*_C*.tif` stacks found in {p}")

    valid_t_ids: List[int] = []
    frame_paths: List[List[Path]] = []
    n_incomplete = 0
    for t_val in sorted(data_map.keys()):
        ch_dict = data_map[t_val]
        if all(ct in ch_dict for ct in c_tags):
            valid_t_ids.append(t_val)
            frame_paths.append([ch_dict[ct] for ct in c_tags])
        else:
            n_incomplete += 1

    if not valid_t_ids:
        raise ValueError(f"No complete timepoints (containing all channels {c_tags}) found in {p}")

    return valid_t_ids, c_tags, frame_paths, n_incomplete


def _safe_num(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _parse_dd_hh_mm_ss(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    parts = [p.strip() for p in str(val).strip().split(":")]
    if len(parts) != 4:
        return None
    try:
        d, h, m, s = [float(x) for x in parts]
        return float(d * 86400.0 + h * 3600.0 + m * 60.0 + s)
    except ValueError:
        return None


def _parse_kv_settings_text(text: str) -> Dict[str, str]:
    """Parse Flamingo `key = value` settings blocks (preserving last non-empty value per key)."""
    out: Dict[str, str] = {}
    for raw_line in text.splitlines():
        if "=" not in raw_line:
            continue
        k, v = raw_line.split("=", 1)
        k_clean = k.strip()
        v_clean = v.strip()
        if k_clean:
            if k_clean not in out or v_clean:
                out[k_clean] = v_clean
    return out


def _inspect_spim_dir(path: Path) -> AcquisitionMetadata:
    import tifffile

    valid_t_ids, c_tags, frame_paths, n_incomplete = discover_spim_timepoints(path)
    T = len(valid_t_ids)
    C = len(c_tags)

    # Inspect first volume header without reading pixel payload
    first_tif = frame_paths[0][0]
    with tifffile.TiffFile(str(first_tif)) as tf:
        series = tf.series[0]
        s_shape = tuple(int(x) for x in series.shape)
        dtype_str = str(series.dtype)
        if len(s_shape) == 3:
            Z, Y, X = s_shape
        elif len(s_shape) == 2:
            Z, Y, X = 1, s_shape[0], s_shape[1]
        else:
            Z = int(s_shape[-3]) if len(s_shape) >= 3 else 1
            Y = int(s_shape[-2])
            X = int(s_shape[-1])

    file_size_bytes = sum(fp.stat().st_size for row in frame_paths for fp in row if fp.exists())

    wf_kv: Dict[str, str] = {}
    wf_text = ""
    wf_path = path / "Workflow.txt"
    if wf_path.exists():
        wf_text = wf_path.read_text(encoding="utf-8", errors="ignore")
        wf_kv = _parse_kv_settings_text(wf_text)
    else:
        settings_files = sorted(path.glob("*_Settings.txt"))
        if settings_files:
            wf_text = settings_files[0].read_text(encoding="utf-8", errors="ignore")
            wf_kv = _parse_kv_settings_text(wf_text)

    fm_kv: Dict[str, str] = {}
    fm_path = path / "FlamingoMetaData.txt"
    if fm_path.exists():
        fm_kv = _parse_kv_settings_text(fm_path.read_text(encoding="utf-8", errors="ignore"))

    timing_kv: Dict[str, str] = {}
    timing_files = sorted(path.glob("*_ImageTiming.txt"))
    if timing_files:
        timing_kv = _parse_kv_settings_text(timing_files[0].read_text(encoding="utf-8", errors="ignore"))

    voxel_um: Dict[str, Optional[float]] = {"z": None, "y": None, "x": None}
    dz_val = _safe_num(wf_kv.get("Plane spacing (um)") or fm_kv.get("StepSizeZ"))
    if dz_val and dz_val > 0:
        voxel_um["z"] = dz_val

    px_x = _safe_num(fm_kv.get("Pixel size") or fm_kv.get("StepSizeX"))
    px_y = _safe_num(fm_kv.get("Pixel size") or fm_kv.get("StepSizeY"))
    eff_mag: Optional[float] = None
    obj_mag = _safe_num(fm_kv.get("Objective lens magnification"))
    tl_design = _safe_num(fm_kv.get("Tube lens design focal length (mm)"))
    tl_actual = _safe_num(fm_kv.get("Tube lens length (mm)"))
    if obj_mag and tl_design and tl_actual and tl_design > 0:
        eff_mag = obj_mag * (tl_actual / tl_design)
    elif obj_mag:
        eff_mag = obj_mag
    elif fm_kv.get("Name"):
        m_mag = re.search(r"(\d+(?:\.\d+)?)\s*x", fm_kv["Name"], flags=re.IGNORECASE)
        if m_mag:
            eff_mag = float(m_mag.group(1))

    camera_name = str(timing_kv.get("camera") or fm_kv.get("Detector model") or "").strip()
    if (px_x is None or px_y is None) and eff_mag and eff_mag > 0:
        # Flamingo pco.panda 4.2 / sCMOS native 6.5 um detector pixel pitch
        est_xy = round(6.5 / float(eff_mag), 6)
        px_x = px_x if px_x is not None else est_xy
        px_y = px_y if px_y is not None else est_xy
    voxel_um["x"] = px_x
    voxel_um["y"] = px_y

    # Parse active lasers & illumination path
    lasers_info: List[Dict[str, Any]] = []
    if wf_text:
        for line in wf_text.splitlines():
            m_las = re.search(r"Laser\s+.*?(\d+\s*nm).*?=\s*([0-9.,]+)\s+([01])", line, flags=re.IGNORECASE)
            if m_las:
                wl = re.sub(r"\s+", "", m_las.group(1))
                pwr = float(m_las.group(2).replace(",", ""))
                active = int(m_las.group(3)) == 1
                if active:
                    lasers_info.append({"wavelength": wl, "power_pct": pwr})

    if len(lasers_info) == C and C > 0:
        channel_names = [item["wavelength"] for item in lasers_info]
    else:
        channel_names = list(c_tags)

    illum_side = ""
    if "ON" in str(wf_kv.get("Left path", "")).upper():
        illum_side = "I0"
    elif "ON" in str(wf_kv.get("Right path", "")).upper():
        illum_side = "I1"

    # Timing and sequential Z-sweep inter-channel lag
    stack_acq_us = _safe_num(timing_kv.get("stack acquisition time (us)"))
    stack_acq_s = (stack_acq_us / 1e6) if (stack_acq_us and stack_acq_us > 0) else None
    interval_s = _parse_dd_hh_mm_ss(wf_kv.get("Interval (dd:hh:mm:ss)"))
    duration_cfg_s = _parse_dd_hh_mm_ss(wf_kv.get("Duration (dd:hh:mm:ss)"))
    fm_step_t = _safe_num(fm_kv.get("StepSizeT"))

    def _parse_timing_table(tf_path: Path) -> List[Tuple[float, Optional[float]]]:
        rows: List[Tuple[float, Optional[float]]] = []
        try:
            for line in tf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or "=" in s or ":" in s:
                    continue
                parts = s.split()
                t_val = _safe_num(parts[0])
                if t_val is None:
                    continue
                dt_val = _safe_num(parts[1]) if len(parts) >= 2 else None
                rows.append((t_val, dt_val))
        except Exception:
            return []
        return rows

    timing_tables: List[Tuple[Path, List[Tuple[float, Optional[float]]]]] = [
        (tf, _parse_timing_table(tf)) for tf in timing_files
    ]

    dt_s: Optional[float] = None
    if interval_s is not None and interval_s > 0.0:
        dt_s = interval_s
    elif fm_step_t is not None and fm_step_t > 0.0:
        dt_s = fm_step_t
    elif T > 1 and duration_cfg_s is not None and duration_cfg_s > 0.0:
        dt_s = duration_cfg_s / float(T - 1)
    elif timing_tables and timing_tables[0][1]:
        first_rows = timing_tables[0][1]
        col_dts = [r[1] for r in first_rows if r[1] is not None and r[1] > 0.0]
        if col_dts:
            dt_s = float(np.median(np.asarray(col_dts, dtype=np.float64)))
        elif len(first_rows) > 1:
            diffs = np.diff(np.asarray([r[0] for r in first_rows], dtype=np.float64))
            pos = diffs[diffs > 1e-4]
            if len(pos) > 0:
                dt_s = float(np.median(pos))
    if dt_s is None and stack_acq_s is not None and stack_acq_s > 0.0:
        dt_s = stack_acq_s * max(1, C) * 1.15
    elif dt_s is None and T > 1:
        try:
            t_steps = [frame_paths[i][0].stat().st_mtime - frame_paths[0][0].stat().st_mtime for i in range(min(T, 6))]
            diffs = np.diff(np.asarray(t_steps, dtype=np.float64))
            pos = diffs[diffs > 1e-4]
            if len(pos) > 0:
                dt_s = float(np.median(pos))
        except Exception:
            dt_s = None

    timestamps_s = [float(i * dt_s) for i in range(T)] if (dt_s and dt_s > 0) else [0.0] * T
    duration_s = float(max(0, T - 1) * dt_s) if (dt_s and dt_s > 0) else 0.0
    fs_hz = (1.0 / dt_s) if (dt_s and dt_s > 0) else None

    multi_lasers = str(wf_kv.get("Run stack with multiple lasers on", "false")).strip().lower() == "true"
    channel_delays_s = [0.0] * C
    if C > 1 and not multi_lasers:
        table_t0: Dict[str, float] = {}
        for tf_path, rows in timing_tables:
            if not rows:
                continue
            for tag in c_tags:
                if f"_{tag}_" in tf_path.name or tf_path.name.startswith(f"{tag}_"):
                    table_t0[tag] = float(rows[0][0])
                    break
        mtimes_t0: List[float] = []
        try:
            mtimes_t0 = [fp.stat().st_mtime for fp in frame_paths[0]]
        except Exception:
            mtimes_t0 = []
        base_table_t0 = table_t0.get(c_tags[0]) if c_tags else None
        for k in range(1, C):
            lag_k: Optional[float] = None
            tag_k = c_tags[k] if k < len(c_tags) else ""
            if base_table_t0 is not None and tag_k in table_t0:
                dt_k = float(table_t0[tag_k] - base_table_t0)
                if dt_k >= 0.0 and (not dt_s or dt_k < dt_s):
                    lag_k = dt_k
            if lag_k is None and len(mtimes_t0) == C:
                dm = float(mtimes_t0[k] - mtimes_t0[0])
                if dt_s and dt_s > 0 and (0.05 * dt_s <= dm <= 0.95 * dt_s):
                    lag_k = dm
            if lag_k is None:
                if stack_acq_s is not None and dt_s and dt_s > 0:
                    lag_k = float(k) * max(stack_acq_s, 0.43 * dt_s)
                elif dt_s and dt_s > 0:
                    lag_k = float(k) * 0.43 * dt_s
                elif stack_acq_s is not None:
                    lag_k = float(k) * stack_acq_s
            channel_delays_s[k] = round(float(lag_k or 0.0), 4)

    warnings_list: List[str] = []
    if n_incomplete > 0:
        warnings_list.append(f"Skipped {n_incomplete} incomplete SPIM timepoint(s) missing one or more channels.")
    if Z > 1:
        warnings_list.append(f"Volumetric Z-stack detected (Z={Z}); use volumetric_3d workflow or specify z_policy.")
    if max((abs(d) for d in channel_delays_s), default=0.0) > 0.15:
        warnings_list.append(
            f"Sequential Z-sweep inter-channel delay detected ({channel_delays_s} s); enable lag compensation."
        )

    return AcquisitionMetadata(
        source_path=str(path),
        format="spim_dir",
        raw_axes="TZCYX",
        raw_shape=(T, Z, C, Y, X),
        sizes={"T": T, "Z": Z, "C": C, "Y": Y, "X": X, "P": 1},
        dtype=dtype_str,
        file_size_bytes=int(file_size_bytes),
        dt_s=dt_s,
        fs_hz=fs_hz,
        duration_s=duration_s,
        timestamps_s=timestamps_s,
        voxel_um=voxel_um,
        channel_names=channel_names,
        channel_delays_s=channel_delays_s,
        objective_mag=eff_mag,
        camera_name=camera_name,
        stage_telemetry={
            "illum_side": illum_side,
            "lasers": lasers_info,
            "stack_acq_s": stack_acq_s,
            "n_incomplete_skipped": n_incomplete,
            "dark_offset_au": _safe_num(fm_kv.get("Offset")),
        },
        epochs=build_epochs_from_pulses([], timestamps_s),
        warnings=warnings_list,
    )


def _inspect_zarr(path: Path) -> AcquisitionMetadata:
    import zarr

    z = zarr.open(str(path), mode="r")
    if hasattr(z, "attrs") and "acquisition" in z.attrs and isinstance(z.attrs["acquisition"], dict):
        meta = AcquisitionMetadata.from_dict(z.attrs["acquisition"])
        meta.source_path = str(path)
        return meta

    arr = None
    if hasattr(z, "shape"):
        arr = z
    else:
        for cand in ("processed", "raw_timeseries"):
            if cand in z and hasattr(z[cand], "shape"):
                arr = z[cand]
                break

    if arr is None:
        return AcquisitionMetadata(
            source_path=str(path),
            format="zarr",
            raw_axes="",
            raw_shape=(),
            sizes={"T": 1, "Z": 1, "C": 1, "Y": 1, "X": 1, "P": 1},
            dtype="unknown",
        )

    raw_shape = tuple(int(x) for x in arr.shape)
    explicit_axes = None
    if hasattr(arr, "attrs") and arr.attrs.get("axes"):
        explicit_axes = str(arr.attrs["axes"]).upper()
    elif hasattr(z, "attrs") and z.attrs.get("axes"):
        explicit_axes = str(z.attrs["axes"]).upper()

    if explicit_axes and len(explicit_axes) == len(raw_shape):
        raw_axes = explicit_axes
    elif len(raw_shape) == 5:
        raw_axes = "TCZYX" if (raw_shape[1] <= 6 and raw_shape[2] > 6) else "TZCYX"
    elif len(raw_shape) == 4:
        raw_axes = "TCYX"
    else:
        raw_axes = "TZCYX"[-len(raw_shape) :]

    sizes = {"T": 1, "Z": 1, "C": 1, "Y": 1, "X": 1, "P": 1}
    for ax, s in zip(raw_axes, raw_shape):
        if ax in sizes:
            sizes[ax] = int(s)

    return AcquisitionMetadata(
        source_path=str(path),
        format="zarr",
        raw_axes=raw_axes,
        raw_shape=raw_shape,
        sizes=sizes,
        dtype=str(arr.dtype),
        channel_names=[f"channel_{i}" for i in range(sizes["C"])],
        channel_delays_s=[0.0] * sizes["C"],
    )


def inspect_file_metadata(path: Union[str, Path]) -> AcquisitionMetadata:
    """
    Inspect `.nd2`, `.tif`/`.tiff`, `.zarr`, or SPIM sequence directory metadata without reading pixel arrays.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    ext = p.suffix.lower()
    file_size_bytes = p.stat().st_size if p.is_file() else 0
    if ext == ".nd2":
        return _inspect_nd2(p, file_size_bytes)
    if ext in (".tif", ".tiff"):
        return _inspect_tiff(p, file_size_bytes)
    if ext == ".zarr" or (p.is_dir() and ((p / ".zarray").exists() or (p / ".zgroup").exists() or (p / "zarr.json").exists())):
        return _inspect_zarr(p)
    if p.is_dir() and is_spim_sequence_dir(p):
        return _inspect_spim_dir(p)
    if p.is_dir():
        return _inspect_zarr(p)
    raise ValueError(f"Unsupported file format for metadata inspection: {p}")


def build_folder_manifest(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    recursive: bool = True,
    extensions: Tuple[str, ...] = (".nd2", ".tif", ".tiff", ".zarr"),
    output_path: Optional[Union[str, Path]] = None,
    dataframe_output_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Build a read-only acquisition manifest DataFrame across a microscopy directory without loading pixel volumes.
    Treats Flamingo/SPIM `_t..._C...` folders as single logical datasets.
    """
    root = Path(images_directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    candidates: List[Path] = []
    if root.is_dir() and is_spim_sequence_dir(root):
        candidates = [root]
    elif recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            for dn in list(dirnames):
                sub = dp / dn
                if dn.endswith(".zarr") and ".zarr" in ext_set:
                    candidates.append(sub)
                    dirnames.remove(dn)
                elif (sub / ".zarray").exists() or (sub / ".zgroup").exists() or (sub / "zarr.json").exists():
                    if ".zarr" in ext_set:
                        candidates.append(sub)
                    dirnames.remove(dn)
                elif is_spim_sequence_dir(sub):
                    candidates.append(sub)
                    dirnames.remove(dn)
            for fn in sorted(filenames):
                fp = dp / fn
                if fp.suffix.lower() in ext_set:
                    candidates.append(fp)
    else:
        for item in sorted(root.iterdir()):
            if item.suffix.lower() in ext_set or is_spim_sequence_dir(item):
                candidates.append(item)

    candidates = sorted(set(candidates))
    rows: List[Dict[str, Any]] = []
    masks_root = Path(masks_directory) if masks_directory else None

    for fp in candidates:
        try:
            meta = inspect_file_metadata(fp)
            mask_match = None
            if masks_root is not None and masks_root.exists():
                for m_ext in (".tif", ".tiff"):
                    cand = masks_root / f"{fp.stem}_masks{m_ext}"
                    if cand.exists():
                        mask_match = str(cand)
                        break

            rows.append(
                {
                    "filename": fp.name,
                    "rel_path": str(fp.relative_to(root)),
                    "abs_path": str(fp),
                    "format": meta.format,
                    "raw_axes": meta.raw_axes,
                    "raw_shape": "x".join(str(x) for x in meta.raw_shape),
                    "T": meta.sizes.get("T", 1),
                    "Z": meta.sizes.get("Z", 1),
                    "C": meta.sizes.get("C", 1),
                    "Y": meta.sizes.get("Y", 1),
                    "X": meta.sizes.get("X", 1),
                    "dtype": meta.dtype,
                    "file_size_mb": round(meta.file_size_bytes / (1024.0 * 1024.0), 3),
                    "dt_s": meta.dt_s,
                    "fs_hz": meta.fs_hz,
                    "duration_s": round(meta.duration_s, 3),
                    "voxel_x_um": meta.voxel_um.get("x"),
                    "voxel_y_um": meta.voxel_um.get("y"),
                    "voxel_z_um": meta.voxel_um.get("z"),
                    "channel_names": ",".join(meta.channel_names),
                    "max_channel_delay_s": max((abs(d) for d in meta.channel_delays_s), default=0.0),
                    "n_stim_pulses": len(meta.stim_pulses),
                    "n_dmd_rois": len(meta.dmd_rois),
                    "n_epochs": len(meta.epochs),
                    "pfs_locked_frac": meta.stage_telemetry.get("pfs_locked_frac"),
                    "stage_xy_max_disp_um": meta.stage_telemetry.get("stage_xy_max_disp_um"),
                    "mask_path": mask_match,
                    "warnings_json": json.dumps(meta.warnings),
                    "status": "OK",
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "filename": fp.name,
                    "rel_path": str(fp.relative_to(root)),
                    "abs_path": str(fp),
                    "format": fp.suffix.lower().lstrip("."),
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    df = pd.DataFrame(rows)
    out_target = output_path or dataframe_output_path
    if out_target is not None:
        from .io import save_dataframe_safely

        out_p = Path(out_target)
        if out_p.is_dir():
            out_p = out_p / "manifest.parquet"
        save_dataframe_safely(df, out_p, fallback_csv=True)
    return df


def freq_mhz_to_fft_bins(
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    fs_hz: Optional[float] = None,
    n_frames: Optional[int] = None,
) -> Tuple[int, Optional[int]]:
    """
    Convert physical frequency bounds in mHz (`[min_freq_mhz, max_freq_mhz]`) into
    inclusive lower bin `cutoff_frequency_bin` and exclusive upper bin `max_bin` for rFFT.
    """
    if fs_hz is None or fs_hz <= 0 or n_frames is None or n_frames < 2:
        raise ValueError("Valid `fs_hz > 0` and `n_frames >= 2` are required to convert mHz to FFT bins.")
    n_bins = int(n_frames) // 2 + 1
    df_mhz = (float(fs_hz) * 1000.0) / float(n_frames)

    cutoff_bin = 0
    if min_freq_mhz is not None:
        cutoff_bin = max(1, min(n_bins - 1, int(math.floor(float(min_freq_mhz) / df_mhz))))

    max_bin: Optional[int] = None
    if max_freq_mhz is not None:
        max_bin = max(cutoff_bin + 1, min(n_bins, int(math.ceil(float(max_freq_mhz) / df_mhz)) + 1))

    return cutoff_bin, max_bin


def freq_mhz_to_cwt_scales(
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    fs_hz: Optional[float] = None,
    n_frames: Optional[int] = None,
    wavelet: Any = "gmw",
    nv: int = 32,
) -> Tuple[int, int]:
    """
    Convert physical frequency bounds in mHz (`[min_freq_mhz, max_freq_mhz]`) into
    CWT scale index bounds `(min_scale, max_scale)` for slicing `Twx[:, min_scale:max_scale, :]`.
    """
    if fs_hz is None or fs_hz <= 0 or n_frames is None or n_frames < 2:
        raise ValueError("Valid `fs_hz > 0` and `n_frames >= 2` are required to convert mHz to CWT scales.")

    from .cwt.engine import process_scales, scale_to_freq

    scales = process_scales("log-piecewise", N=int(n_frames), wavelet=wavelet, nv=int(nv))
    freqs_hz = scale_to_freq(scales, wavelet=wavelet, N=int(n_frames), fs=float(fs_hz))
    freqs_mhz = np.asarray(freqs_hz, dtype=np.float64) * 1000.0

    mask = np.ones(len(freqs_mhz), dtype=bool)
    if min_freq_mhz is not None:
        mask &= freqs_mhz >= float(min_freq_mhz)
    if max_freq_mhz is not None:
        mask &= freqs_mhz <= float(max_freq_mhz)

    idx = np.where(mask)[0]
    if len(idx) == 0:
        # Closest single scale if bounds fall between discrete scales
        target_mhz = float(min_freq_mhz if min_freq_mhz is not None else max_freq_mhz or freqs_mhz[len(freqs_mhz) // 2])
        best = int(np.argmin(np.abs(freqs_mhz - target_mhz)))
        return best, best + 1
    return int(idx.min()), int(idx.max()) + 1
