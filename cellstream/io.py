"""
cellstream.io

Memory-bounded microscopy I/O for live-cell and volumetric time-series datasets
(`.nd2`, `.tif`/`.tiff`, light-sheet SPIM sequences, and Zarr v2/v3 stores),
preserving physical timing (`dt_s`, `fs_hz`), voxel calibration (`µm`), channel
names, and sequential exposure delays (`s`).
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import nd2
import numpy as np
import tifffile
import torch
import zarr

from .metadata import (
    AcquisitionMetadata,
    discover_spim_timepoints,
    inspect_file_metadata,
    sanitize_metadata,
)
from .zstack import compute_z_focus_weights, reduce_z_stack

logger = logging.getLogger(__name__)

try:
    from rich.tree import Tree
    from rich.console import Console

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


@dataclass
class MemoryPlan:
    """Computed memory budget and recommended execution strategy for a microscopy stream."""

    raw_bytes: int
    output_float32_bytes: int
    output_shape: Tuple[int, ...]
    chunk_frames: int
    available_ram_bytes: int
    available_vram_bytes: int
    shm_free_bytes: int
    recommended_mode: str  # "in_memory_chunked", "ring_buffer", "t_chunked_zarr"
    staging_dir: str


def _get_memory_stats() -> Tuple[int, int, int]:
    """Return `(available_ram_bytes, available_vram_bytes, shm_free_bytes)`."""
    try:
        import psutil

        avail_ram = int(psutil.virtual_memory().available)
    except Exception:
        avail_ram = 8 * 1024**3

    avail_vram = 0
    try:
        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(0)
            avail_vram = int(free_b)
    except Exception:
        avail_vram = 0

    shm_free = 0
    try:
        shm_path = Path("/dev/shm")
        if shm_path.exists() and os.access(shm_path, os.W_OK | os.X_OK):
            shm_free = int(shutil.disk_usage(shm_path).free)
    except Exception:
        shm_free = 0

    return avail_ram, avail_vram, shm_free


def plan_memory_strategy(
    metadata: AcquisitionMetadata,
    downsample_by: Optional[float] = None,
    t_stride: int = 1,
    t_slice: Optional[slice] = None,
    channels: Optional[Sequence[int]] = None,
    z_policy: str = "max",
    max_ram_fraction: float = 0.45,
    max_chunk_bytes: int = 256 * 1024 * 1024,
) -> MemoryPlan:
    """Plan chunking, mode ('in_memory_chunked', 'ring_buffer', 't_chunked_zarr'), and staging dir."""
    avail_ram, avail_vram, shm_free = _get_memory_stats()

    z_reduced = str(z_policy).lower() != "keep"
    meta_out = metadata.transformed(
        downsample_by=downsample_by,
        t_stride=t_stride,
        t_slice=t_slice,
        channels=channels,
        z_reduced=z_reduced,
        z_policy=z_policy,
    )

    T_out = max(1, int(meta_out.sizes.get("T", 1)))
    Z_out = max(1, int(meta_out.sizes.get("Z", 1)))
    C_out = max(1, int(meta_out.sizes.get("C", 1)))
    Y_out = max(1, int(meta_out.sizes.get("Y", 1)))
    X_out = max(1, int(meta_out.sizes.get("X", 1)))

    if z_reduced:
        output_shape: Tuple[int, ...] = (T_out, C_out, Y_out, X_out)
    else:
        output_shape = (T_out, Z_out, C_out, Y_out, X_out)

    Z_raw = max(1, int(metadata.sizes.get("Z", 1)))
    C_raw = max(1, int(metadata.sizes.get("C", 1)))
    Y_raw = max(1, int(metadata.sizes.get("Y", 1)))
    X_raw = max(1, int(metadata.sizes.get("X", 1)))
    try:
        itemsize = np.dtype(metadata.dtype).itemsize
    except Exception:
        itemsize = 4

    raw_bytes = int(metadata.sizes.get("T", 1)) * Z_raw * C_raw * Y_raw * X_raw * itemsize
    output_float32_bytes = int(np.prod(output_shape, dtype=np.int64)) * 4

    # Bound transient float32 chunk buffer before Z-reduction & spatial pooling
    bytes_per_raw_frame_f32 = max(1, Z_raw * C_raw * Y_raw * X_raw * 4)
    chunk_frames = max(1, min(T_out, int(max_chunk_bytes // bytes_per_raw_frame_f32)))

    if output_float32_bytes <= max_ram_fraction * avail_ram:
        recommended_mode = "in_memory_chunked"
    elif T_out > 1:
        recommended_mode = "ring_buffer"
    else:
        recommended_mode = "t_chunked_zarr"

    if shm_free > 0 and output_float32_bytes < 0.35 * shm_free:
        staging_dir = "/dev/shm"
    else:
        staging_dir = tempfile.gettempdir()

    return MemoryPlan(
        raw_bytes=raw_bytes,
        output_float32_bytes=output_float32_bytes,
        output_shape=output_shape,
        chunk_frames=chunk_frames,
        available_ram_bytes=avail_ram,
        available_vram_bytes=avail_vram,
        shm_free_bytes=shm_free,
        recommended_mode=recommended_mode,
        staging_dir=staging_dir,
    )


def _axes_to_tzcyx_np(arr: np.ndarray, axes: str) -> np.ndarray:
    """Reorder an arbitrary NumPy array described by `axes` into canonical 5D `(T, Z, C, Y, X)`."""
    ax = str(axes).upper().replace("H", "Y").replace("W", "X")
    if len(ax) != arr.ndim:
        ax = "TZCYX"[-arr.ndim :]
    if "P" in ax:
        p_idx = ax.index("P")
        p_size = int(arr.shape[p_idx])
        if p_size > 1:
            raise ValueError(
                f"Un-sliced multipoint axis 'P' (size={p_size}) reached _axes_to_tzcyx_np "
                f"(axes='{axes}', shape={tuple(arr.shape)}). Select a single position via `position=0..{p_size - 1}` first."
            )
        arr = np.squeeze(arr, axis=p_idx)
        ax = ax[:p_idx] + ax[p_idx + 1 :]
    present = {ch: i for i, ch in enumerate(ax)}
    order = [present[k] for k in ("T", "Z", "C", "Y", "X") if k in present]
    out = np.transpose(arr, order) if order != list(range(arr.ndim)) else arr
    if "T" not in present:
        out = np.expand_dims(out, 0)
    if "Z" not in present:
        out = np.expand_dims(out, 1)
    if "C" not in present:
        out = np.expand_dims(out, 2)
    return out


class MovieStream:
    """
    Metadata-aware bounded-memory streaming reader for `.nd2`, `.tif`/`.tiff`,
    SPIM folders, and `.zarr` time-series microscopy recordings.
    """

    def __init__(self, path: Union[str, Path], position: Optional[int] = None) -> None:
        self.path = Path(path)
        self.position: Optional[int] = int(position) if position is not None else None
        self.metadata = inspect_file_metadata(self.path)
        self._handle: Any = None
        self._nd2_frame_map: Optional[Dict[Tuple[int, ...], int]] = None
        self._nd2_has_c_loop: bool = False
        self._tif_file: Any = None
        self._tif_memmap: Any = None
        self._tif_pages_per_t: Optional[int] = None
        self._zarr_arr: Any = None
        self._spim_frames: Optional[list] = None
        self._cached_full: Optional[np.ndarray] = None
        self._open_backend()

    def _build_nd2_frame_map(self, eff_pos: int) -> None:
        """Build a zero-dask named-axis frame index map from `ND2File.loop_indices`."""
        loop_indices = getattr(self._handle, "loop_indices", None)
        if not loop_indices:
            self._nd2_frame_map = None
            self._nd2_has_c_loop = False
            return

        has_c_loop = any(isinstance(entry, dict) and ("C" in entry) for entry in loop_indices)
        frame_map: Dict[Tuple[int, ...], int] = {}
        for f_idx, entry in enumerate(loop_indices):
            if not isinstance(entry, dict):
                continue
            if int(entry.get("P", 0)) != eff_pos:
                continue
            t_k = int(entry.get("T", 0))
            z_k = int(entry.get("Z", 0))
            if has_c_loop:
                c_k = int(entry.get("C", 0))
                frame_map[(t_k, z_k, c_k)] = f_idx
            else:
                frame_map[(t_k, z_k)] = f_idx

        self._nd2_frame_map = frame_map
        self._nd2_has_c_loop = has_c_loop

        # Check contiguous complete timepoints to handle incomplete/aborted acquisitions cleanly
        T_meta = max(1, int(self.metadata.sizes.get("T", 1)))
        Z_meta = max(1, int(self.metadata.sizes.get("Z", 1)))
        C_meta = max(1, int(self.metadata.sizes.get("C", 1)))

        def _t_is_complete(t_i: int) -> bool:
            if has_c_loop:
                return all((t_i, z_i, c_i) in frame_map for z_i in range(Z_meta) for c_i in range(C_meta))
            return all((t_i, z_i) in frame_map for z_i in range(Z_meta))

        t_complete = 0
        for t_i in range(T_meta):
            if _t_is_complete(t_i):
                t_complete += 1
            else:
                break

        # Only truncate when trailing frames after t_complete are missing (aborted acquisition).
        # If later timepoints exist (mid-sequence drop), leave T intact so _read_single_raw_t raises cleanly.
        any_later_complete = any(_t_is_complete(t_i) for t_i in range(t_complete + 1, T_meta))
        if t_complete < T_meta and not any_later_complete:
            if t_complete == 0:
                self.close()
                raise RuntimeError(
                    f"ND2 file '{self.path.name}' (position={eff_pos}) contains 0 complete timepoints "
                    f"(expected T={T_meta}, Z={Z_meta}, C={C_meta})."
                )
            warn_msg = (
                f"Incomplete/aborted ND2 acquisition detected in '{self.path.name}' (position={eff_pos}): "
                f"only {t_complete}/{T_meta} trailing-complete timepoints present; truncating T to {t_complete}."
            )
            logger.warning(warn_msg)
            self.metadata.warnings.append(warn_msg)
            self.metadata.sizes["T"] = t_complete
            if len(self.metadata.timestamps_s) > t_complete:
                self.metadata.timestamps_s = list(self.metadata.timestamps_s[:t_complete])
                if self.metadata.timestamps_s:
                    self.metadata.duration_s = float(self.metadata.timestamps_s[-1] - self.metadata.timestamps_s[0])

        # Record stage XY(Z) coordinates for the selected position if present in frame_metadata
        if frame_map and hasattr(self._handle, "frame_metadata"):
            first_key = (0, 0, 0) if has_c_loop else (0, 0)
            first_idx = frame_map.get(first_key, min(frame_map.values()))
            try:
                fm = self._handle.frame_metadata(int(first_idx))
                chs = getattr(fm, "channels", None) if fm is not None else None
                if chs:
                    pos_obj = getattr(chs[0], "position", None)
                    stg = getattr(pos_obj, "stagePositionUm", None) if pos_obj is not None else None
                    if stg is not None:
                        x_um = getattr(stg, "x", None)
                        y_um = getattr(stg, "y", None)
                        z_um = getattr(stg, "z", None)
                        if x_um is not None:
                            self.metadata.stage_telemetry["x_um"] = float(x_um)
                        if y_um is not None:
                            self.metadata.stage_telemetry["y_um"] = float(y_um)
                        if z_um is not None:
                            self.metadata.stage_telemetry["z_um"] = float(z_um)
                    pos_name = getattr(pos_obj, "name", None) if pos_obj is not None else None
                    if pos_name:
                        self.metadata.stage_telemetry["position_name"] = str(pos_name)
            except Exception:
                pass

    def _open_backend(self) -> None:
        fmt = self.metadata.format
        if fmt == "nd2":
            n_pos = max(1, int(self.metadata.sizes.get("P", 1)))
            if n_pos > 1:
                if self.position is None:
                    raise ValueError(
                        f"Multipoint ND2 file '{self.path.name}' contains P={n_pos} stage positions. "
                        f"Pass `position=0..{n_pos - 1}` to open_stream()/load_image()/MovieStream() "
                        f"(or run batch mode with `split_positions = true`)."
                    )
                if self.position < 0 or self.position >= n_pos:
                    raise ValueError(
                        f"Position {self.position} out of range for '{self.path.name}' "
                        f"(P={n_pos}; valid indices: 0..{n_pos - 1})."
                    )
                eff_pos = self.position
                self.metadata.position_index = eff_pos
                self.metadata.stage_telemetry["position_index"] = eff_pos
            else:
                if self.position is not None and self.position != 0:
                    raise ValueError(
                        f"Position {self.position} out of range for single-position ND2 file '{self.path.name}' (P={n_pos})."
                    )
                eff_pos = 0
                if self.position is not None:
                    self.metadata.position_index = 0
                    self.metadata.stage_telemetry["position_index"] = 0

            self._handle = nd2.ND2File(str(self.path))
            self._build_nd2_frame_map(eff_pos)
        elif fmt == "tiff":
            try:
                mm = tifffile.memmap(str(self.path), mode="r")
                if tuple(mm.shape) == tuple(self.metadata.raw_shape):
                    self._tif_memmap = mm
                    return
            except Exception:
                self._tif_memmap = None

            self._tif_file = tifffile.TiffFile(str(self.path))
            series = self._tif_file.series[0]
            T = max(1, int(self.metadata.sizes.get("T", 1)))
            if self.metadata.raw_axes.startswith("T") and len(series.pages) > 0 and len(series.pages) % T == 0:
                self._tif_pages_per_t = len(series.pages) // T
        elif fmt == "spim_dir":
            _, _, frame_paths, _ = discover_spim_timepoints(self.path)
            self._spim_frames = frame_paths
        elif fmt == "zarr":
            z = zarr.open(str(self.path), mode="r")
            if hasattr(z, "shape"):
                self._zarr_arr = z
            elif "processed" in z:
                self._zarr_arr = z["processed"]
            elif "raw_timeseries" in z:
                self._zarr_arr = z["raw_timeseries"]
            else:
                raise ValueError(f"Zarr store {self.path} has no array, 'processed', or 'raw_timeseries'.")
        else:
            raise ValueError(f"Unsupported format '{fmt}' for {self.path}")

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
            self._handle = None
        if self._tif_file is not None:
            try:
                self._tif_file.close()
            except Exception:
                pass
            self._tif_file = None
        self._tif_memmap = None
        self._cached_full = None

    def __enter__(self) -> "MovieStream":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def plan(
        self,
        downsample_by: Optional[float] = None,
        t_stride: int = 1,
        t_slice: Optional[slice] = None,
        channels: Optional[Sequence[int]] = None,
        z_policy: str = "max",
        max_ram_fraction: float = 0.45,
    ) -> MemoryPlan:
        return plan_memory_strategy(
            self.metadata,
            downsample_by=downsample_by,
            t_stride=t_stride,
            t_slice=t_slice,
            channels=channels,
            z_policy=z_policy,
            max_ram_fraction=max_ram_fraction,
        )

    def _read_single_raw_t(self, t_idx: int) -> np.ndarray:
        """Read one logical T index and return a 4D `(Z, C, Y, X)` numpy array."""
        Z = max(1, int(self.metadata.sizes.get("Z", 1)))
        C = max(1, int(self.metadata.sizes.get("C", 1)))
        Y = max(1, int(self.metadata.sizes.get("Y", 1)))
        X = max(1, int(self.metadata.sizes.get("X", 1)))
        fmt = self.metadata.format

        if fmt == "nd2":
            # Preferred zero-dask named-axis frame map built from ND2File.loop_indices
            if self._nd2_frame_map is not None and hasattr(self._handle, "read_frame"):
                eff_pos = 0 if self.position is None else self.position
                if self._nd2_has_c_loop:
                    z_planes: List[np.ndarray] = []
                    for z_i in range(Z):
                        c_planes: List[np.ndarray] = []
                        for c_i in range(C):
                            frame_idx = self._nd2_frame_map.get((int(t_idx), z_i, c_i))
                            if frame_idx is None:
                                raise RuntimeError(
                                    f"Missing ND2 frame for position={eff_pos}, t={int(t_idx)}, z={z_i}, c={c_i} "
                                    f"in '{self.path.name}'."
                                )
                            fr = np.asarray(self._handle.read_frame(int(frame_idx)))
                            while fr.ndim > 2:
                                fr = fr[0]
                            c_planes.append(fr)
                        z_planes.append(np.stack(c_planes, axis=0))
                    return np.stack(z_planes, axis=0)
                else:
                    z_planes = []
                    for z_i in range(Z):
                        frame_idx = self._nd2_frame_map.get((int(t_idx), z_i))
                        if frame_idx is None:
                            raise RuntimeError(
                                f"Missing ND2 frame for position={eff_pos}, t={int(t_idx)}, z={z_i} "
                                f"in '{self.path.name}'."
                            )
                        fr = np.asarray(self._handle.read_frame(int(frame_idx)))
                        if fr.ndim == 2:
                            fr_cyx = fr[np.newaxis, :, :]
                        elif fr.ndim == 3:
                            if fr.shape[0] == C:
                                fr_cyx = fr
                            elif fr.shape[-1] == C and fr.shape[0] == Y and fr.shape[1] == X:
                                fr_cyx = np.moveaxis(fr, -1, 0)
                            else:
                                fr_cyx = fr
                        elif fr.ndim == 4 and fr.shape[0] == 1:
                            fr_cyx = fr[0]
                        else:
                            fr_cyx = _axes_to_tzcyx_np(fr, "CYX"[-fr.ndim :])[0, 0]
                        z_planes.append(fr_cyx)
                    return np.stack(z_planes, axis=0)

            n_pos = max(1, int(self.metadata.sizes.get("P", 1)))
            if n_pos > 1:
                raise RuntimeError(
                    f"Multipoint ND2 file '{self.path.name}' (P={n_pos}) requires `ND2File.loop_indices` "
                    "for safe per-position frame slicing."
                )

            # Single-position fallback if a mock/legacy ND2 handle does not expose `loop_indices`
            if Z == 1 and hasattr(self._handle, "read_frame"):
                fr = self._handle.read_frame(int(t_idx))
                if fr.ndim == 2:
                    return fr[np.newaxis, np.newaxis, :, :]
                if fr.ndim == 3:
                    # (C, Y, X)
                    return fr[np.newaxis, :, :, :]
                if fr.ndim == 4:
                    return fr
            if self._cached_full is None:
                self._cached_full = _axes_to_tzcyx_np(self._handle.asarray(), self.metadata.raw_axes)
            return self._cached_full[int(t_idx)]

        if fmt == "tiff":
            if self._tif_memmap is not None:
                ax = self.metadata.raw_axes
                if "T" in ax:
                    t_pos = ax.index("T")
                    slc = [slice(None)] * self._tif_memmap.ndim
                    slc[t_pos] = slice(int(t_idx), int(t_idx) + 1)
                    sub = np.asarray(self._tif_memmap[tuple(slc)])
                    return _axes_to_tzcyx_np(sub, ax)[0]
                return _axes_to_tzcyx_np(np.asarray(self._tif_memmap), ax)[0]

            if self._tif_pages_per_t is not None and self._tif_file is not None:
                series = self._tif_file.series[0]
                p_per_t = self._tif_pages_per_t
                start = int(t_idx) * p_per_t
                planes = [series.pages[start + k].asarray() for k in range(p_per_t)]
                stack = np.stack(planes, axis=0) if p_per_t > 1 else planes[0][np.newaxis, ...]
                # Reconstruct per-T axes (raw_axes without 'T')
                sub_axes = self.metadata.raw_axes[1:]
                # If a single page had shape (C, Y, X) or (Y, X, C) handle gracefully
                if stack.shape == (Z, C, Y, X):
                    return stack
                if stack.ndim == 3 and stack.shape == (C, Y, X) and Z == 1:
                    return stack[np.newaxis, ...]
                if stack.ndim == 3 and stack.shape == (Z, Y, X) and C == 1:
                    return stack[:, np.newaxis, :, :]
                if p_per_t == 1 and stack.shape[-1] in (C, 3, 4) and stack.ndim >= 3 and C == stack.shape[-1]:
                    # RGB / channels-last page
                    arr = np.moveaxis(stack[0], -1, 0)
                    return arr[np.newaxis, ...]
                return _axes_to_tzcyx_np(stack, f"T{sub_axes}" if stack.ndim == len(sub_axes) + 1 else sub_axes)[0]

            if self._cached_full is None and self._tif_file is not None:
                self._cached_full = _axes_to_tzcyx_np(self._tif_file.series[0].asarray(), self.metadata.raw_axes)
            return self._cached_full[int(t_idx)]

        if fmt == "spim_dir":
            assert self._spim_frames is not None
            ch_paths = self._spim_frames[int(t_idx)]
            ch_vols = []
            for p in ch_paths:
                arr = tifffile.imread(str(p))
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                elif arr.ndim > 3:
                    arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
                ch_vols.append(arr)
            return np.stack(ch_vols, axis=1)

        if fmt == "zarr":
            ax = self.metadata.raw_axes
            if "T" in ax:
                t_pos = ax.index("T")
                slc = [slice(None)] * self._zarr_arr.ndim
                slc[t_pos] = slice(int(t_idx), int(t_idx) + 1)
                sub = np.asarray(self._zarr_arr[tuple(slc)])
                return _axes_to_tzcyx_np(sub, ax)[0]
            return _axes_to_tzcyx_np(np.asarray(self._zarr_arr[:]), ax)[0]

        raise RuntimeError(f"Unsupported stream backend format: {fmt}")

    def read_raw_chunk_np(self, t_indices: Sequence[int], channels: Optional[Sequence[int]] = None) -> np.ndarray:
        """Read a batch of `t_indices` into a `(B, Z, C, Y, X)` numpy array (native dtype)."""
        idx_list = [int(i) for i in t_indices]
        if not idx_list:
            Z = max(1, int(self.metadata.sizes.get("Z", 1)))
            C = len(channels) if channels is not None else max(1, int(self.metadata.sizes.get("C", 1)))
            Y = max(1, int(self.metadata.sizes.get("Y", 1)))
            X = max(1, int(self.metadata.sizes.get("X", 1)))
            return np.empty((0, Z, C, Y, X), dtype=np.float32)

        # Fast contiguous Zarr slice when possible
        if self.metadata.format == "zarr" and self.metadata.raw_axes.startswith("T") and len(idx_list) > 1:
            if idx_list == list(range(idx_list[0], idx_list[-1] + 1)):
                sub = np.asarray(self._zarr_arr[idx_list[0] : idx_list[-1] + 1])
                arr5d = _axes_to_tzcyx_np(sub, self.metadata.raw_axes)
                if channels is not None:
                    arr5d = arr5d[:, :, list(channels), :, :]
                return arr5d

        if self.metadata.format == "spim_dir" and len(idx_list) > 2:
            with ThreadPoolExecutor(max_workers=min(8, len(idx_list))) as ex:
                frames = list(ex.map(self._read_single_raw_t, idx_list))
        else:
            frames = [self._read_single_raw_t(t) for t in idx_list]
        arr5d = np.stack(frames, axis=0)
        if channels is not None:
            arr5d = arr5d[:, :, list(channels), :, :]
        return arr5d

    def read_frames(
        self,
        t_indices: Union[Sequence[int], slice, int],
        channels: Optional[Sequence[int]] = None,
        z_policy: str = "max",
        downsample_by: Optional[float] = None,
        focus_weights: Optional[torch.Tensor] = None,
        **z_kwargs: Any,
    ) -> torch.Tensor:
        """
        Read requested frames, apply `z_policy` inline, cast to `float32`, and optionally downsample.
        """
        from .utils import downsample

        T = max(1, int(self.metadata.sizes.get("T", 1)))
        if isinstance(t_indices, int):
            idx_list = [t_indices]
        elif isinstance(t_indices, slice):
            idx_list = list(range(*t_indices.indices(T)))
        else:
            idx_list = [int(i) for i in t_indices]

        arr5d = self.read_raw_chunk_np(idx_list, channels=channels)
        # Ensure native endianness for torch.from_numpy
        if arr5d.dtype.byteorder not in ("=", "|"):
            arr5d = arr5d.astype(arr5d.dtype.newbyteorder("="))
        t5d = torch.from_numpy(np.ascontiguousarray(arr5d, dtype=np.float32))
        out = reduce_z_stack(t5d, z_policy=z_policy, focus_weights=focus_weights, **z_kwargs)

        if downsample_by is not None and abs(float(downsample_by) - 1.0) > 1e-6:
            if out.dim() == 5:
                B, Z, C, Y, X = out.shape
                out = downsample(out.reshape(B * Z, C, Y, X), float(downsample_by))
                out = out.reshape(B, Z, C, out.shape[-2], out.shape[-1])
            else:
                out = downsample(out, float(downsample_by))
        return out

    def _resolve_t_indices(self, t_slice: Optional[slice], t_stride: int) -> np.ndarray:
        T = max(1, int(self.metadata.sizes.get("T", 1)))
        idx = np.arange(T, dtype=np.int64)
        if t_slice is not None:
            idx = idx[t_slice]
        if t_stride is not None and int(t_stride) > 1:
            idx = idx[:: int(t_stride)]
        return idx

    def _resolve_focus_weights(
        self,
        t_idx_arr: np.ndarray,
        channels: Optional[Sequence[int]],
        z_policy: str,
        z_kwargs: Dict[str, Any],
    ) -> Optional[torch.Tensor]:
        if str(z_policy).lower() not in ("best_focus", "focus_weighted"):
            return None
        if int(self.metadata.sizes.get("Z", 1)) <= 1:
            return None
        if "focus_weights" in z_kwargs and z_kwargs["focus_weights"] is not None:
            return torch.as_tensor(z_kwargs["focus_weights"], dtype=torch.float32)

        sample_n = min(int(z_kwargs.get("sample_frames", 8)), len(t_idx_arr))
        pos = np.unique(np.linspace(0, len(t_idx_arr) - 1, num=max(1, sample_n)).round().astype(int))
        sample_ts = [int(t_idx_arr[i]) for i in pos]
        arr5d = self.read_raw_chunk_np(sample_ts, channels=channels)
        t5d = torch.from_numpy(np.ascontiguousarray(arr5d, dtype=np.float32))
        return compute_z_focus_weights(t5d, focus_channel=z_kwargs.get("focus_channel"))

    def to_tensor(
        self,
        downsample_by: Optional[float] = None,
        channels: Optional[Sequence[int]] = None,
        t_slice: Optional[slice] = None,
        t_stride: int = 1,
        z_policy: str = "max",
        return_metadata: bool = False,
        max_ram_fraction: float = 0.75,
        **z_kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """
        Load the full selected movie into a pre-allocated float32 tensor in bounded chunks.
        Raises `MemoryError` with actionable streaming guidance if output exceeds `max_ram_fraction` of RAM.
        """
        mem_plan = self.plan(
            downsample_by=downsample_by,
            t_stride=t_stride,
            t_slice=t_slice,
            channels=channels,
            z_policy=z_policy,
            max_ram_fraction=max_ram_fraction,
        )
        if mem_plan.output_float32_bytes > max_ram_fraction * mem_plan.available_ram_bytes:
            need_gb = mem_plan.output_float32_bytes / (1024**3)
            avail_gb = mem_plan.available_ram_bytes / (1024**3)
            raise MemoryError(
                f"Target tensor {mem_plan.output_shape} requires {need_gb:.2f} GB float32 RAM, "
                f"exceeding {max_ram_fraction:.0%} of available RAM ({avail_gb:.2f} GB). "
                f"Use `open_stream(path).iter_temporal_windows(...)`, `to_t_chunked_zarr(...)`, "
                f"`downsample_by=0.5`, or `t_stride`."
            )

        t_idx_arr = self._resolve_t_indices(t_slice, t_stride)
        T_out = len(t_idx_arr)
        out = torch.empty(mem_plan.output_shape, dtype=torch.float32)

        if T_out > 0:
            focus_weights = self._resolve_focus_weights(t_idx_arr, channels, z_policy, z_kwargs)
            z_kw = dict(z_kwargs)
            z_kw.pop("focus_weights", None)
            step = max(1, mem_plan.chunk_frames)

            for s in range(0, T_out, step):
                e = min(s + step, T_out)
                chunk = self.read_frames(
                    t_idx_arr[s:e].tolist(),
                    channels=channels,
                    z_policy=z_policy,
                    downsample_by=downsample_by,
                    focus_weights=focus_weights,
                    **z_kw,
                )
                out[s:e] = chunk

        meta_out = self.metadata.transformed(
            downsample_by=downsample_by,
            t_stride=t_stride,
            t_slice=t_slice,
            channels=channels,
            z_reduced=(str(z_policy).lower() != "keep"),
            z_policy=z_policy,
        )
        from .tensor import CellStreamTensor

        out_wrapped = CellStreamTensor(out, metadata=meta_out, copy_metadata=False)
        if return_metadata:
            return out_wrapped, meta_out.to_dict()
        return out_wrapped

    def iter_temporal_windows(
        self,
        window_size: int,
        step_size: Optional[int] = None,
        downsample_by: Optional[float] = None,
        channels: Optional[Sequence[int]] = None,
        z_policy: str = "max",
        t_slice: Optional[slice] = None,
        t_stride: int = 1,
        prefetch: int = 2,
        **z_kwargs: Any,
    ) -> Iterator[Tuple[int, int, torch.Tensor]]:
        """
        Single-pass circular ring-buffer generator with threaded read prefetching.
        Yields `(t_start_idx, t_end_idx, window_tensor)` of shape `(window_size, C, Y, X)`.
        """
        W = int(window_size)
        H = int(step_size if step_size is not None else max(1, W // 2))
        if W <= 0 or H <= 0:
            raise ValueError("window_size and step_size must be positive integers.")

        t_idx_arr = self._resolve_t_indices(t_slice, t_stride)
        T_out = len(t_idx_arr)
        if T_out < W:
            return

        focus_weights = self._resolve_focus_weights(t_idx_arr, channels, z_policy, z_kwargs)
        z_kw = dict(z_kwargs)
        z_kw.pop("focus_weights", None)

        def _fetch(indices: Sequence[int]) -> torch.Tensor:
            return self.read_frames(
                list(indices),
                channels=channels,
                z_policy=z_policy,
                downsample_by=downsample_by,
                focus_weights=focus_weights,
                **z_kw,
            )

        # Schedule window read intervals using circular slot overwrite when H <= W
        starts = list(range(0, T_out - W + 1, H))
        ring_buf: Optional[torch.Tensor] = None
        cursor_end = 0
        ring_head = 0

        # Build sequential non-overlapping read jobs feeding the circular ring buffer
        read_jobs: list[Tuple[int, int]] = []
        last_covered = 0
        for st in starts:
            need_end = st + W
            if need_end > last_covered:
                read_jobs.append((max(last_covered, st), need_end))
                last_covered = need_end

        if not read_jobs:
            return

        with ThreadPoolExecutor(max_workers=1 if prefetch > 0 else 1) as pool:
            futs = {}
            n_pre = max(1, int(prefetch))
            for k in range(min(n_pre, len(read_jobs))):
                a, b = read_jobs[k]
                futs[k] = pool.submit(_fetch, t_idx_arr[a:b].tolist())

            job_idx = 0
            for st in starts:
                need_end = st + W
                while cursor_end < need_end:
                    a, b = read_jobs[job_idx]
                    if job_idx + n_pre < len(read_jobs):
                        na, nb = read_jobs[job_idx + n_pre]
                        futs[job_idx + n_pre] = pool.submit(_fetch, t_idx_arr[na:nb].tolist())
                    slab = futs.pop(job_idx).result()
                    job_idx += 1

                    # If step > W skipped frames, reset ring cursor cleanly
                    if a > cursor_end:
                        ring_head = 0
                        cursor_end = a

                    n_new = slab.shape[0]
                    if ring_buf is None:
                        ring_buf = torch.empty((W, *slab.shape[1:]), dtype=slab.dtype)

                    if n_new >= W:
                        ring_buf[:] = slab[-W:]
                        ring_head = 0
                    else:
                        first_part = min(n_new, W - ring_head)
                        ring_buf[ring_head : ring_head + first_part] = slab[:first_part]
                        rem = n_new - first_part
                        if rem > 0:
                            ring_buf[:rem] = slab[first_part:]
                        ring_head = (ring_head + n_new) % W
                    cursor_end = b

                # Reconstruct chronological window from ring_buf
                if ring_head == 0:
                    win_tensor = ring_buf.clone()
                else:
                    win_tensor = torch.cat([ring_buf[ring_head:], ring_buf[:ring_head]], dim=0)

                yield int(t_idx_arr[st]), int(t_idx_arr[st + W - 1] + 1), win_tensor

    def iter_z_planes(
        self,
        downsample_by: Optional[float] = None,
        channels: Optional[Sequence[int]] = None,
        t_slice: Optional[slice] = None,
        t_stride: int = 1,
    ) -> Iterator[Tuple[int, torch.Tensor]]:
        """Yield `(z_idx, tensor_4d)` one Z plane at a time for memory-bounded 3D+T spectral passes."""
        Z = max(1, int(self.metadata.sizes.get("Z", 1)))
        for z_idx in range(Z):
            plane = self.to_tensor(
                downsample_by=downsample_by,
                channels=channels,
                t_slice=t_slice,
                t_stride=t_stride,
                z_policy="slice",
                z_index=z_idx,
            )
            yield z_idx, plane

    def to_t_chunked_zarr(
        self,
        output_zarr: Union[str, Path],
        spatial_chunk: Tuple[int, int] = (64, 64),
        downsample_by: Optional[float] = None,
        z_policy: str = "max",
        prefer_shm: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Convert this recording into a temporally contiguous Zarr store chunked along spatial tiles."""
        from .large_data import convert_to_t_chunked_zarr

        return convert_to_t_chunked_zarr(
            str(self.path),
            str(output_zarr),
            spatial_chunk=spatial_chunk,
            downsample_scale=downsample_by,
            z_policy=z_policy,
            prefer_shm=prefer_shm,
            **kwargs,
        )


class LazyMovieStream:
    """Bounded-memory duck-array adapter around :class:`MovieStream`.

    Exposes ``ndim``, ``shape``, ``dtype``, and slice-based indexing compatible
    with napari without materializing an entire multi-hour recording into RAM.
    Includes an LRU frame cache, fast chunked pixel-trace extraction for the
    Pixel Inspector, and bounded ROI tensor extraction.
    """

    def __init__(
        self,
        path_or_stream: Union[str, Path, MovieStream],
        z_policy: str = "max",
        channels: Optional[Sequence[int]] = None,
        cache_max_frames: int = 128,
        pixel_cache_max: int = 64,
        position: Optional[int] = None,
    ) -> None:
        from collections import OrderedDict
        import threading

        if isinstance(path_or_stream, MovieStream):
            self.stream = path_or_stream
            self._owns_stream = False
        else:
            self.stream = MovieStream(path_or_stream, position=position)
            self._owns_stream = True

        self.path = self.stream.path
        self.metadata = self.stream.metadata
        self.is_lazy = True
        self.z_policy = str(z_policy).lower()
        self.channels = [int(c) for c in channels] if channels is not None else None
        self.cache_max_frames = max(4, int(cache_max_frames))
        self.pixel_cache_max = max(4, int(pixel_cache_max))
        self._frame_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._pixel_cache: "OrderedDict[Tuple[int, int, Optional[int]], np.ndarray]" = OrderedDict()
        self._lock = threading.RLock()

        sizes = self.metadata.sizes
        self._T = int(sizes.get("T", 1))
        self._Z = int(sizes.get("Z", 1))
        self._C = len(self.channels) if self.channels is not None else int(sizes.get("C", 1))
        self._Y = int(sizes.get("Y", 1))
        self._X = int(sizes.get("X", 1))
        self._keep_z = self.z_policy in ("keep", "spectral_3d") and self._Z > 1

        try:
            self.dtype = np.dtype(self.metadata.dtype or "float32")
        except Exception:
            self.dtype = np.dtype("float32")

    @property
    def shape(self) -> Tuple[int, ...]:
        if self._keep_z:
            return (self._T, self._Z, self._C, self._Y, self._X)
        return (self._T, self._C, self._Y, self._X)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        return int(self.size * self.dtype.itemsize)

    def __len__(self) -> int:
        return self._T

    def close(self) -> None:
        if self._owns_stream:
            self.stream.close()

    def _reduce_z_batch(self, arr_5d: np.ndarray) -> np.ndarray:
        """Convert `(B, Z, C, Y, X)` to `(B, C, Y, X)` or keep `(B, Z, C, Y, X)`."""
        if self._keep_z:
            return arr_5d
        if arr_5d.shape[1] == 1:
            return arr_5d[:, 0]
        if self.z_policy == "mean":
            return arr_5d.mean(axis=1)
        if self.z_policy == "slice":
            return arr_5d[:, arr_5d.shape[1] // 2]
        return arr_5d.max(axis=1)

    def _get_frame(self, t_idx: int) -> np.ndarray:
        t_idx = int(t_idx)
        if t_idx < 0:
            t_idx += self._T
        if t_idx < 0 or t_idx >= self._T:
            raise IndexError(f"Frame index {t_idx} out of range [0, {self._T})")
        with self._lock:
            cached = self._frame_cache.get(t_idx)
            if cached is not None:
                self._frame_cache.move_to_end(t_idx)
                return cached
            raw = self.stream.read_raw_chunk_np([t_idx], channels=self.channels)
            reduced = self._reduce_z_batch(raw)[0]
            if reduced.dtype != self.dtype:
                reduced = reduced.astype(self.dtype, copy=False)
            self._frame_cache[t_idx] = reduced
            while len(self._frame_cache) > self.cache_max_frames:
                self._frame_cache.popitem(last=False)
            return reduced

    def _get_frames_batch(self, t_indices: Sequence[int]) -> np.ndarray:
        norm_idx = []
        for idx in t_indices:
            ii = int(idx)
            if ii < 0:
                ii += self._T
            if ii < 0 or ii >= self._T:
                raise IndexError(f"Frame index {ii} out of range [0, {self._T})")
            norm_idx.append(ii)
        if not norm_idx:
            return np.empty((0,) + self.shape[1:], dtype=self.dtype)
        if len(norm_idx) == 1:
            return self._get_frame(norm_idx[0])[np.newaxis, ...]

        out_frames: List[Optional[np.ndarray]] = [None] * len(norm_idx)
        missing_pos: List[Tuple[int, int]] = []
        with self._lock:
            for pos, t_idx in enumerate(norm_idx):
                cached = self._frame_cache.get(t_idx)
                if cached is not None:
                    self._frame_cache.move_to_end(t_idx)
                    out_frames[pos] = cached
                else:
                    missing_pos.append((pos, t_idx))

            if missing_pos:
                unique_missing = sorted(set(t for _, t in missing_pos))
                raw = self.stream.read_raw_chunk_np(unique_missing, channels=self.channels)
                reduced = self._reduce_z_batch(raw)
                if reduced.dtype != self.dtype:
                    reduced = reduced.astype(self.dtype, copy=False)
                fetched_map = {}
                for k, t_idx in enumerate(unique_missing):
                    fr = reduced[k]
                    fetched_map[t_idx] = fr
                    self._frame_cache[t_idx] = fr
                while len(self._frame_cache) > self.cache_max_frames:
                    self._frame_cache.popitem(last=False)
                for pos, t_idx in missing_pos:
                    out_frames[pos] = fetched_map[t_idx]

        return np.stack([f for f in out_frames if f is not None], axis=0)

    def _normalize_key(self, key: Any) -> Tuple[Any, ...]:
        if not isinstance(key, tuple):
            key = (key,)
        n_dims = self.ndim
        out: List[Any] = []
        expanded_ellipsis = False
        for item in key:
            if item is Ellipsis:
                if expanded_ellipsis:
                    raise IndexError("an index can only have a single ellipsis ('...')")
                expanded_ellipsis = True
                n_explicit = sum(1 for k in key if k is not Ellipsis and k is not None)
                n_pad = max(0, n_dims - n_explicit)
                out.extend([slice(None)] * n_pad)
            else:
                out.append(item)
        while sum(1 for k in out if k is not None) < n_dims:
            out.append(slice(None))
        return tuple(out)

    def __getitem__(self, key: Any) -> np.ndarray:
        norm_key = self._normalize_key(key)
        # Filter out np.newaxis (None) tokens only to track axis slots cleanly
        axis_selectors: List[Any] = []
        newaxis_positions: List[int] = []
        for idx_pos, item in enumerate(norm_key):
            if item is None:
                newaxis_positions.append(idx_pos)
            else:
                axis_selectors.append(item)

        t_sel = axis_selectors[0]
        rest_sel = tuple(axis_selectors[1:])

        if isinstance(t_sel, (int, np.integer)):
            frame = self._get_frame(int(t_sel))
            res = frame[rest_sel] if rest_sel else frame
        elif isinstance(t_sel, slice):
            start, stop, step = t_sel.indices(self._T)
            t_list = list(range(start, stop, step))
            batch = self._get_frames_batch(t_list)
            res = batch[(slice(None),) + rest_sel] if rest_sel else batch
        else:
            t_arr = np.asarray(t_sel)
            if t_arr.dtype == bool:
                t_list = list(np.flatnonzero(t_arr))
            else:
                t_list = [int(x) for x in t_arr.ravel()]
            batch = self._get_frames_batch(t_list)
            res = batch[(slice(None),) + rest_sel] if rest_sel else batch
            if t_arr.ndim > 1 and t_arr.dtype != bool:
                res = res.reshape(t_arr.shape + res.shape[1:])

        for pos in newaxis_positions:
            res = np.expand_dims(res, axis=min(pos, res.ndim))
        return np.asarray(res, dtype=self.dtype)

    def __array__(self, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray:
        arr = self._get_frames_batch(list(range(self._T)))
        if dtype is not None:
            return arr.astype(dtype, copy=False)
        return arr

    def astype(self, dtype: Any, copy: bool = True) -> np.ndarray:
        """Materialize full stream cast to `dtype` (compat helper for ndarray callers)."""
        arr = self.__array__(dtype=dtype)
        return arr.copy() if copy else arr

    def sample_contrast_limits(self, low_pct: float = 1.0, high_pct: float = 99.5, n_samples: int = 5) -> Tuple[float, float]:
        """Compute robust intensity bounds by inspecting only a few evenly spaced frames."""
        n_s = max(1, min(int(n_samples), self._T))
        idxs = np.unique(np.linspace(0, max(0, self._T - 1), n_s, dtype=int))
        sample_frames = self._get_frames_batch([int(i) for i in idxs]).astype(np.float32, copy=False)
        lo, hi = np.percentile(sample_frames, [float(low_pct), float(high_pct)])
        if float(hi) <= float(lo):
            hi = float(lo) + 1.0
        return float(lo), float(hi)

    def read_pixel_trace(
        self,
        row: int,
        col: int,
        z: Optional[int] = None,
        progress_cb: Optional[Callable[[int, int], Any]] = None,
    ) -> np.ndarray:
        """Read full-length `(T, C)` trace at pixel `(row, col)` with LRU caching."""
        r = int(np.clip(int(row), 0, self._Y - 1))
        c_idx = int(np.clip(int(col), 0, self._X - 1))
        z_eff = int(np.clip(int(z), 0, self._Z - 1)) if (z is not None and self._Z > 1) else None
        cache_key = (r, c_idx, z_eff)
        with self._lock:
            cached = self._pixel_cache.get(cache_key)
            if cached is not None:
                self._pixel_cache.move_to_end(cache_key)
                return cached.copy()

        trace_out = np.zeros((self._T, self._C), dtype=np.float64)
        # Fast direct slice if stream is backed by Zarr
        if self.stream.metadata.format == "zarr" and self.stream._zarr_arr is not None:
            ax = list(self.stream.metadata.raw_axes)
            slc: List[Any] = [slice(None)] * len(ax)
            if "Y" in ax:
                slc[ax.index("Y")] = r
            if "X" in ax:
                slc[ax.index("X")] = c_idx
            if "Z" in ax and z_eff is not None:
                slc[ax.index("Z")] = z_eff
            raw_pt = np.asarray(self.stream._zarr_arr[tuple(slc)], dtype=np.float64)
            rem_ax = [a for a, s in zip(ax, slc) if isinstance(s, slice)]
            # Reorder remaining dims into (T, Z?, C)
            if "Z" in rem_ax and raw_pt.ndim >= 2:
                z_pos = rem_ax.index("Z")
                if self.z_policy == "mean":
                    raw_pt = raw_pt.mean(axis=z_pos)
                elif self.z_policy == "slice":
                    raw_pt = np.take(raw_pt, self._Z // 2, axis=z_pos)
                else:
                    raw_pt = raw_pt.max(axis=z_pos)
                rem_ax = [a for a in rem_ax if a != "Z"]
            if "T" in rem_ax:
                t_pos = rem_ax.index("T")
                if t_pos != 0:
                    raw_pt = np.moveaxis(raw_pt, t_pos, 0)
            if raw_pt.ndim == 1:
                trace_out[:, 0] = raw_pt
            else:
                if self.channels is not None:
                    raw_pt = raw_pt[:, self.channels]
                trace_out = raw_pt.astype(np.float64, copy=False)
        else:
            batch_size = 512
            with self._lock:
                for t0 in range(0, self._T, batch_size):
                    t1 = min(self._T, t0 + batch_size)
                    chunk = self.stream.read_raw_chunk_np(range(t0, t1), channels=self.channels)
                    pt_chunk = chunk[:, :, :, r, c_idx]
                    if z_eff is not None:
                        pt_5d = pt_chunk[:, z_eff, :]
                    elif pt_chunk.shape[1] == 1:
                        pt_5d = pt_chunk[:, 0, :]
                    elif self.z_policy == "mean":
                        pt_5d = pt_chunk.mean(axis=1)
                    elif self.z_policy == "slice":
                        pt_5d = pt_chunk[:, pt_chunk.shape[1] // 2, :]
                    else:
                        pt_5d = pt_chunk.max(axis=1)
                    trace_out[t0:t1] = pt_5d
                    if progress_cb is not None:
                        progress_cb(t1, self._T)

        with self._lock:
            self._pixel_cache[cache_key] = trace_out.copy()
            while len(self._pixel_cache) > self.pixel_cache_max:
                self._pixel_cache.popitem(last=False)
        return trace_out

    def extract_roi(
        self,
        t_start: int = 0,
        t_end: Optional[int] = None,
        t_stride: int = 1,
        y0: int = 0,
        y1: Optional[int] = None,
        x0: int = 0,
        x1: Optional[int] = None,
        downsample_by: Optional[float] = None,
        keep_dtype: bool = False,
        progress_cb: Optional[Callable[[int, int], Any]] = None,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Materialize a spatio-temporal ROI slice into memory without doubling allocation."""
        ts0 = max(0, int(t_start))
        ts1 = self._T if t_end is None else min(self._T, int(t_end))
        stride = max(1, int(t_stride))
        ry0 = max(0, int(y0))
        ry1 = self._Y if y1 is None else min(self._Y, int(y1))
        rx0 = max(0, int(x0))
        rx1 = self._X if x1 is None else min(self._X, int(x1))
        if ts1 <= ts0 or ry1 <= ry0 or rx1 <= rx0:
            raise ValueError(
                f"Invalid ROI bounds: t=[{ts0},{ts1}), y=[{ry0},{ry1}), x=[{rx0},{rx1})."
            )

        ds_scale = 1.0
        if downsample_by is not None:
            ds_val = float(downsample_by)
            ds_scale = ds_val if 0.0 < ds_val < 0.999 else (1.0 / ds_val if ds_val > 1.001 else 1.0)
        want_compact_np = bool(keep_dtype) and ds_scale >= 0.999

        t_indices = list(range(ts0, ts1, stride))
        z_eff = self._Z if self._keep_z else 1
        frame_bytes = max(1, z_eff * self._C * (ry1 - ry0) * (rx1 - rx0) * max(1, int(self.dtype.itemsize)))
        batch_size = max(8, min(256, int((256 * 1024 * 1024) // frame_bytes)))
        total = len(t_indices)

        out_buf: Union[np.ndarray, torch.Tensor, None] = None
        written = 0
        with self._lock:
            for pos in range(0, total, batch_size):
                sub_t = t_indices[pos : pos + batch_size]
                raw = self.stream.read_raw_chunk_np(sub_t, channels=self.channels)
                raw_roi = raw[:, :, :, ry0:ry1, rx0:rx1]
                red = self._reduce_z_batch(raw_roi)
                if want_compact_np:
                    arr_sub = np.ascontiguousarray(red, dtype=self.dtype)
                    if out_buf is None:
                        out_buf = np.empty((total,) + arr_sub.shape[1:], dtype=self.dtype)
                    n_sub = int(arr_sub.shape[0])
                    out_buf[written : written + n_sub] = arr_sub
                    written += n_sub
                else:
                    ten = torch.from_numpy(np.ascontiguousarray(red.astype(np.float32, copy=False)))
                    if ds_scale < 0.999:
                        from .utils import downsample as _ds
                        ten = _ds(ten, ds_scale)
                    if out_buf is None:
                        out_buf = torch.empty((total,) + tuple(ten.shape[1:]), dtype=torch.float32)
                    n_sub = int(ten.shape[0])
                    out_buf[written : written + n_sub] = ten
                    written += n_sub
                if progress_cb is not None:
                    progress_cb(min(total, pos + len(sub_t)), total)
        if out_buf is None:
            return np.empty((0,), dtype=self.dtype) if want_compact_np else torch.empty((0,), dtype=torch.float32)
        if isinstance(out_buf, torch.Tensor) and self.metadata is not None:
            from .tensor import CellStreamTensor

            roi_meta = self.metadata.transformed(
                downsample_by=(ds_scale if ds_scale < 0.999 else None),
                t_slice=slice(ts0, ts1, stride),
                channels=self.channels,
                z_reduced=(not self._keep_z),
                z_policy=self.z_policy,
            )
            roi_meta.sizes["T"] = int(out_buf.shape[0])
            roi_meta.sizes["Y"] = int(out_buf.shape[-2])
            roi_meta.sizes["X"] = int(out_buf.shape[-1])
            return CellStreamTensor(out_buf, metadata=roi_meta, copy_metadata=False)
        return out_buf


def open_stream(path: Union[str, Path], position: Optional[int] = None) -> MovieStream:
    """Open a `.nd2`, `.tif`/`.tiff`, or `.zarr` file as a bounded-memory `MovieStream`."""
    return MovieStream(path, position=position)


def _safe_torch_from_numpy(arr_np: np.ndarray) -> torch.Tensor:
    """Convert a numpy array to a Torch tensor, fixing byteorder and >=16-bit unsigned dtypes."""
    arr = np.asarray(arr_np)
    if arr.dtype.byteorder not in ("=", "|"):
        arr = arr.astype(arr.dtype.newbyteorder("="))
    if arr.dtype == np.uint16:
        arr = arr.astype(np.int32, copy=False)
    elif arr.dtype in (np.uint32, np.uint64):
        arr = arr.astype(np.int64, copy=False)
    return torch.from_numpy(np.ascontiguousarray(arr))


class TorchZarrStore:
    """Wrapper around Zarr group or array (v2 or v3) to return Torch tensors."""

    def __init__(self, path_or_zarr: Any) -> None:
        if hasattr(path_or_zarr, "attrs"):
            self._z = path_or_zarr
        else:
            self._z = zarr.open(str(path_or_zarr), mode="r")

        self._is_array = hasattr(self._z, "shape")

    @property
    def attrs(self) -> Dict[str, Any]:
        """Returns the attributes of the Zarr store."""
        return dict(self._z.attrs)

    @property
    def acquisition_metadata(self) -> Optional[Dict[str, Any]]:
        """Return persisted acquisition metadata dict if stored under `.attrs['acquisition']`."""
        acq = self._z.attrs.get("acquisition", None)
        return dict(acq) if isinstance(acq, dict) else None

    def keys(self) -> List[str]:
        """Returns the keys available in the Zarr store."""
        if not self._is_array:
            base_keys = list(self._z.keys())
        else:
            base_keys = ["data"]

        if len(self._z.attrs) > 0:
            base_keys.append("_attrs")
        return base_keys

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __contains__(self, key: Any) -> bool:
        return key in self.keys()

    def get_slice(self, key: str, slices: Any = slice(None)) -> torch.Tensor:
        """Lazily read a slice of a Zarr array without materializing the full array into RAM."""
        if not self._is_array:
            if key not in self._z:
                raise KeyError(f"Key '{key}' not found. Available keys: {self.keys()}")
            item = self._z[key]
            if not hasattr(item, "shape"):
                raise TypeError(f"Key '{key}' is a Zarr group, not an array.")
            arr_np = np.asarray(item[slices])
        else:
            arr_np = np.asarray(self._z[slices])
        return _safe_torch_from_numpy(arr_np)

    def __repr__(self) -> str:
        if RICH_AVAILABLE:
            path_name = "Zarr Store"
            if hasattr(self._z, "store"):
                if hasattr(self._z.store, "path"):
                    path_name = self._z.store.path
                elif hasattr(self._z.store, "dir_path"):
                    path_name = self._z.store.dir_path

            tree = Tree(f"[bold red]TorchZarrStore[/bold red] ({path_name})")

            def build_tree(
                z_obj: Any,
                parent_tree: Any,
                max_depth: int = 2,
                current_depth: int = 0,
                force_full: bool = False,
            ) -> None:
                if current_depth > max_depth and not force_full:
                    parent_tree.add("[cyan]... (max depth reached)[/cyan]")
                    return

                if hasattr(z_obj, "shape"):
                    parent_tree.add(f"[green]Array[/green] {z_obj.shape} {z_obj.dtype}")
                else:
                    keys = list(z_obj.keys())
                    keys_to_print = keys if force_full else keys[:20]

                    for i, k in enumerate(keys_to_print):
                        child = z_obj[k]
                        is_last_at_root = current_depth == 0 and i == len(keys_to_print) - 1
                        child_force_full = force_full or is_last_at_root

                        if hasattr(child, "shape"):
                            parent_tree.add(f"[blue]{k}[/blue] : [green]Array[/green] {child.shape} {child.dtype}")
                        else:
                            node = parent_tree.add(f"[blue]{k}[/blue] : [yellow]Group[/yellow]")
                            build_tree(child, node, max_depth, current_depth + 1, force_full=child_force_full)

                    if not force_full and len(keys) > 20:
                        parent_tree.add(f"[cyan]... and {len(keys) - 20} more[/cyan]")

            build_tree(self._z, tree, max_depth=2)

            console = Console(force_terminal=False, color_system="truecolor")
            with console.capture() as capture:
                console.print(tree)
            return capture.get().rstrip("\n")
        else:
            if not self._is_array:
                return f"TorchZarrStore(keys={self.keys()})"
            else:
                return f"TorchZarrStore(shape={self._z.shape}, dtype={str(self._z.dtype)})"

    def __getitem__(self, key: Any) -> Any:
        if key == "_attrs" and len(self._z.attrs) > 0:
            return dict(self._z.attrs)

        if not self._is_array:
            if key not in self._z:
                raise KeyError(f"Key '{key}' not found. Available keys: {self.keys()}")

            item = self._z[key]
            if not hasattr(item, "shape"):
                return TorchZarrStore(item)

            ten = _safe_torch_from_numpy(np.asarray(item[:]))
            if key in ("processed", "raw_timeseries", "timeseries") and ten.ndim >= 3:
                acq = self._z.attrs.get("acquisition")
                if isinstance(acq, dict):
                    from .tensor import attach_metadata

                    ten = attach_metadata(ten, acq, copy_metadata=True)
            return ten
        else:
            if isinstance(key, str):
                return _safe_torch_from_numpy(np.asarray(self._z[:]))

            return _safe_torch_from_numpy(np.asarray(self._z[key]))


def load_zarr(path: Any) -> TorchZarrStore:
    """Open a Zarr store or group as a `TorchZarrStore`."""
    return TorchZarrStore(path)


def load_image(
    filename: Union[str, os.PathLike],
    downsample_by: Optional[float] = None,
    channels: Optional[Sequence[int]] = None,
    t_slice: Optional[slice] = None,
    t_stride: int = 1,
    z_policy: str = "max",
    return_metadata: bool = False,
    max_ram_fraction: float = 0.75,
    position: Optional[int] = None,
    dt_s: Optional[float] = None,
    voxel_um: Optional[Union[float, int, Sequence[Optional[float]], Dict[str, Any]]] = None,
    channel_names: Optional[Sequence[str]] = None,
    **z_kwargs: Any,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Load image from `.tif`, `.tiff`, `.nd2`, SPIM directory, or `.zarr` in bounded
    chunks and return a `CellStreamTensor` (`(T, C, Y, X)` or `(T, Z, C, Y, X)` float32
    `torch.Tensor` subclass carrying `.metadata` automatically).

    Passing the returned tensor directly into `cellstream` transforms (`generate_fft_features`,
    `generate_cwt_image_cellstreams`, `generate_stft_image_cellstreams`, `generate_vocoder_features`,
    `segment_fm_barcodes`, `register_wave_safe`, etc.) automatically supplies physical timing
    (`dt_s` in `s`, `fs_hz` in `Hz`), voxel calibration (`voxel_um` in `µm`), channel names,
    and sequential channel exposure delays (`s`).
    Setting `return_metadata=True` returns `(tensor, metadata_dict)` for backwards compatibility.
    For multipoint `.nd2` files (`P > 1`), pass `position=0..P-1`.
    Optional `dt_s`, `voxel_um`, and `channel_names` override header metadata cleanly.
    """
    with open_stream(filename, position=position) as stream:
        if dt_s is not None or voxel_um is not None or channel_names is not None:
            from .metadata import apply_metadata_overrides

            stream.metadata = apply_metadata_overrides(
                stream.metadata,
                dt_s=dt_s,
                voxel_um=voxel_um,
                channel_names=channel_names if channels is None else None,
            )
        res = stream.to_tensor(
            downsample_by=downsample_by,
            channels=channels,
            t_slice=t_slice,
            t_stride=t_stride,
            z_policy=z_policy,
            return_metadata=return_metadata,
            max_ram_fraction=max_ram_fraction,
            **z_kwargs,
        )
    # If channels subset was applied AND channel_names was provided, validate against selected C
    if channel_names is not None and channels is not None:
        from .metadata import apply_metadata_overrides
        from .tensor import CellStreamTensor

        ten_out, meta_out = res if return_metadata else (res, getattr(res, "metadata", None))
        c_sel = int(ten_out.shape[2] if ten_out.dim() == 5 else ten_out.shape[1])
        if meta_out is not None:
            if isinstance(meta_out, dict):
                meta_obj = apply_metadata_overrides(
                    AcquisitionMetadata.from_dict(meta_out), channel_names=channel_names, n_channels=c_sel
                )
                meta_out = meta_obj.to_dict()
                if isinstance(ten_out, CellStreamTensor):
                    ten_out = CellStreamTensor(ten_out, metadata=meta_obj, copy_metadata=False)
            else:
                meta_obj = apply_metadata_overrides(meta_out, channel_names=channel_names, n_channels=c_sel)
                meta_out = meta_obj
                if isinstance(ten_out, CellStreamTensor):
                    ten_out = CellStreamTensor(ten_out, metadata=meta_obj, copy_metadata=False)
        res = (ten_out, meta_out) if return_metadata else ten_out
    return res


def _load_mask_array_np(fp: Path) -> np.ndarray:
    """
    Read a raw integer segmentation mask array from `.tif`/`.tiff`, `.png`, `.npy`
    (plain array or Cellpose `*_seg.npy` pickled dict), `.nd2`, or `.zarr`.
    """
    filename_str = str(fp)
    ext = fp.suffix.lower()
    if ext == ".nd2":
        return np.asarray(nd2.imread(filename_str))
    if ext in (".tif", ".tiff"):
        return np.asarray(tifffile.imread(filename_str))
    if ext == ".png":
        from PIL import Image

        with Image.open(filename_str) as im:
            arr = np.asarray(im)
        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            elif arr.shape[-1] in (3, 4) and np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]):
                arr = arr[..., 0]
            else:
                raise ValueError(
                    f"PNG mask '{fp.name}' has non-grayscale shape {tuple(arr.shape)}; expected a 2D integer label image."
                )
        return arr
    if ext == ".npy":
        try:
            arr = np.load(filename_str, allow_pickle=False)
        except ValueError:
            arr = np.load(filename_str, allow_pickle=True)
        if arr.dtype == object:
            obj = arr.item() if arr.ndim == 0 else None
            if isinstance(obj, dict):
                if "masks" not in obj or obj["masks"] is None:
                    raise ValueError(
                        f"Cellpose/dict .npy mask file '{fp.name}' is missing required key 'masks' "
                        f"(available keys: {sorted(str(k) for k in obj.keys())})."
                    )
                return np.asarray(obj["masks"])
            raise ValueError(
                f"Unsupported object array in mask file '{fp.name}': expected integer array or Cellpose dict with 'masks'."
            )
        return np.asarray(arr)
    if ext == ".zarr":
        z = zarr.open(filename_str, mode="r")
        if hasattr(z, "shape"):
            return np.asarray(z[:])
        for key in ("masks", "masks_3d"):
            if key in z:
                return np.asarray(z[key][:])
        raise ValueError(f"Zarr store '{fp.name}' does not contain a 'masks' or 'masks_3d' array.")
    raise ValueError(f"Unsupported mask file format: {filename_str}")


def load_masks(
    filename: Union[str, os.PathLike],
    dtype: Union[str, np.dtype[Any], type] = "int64",
    downsample_by: Optional[float] = None,
    t_slice: Optional[slice] = None,
    t_stride: int = 1,
    z_policy: str = "max",
) -> torch.Tensor:
    """
    Load 2D static `(Y, X)` or 3D tracked `(T, Y, X)` integer cell/domain segmentation
    masks from `.tif`, `.tiff`, `.png`, `.npy` (including Cellpose `*_seg.npy` dicts),
    `.nd2`, or `.zarr` and return as a PyTorch tensor.
    Supports `dtype='int64'` (default), `'auto'` (`uint16` or `int32`), `'uint16'`, `'int32'`.
    """
    data = _load_mask_array_np(Path(filename))

    if t_slice is not None and data.ndim >= 3:
        data = data[t_slice]
    if t_stride is not None and int(t_stride) > 1 and data.ndim >= 3:
        data = data[:: int(t_stride)]

    # Reduce Z if 4D/5D volumetric masks unless z_policy == 'keep'
    if str(z_policy).lower() != "keep":
        while data.ndim > 3:
            if z_policy == "slice":
                data = data[:, data.shape[1] // 2]
            else:
                data = data.max(axis=1)

    if dtype == "auto":
        dmax = int(data.max()) if data.size > 0 else 0
        dmin = int(data.min()) if data.size > 0 else 0
        if dmin >= 0 and dmax <= 65535:
            # Note: PyTorch uint16 support on CPU/ops is limited; keep int32 if needed or uint16
            np_dtype = np.int32 if dmax > 32767 else np.int32
            if hasattr(torch, "uint16"):
                np_dtype = np.uint16
        else:
            np_dtype = np.int32
    else:
        np_dtype = np.dtype(dtype)

    if data.dtype.byteorder not in ("=", "|"):
        data = data.astype(data.dtype.newbyteorder("="))
    tensor = torch.from_numpy(np.ascontiguousarray(data.astype(np_dtype, copy=False)))

    if downsample_by is not None and abs(float(downsample_by) - 1.0) > 1e-6:
        from .utils import downsample

        tensor = downsample(tensor, float(downsample_by), is_mask=True)

    return tensor


def resolve_zarr_compressor(compressor: Any = "default") -> Any:
    """Resolve Zarr compressor across Zarr v2 (numcodecs Blosc) and Zarr v3 (BloscCodec)."""
    is_v3 = zarr.__version__.startswith("3.")
    if compressor == "default":
        if is_v3:
            return zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")
        return zarr.Blosc(cname="zstd", clevel=5, shuffle=zarr.Blosc.BITSHUFFLE)
    if is_v3 and isinstance(compressor, dict):
        cname = compressor.get("name", "zstd")
        if cname == "zstd" and "configuration" not in compressor:
            return zarr.codecs.BloscCodec(
                cname="zstd",
                clevel=int(compressor.get("level", 5)),
                shuffle="bitshuffle",
            )
    if is_v3 and compressor is not None and type(compressor).__name__ == "Blosc":
        cname = getattr(compressor, "cname", "zstd")
        clevel = int(getattr(compressor, "clevel", 5))
        return zarr.codecs.BloscCodec(cname=cname, clevel=clevel, shuffle="bitshuffle")
    return compressor


def _norm_store_key(path: Union[str, os.PathLike]) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


class InMemoryZarrArray:
    """Zero-copy NumPy-backed drop-in for a Zarr Array during in-memory pipeline streaming."""

    def __init__(self, data: np.ndarray, name: str = "") -> None:
        self._data = np.asarray(data)
        self.name = str(name)
        self.attrs: Dict[str, Any] = {}

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(int(s) for s in self._data.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._data.dtype

    @property
    def ndim(self) -> int:
        return int(self._data.ndim)

    @property
    def size(self) -> int:
        return int(self._data.size)

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = value

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._data, dtype=dtype)

    def astype(self, dtype: Any, copy: bool = True) -> np.ndarray:
        return self._data.astype(dtype, copy=copy)


class InMemoryZarrGroup:
    """Zero-copy dict-backed drop-in for a Zarr Group (v2 & v3 API compatible)."""

    def __init__(self, name: str = "", persist_sidecars: bool = True) -> None:
        self.name = str(name)
        self.persist_sidecars: bool = bool(persist_sidecars)
        self._children: Dict[str, Union["InMemoryZarrGroup", InMemoryZarrArray]] = {}
        self.attrs: Dict[str, Any] = {}

    @staticmethod
    def _split_path(key: str) -> List[str]:
        return [p for p in str(key).strip("/").split("/") if p]

    def clear(self) -> None:
        self._children.clear()
        self.attrs.clear()

    def __contains__(self, key: str) -> bool:
        parts = self._split_path(key)
        if not parts:
            return False
        cur: Any = self
        for p in parts:
            if not isinstance(cur, InMemoryZarrGroup) or p not in cur._children:
                return False
            cur = cur._children[p]
        return True

    def __getitem__(self, key: str) -> Any:
        parts = self._split_path(key)
        if not parts:
            return self
        cur: Any = self
        for p in parts:
            if not isinstance(cur, InMemoryZarrGroup) or p not in cur._children:
                raise KeyError(key)
            cur = cur._children[p]
        return cur

    def __delitem__(self, key: str) -> None:
        parts = self._split_path(key)
        if not parts:
            return
        cur: Any = self
        for p in parts[:-1]:
            if not isinstance(cur, InMemoryZarrGroup) or p not in cur._children:
                raise KeyError(key)
            cur = cur._children[p]
        del cur._children[parts[-1]]

    def __iter__(self) -> Iterator[str]:
        return iter(self._children)

    def __len__(self) -> int:
        return len(self._children)

    def keys(self) -> Any:
        return self._children.keys()

    def items(self) -> Any:
        return self._children.items()

    def values(self) -> Any:
        return self._children.values()

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def group_keys(self) -> List[str]:
        return [k for k, v in self._children.items() if isinstance(v, InMemoryZarrGroup)]

    def array_keys(self) -> List[str]:
        return [k for k, v in self._children.items() if isinstance(v, InMemoryZarrArray)]

    def groups(self) -> List[Tuple[str, "InMemoryZarrGroup"]]:
        return [(k, v) for k, v in self._children.items() if isinstance(v, InMemoryZarrGroup)]

    def arrays(self) -> List[Tuple[str, InMemoryZarrArray]]:
        return [(k, v) for k, v in self._children.items() if isinstance(v, InMemoryZarrArray)]

    def require_group(self, name: str, overwrite: bool = False) -> "InMemoryZarrGroup":
        parts = self._split_path(name)
        cur = self
        for p in parts:
            existing = cur._children.get(p)
            if overwrite or not isinstance(existing, InMemoryZarrGroup):
                grp = InMemoryZarrGroup(
                    name=f"{cur.name}/{p}" if cur.name else p,
                    persist_sidecars=self.persist_sidecars,
                )
                cur._children[p] = grp
                cur = grp
            else:
                cur = existing
        return cur

    def create_group(self, name: str, overwrite: bool = True) -> "InMemoryZarrGroup":
        parts = self._split_path(name)
        if not parts:
            return self
        parent = self.require_group("/".join(parts[:-1])) if len(parts) > 1 else self
        leaf = parts[-1]
        if leaf in parent._children and not overwrite:
            raise ValueError(f"Group already exists: {name}")
        grp = InMemoryZarrGroup(
            name=f"{parent.name}/{leaf}" if parent.name else leaf,
            persist_sidecars=self.persist_sidecars,
        )
        parent._children[leaf] = grp
        return grp

    def create_dataset(
        self,
        name: str,
        shape: Optional[Sequence[int]] = None,
        dtype: Any = None,
        data: Any = None,
        overwrite: bool = True,
        **kwargs: Any,
    ) -> InMemoryZarrArray:
        parts = self._split_path(name)
        if not parts:
            raise ValueError("Array name cannot be empty.")
        parent = self.require_group("/".join(parts[:-1])) if len(parts) > 1 else self
        leaf = parts[-1]
        if leaf in parent._children and not overwrite:
            raise ValueError(f"Array already exists: {name}")
        if data is not None:
            arr_np = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
            if dtype is not None and arr_np.dtype != np.dtype(dtype):
                arr_np = arr_np.astype(dtype, copy=False)
        else:
            if shape is None:
                raise ValueError("Either `data` or `shape` must be provided.")
            arr_np = np.zeros(tuple(int(s) for s in shape), dtype=dtype or np.float32)
        node = InMemoryZarrArray(arr_np, name=f"{parent.name}/{leaf}" if parent.name else leaf)
        parent._children[leaf] = node
        return node

    def create_array(
        self,
        name: str,
        shape: Optional[Sequence[int]] = None,
        dtype: Any = None,
        data: Any = None,
        overwrite: bool = True,
        **kwargs: Any,
    ) -> InMemoryZarrArray:
        return self.create_dataset(name=name, shape=shape, dtype=dtype, data=data, overwrite=overwrite, **kwargs)


_ACTIVE_MEMORY_STORES: Dict[str, InMemoryZarrGroup] = {}
_MEMORY_STORES_LOCK = threading.RLock()


def should_persist_sidecars(store_or_path: Any) -> bool:
    """
    Return False when `store_or_path` refers to an `InMemoryZarrGroup` configured with
    `persist_sidecars=False` (e.g., interactive Napari replay), otherwise True.
    """
    if store_or_path is None:
        return True
    if hasattr(store_or_path, "persist_sidecars"):
        return bool(getattr(store_or_path, "persist_sidecars"))
    if isinstance(store_or_path, (str, os.PathLike)):
        mem = get_memory_zarr(store_or_path)
        if mem is not None:
            return bool(mem.persist_sidecars)
    return True


def register_memory_zarr(
    store_path: Union[str, os.PathLike],
    group: Optional[InMemoryZarrGroup] = None,
    *,
    persist_sidecars: bool = True,
) -> InMemoryZarrGroup:
    """Register a virtual in-memory Zarr store path for zero-disk-I/O pipeline streaming (thread-safe)."""
    if group is not None:
        grp = group
    else:
        grp = InMemoryZarrGroup(persist_sidecars=persist_sidecars)
    key = _norm_store_key(store_path)
    with _MEMORY_STORES_LOCK:
        _ACTIVE_MEMORY_STORES[key] = grp
    return grp


def unregister_memory_zarr(store_path: Union[str, os.PathLike]) -> Optional[InMemoryZarrGroup]:
    key = _norm_store_key(store_path)
    with _MEMORY_STORES_LOCK:
        return _ACTIVE_MEMORY_STORES.pop(key, None)


def get_memory_zarr(store_path: Union[str, os.PathLike]) -> Optional[InMemoryZarrGroup]:
    key = _norm_store_key(store_path)
    with _MEMORY_STORES_LOCK:
        if not _ACTIVE_MEMORY_STORES:
            return None
        return _ACTIVE_MEMORY_STORES.get(key)


@contextlib.contextmanager
def memory_zarr_session(
    virtual_path: Union[str, os.PathLike],
    *,
    group: Optional[InMemoryZarrGroup] = None,
    persist_sidecars: bool = False,
) -> Iterator[InMemoryZarrGroup]:
    """
    Thread-safe context manager registering an in-memory Zarr store at `virtual_path`
    and guaranteeing cleanup (unregister + clear) on completion, cancellation, or error.

    Defaults to `persist_sidecars=False` so interactive sessions (such as `napari-cellstream`
    workflow replay) populate `/tables/*` and Zarr arrays strictly in memory with zero disk writes.
    """
    grp = group if group is not None else InMemoryZarrGroup(persist_sidecars=persist_sidecars)
    if group is not None:
        grp.persist_sidecars = bool(persist_sidecars)
    register_memory_zarr(virtual_path, grp, persist_sidecars=persist_sidecars)
    try:
        yield grp
    finally:
        unregister_memory_zarr(virtual_path)
        grp.clear()


def open_pipeline_zarr(store_path: Union[str, os.PathLike], mode: str = "a") -> Any:
    """Open either an active in-memory streaming Zarr store or a disk-backed Zarr store."""
    mem = get_memory_zarr(store_path)
    if mem is not None:
        return mem
    return zarr.open_group(str(store_path), mode=mode)


def flush_memory_zarr_to_disk(
    mem_root: InMemoryZarrGroup,
    output_path: Union[str, os.PathLike],
    *,
    exclude_keys: Sequence[str] = (),
    compressor: Any = "default",
) -> Path:
    """Persist an `InMemoryZarrGroup` to a real compressed Zarr v2/v3 directory, omitting `exclude_keys`."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        for attempt in range(5):
            try:
                shutil.rmtree(str(out_p))
                break
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"Could not replace existing Zarr store at {out_p}: {e}") from e
                time.sleep(0.3)

    exclude_set = set(str(k) for k in exclude_keys)
    disk_root = zarr.open_group(str(out_p), mode="w")

    def _copy_group(src_g: InMemoryZarrGroup, dst_g: Any, is_top: bool = False) -> None:
        for ak, av in src_g.attrs.items():
            try:
                dst_g.attrs[str(ak)] = _sanitize_metadata(av)
            except Exception as exc:
                logger.warning(f"Could not save Zarr attribute '{ak}': {exc}")
        for k, node in src_g.items():
            if is_top and k in exclude_set:
                continue
            if isinstance(node, InMemoryZarrGroup):
                sub_dst = dst_g.create_group(k)
                _copy_group(node, sub_dst, is_top=False)
            elif isinstance(node, InMemoryZarrArray):
                arr_np = node._data
                if arr_np.ndim >= 3 and arr_np.shape[0] == 1:
                    chunks = (1, arr_np.shape[1], arr_np.shape[-2], arr_np.shape[-1]) if arr_np.ndim == 4 else True
                else:
                    chunks = True
                arr_dst = create_zarr_array(
                    dst_g,
                    name=k,
                    data=arr_np,
                    chunks=chunks,
                    compressor=compressor,
                    overwrite=True,
                )
                for ak, av in node.attrs.items():
                    try:
                        arr_dst.attrs[str(ak)] = _sanitize_metadata(av)
                    except Exception:
                        pass

    _copy_group(mem_root, disk_root, is_top=True)
    return out_p


def create_zarr_array(
    target: Any,
    *,
    name: Optional[str] = None,
    shape: Optional[Sequence[int]] = None,
    dtype: Any = None,
    data: Any = None,
    chunks: Any = True,
    compressor: Any = "default",
    overwrite: bool = True,
) -> Any:
    """Create a Zarr array cleanly on a path or Group across Zarr v2 and Zarr v3."""
    if isinstance(target, InMemoryZarrGroup):
        if data is not None:
            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy()
            elif not isinstance(data, np.ndarray):
                data = np.asarray(data)
        return target.create_dataset(
            name=str(name),
            shape=shape,
            dtype=dtype,
            data=data,
            overwrite=overwrite,
        )

    if data is not None:
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        elif not isinstance(data, np.ndarray):
            data = np.asarray(data)
        if shape is None:
            shape = data.shape
        if dtype is None:
            dtype = data.dtype

    is_v3 = zarr.__version__.startswith("3.")
    comp = resolve_zarr_compressor(compressor)
    shape = tuple(int(s) for s in shape)

    if is_v3:
        if chunks is True or chunks is None:
            resolved_chunks = () if len(shape) == 0 else "auto"
        elif isinstance(chunks, (tuple, list)):
            resolved_chunks = tuple(
                max(1, min(int(c), int(s))) if int(s) > 0 else max(1, int(c))
                for c, s in zip(chunks, shape)
            )
        else:
            resolved_chunks = chunks

        if comp is None:
            compressors = []
        elif isinstance(comp, (list, tuple)):
            compressors = list(comp)
        else:
            compressors = [comp]

        if isinstance(target, (str, os.PathLike)):
            arr = zarr.create_array(
                str(target),
                shape=shape,
                dtype=dtype,
                chunks=resolved_chunks,
                compressors=compressors,
                overwrite=overwrite,
            )
        else:
            arr = target.create_array(
                name=str(name),
                shape=shape,
                dtype=dtype,
                chunks=resolved_chunks,
                compressors=compressors,
                overwrite=overwrite,
            )
    else:
        if isinstance(target, (str, os.PathLike)):
            arr = zarr.open(
                str(target),
                mode="w",
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                compressor=comp,
            )
        elif hasattr(target, "create_dataset"):
            arr = target.create_dataset(
                name=str(name),
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                compressor=comp,
                overwrite=overwrite,
            )
        else:
            arr = target.create_array(
                name=str(name),
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                compressor=comp,
                overwrite=overwrite,
            )

    if data is not None:
        if len(shape) == 0:
            arr[()] = data
        else:
            arr[:] = data
    return arr


def write_to_zarr(
    data: Any,
    path: Union[str, os.PathLike],
    chunks: Any = True,
    compressor: Any = "default",
) -> None:
    """
    Write a tensor, array, or dictionary of such to a Zarr store (Supports v2 and v3).
    """
    compressor = resolve_zarr_compressor(compressor)

    if isinstance(data, (torch.Tensor, np.ndarray)):
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        create_zarr_array(
            str(path),
            data=data,
            chunks=chunks,
            compressor=compressor,
            overwrite=True,
        )

    elif isinstance(data, dict):
        root = zarr.open_group(str(path), mode="w")
        _write_dict_to_zarr_group(root, data, chunks=chunks, compressor=compressor)
    else:
        raise TypeError(f"Unsupported data type for write_to_zarr: {type(data)}")


def _sanitize_metadata(val: Any) -> Any:
    """Recursively convert values to JSON-serializable types for Zarr attributes."""
    return sanitize_metadata(val)


def _write_dict_to_zarr_group(
    group: Any,
    d: Dict[str, Any],
    chunks: Any = True,
    compressor: Any = None,
) -> None:
    """Recursively write a dictionary to a Zarr group (v2 and v3 compatible)."""
    if "_attrs" in d and isinstance(d["_attrs"], dict):
        for meta_k, meta_v in d["_attrs"].items():
            try:
                group.attrs[str(meta_k)] = _sanitize_metadata(meta_v)
            except Exception as e:
                logger.warning(f"Warning: Could not save attribute {meta_k} to Zarr: {e}")

    for k, v in d.items():
        if k == "_attrs":
            continue
        key = str(k)

        if isinstance(v, dict):
            subgroup = group.create_group(key)
            _write_dict_to_zarr_group(subgroup, v, chunks=chunks, compressor=compressor)
        else:
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            elif not isinstance(v, np.ndarray):
                v = np.asarray(v)

            create_zarr_array(
                group,
                name=key,
                data=v,
                chunks=chunks,
                compressor=compressor,
                overwrite=True,
            )


def write_unified_zarr(
    output_path: Union[str, os.PathLike],
    raw_data: Any = None,
    processed_data: Any = None,
    features_dict: Optional[Dict[str, Any]] = None,
    masks: Any = None,
    save_full_field: bool = False,
    save_raw_timeseries: bool = False,
    save_processed_timeseries: bool = False,
    crop_zarrs: bool = False,
    crop_kwargs: Optional[Dict[str, Any]] = None,
    acquisition_metadata: Any = None,
) -> Any:
    """
    Create a unified CellStream Zarr store bundling raw/processed `(T, C, Y, X)` movies,
    spectral/wavelet feature hierarchies, label `masks`, and optional per-cell bounding-box
    crops under `<store>/cells` alongside JSON-sanitized `acquisition` metadata.
    """
    mem_root = get_memory_zarr(output_path)
    if mem_root is not None:
        mem_root.clear()
        root = mem_root
    else:
        if os.path.exists(str(output_path)):
            for attempt in range(5):
                try:
                    shutil.rmtree(str(output_path))
                    break
                except Exception as e:
                    if attempt == 4:
                        raise RuntimeError(
                            f"Could not delete existing zarr store at {output_path} due to file lock: {e}."
                        ) from e
                    time.sleep(0.5)

        root = zarr.open_group(str(output_path), mode="w")

    if acquisition_metadata is not None:
        if isinstance(acquisition_metadata, AcquisitionMetadata):
            acq_dict = acquisition_metadata.to_dict()
        else:
            acq_dict = _sanitize_metadata(acquisition_metadata)
        root.attrs["acquisition"] = acq_dict
        if isinstance(acq_dict, dict) and acq_dict.get("source_path"):
            root.attrs["source_path"] = str(acq_dict["source_path"])

    if save_raw_timeseries and raw_data is not None:
        _write_dict_to_zarr_group(root, {"raw_timeseries": raw_data})

    if save_processed_timeseries and processed_data is not None:
        _write_dict_to_zarr_group(root, {"processed": processed_data})

    if save_full_field and features_dict is not None:
        _write_dict_to_zarr_group(root, features_dict)

    if masks is not None:
        _write_dict_to_zarr_group(root, {"masks": masks})

    if crop_zarrs and masks is not None:
        from .spatial.crop import crop_zarr_from_masks

        cells_group = root.create_group("cells")
        ckw = dict(crop_kwargs or {})

        crop_dict = {}
        if raw_data is not None:
            crop_dict["raw_timeseries"] = raw_data
        if processed_data is not None:
            crop_dict["processed"] = processed_data
        if features_dict is not None:
            crop_dict.update(features_dict)

        crop_zarr_from_masks(
            features=crop_dict,
            label_image=masks,
            output_path=cells_group,
            **ckw,
        )

    return root


def _has_parquet_engine() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def save_dataframe_safely(
    df: Any,
    output_path: Union[str, os.PathLike],
    fallback_csv: bool = True,
) -> Path:
    """
    Save a pandas DataFrame to Parquet, CSV, or TSV cleanly.
    When `.parquet` is requested in an environment without `pyarrow`/`fastparquet`,
    logs a warning and falls back to writing a sibling `.csv` file when `fallback_csv=True`.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix.lower()

    if suffix == ".parquet":
        if _has_parquet_engine():
            df.to_parquet(out_p, index=False)
            return out_p
        if fallback_csv:
            csv_p = out_p.with_suffix(".csv")
            logger.warning(
                f"No parquet engine (pyarrow/fastparquet) available; writing CSV fallback to {csv_p}"
            )
            df.to_csv(csv_p, index=False)
            return csv_p
        raise ImportError("Saving .parquet requires `pyarrow` or `fastparquet`.")

    if suffix == ".tsv":
        df.to_csv(out_p, sep="\t", index=False)
        return out_p

    df.to_csv(out_p, index=False)
    return out_p


def write_dataframe_to_zarr_group(root_group: Any, table_name: str, df: Any) -> None:
    """
    Embed a pandas DataFrame directly inside `<zarr>/tables/<table_name>`
    using typed 1D Zarr arrays + JSON string metadata (Zarr v2 & v3 compatible),
    making unified `.zarr` stores completely self-contained without requiring external `.parquet` files.
    """
    import pandas as pd

    if df is None or len(df) == 0:
        return
    tables_grp = root_group.require_group("tables")
    if table_name in tables_grp:
        del tables_grp[table_name]
    tgrp = tables_grp.create_group(table_name)

    col_order = [str(c) for c in df.columns]
    str_cols = {}
    col_dtypes = {}
    for col in df.columns:
        cname = str(col)
        s = df[col]
        col_dtypes[cname] = str(s.dtype)
        if pd.api.types.is_bool_dtype(s):
            create_zarr_array(tgrp, name=cname, data=s.to_numpy(dtype=np.bool_, copy=True), overwrite=True)
        elif pd.api.types.is_integer_dtype(s) and not s.isna().any():
            create_zarr_array(tgrp, name=cname, data=s.to_numpy(dtype=np.int64, copy=True), overwrite=True)
        elif pd.api.types.is_numeric_dtype(s):
            arr_f = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            create_zarr_array(tgrp, name=cname, data=arr_f, overwrite=True)
        else:
            str_cols[cname] = [None if pd.isna(v) else str(v) for v in s.tolist()]

    tgrp.attrs["format"] = "cellstream_table_v1"
    tgrp.attrs["n_rows"] = int(len(df))
    tgrp.attrs["columns"] = col_order
    tgrp.attrs["dtypes"] = col_dtypes
    tgrp.attrs["string_columns"] = str_cols


def read_dataframe_from_zarr_group(table_group: Any) -> Any:
    """Reconstruct a pandas DataFrame embedded inside `<zarr>/tables/<table_name>`."""
    import pandas as pd

    attrs = dict(getattr(table_group, "attrs", {}) or {})
    if attrs.get("format") != "cellstream_table_v1":
        return None
    cols = list(attrs.get("columns") or [])
    str_cols = dict(attrs.get("string_columns") or {})
    data = {}
    for col in cols:
        if hasattr(table_group, "__contains__") and col in table_group:
            data[col] = np.asarray(table_group[col][...])
        elif col in str_cols:
            data[col] = str_cols[col]
    return pd.DataFrame(data) if data else None


def load_dataframe_safely(path: Union[str, os.PathLike]) -> Any:
    """Load a DataFrame from Parquet, CSV, or TSV, checking sibling `.csv` fallback if needed."""
    import pandas as pd

    p = Path(path)
    if p.exists():
        if p.suffix.lower() == ".parquet" and _has_parquet_engine():
            return pd.read_parquet(p)
        if p.suffix.lower() == ".tsv":
            return pd.read_csv(p, sep="\t")
        if p.suffix.lower() == ".csv":
            return pd.read_csv(p)
    csv_alt = p.with_suffix(".csv")
    if csv_alt.exists():
        return pd.read_csv(csv_alt)
    if p.exists() and p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    raise FileNotFoundError(f"DataFrame file not found: {path}")


def export_imagej_hyperstack(
    tensor_or_arr: Union[torch.Tensor, np.ndarray],
    output_path: Union[str, os.PathLike],
    dt_s: float = 1.0,
    voxel_um: Optional[Dict[str, Optional[float]]] = None,
    channel_luts: Optional[Sequence[str]] = None,
    write_ijm: bool = False,
    value_range: Optional[Tuple[float, float]] = None,
    display_ranges: Optional[Sequence[Tuple[float, float]]] = None,
) -> Path:
    """
    Export a 4D `(T, C, Y, X)` or 5D `(T, Z, C, Y, X)` tensor/array as an
    ImageJ/Fiji-compatible 5D `TZCYX` `uint16` hyperstack TIFF (auto-enabling
    BigTIFF when >= 3.8 GiB) and optionally write a 1-click `.ijm` Fiji launcher.
    """
    arr = tensor_or_arr.detach().cpu().numpy() if isinstance(tensor_or_arr, torch.Tensor) else np.asarray(tensor_or_arr)
    if arr.ndim == 4:
        arr = arr[:, np.newaxis, :, :, :]
    elif arr.ndim != 5:
        raise ValueError(f"Expected 4D (T, C, Y, X) or 5D (T, Z, C, Y, X) array, got shape {arr.shape}")

    if arr.dtype == np.uint16 and value_range is None:
        arr_u16 = np.ascontiguousarray(arr)
    else:
        arr_f = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=65535.0, neginf=0.0)
        if value_range is not None:
            lo, hi = float(value_range[0]), float(value_range[1])
            scale = max(hi - lo, 1e-12)
            arr_u16 = np.clip(np.rint((arr_f - lo) / scale * 65535.0), 0.0, 65535.0).astype(np.uint16)
        else:
            mn = float(arr_f.min()) if arr_f.size else 0.0
            mx = float(arr_f.max()) if arr_f.size else 0.0
            if mn >= 0.0 and mx <= 65535.0 and mx > 255.0:
                arr_u16 = np.clip(np.rint(arr_f), 0.0, 65535.0).astype(np.uint16)
            else:
                p_lo, p_hi = np.percentile(arr_f, [0.1, 99.9]) if arr_f.size else (0.0, 1.0)
                if p_hi <= p_lo:
                    p_lo, p_hi = mn, max(mx, mn + 1e-6)
                scaled = 100.0 + ((arr_f - float(p_lo)) / max(float(p_hi - p_lo), 1e-12)) * 59900.0
                arr_u16 = np.clip(np.rint(scaled), 0.0, 65535.0).astype(np.uint16)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bigtiff = arr_u16.nbytes >= int(3.8 * (1024**3))
    use_ij = not bigtiff

    ij_meta: Dict[str, Any] = {
        "axes": "TZCYX",
        "finterval": float(dt_s) if float(dt_s) > 0 else 1.0,
        "unit": "um",
    }
    write_kw: Dict[str, Any] = {
        "bigtiff": bigtiff,
        "imagej": use_ij,
        "metadata": ij_meta,
    }
    if voxel_um:
        if voxel_um.get("z") is not None and float(voxel_um["z"]) > 0:
            ij_meta["spacing"] = float(voxel_um["z"])
        vx = voxel_um.get("x")
        vy = voxel_um.get("y")
        if vx is not None and vy is not None and float(vx) > 0 and float(vy) > 0:
            write_kw["resolution"] = (1.0 / float(vx), 1.0 / float(vy))

    tifffile.imwrite(str(out_p), arr_u16, **write_kw)

    if write_ijm:
        _, Z, C, _, _ = arr_u16.shape
        luts = list(channel_luts) if channel_luts else ["Green", "Magenta", "Cyan", "Fire", "Grays", "Yellow"]
        ijm_lines = [
            "// Auto-generated by cellstream.io.export_imagej_hyperstack",
            f'open("{out_p.resolve().as_posix()}");',
            'Stack.setDisplayMode("composite");',
        ]
        for c in range(C):
            lut = luts[c % len(luts)]
            ijm_lines.append(f"Stack.setChannel({c + 1});")
            ijm_lines.append(f'run("{lut}");')
            if display_ranges is not None and c < len(display_ranges):
                cmin, cmax = float(display_ranges[c][0]), float(display_ranges[c][1])
            else:
                ch_slc = arr_u16[:, :, c]
                if ch_slc.size > 0:
                    cmin, cmax = [float(x) for x in np.percentile(ch_slc, [1.0, 99.8])]
                    if cmax <= cmin:
                        cmax = cmin + 1.0
                else:
                    cmin, cmax = 0.0, 65535.0
            ijm_lines.append(f"setMinAndMax({cmin:.1f}, {cmax:.1f});")
        ijm_lines.append(f"Stack.setSlice({max(1, Z // 2 + 1)});")
        ijm_lines.append("Stack.setFrame(1);")
        ijm_path = out_p.with_name(f"{out_p.stem}_open_in_fiji.ijm")
        ijm_path.write_text("\n".join(ijm_lines) + "\n", encoding="utf-8")

    return out_p


VALID_IMAGE_EXTS = (".nd2", ".tif", ".tiff", ".zarr")


def _is_mask_filename(name: str) -> bool:
    """Return True if a filename looks like a segmentation mask rather than a raw movie."""
    low = name.lower()
    return ("_masks" in low) or ("_cp_masks" in low) or low.endswith("_seg.npy")


def _find_mask_for_stem(
    mask_root: Path,
    stem: str,
    base_stem: str,
    *,
    mask_pattern: Optional[str] = None,
    rel_subdir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a matching mask file in `mask_root` (supporting Cellpose `_cp_masks.*`, `_seg.npy`, and `mask_pattern`)."""
    search_dirs: List[Path] = []
    if rel_subdir is not None and str(rel_subdir) not in ("", "."):
        sub_dir = mask_root / rel_subdir
        if sub_dir.exists() and sub_dir.is_dir():
            search_dirs.append(sub_dir)
    search_dirs.append(mask_root)

    rel_candidates: List[str] = []
    if mask_pattern:
        pat = str(mask_pattern).strip()
        for fmt_vars in ({"stem": stem, "base_stem": base_stem}, {"stem": base_stem, "base_stem": base_stem}):
            try:
                formatted = pat.format(**fmt_vars)
            except KeyError as exc:
                raise ValueError(
                    f"Invalid mask_pattern '{mask_pattern}': unknown placeholder {exc}. "
                    "Supported placeholders: {stem}, {base_stem}."
                ) from exc
            if formatted not in rel_candidates:
                rel_candidates.append(formatted)

    stems_ordered = [stem] if stem == base_stem else [stem, base_stem]
    for st in stems_ordered:
        rel_candidates.extend(
            [
                f"{st}_cp_masks.tif",
                f"{st}_cp_masks.tiff",
                f"{st}_cp_masks.png",
                f"{st}_seg.npy",
                f"{st}_masks.tif",
                f"{st}_masks.tiff",
                f"{st}_masks.png",
                f"{st}_masks.npy",
            ]
        )
    for st in stems_ordered:
        rel_candidates.extend([f"{st}.tif", f"{st}.tiff", f"{st}.png"])

    for sdir in search_dirs:
        for rel_name in rel_candidates:
            cand = sdir / rel_name
            if cand.exists() and cand.is_file():
                return cand
    return None


def discover_image_and_mask_pairs(
    images_directory: Union[str, os.PathLike],
    masks_directory: Optional[Union[str, os.PathLike]] = None,
    mask_pattern: Optional[str] = None,
    include_glob: Optional[str] = None,
    exclude_glob: Optional[str] = None,
    recursive: bool = False,
) -> List[Tuple[Path, Optional[Path]]]:
    """
    Resolve `(image_path, optional_mask_path)` pairs from a single file, a `.zarr` store,
    a SPIM sequence folder, or a directory containing multiple microscopy datasets.

    Recognizes standard `{stem}_masks.*` as well as Cellpose `{stem}_cp_masks.{tif,tiff,png}`
    and `{stem}_seg.npy` masks, plus optional `mask_pattern`, `include_glob`, `exclude_glob`,
    and `recursive` traversal.
    """
    import fnmatch
    from .metadata import is_spim_sequence_dir

    img_root = Path(images_directory)
    if not img_root.exists():
        raise FileNotFoundError(f"Images path not found: {img_root}")

    if img_root.is_file() or img_root.suffix.lower() == ".zarr" or (
        img_root.is_dir() and is_spim_sequence_dir(img_root)
    ):
        img_files = [img_root]
    else:
        collected: List[Path] = []

        def _scan_dir(cur_dir: Path) -> None:
            for p in sorted(cur_dir.iterdir(), key=lambda x: x.name):
                if p.name.startswith(".") or p.name.startswith("._"):
                    continue
                if p.is_dir():
                    if p.suffix.lower() == ".zarr" or is_spim_sequence_dir(p):
                        collected.append(p)
                    elif recursive:
                        _scan_dir(p)
                elif p.is_file():
                    if _is_mask_filename(p.name):
                        continue
                    if p.suffix.lower() in VALID_IMAGE_EXTS:
                        collected.append(p)

        _scan_dir(img_root)

        def _matches_glob(p: Path, pattern: str) -> bool:
            rel_s = p.relative_to(img_root).as_posix()
            return fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel_s, pattern)

        if include_glob:
            inc_pats = [include_glob] if isinstance(include_glob, str) else list(include_glob)
            collected = [p for p in collected if any(_matches_glob(p, pat) for pat in inc_pats)]
        if exclude_glob:
            exc_pats = [exclude_glob] if isinstance(exclude_glob, str) else list(exclude_glob)
            collected = [p for p in collected if not any(_matches_glob(p, pat) for pat in exc_pats)]

        img_files = sorted(collected, key=lambda x: str(x))

    if not img_files:
        raise FileNotFoundError(
            f"No microscopy files or SPIM/Zarr datasets ({VALID_IMAGE_EXTS}) found under {img_root}"
        )

    mask_root = Path(masks_directory) if masks_directory else None
    pairs: List[Tuple[Path, Optional[Path]]] = []
    for fp in img_files:
        m_path: Optional[Path] = None
        if mask_root is not None:
            if not mask_root.exists():
                raise FileNotFoundError(f"Masks path not found: {mask_root}")
            if mask_root.is_file():
                m_path = mask_root
            else:
                stem = fp.stem
                base_stem = fp.name.split(".")[0]
                rel_sub = fp.parent.relative_to(img_root) if (img_root.is_dir() and fp != img_root) else None
                m_path = _find_mask_for_stem(
                    mask_root,
                    stem,
                    base_stem,
                    mask_pattern=mask_pattern,
                    rel_subdir=rel_sub,
                )
        pairs.append((fp, m_path))
    return pairs


def load_masks_optional(
    mask_path: Optional[Union[str, os.PathLike]],
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
) -> Optional[torch.Tensor]:
    """
    Load an optional segmentation mask file (`.tif`, `.tiff`, `.png`, `.npy` including Cellpose
    `*_seg.npy`, `.nd2`, or `.zarr`), returning `None` if omitted.
    """
    if mask_path is None:
        return None
    return load_masks(str(mask_path), downsample_by=downsample_by, z_policy=z_policy)
