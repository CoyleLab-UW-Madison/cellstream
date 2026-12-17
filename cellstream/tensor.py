"""
cellstream.tensor

Metadata-carrying `torch.Tensor` subclass (`CellStreamTensor`) and unified
input/metadata resolution helpers for `cellstream` DSP primitives.

`CellStreamTensor` is a true `torch.Tensor` (`isinstance(x, torch.Tensor) == True`)
that transparently carries an `AcquisitionMetadata` object across device moves,
dtype casts, elementwise arithmetic, and spatial/temporal/channel slicing (updating
`dt_s`, `fs_hz`, `voxel_um`, `channel_names`, and `channel_delays_s` automatically
when sliced or strided). Ordinary `torch.Tensor` and NumPy inputs remain 100%
first-class everywhere—metadata is simply optional.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .metadata import AcquisitionMetadata


def coerce_acquisition_metadata(
    meta: Optional[Union[AcquisitionMetadata, Dict[str, Any]]],
    *,
    copy_obj: bool = False,
) -> Optional[AcquisitionMetadata]:
    """Normalize `AcquisitionMetadata`, metadata `dict`, or `None` into `AcquisitionMetadata`."""
    if meta is None:
        return None
    if isinstance(meta, AcquisitionMetadata):
        return copy.deepcopy(meta) if copy_obj else meta
    if isinstance(meta, dict):
        # Accept partial convenience dicts like {"dt_s": 2.0} as well as full to_dict() payloads
        d = dict(meta)
        if "dt_s" in d and d["dt_s"] is not None and d.get("fs_hz") is None:
            try:
                dt_v = float(d["dt_s"])
                if dt_v > 0:
                    d["fs_hz"] = 1.0 / dt_v
            except (TypeError, ValueError):
                pass
        elif "fs_hz" in d and d["fs_hz"] is not None and d.get("dt_s") is None:
            try:
                fs_v = float(d["fs_hz"])
                if fs_v > 0:
                    d["dt_s"] = 1.0 / fs_v
            except (TypeError, ValueError):
                pass
        return AcquisitionMetadata.from_dict(d)
    return None


def _build_default_metadata_from_shape(
    shape: Sequence[int],
    *,
    dt_s: Optional[float] = None,
    fs_hz: Optional[float] = None,
    voxel_um: Optional[Union[Dict[str, Optional[float]], Sequence[float]]] = None,
    channel_names: Optional[Sequence[str]] = None,
    channel_delays_s: Optional[Sequence[float]] = None,
) -> AcquisitionMetadata:
    shp = tuple(int(s) for s in shape)
    ndim = len(shp)
    if ndim == 5:
        axes = "TZCYX"
        sizes = {"T": shp[0], "Z": shp[1], "C": shp[2], "Y": shp[3], "X": shp[4]}
    elif ndim == 4:
        axes = "TCYX"
        sizes = {"T": shp[0], "Z": 1, "C": shp[1], "Y": shp[2], "X": shp[3]}
    elif ndim == 3:
        axes = "TYX"
        sizes = {"T": shp[0], "Z": 1, "C": 1, "Y": shp[1], "X": shp[2]}
    else:
        axes = "YX"[-ndim:] if ndim > 0 else ""
        sizes = {"T": 1, "Z": 1, "C": 1, "Y": shp[-2] if ndim >= 2 else 1, "X": shp[-1] if ndim >= 1 else 1}

    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else None
    eff_fs = float(fs_hz) if (fs_hz is not None and float(fs_hz) > 0) else None
    if eff_dt is None and eff_fs is not None:
        eff_dt = 1.0 / eff_fs
    elif eff_fs is None and eff_dt is not None:
        eff_fs = 1.0 / eff_dt

    vox = {"z": None, "y": None, "x": None}
    if isinstance(voxel_um, dict):
        for k in ("z", "y", "x"):
            if voxel_um.get(k) is not None:
                vox[k] = float(voxel_um[k])
    elif isinstance(voxel_um, (list, tuple)):
        if len(voxel_um) == 3:
            vox = {"z": float(voxel_um[0]), "y": float(voxel_um[1]), "x": float(voxel_um[2])}
        elif len(voxel_um) == 2:
            vox = {"z": None, "y": float(voxel_um[0]), "x": float(voxel_um[1])}

    T_sz = sizes["T"]
    dur = float(max(0, T_sz - 1) * eff_dt) if eff_dt is not None else 0.0
    ts = [float(i * eff_dt) for i in range(T_sz)] if eff_dt is not None else []
    return AcquisitionMetadata(
        source_path="",
        format="tensor",
        raw_axes=axes,
        raw_shape=shp,
        sizes=sizes,
        dtype="float32",
        dt_s=eff_dt,
        fs_hz=eff_fs,
        duration_s=dur,
        timestamps_s=ts,
        voxel_um=vox,
        channel_names=[str(c) for c in channel_names] if channel_names else [],
        channel_delays_s=[float(d) for d in channel_delays_s] if channel_delays_s else [],
    )


def _normalize_index_tuple(index: Any, ndim: int) -> Optional[List[Any]]:
    """Expand `index` (including `Ellipsis`) into a per-axis list of length `ndim`, or None if unsupported."""
    if not isinstance(index, tuple):
        idx_list = [index]
    else:
        idx_list = list(index)

    # Boolean mask indexing changes layout unpredictably -> drop metadata cleanly
    for item in idx_list:
        if item is None:
            return None
        if isinstance(item, torch.Tensor) and item.dtype == torch.bool:
            return None
        if isinstance(item, np.ndarray) and item.dtype == np.bool_:
            return None

    ell_positions = [i for i, x in enumerate(idx_list) if x is Ellipsis]
    if len(ell_positions) > 1:
        return None
    if len(ell_positions) == 1:
        pos = ell_positions[0]
        n_missing = ndim - (len(idx_list) - 1)
        if n_missing < 0:
            return None
        idx_list = idx_list[:pos] + [slice(None)] * n_missing + idx_list[pos + 1 :]
    elif len(idx_list) < ndim:
        idx_list = idx_list + [slice(None)] * (ndim - len(idx_list))
    elif len(idx_list) > ndim:
        return None
    return idx_list


def _slice_metadata_for_getitem(
    meta: AcquisitionMetadata,
    src_shape: Tuple[int, ...],
    index: Any,
    ret_shape: Tuple[int, ...],
) -> Optional[AcquisitionMetadata]:
    """Update `AcquisitionMetadata` when slicing a 3D `(T,Y,X)`, 4D `(T,C,Y,X)`, or 5D `(T,Z,C,Y,X)` tensor."""
    ndim = len(src_shape)
    if ndim not in (3, 4, 5):
        return None
    idx_list = _normalize_index_tuple(index, ndim)
    if idx_list is None:
        return None

    # Map canonical movie axes to indices
    if ndim == 5:
        axis_map = {"T": 0, "Z": 1, "C": 2, "Y": 3, "X": 4}
    elif ndim == 4:
        axis_map = {"T": 0, "C": 1, "Y": 2, "X": 3}
    else:
        axis_map = {"T": 0, "Y": 1, "X": 2}

    t_idx = idx_list[axis_map["T"]]
    # Integer indexing on T collapses time into a static frame -> drop movie metadata
    if isinstance(t_idx, (int, np.integer)):
        return None
    # Fancy non-slice T indexing (e.g. arbitrary list) -> keep copy only if monotone/regular; otherwise drop
    if isinstance(t_idx, slice):
        if t_idx.step is not None and int(t_idx.step) <= 0:
            return None
        t_slice: Optional[slice] = t_idx
    else:
        return None

    # Channels
    channels_sel: Optional[List[int]] = None
    c_collapsed = False
    if "C" in axis_map:
        c_dim_size = src_shape[axis_map["C"]]
        c_idx = idx_list[axis_map["C"]]
        if isinstance(c_idx, (int, np.integer)):
            ci = int(c_idx)
            if ci < 0:
                ci += c_dim_size
            channels_sel = [ci]
            c_collapsed = True
        elif isinstance(c_idx, slice):
            if c_idx != slice(None):
                channels_sel = list(range(*c_idx.indices(c_dim_size)))
        elif isinstance(c_idx, (list, tuple, np.ndarray, torch.Tensor)):
            arr_c = np.asarray(c_idx).ravel()
            if arr_c.dtype.kind in ("i", "u"):
                channels_sel = [int(v) + c_dim_size if int(v) < 0 else int(v) for v in arr_c.tolist()]
            else:
                return None
        else:
            return None

    # Z axis (5D only)
    z_reduced = False
    z_step = 1
    z_new_len: Optional[int] = None
    if "Z" in axis_map:
        z_dim_size = src_shape[axis_map["Z"]]
        z_idx = idx_list[axis_map["Z"]]
        if isinstance(z_idx, (int, np.integer)):
            z_reduced = True
            z_new_len = 1
        elif isinstance(z_idx, slice):
            if z_idx.step is not None and int(z_idx.step) <= 0:
                return None
            z_rng = range(*z_idx.indices(z_dim_size))
            z_new_len = len(z_rng)
            z_step = int(z_idx.step or 1)
        else:
            return None

    # Spatial Y, X axes
    yx_steps: Dict[str, int] = {}
    yx_lens: Dict[str, int] = {}
    for ax_name in ("Y", "X"):
        ax_i = axis_map[ax_name]
        dim_sz = src_shape[ax_i]
        s_idx = idx_list[ax_i]
        if isinstance(s_idx, (int, np.integer)):
            return None  # Spatial axis collapsed (1D/2D kymograph, not an image stack)
        if isinstance(s_idx, slice):
            if s_idx.step is not None and int(s_idx.step) <= 0:
                return None
            s_rng = range(*s_idx.indices(dim_sz))
            yx_lens[ax_name] = len(s_rng)
            yx_steps[ax_name] = int(s_idx.step or 1)
        else:
            return None

    # Build derived metadata using AcquisitionMetadata.transformed() for T/C/Z consistency
    out = meta.transformed(
        t_slice=t_slice if t_slice != slice(None) else None,
        channels=channels_sel,
        z_reduced=z_reduced,
    )
    out.sizes["T"] = int(ret_shape[0])
    if "Z" in axis_map and not z_reduced and z_new_len is not None:
        out.sizes["Z"] = int(z_new_len)
        if z_step > 1 and out.voxel_um.get("z") is not None:
            out.voxel_um["z"] = float(out.voxel_um["z"]) * float(z_step)
    if c_collapsed:
        out.sizes["C"] = 1
    out.sizes["Y"] = int(yx_lens["Y"])
    out.sizes["X"] = int(yx_lens["X"])
    if yx_steps["Y"] > 1 and out.voxel_um.get("y") is not None:
        out.voxel_um["y"] = float(out.voxel_um["y"]) * float(yx_steps["Y"])
    if yx_steps["X"] > 1 and out.voxel_um.get("x") is not None:
        out.voxel_um["x"] = float(out.voxel_um["x"]) * float(yx_steps["X"])
    return out


_NON_MOVIE_FUNCS = {
    torch.fft.fft,
    torch.fft.rfft,
    torch.fft.ifft,
    torch.fft.irfft,
    torch.fft.fft2,
    torch.fft.rfft2,
    torch.fft.ifft2,
    torch.fft.irfft2,
    torch.fft.fftn,
    torch.fft.rfftn,
    torch.stft,
    torch.istft,
    torch.unique,
    torch.argmax,
    torch.argmin,
    torch.topk,
    torch.sort,
    torch.nonzero,
    torch.Tensor.argmax,
    torch.Tensor.argmin,
    torch.Tensor.topk,
    torch.Tensor.sort,
    torch.Tensor.nonzero,
}


def _find_first_cellstream_tensor(obj: Any) -> Optional["CellStreamTensor"]:
    if isinstance(obj, CellStreamTensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _find_first_cellstream_tensor(item)
            if found is not None:
                return found
    elif isinstance(obj, dict):
        for item in obj.values():
            found = _find_first_cellstream_tensor(item)
            if found is not None:
                return found
    return None


def _reconstruct_cellstream_tensor(base_tensor: torch.Tensor, meta_dict: Optional[Dict[str, Any]]) -> "CellStreamTensor":
    return CellStreamTensor(base_tensor, metadata=meta_dict, copy_metadata=False)


class CellStreamTensor(torch.Tensor):
    """
    A `torch.Tensor` subclass that transparently carries `AcquisitionMetadata`.

    - `isinstance(x, torch.Tensor)` is `True` everywhere (PyTorch, NumPy, Matplotlib, napari).
    - Preserves metadata across `.to()`, `.cpu()`, `.cuda()`, `.float()`, `.clone()`,
      `.contiguous()`, elementwise arithmetic (`img - bg`), and slicing (`img[50:150]`,
      `img[::2]`, `img[:, [0, 2]]`, `img[:, :, ::2, ::2]`), updating physical `dt_s`,
      `fs_hz`, `voxel_um`, `channel_names`, and `channel_delays_s` automatically.
    - Drops cleanly back to a plain `torch.Tensor` on scalar reductions, spectra (`rfft`),
      and rank/layout-breaking reshapes so stale metadata never leaks.
    """

    _metadata: Optional[AcquisitionMetadata] = None

    @staticmethod
    def __new__(
        cls,
        data: Any,
        metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]] = None,
        *,
        copy_metadata: bool = True,
        **kwargs: Any,
    ) -> "CellStreamTensor":
        if isinstance(data, CellStreamTensor):
            if metadata is None:
                metadata = data._metadata
            base = data.as_tensor()
            if kwargs:
                base = torch.as_tensor(base, **kwargs)
        elif isinstance(data, torch.Tensor):
            base = torch.as_tensor(data, **kwargs) if kwargs else data
        else:
            base = torch.as_tensor(data, **kwargs)

        with torch._C.DisableTorchFunctionSubclass():
            inst = torch.Tensor._make_subclass(cls, base, require_grad=base.requires_grad)
        inst._metadata = coerce_acquisition_metadata(metadata, copy_obj=copy_metadata)
        return inst

    @property
    def metadata(self) -> Optional[AcquisitionMetadata]:
        return self._metadata

    @metadata.setter
    def metadata(self, value: Optional[Union[AcquisitionMetadata, Dict[str, Any]]]) -> None:
        self._metadata = coerce_acquisition_metadata(value, copy_obj=True)

    @property
    def dt_s(self) -> Optional[float]:
        return self._metadata.dt_s if self._metadata is not None else None

    @property
    def fs_hz(self) -> Optional[float]:
        return self._metadata.fs_hz if self._metadata is not None else None

    @property
    def voxel_um(self) -> Dict[str, Optional[float]]:
        if self._metadata is not None and isinstance(self._metadata.voxel_um, dict):
            return dict(self._metadata.voxel_um)
        return {"z": None, "y": None, "x": None}

    @property
    def channel_names(self) -> List[str]:
        return list(self._metadata.channel_names) if self._metadata is not None else []

    @property
    def channel_delays_s(self) -> List[float]:
        return list(self._metadata.channel_delays_s) if self._metadata is not None else []

    def as_tensor(self) -> torch.Tensor:
        """Return a zero-copy plain `torch.Tensor` view without subclass dispatch overhead."""
        with torch._C.DisableTorchFunctionSubclass():
            return self.as_subclass(torch.Tensor)

    def with_metadata(
        self,
        metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]] = None,
        **updates: Any,
    ) -> "CellStreamTensor":
        """Return a view of this tensor carrying updated `AcquisitionMetadata`."""
        base = self.as_tensor()
        base_meta = coerce_acquisition_metadata(metadata if metadata is not None else self._metadata, copy_obj=True)
        if base_meta is None:
            base_meta = _build_default_metadata_from_shape(base.shape)
        if updates:
            d = base_meta.to_dict()
            d.update(updates)
            base_meta = coerce_acquisition_metadata(d, copy_obj=False)
        return CellStreamTensor(base, metadata=base_meta, copy_metadata=False)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "CellStreamTensor":
        cloned = self.as_tensor().clone()
        return CellStreamTensor(cloned, metadata=self._metadata, copy_metadata=True)

    def __reduce_ex__(
        self, protocol: int
    ) -> Tuple[Any, Tuple[torch.Tensor, Optional[Dict[str, Any]]]]:
        meta_dict = self._metadata.to_dict() if self._metadata is not None else None
        return (_reconstruct_cellstream_tensor, (self.as_tensor(), meta_dict))

    def __repr__(self) -> str:
        base = self.as_tensor()
        parts = [f"shape={tuple(base.shape)}", f"dtype={str(base.dtype).replace('torch.', '')}"]
        if base.device.type != "cpu":
            parts.append(f"device='{base.device}'")
        m = self._metadata
        if m is not None:
            if m.dt_s is not None:
                parts.append(f"dt_s={m.dt_s:.3g}")
            vx = m.voxel_um or {}
            if vx.get("x") is not None:
                if vx.get("z") is not None and base.dim() == 5:
                    parts.append(f"voxel_um=({vx['z']:.2g}, {vx.get('y', vx['x']):.2g}, {vx['x']:.2g})")
                else:
                    parts.append(f"pixel_um={vx['x']:.3g}")
            if m.channel_names:
                parts.append(f"channels={m.channel_names}")
            if m.channel_delays_s and any(abs(float(d)) > 1e-6 for d in m.channel_delays_s):
                parts.append(f"channel_delays_s={[round(float(d), 3) for d in m.channel_delays_s]}")
        return f"CellStreamTensor({', '.join(parts)})"

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: Any,
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}
        src = _find_first_cellstream_tensor(args)
        if src is None:
            src = _find_first_cellstream_tensor(kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            src_meta = src._metadata if src is not None else None
            src_shape = tuple(src.shape) if src is not None else None
            src_ndim = int(src.dim()) if src is not None else 0

        ret = super().__torch_function__(func, types, args, kwargs)

        if not isinstance(ret, cls):
            return ret

        with torch._C.DisableTorchFunctionSubclass():
            ret_ndim = int(ret.ndim)
            ret_shape = tuple(ret.shape)
            ret_complex = bool(ret.is_complex())
            ret_bool = bool(ret.dtype == torch.bool)

            # Never attach movie metadata to scalars, 1D/2D slices, complex spectra, bool masks, or non-movie ops
            if (
                src_meta is None
                or func in _NON_MOVIE_FUNCS
                or ret_ndim < 3
                or ret_complex
                or ret_bool
            ):
                return ret.as_subclass(torch.Tensor)

            # Indexing / slicing: update temporal, channel, Z, and spatial metadata cleanly
            if func is torch.Tensor.__getitem__ and len(args) >= 2 and args[0] is src:
                new_meta = _slice_metadata_for_getitem(src_meta, src_shape, args[1], ret_shape)
                if new_meta is None:
                    return ret.as_subclass(torch.Tensor)
                ret._metadata = new_meta
                return ret

            # Same-shape movie operations (.to, .float, .clone, .contiguous, elementwise arithmetic, clamp, etc.)
            if ret_shape == src_shape:
                ret._metadata = src_meta
                return ret

            # Adding singleton channel axis: (T, Y, X) -> (T, 1, Y, X)
            if src_ndim == 3 and ret_ndim == 4 and ret_shape == (src_shape[0], 1, src_shape[1], src_shape[2]):
                m_copy = copy.deepcopy(src_meta)
                m_copy.sizes["C"] = 1
                ret._metadata = m_copy
                return ret

            # Anything else (reshape, permute, spatial/temporal reductions) -> plain torch.Tensor
            return ret.as_subclass(torch.Tensor)


def extract_metadata(
    obj: Any,
    metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]] = None,
    *,
    copy_obj: bool = False,
) -> Optional[AcquisitionMetadata]:
    """
    Extract `AcquisitionMetadata` from an explicit `metadata` override, a `CellStreamTensor`,
    a `MovieStream` / `LazyMovieStream`, or a feature dictionary containing `_attrs["acquisition"]`.
    """
    if metadata is not None:
        return coerce_acquisition_metadata(metadata, copy_obj=copy_obj)
    if obj is None:
        return None
    if isinstance(obj, CellStreamTensor):
        return copy.deepcopy(obj._metadata) if (copy_obj and obj._metadata is not None) else obj._metadata
    # MovieStream / LazyMovieStream or custom wrapper with .metadata
    obj_meta = getattr(obj, "metadata", None)
    if isinstance(obj_meta, (AcquisitionMetadata, dict)):
        return coerce_acquisition_metadata(obj_meta, copy_obj=copy_obj)
    # Feature dictionaries produced by generate_fft_features / CWT / STFT / vocoder
    if isinstance(obj, dict):
        attrs = obj.get("_attrs")
        if isinstance(attrs, dict):
            acq = attrs.get("acquisition")
            if isinstance(acq, (AcquisitionMetadata, dict)):
                return coerce_acquisition_metadata(acq, copy_obj=copy_obj)
    return None


def attach_metadata(
    tensor: torch.Tensor,
    metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]],
    *,
    copy_metadata: bool = False,
) -> torch.Tensor:
    """
    Wrap `tensor` in a `CellStreamTensor` if `metadata` is non-None; otherwise return `tensor` unchanged.
    """
    meta = coerce_acquisition_metadata(metadata, copy_obj=copy_metadata)
    if meta is None:
        return tensor.as_tensor() if isinstance(tensor, CellStreamTensor) else tensor
    return CellStreamTensor(tensor, metadata=meta, copy_metadata=False)


def resolve_image_and_metadata(
    image: Any,
    *,
    metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]] = None,
    acquisition_metadata: Optional[Union[AcquisitionMetadata, Dict[str, Any]]] = None,
    downsample_by: Optional[float] = None,
    t_stride: int = 1,
    t_slice: Optional[slice] = None,
    channels: Optional[Sequence[int]] = None,
    z_policy: str = "max",
    keep_dtype: bool = False,
    float_for_dsp: bool = False,
) -> Tuple[Union[torch.Tensor, np.ndarray], Optional[AcquisitionMetadata], bool]:
    """
    Unified input + metadata resolver for low-level `cellstream` DSP primitives.

    Accepts:
    - `CellStreamTensor` (reads `.metadata` automatically)
    - `MovieStream` (`open_stream(...)`, materializing via `to_tensor` with requested `downsample_by`/`z_policy`)
    - `LazyMovieStream` (materializing via `extract_roi` and preserving `.metadata`)
    - Plain `torch.Tensor` or `np.ndarray` (optional explicit `metadata` / `acquisition_metadata`)

    Returns `(data, resolved_metadata, already_downsampled)` where `data` is a plain
    `torch.Tensor` (or compact `np.ndarray` if `keep_dtype=True` on a lazy stream) so inner
    compute loops incur zero subclass dispatch overhead.
    """
    explicit_meta = metadata if metadata is not None else acquisition_metadata
    already_downsampled = False

    ds_eff = downsample_by
    if ds_eff is not None and 0.999 <= float(ds_eff) <= 1.001:
        ds_eff = None

    # 1. LazyMovieStream (duck-array with .is_lazy and .extract_roi)
    if getattr(image, "is_lazy", False) and hasattr(image, "extract_roi"):
        base_meta = extract_metadata(image, explicit_meta, copy_obj=True)
        raw = image.extract_roi(
            t_stride=max(1, int(t_stride)),
            downsample_by=ds_eff,
            keep_dtype=keep_dtype,
        )
        already_downsampled = ds_eff is not None
        if base_meta is not None:
            z_red = str(getattr(image, "z_policy", z_policy)).lower() != "keep"
            base_meta = base_meta.transformed(
                downsample_by=ds_eff,
                t_stride=max(1, int(t_stride)),
                z_reduced=z_red,
                z_policy=str(getattr(image, "z_policy", z_policy)),
            )
            if isinstance(raw, (torch.Tensor, np.ndarray)):
                base_meta.sizes["T"] = int(raw.shape[0])
                base_meta.sizes["Y"] = int(raw.shape[-2])
                base_meta.sizes["X"] = int(raw.shape[-1])
        if isinstance(raw, CellStreamTensor):
            raw = raw.as_tensor()
        return raw, base_meta, already_downsampled

    # 2. MovieStream (open_stream(...) with .to_tensor and .metadata)
    if hasattr(image, "to_tensor") and hasattr(image, "metadata") and not isinstance(image, (torch.Tensor, np.ndarray)):
        raw_t, meta_d = image.to_tensor(
            downsample_by=ds_eff,
            channels=channels,
            t_slice=t_slice,
            t_stride=max(1, int(t_stride)),
            z_policy=z_policy,
            return_metadata=True,
        )
        already_downsampled = ds_eff is not None
        resolved_meta = coerce_acquisition_metadata(explicit_meta if explicit_meta is not None else meta_d, copy_obj=True)
        if isinstance(raw_t, CellStreamTensor):
            raw_t = raw_t.as_tensor()
        return raw_t, resolved_meta, already_downsampled

    # 3. CellStreamTensor, plain torch.Tensor, or numpy/array-like
    resolved_meta = extract_metadata(image, explicit_meta, copy_obj=True)
    if isinstance(image, CellStreamTensor):
        raw_out: Any = image.as_tensor()
    else:
        raw_out = image

    if float_for_dsp and isinstance(raw_out, torch.Tensor):
        if not raw_out.is_complex() and raw_out.dtype not in (torch.float32, torch.float64):
            raw_out = raw_out.float()

    return raw_out, resolved_meta, already_downsampled


def sampling_from_metadata(
    meta: Optional[AcquisitionMetadata],
    n_frames: int,
    *,
    dt_s: Optional[float] = None,
    sampling: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build or pass through a `{'fs': fs_hz, 'N': n_frames}` dict from explicit `sampling`, `dt_s`, or `meta`."""
    if sampling is not None:
        out = dict(sampling)
        if "N" not in out:
            out["N"] = int(n_frames)
        return out
    if dt_s is not None and float(dt_s) > 0:
        return {"fs": 1.0 / float(dt_s), "N": int(n_frames)}
    if meta is not None:
        if meta.fs_hz is not None and float(meta.fs_hz) > 0:
            return {"fs": float(meta.fs_hz), "N": int(n_frames)}
        if meta.dt_s is not None and float(meta.dt_s) > 0:
            return {"fs": 1.0 / float(meta.dt_s), "N": int(n_frames)}
    return None
