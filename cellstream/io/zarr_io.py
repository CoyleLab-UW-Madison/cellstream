"""
cellstream.io.zarr_io

Zarr v2/v3 readers & writers (`TorchZarrStore`, `create_zarr_array`, `write_unified_zarr`),
thread-safe in-memory Zarr sessions (`InMemoryZarrGroup`, `memory_zarr_session`),
self-contained DataFrame I/O, and ImageJ/BigTIFF hyperstack export.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import tifffile
import torch
import zarr

from ..metadata import AcquisitionMetadata, sanitize_metadata

logger = logging.getLogger(__name__)

try:
    from rich.tree import Tree
    from rich.console import Console

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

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
                    from ..tensor import attach_metadata

                    ten = attach_metadata(ten, acq, copy_metadata=True)
            return ten
        else:
            if isinstance(key, str):
                return _safe_torch_from_numpy(np.asarray(self._z[:]))

            return _safe_torch_from_numpy(np.asarray(self._z[key]))


def load_zarr(path: Any) -> TorchZarrStore:
    """Open a Zarr store or group as a `TorchZarrStore`."""
    return TorchZarrStore(path)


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
        from ..spatial.crop import crop_zarr_from_masks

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

