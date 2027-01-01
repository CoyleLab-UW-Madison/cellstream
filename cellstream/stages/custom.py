"""
cellstream.stages.custom

User-defined Python callable stage hook (`type = "custom"`).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

from ..io import save_dataframe_safely, should_persist_sidecars, write_dataframe_to_zarr_group
from .registry import (
    _clean_stem,
    _is_zarr_store_dir,
    _open_group_rw,
    iter_zarr_stores,
    register_stage,
)

def _load_python_callable(callable_spec: str) -> Callable[..., Any]:
    spec = str(callable_spec).strip()
    if not spec:
        raise ValueError("Custom stage requires non-empty `callable` (e.g. 'my_script.py:my_func' or 'pkg.mod:fn').")

    # Handle `script.py:func` or `C:\path\script.py:func` cleanly via `.py:` split or rsplit
    py_match = re.match(r"^(.+?\.py)(?::([A-Za-z_][A-Za-z0-9_]*))?$", spec)
    if py_match:
        py_path = Path(py_match.group(1))
        fn_name = py_match.group(2) or "run"
        if not py_path.exists():
            raise FileNotFoundError(f"Custom stage Python file not found: {py_path}")
        mod_spec = importlib.util.spec_from_file_location(f"_cellstream_custom_{py_path.stem}", str(py_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module spec from {py_path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    elif ":" in spec:
        mod_path, fn_name = spec.rsplit(":", 1)
        mod = importlib.import_module(mod_path)
    else:
        raise ValueError(
            f"Invalid callable specification '{spec}'. Use 'path/to/script.py:func' or 'package.module:func'."
        )

    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Callable '{fn_name}' not found in '{spec}'.")
    return fn


@register_stage(
    "custom",
    category="Custom Hook",
    modes=("folder", "zarr"),
    reads=["user-defined Python callable"],
    writes=["user-defined Zarr arrays / Parquet table"],
    key_params=["callable", "table_name", "dataframe_output_path"],
    description="Execute a user-defined Python function (`path/to/script.py:func` or `module:func`) inside a pipeline.",
    optional_masks=True,
    dataset_zarr=True,
)
def run_custom_stage(
    callable: str,
    zarr_path: Optional[Union[str, Path]] = None,
    images_directory: Optional[Union[str, Path]] = None,
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    table_name: Optional[str] = None,
    dataframe_output_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> Any:
    """Execute a user-defined Python function cleanly as a composable pipeline stage."""
    fn = _load_python_callable(callable)
    stores: Optional[List[Path]] = iter_zarr_stores(zarr_path) if zarr_path else None

    ctx: Dict[str, Any] = {
        "zarr_path": str(zarr_path) if zarr_path is not None else None,
        "stores": stores,
        "images_directory": str(images_directory) if images_directory is not None else None,
        "masks_directory": str(masks_directory) if masks_directory is not None else None,
        "output": str(output) if output is not None else None,
    }
    ctx.update(kwargs)

    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        call_kw = {k: v for k, v in ctx.items() if v is not None or k in sig.parameters}
    else:
        call_kw = {k: v for k, v in ctx.items() if k in sig.parameters}

    result = fn(**call_kw)

    if isinstance(result, pd.DataFrame):
        if zarr_path and not should_persist_sidecars(zarr_path):
            root_c = _open_group_rw(zarr_path)
            tkey = str(table_name or "custom_table")
            for ext_s in (".parquet", ".csv", ".tsv"):
                if tkey.endswith(ext_s):
                    tkey = tkey[: -len(ext_s)]
            write_dataframe_to_zarr_group(root_c, tkey, result)
        else:
            if dataframe_output_path:
                out_tbl = Path(dataframe_output_path)
            else:
                out_dir = Path(output) if output else (Path(zarr_path).parent if zarr_path else Path.cwd())
                out_dir.mkdir(parents=True, exist_ok=True)
                tname = table_name or (f"{_clean_stem(Path(zarr_path))}_custom" if zarr_path and _is_zarr_store_dir(Path(zarr_path)) else "custom_table")
                fname = tname if tname.endswith((".parquet", ".csv", ".tsv")) else f"{tname}.parquet"
                out_tbl = out_dir / fname
            save_dataframe_safely(result, out_tbl)

    if isinstance(result, (str, Path)):
        return str(result)
    return result

