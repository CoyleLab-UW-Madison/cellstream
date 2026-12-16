"""
cellstream.runner

TOML job configuration loader, parser, and sequential pipeline execution engine.
"""

from __future__ import annotations

import glob
import importlib
import inspect
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # Handled with explicit error if called

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# Registry of supported job types and their underlying module functions
JOB_DISPATCH = {
    "manifest": {
        "folder": ("cellstream.metadata", "build_folder_manifest"),
        "zarr": None,
    },
    "ingest": {
        "folder": ("cellstream.stages", "run_ingest_stage"),
        "zarr": None,
    },
    "preprocess": {
        "folder": ("cellstream.preprocess", "process_folder_preprocess"),
        "zarr": ("cellstream.preprocess", "process_zarr_store"),
    },
    "lag_align": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_lag_align_stage"),
    },
    "register": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_register_stage"),
    },
    "register_3d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_register_stage"),
    },
    "compartments": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_compartments_stage"),
    },
    "segment_domains": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_segment_domains_stage"),
    },
    "fft": {
        "folder": ("cellstream.fft", "process_folder_cellstreams"),
        "zarr": ("cellstream.fft", "process_zarr_store"),
    },
    "cwt": {
        "folder": ("cellstream.cwt", "process_folder_cwt_cellstreams"),
        "zarr": ("cellstream.cwt", "process_zarr_store"),
    },
    "stft": {
        "folder": ("cellstream.stft", "process_folder_stft_cellstreams"),
        "zarr": ("cellstream.stages", "run_stft_stage"),
    },
    "dual_phase_unmix": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_dual_phase_unmix_stage"),
    },
    "phase": {
        "folder": None,
        "zarr": ("cellstream.phase", "process_zarr_store"),
    },
    "pixels": {
        "folder": ("cellstream.pixels", "batch_profile_pixels"),
        "zarr": None,
    },
    "coupling": {
        "folder": ("cellstream.workflows", "run_carrier_coupling_workflow"),
        "zarr": None,
    },
    "opto_triage": {
        "folder": ("cellstream.workflows", "run_opto_triage_workflow"),
        "zarr": None,
    },
    "vocoder": {
        "folder": ("cellstream.workflows", "run_vocoder_atlas_workflow"),
        "zarr": ("cellstream.stages", "run_vocoder_stage"),
    },
    "windowed_vocoder": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_windowed_vocoder_stage"),
    },
    "coupled_cwt": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_coupled_cwt_stage"),
    },
    "track_4d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_track_4d_stage"),
    },
    "manifold": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_manifold_stage"),
    },
    "coherence": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_coherence_stage"),
    },
    "crop_cells": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_crop_cells_stage"),
    },
    "viz3d": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_viz3d_stage"),
    },
    "export_hyperstack": {
        "folder": None,
        "zarr": ("cellstream.stages", "run_export_hyperstack_stage"),
    },
    "navigator": {
        "folder": ("cellstream.workflows", "run_wave_navigator_workflow"),
        "zarr": None,
    },
    "volumetric_3d": {
        "folder": ("cellstream.workflows", "run_volumetric_3d_workflow"),
        "zarr": ("cellstream.workflows", "run_volumetric_3d_workflow"),
    },
    "custom": {
        "folder": ("cellstream.stages", "run_custom_stage"),
        "zarr": ("cellstream.stages", "run_custom_stage"),
    },
}

OPTIONAL_MASKS_JOBS = {
    "manifest",
    "ingest",
    "fft",
    "cwt",
    "stft",
    "pixels",
    "coupling",
    "opto_triage",
    "vocoder",
    "navigator",
    "volumetric_3d",
    "custom",
}

DATASET_ZARR_JOBS = {"volumetric_3d", "manifold", "custom"}


def load_job_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Load and validate a TOML job configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the .toml file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Job configuration file not found: {config_path}")

    if tomllib is None:
        raise ImportError(
            "TOML parser not available. Please install 'tomli' (for Python < 3.11) "
            "or run on Python >= 3.11."
        )

    with open(config_path, "rb") as f:
        try:
            config = tomllib.load(f)
        except Exception as e:
            raise ValueError(f"Error parsing TOML file '{config_path}': {e}")

    if "preset" in config or (isinstance(config.get("defaults"), dict) and "preset" in config["defaults"]):
        from .workflows.templates import expand_preset_config

        config = expand_preset_config(config)

    if "jobs" not in config or not isinstance(config["jobs"], list) or len(config["jobs"]) == 0:
        raise ValueError(f"Configuration file '{config_path}' must contain a non-empty [[jobs]] array.")

    base_dir = config_path.resolve().parent
    path_keys = {
        "images",
        "masks",
        "whole_cell_masks",
        "whole_cell_masks_directory",
        "output",
        "input",
        "crop_output_path",
        "dataframe_output_path",
        "output_path",
    }

    def resolve_paths(d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if k in path_keys and isinstance(v, str):
                p = Path(v)
                if not p.is_absolute():
                    d[k] = str((base_dir / p).resolve())
            elif k == "callable" and isinstance(v, str):
                py_m = re.match(r"^(.+?\.py)(:[A-Za-z_][A-Za-z0-9_]*)?$", v.strip())
                if py_m:
                    py_p = Path(py_m.group(1))
                    if not py_p.is_absolute():
                        suffix = py_m.group(2) or ""
                        d[k] = f"{(base_dir / py_p).resolve()}{suffix}"

    if "defaults" in config and isinstance(config["defaults"], dict):
        resolve_paths(config["defaults"])

    for idx, job in enumerate(config["jobs"]):
        if not isinstance(job, dict):
            raise ValueError(f"Job entry #{idx + 1} is invalid.")
        if "type" not in job:
            raise ValueError(f"Job entry #{idx + 1} is missing the required 'type' field.")
        job_type = str(job["type"]).lower()
        if job_type not in JOB_DISPATCH:
            valid_types = ", ".join(sorted(JOB_DISPATCH.keys()))
            raise ValueError(f"Unknown job type '{job['type']}' in job #{idx + 1}. Valid types: {valid_types}")

        resolve_paths(job)

    return config


def resolve_job_params(
    job_dict: Dict[str, Any],
    defaults: Dict[str, Any],
    previous_output: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Merge global defaults with job-specific parameters and resolve execution mode.

    Parameters
    ----------
    job_dict : dict
        Job parameters from TOML.
    defaults : dict
        Global defaults dictionary from TOML.
    previous_output : str, optional
        Output path from previous job in chain (if available).

    Returns
    -------
    tuple (job_type, mode, resolved_params)
        job_type: str
        mode: str ('folder' or 'zarr')
        resolved_params: dict containing merged parameters
    """
    # Start with global defaults, then override with job-specific settings
    merged = dict(defaults)
    merged.update(job_dict)

    job_type = str(merged.pop("type")).lower()

    # Propagate global carrier_channel to job-specific parameters
    if "carrier_channel" in merged:
        if job_type == "fft" and "carrier_index" not in merged:
            merged["carrier_index"] = merged["carrier_channel"]
        if job_type == "pixels" and "filter_channel" not in merged:
            merged["filter_channel"] = merged["carrier_channel"]
        if job_type == "vocoder" and "d_channel" not in merged:
            merged["d_channel"] = merged["carrier_channel"]

    # Parse channel_outputs to ensure dictionary with integer keys
    if "channel_outputs" in merged:
        co = merged["channel_outputs"]
        if isinstance(co, list):
            carrier = merged.get("carrier_channel", 0)
            merged["channel_outputs"] = {int(carrier): co}
        elif isinstance(co, dict):
            merged["channel_outputs"] = {
                int(k) if str(k).isdigit() else k: v
                for k, v in co.items()
            }

    # Check explicit job_dict keys first
    job_has_images = "images" in job_dict and job_dict["images"]
    job_has_masks = "masks" in job_dict and job_dict["masks"]
    job_has_input = "input" in job_dict and job_dict["input"]

    if job_has_input:
        mode = "zarr"
    elif job_has_images and job_has_masks:
        mode = "folder"
    elif job_has_images and job_type in OPTIONAL_MASKS_JOBS:
        mode = "folder"
    elif previous_output is not None and JOB_DISPATCH[job_type]["zarr"] is not None:
        # Chained step: use previous output Zarr store if supported
        mode = "zarr"
        merged["input"] = previous_output
    elif job_type in OPTIONAL_MASKS_JOBS and ("images" in merged and merged["images"]):
        mode = "folder"
    elif "images" in merged and "masks" in merged and merged["images"] and merged["masks"]:
        mode = "folder"
    elif "input" in merged and merged["input"]:
        mode = "zarr"
    elif job_type == "custom":
        mode = "folder"
    else:
        if JOB_DISPATCH[job_type]["folder"] is None:
            raise ValueError(
                f"Job type '{job_type}' operates on Zarr stores. It requires 'input' or must be chained "
                "after a job that produces Zarr stores (e.g., 'ingest', 'preprocess', or crop_zarrs=true)."
            )
        raise ValueError(
            f"Job type '{job_type}' requires both 'images' and 'masks' parameters (folder mode), "
            "or an 'input' Zarr path (zarr mode), or must be chained after a Zarr-producing job."
        )

    # Check if job type supports the resolved mode
    dispatch_info = JOB_DISPATCH[job_type][mode]
    if dispatch_info is None:
        if mode == "folder" and JOB_DISPATCH[job_type]["folder"] is None:
            raise ValueError(
                f"Job type '{job_type}' operates on Zarr stores and does not support raw folder mode. "
                "Use Zarr store input or chain after 'ingest' / 'preprocess'."
            )
        raise ValueError(f"Job type '{job_type}' does not support '{mode}' mode.")

    return job_type, mode, merged


def run_job(
    job_type: str,
    mode: str,
    params: Dict[str, Any],
    dry_run: bool = False,
) -> Optional[str]:
    """
    Execute or dry-run a single job step.

    Parameters
    ----------
    job_type : str
        The type of job ('ingest', 'cwt', 'fft', 'vocoder', etc.).
    mode : str
        Execution mode ('folder' or 'zarr').
    params : dict
        Resolved parameter dictionary.
    dry_run : bool, default False
        If True, validate parameters and print plan without calling compute function.

    Returns
    -------
    str or None
        The output path produced by this job (for pipeline chaining), or None.
    """
    module_path, fn_name = JOB_DISPATCH[job_type][mode]

    # Prepare function arguments copy
    fn_kwargs = dict(params)

    # Determine chaining output path
    output_dir = fn_kwargs.get("output", None)
    crop_zarrs = fn_kwargs.get("crop_zarrs", False)

    chain_output_path: Optional[str] = None
    if mode == "zarr":
        chain_output_path = str(fn_kwargs.get("input", ""))
    elif mode == "folder" and (crop_zarrs or job_type in ("preprocess", "ingest")):
        if "crop_output_path" in fn_kwargs and fn_kwargs["crop_output_path"]:
            chain_output_path = str(fn_kwargs["crop_output_path"])
        elif output_dir:
            chain_output_path = str(output_dir)
        elif "images" in fn_kwargs and fn_kwargs["images"]:
            if job_type == "ingest":
                img_p = Path(fn_kwargs["images"])
                base_p = img_p if img_p.is_dir() else img_p.parent
                chain_output_path = str(base_p / "ingest_zarr")
            else:
                chain_output_path = str(Path(fn_kwargs["images"]).parent)

    if dry_run:
        console.print(f"[bold cyan]DRY-RUN:[/] Job type='[bold yellow]{job_type}[/]' mode='[bold yellow]{mode}[/]'")
        console.print(f"  Target function: [dim]{module_path}.{fn_name}[/]")
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("Parameter")
        table.add_column("Value")
        for k, v in fn_kwargs.items():
            table.add_row(str(k), str(v))
        console.print(table)
        if chain_output_path:
            console.print(f"  [dim]Expected chain output -> {chain_output_path}[/]")
        console.print("")
        return chain_output_path

    # Lazy-import target module and function
    mod = importlib.import_module(module_path)
    fn = getattr(mod, fn_name)

    def _filter_kwargs(target_fn, kwargs_dict: Dict[str, Any]) -> Dict[str, Any]:
        sig = inspect.signature(target_fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return kwargs_dict
        return {k: v for k, v in kwargs_dict.items() if k in sig.parameters}

    # Always pop routing/configuration keys that shouldn't be passed to inner compute functions
    images_dir = fn_kwargs.pop("images", None)
    masks_dir = fn_kwargs.pop("masks", None)
    wc_masks_dir = fn_kwargs.pop("whole_cell_masks", None) or fn_kwargs.pop("whole_cell_masks_directory", None)
    out_dir = fn_kwargs.pop("output", None)
    fn_kwargs.pop("input", None)
    fn_kwargs.pop("name", None)
    fn_kwargs.pop("keep_raw_timeseries", None)
    if job_type == "fft" and "use_gpu" in fn_kwargs:
        use_gpu_flag = bool(fn_kwargs.pop("use_gpu"))
        if "device" not in fn_kwargs:
            from .utils import get_compute_device

            fn_kwargs["device"] = str(get_compute_device(use_gpu=use_gpu_flag))

    if mode == "folder":
        if images_dir and not Path(images_dir).exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        if masks_dir and not Path(masks_dir).exists():
            raise FileNotFoundError(f"Masks directory not found: {masks_dir}")
        if wc_masks_dir and not Path(wc_masks_dir).exists():
            raise FileNotFoundError(f"Whole-cell masks directory not found: {wc_masks_dir}")

        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)

        if job_type == "manifest":
            if out_dir and "output_path" not in fn_kwargs and "dataframe_output_path" not in fn_kwargs:
                fn_kwargs["output_path"] = str(Path(out_dir) / "manifest.parquet")
            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)
        elif job_type in ("coupling", "opto_triage", "vocoder", "navigator", "volumetric_3d", "ingest", "custom"):
            if job_type in ("navigator", "ingest") and wc_masks_dir:
                fn_kwargs["whole_cell_masks_directory"] = wc_masks_dir
            if out_dir:
                fn_kwargs["output"] = out_dir
            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            res = fn(**call_kw)
            if job_type == "ingest" and isinstance(res, dict) and res.get("output_dir"):
                chain_output_path = str(res["output_dir"])
            elif job_type == "custom" and isinstance(res, (str, Path)):
                chain_output_path = str(res)
        elif job_type == "pixels":
            img_p = Path(images_dir)
            if img_p.is_file():
                file_paths = [str(img_p)]
            else:
                search_pattern_tif = os.path.join(images_dir, "*.tif")
                search_pattern_nd2 = os.path.join(images_dir, "*.nd2")
                file_paths = sorted(glob.glob(search_pattern_tif) + glob.glob(search_pattern_nd2))
            if not file_paths:
                raise FileNotFoundError(f"No .tif or .nd2 files found in images directory: {images_dir}")
            fn_kwargs["file_paths"] = file_paths
            df_out = fn_kwargs.pop("dataframe_output_path", None)
            if out_dir and not df_out:
                df_out = str(Path(out_dir) / "pixel_profiles.parquet")
            result = fn(**_filter_kwargs(fn, fn_kwargs))
            if df_out is not None and hasattr(result, "to_csv"):
                from .io import save_dataframe_safely

                save_dataframe_safely(result, df_out, fallback_csv=True)
        else:
            if out_dir:
                if "dataframe_output_path" not in fn_kwargs:
                    fn_kwargs["dataframe_output_path"] = str(Path(out_dir) / f"{job_type}_summary.parquet")
                if crop_zarrs and "crop_output_path" not in fn_kwargs:
                    fn_kwargs["crop_output_dir"] = out_dir
                fn_kwargs["output"] = out_dir

            call_kw = _filter_kwargs(fn, {"images_directory": images_dir, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)

    elif mode == "zarr":
        input_zarr = params.get("input", None)
        if not input_zarr or not Path(input_zarr).exists():
            raise FileNotFoundError(f"Zarr store input not found: {input_zarr}")

        sig = inspect.signature(fn)
        if "output" in sig.parameters and out_dir is not None:
            fn_kwargs["output"] = out_dir

        if job_type == "volumetric_3d":
            call_kw = _filter_kwargs(fn, {"images_directory": input_zarr, "masks_directory": masks_dir, **fn_kwargs})
            fn(**call_kw)
            return chain_output_path

        if job_type in DATASET_ZARR_JOBS:
            call_kw = _filter_kwargs(fn, {"zarr_path": input_zarr, **fn_kwargs})
            res = fn(**call_kw)
            if job_type == "custom" and isinstance(res, (str, Path)):
                return str(res)
            return chain_output_path

        input_path = Path(input_zarr)
        is_store = (
            str(input_path).endswith(".zarr")
            or any((input_path / marker).exists() for marker in (".zgroup", ".zarray", "zarr.json"))
        )
        if input_path.is_dir() and not is_store:
            zarr_stores = sorted(input_path.glob("*.zarr"))
            if not zarr_stores:
                raise FileNotFoundError(f"No .zarr stores found in directory: {input_zarr}")

            console.print(f"\n[bold cyan]Found {len(zarr_stores)} Zarr stores to process.[/]")
            for idx, zs in enumerate(zarr_stores, 1):
                console.print(f"[bold blue]──▶ Processing {idx}/{len(zarr_stores)}: {zs.name}[/]")
                call_kw = _filter_kwargs(fn, {"zarr_path": str(zs), **fn_kwargs})
                fn(**call_kw)
        else:
            call_kw = _filter_kwargs(fn, {"zarr_path": input_zarr, **fn_kwargs})
            fn(**call_kw)

    return chain_output_path


def run_pipeline(config_path: str | Path, dry_run: bool = False) -> None:
    """
    Parse and execute a multi-step job pipeline from a TOML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the TOML job configuration file.
    dry_run : bool, default False
        If True, prints execution plan without executing jobs.
    """
    config = load_job_config(config_path)
    defaults = dict(config.get("defaults", {}))
    keep_raw_timeseries = bool(defaults.pop("keep_raw_timeseries", True))
    jobs = config.get("jobs", [])

    header = f"cellstream Pipeline {'[DRY-RUN]' if dry_run else ''}"
    console.print(Panel(f"[bold green]{header}[/]\nConfig: [dim]{config_path}[/]", expand=False))

    previous_output: Optional[str] = None
    total_jobs = len(jobs)
    executed_log: List[Dict[str, Any]] = []
    touched_zarr_roots: List[str] = []

    for idx, job_entry in enumerate(jobs, start=1):
        console.print(f"[bold blue]Step [{idx}/{total_jobs}]:[/] Processing job type='[yellow]{job_entry.get('type')}[/]'...")

        job_type, mode, resolved_params = resolve_job_params(job_entry, defaults, previous_output)
        step_output = run_job(job_type, mode, resolved_params, dry_run=dry_run)
        if step_output is not None:
            previous_output = step_output
            if step_output not in touched_zarr_roots:
                touched_zarr_roots.append(step_output)
        executed_log.append(
            {
                "type": str(job_type),
                "name": str(job_entry.get("name") or job_type),
                "mode": str(mode),
                "params": {k: v for k, v in job_entry.items() if k not in ("type", "name")},
            }
        )

        if not dry_run:
            console.print(f"[bold green][OK] Step [{idx}/{total_jobs}] completed successfully.[/]\n")

    if not dry_run and touched_zarr_roots:
        from .io import _sanitize_metadata
        from .stages import _open_group_rw, iter_zarr_stores

        seen_stores = set()
        for zr in touched_zarr_roots:
            zr_p = Path(zr)
            if not zr_p.exists():
                continue
            try:
                stores = iter_zarr_stores(zr_p)
            except Exception:
                continue
            for sp in stores:
                sp_s = str(sp.resolve())
                if sp_s in seen_stores:
                    continue
                seen_stores.add(sp_s)
                try:
                    root = _open_group_rw(sp)
                    root.attrs["cellstream_pipeline_log"] = _sanitize_metadata(executed_log)
                    if not keep_raw_timeseries:
                        pruned = []
                        for ts_key in ("raw_timeseries", "processed"):
                            if ts_key in root:
                                del root[ts_key]
                                pruned.append(ts_key)
                        if pruned:
                            root.attrs["raw_timeseries_pruned"] = True
                            console.print(
                                f"[dim]Pruned {', '.join(pruned)} from {sp.name} (keep_raw_timeseries=false).[/]"
                            )
                except Exception as exc:
                    console.print(f"[yellow]Warning: could not finalize Zarr metadata for {sp}: {exc}[/]")

    if dry_run and not keep_raw_timeseries:
        console.print("[dim]Note: keep_raw_timeseries=false — raw_timeseries/processed will be pruned from Zarr stores after final step.[/]")

    console.print(f"[bold green][OK] All {total_jobs} job(s) finished.[/]")
