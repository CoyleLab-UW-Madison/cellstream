"""
cellstream.mcp_server

Zero-dependency stdio Model Context Protocol (MCP) JSON-RPC 2.0 server exposing
cellstream inspection, preset generation, TOML validation, and pipeline execution tools.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__ as CELLSTREAM_VERSION
from .io import plan_memory_strategy
from .metadata import build_folder_manifest, inspect_file_metadata
from .runner import (
    _maybe_prepend_implicit_ingest,
    load_job_config,
    resolve_job_params,
    resolve_output_mode,
    run_pipeline,
)
from .stages import list_pipeline_stages
from .viz3d import render_optical_slice_fm, render_volumetric_raycast, save_volumetric_showcase_card
from .workflows.templates import (
    BASE_WORKFLOW_PRESETS,
    WORKFLOW_PRESETS,
    get_workflow_template,
    list_workflow_templates,
    write_workflow_template,
)

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "inspect_dataset",
        "description": "Inspect hardware metadata (.nd2, .tif/.tiff, .zarr) and compute a bounded-memory plan, or scan a directory into a manifest without loading pixels.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a microscopy file, .zarr store, or folder."},
                "downsample_by": {"type": "number", "description": "Optional spatial downsample scale for memory budget planning."},
                "z_policy": {"type": "string", "default": "max", "description": "Z-stack reduction policy."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_workflows",
        "description": "List available built-in CellStream workflow presets and their default parameters.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_pipeline_stages",
        "description": "List atomic composable `[[jobs]]` pipeline bricks (ingest, lag_align, register, compartments, vocoder, segment_domains, windowed_vocoder, track_4d, coupled_cwt, manifold, coherence, crop_cells, phase, viz3d, export_hyperstack, custom) and their parameters.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "generate_workflow_toml",
        "description": "Generate a declarative .toml configuration for one of the built-in workflow presets (compact or decomposed into composable stages).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "description": (
                        "Canonical preset name ("
                        + ", ".join(p["id"] for p in BASE_WORKFLOW_PRESETS)
                        + "). Legacy/extended presets (fm_segment, glp1r_coupling, opto_dmd_triage, "
                        "stemcell_vocoder, nls_wave_navigator, zstack_3d_waves, volumetric_3d) are also accepted as aliases."
                    ),
                },
                "images": {"type": "string", "description": "Images file or directory path."},
                "output": {"type": "string", "description": "Output directory path."},
                "masks": {"type": "string", "description": "Optional masks file or directory path."},
                "overrides": {"type": "object", "description": "Optional [defaults] parameter overrides."},
                "output_path": {"type": "string", "description": "Optional path to write the generated .toml file."},
                "composable": {"type": "boolean", "default": False, "description": "Emit explicit composable multi-stage [[jobs]] bricks instead of a macro preset."},
            },
            "required": ["preset", "images", "output"],
        },
    },
    {
        "name": "validate_pipeline_toml",
        "description": "Parse and dry-run validate a .toml workflow configuration without processing pixel volumes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string", "description": "Path to the .toml pipeline configuration."},
            },
            "required": ["config_path"],
        },
    },
    {
        "name": "run_pipeline_toml",
        "description": "Execute (or dry-run) a multi-step .toml workflow pipeline via cellstream.runner.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string", "description": "Path to the .toml pipeline configuration."},
                "dry_run": {"type": "boolean", "default": False, "description": "Validate and print plan without running compute."},
            },
            "required": ["config_path"],
        },
    },
    {
        "name": "render_3d_volume",
        "description": "Render an offscreen 3D raycast, 90-degree cutaway wedge, semi-transparent shell, optical slice, or 2x2 showcase PNG from a spectral3d .zarr store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "zarr_path": {"type": "string", "description": "Path to a .zarr store containing freq_mhz and z_score (or a 3D array)."},
                "output_png": {"type": "string", "description": "Destination PNG file path."},
                "mode": {"type": "string", "default": "full", "description": "Render mode: full, cutaway, smoked_glass, slice, or showcase."},
                "azimuth_deg": {"type": "number", "default": -24.0, "description": "Camera azimuth angle in degrees."},
                "elevation_deg": {"type": "number", "default": 22.0, "description": "Camera elevation angle in degrees."},
                "cutaway_deg": {"type": "number", "default": 90.0, "description": "Cutaway wedge opening angle in degrees."},
            },
            "required": ["zarr_path", "output_png"],
        },
    },
]


def _call_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    args = arguments or {}
    if name == "inspect_dataset":
        target = Path(args["path"])
        if not target.exists():
            raise FileNotFoundError(f"Dataset path not found: {target}")
        if target.is_dir() and target.suffix.lower() != ".zarr":
            df = build_folder_manifest(target)
            return {
                "kind": "folder_manifest",
                "count": int(len(df)),
                "records": df.fillna("").to_dict(orient="records"),
            }
        meta = inspect_file_metadata(target)
        plan = plan_memory_strategy(
            meta,
            downsample_by=args.get("downsample_by"),
            z_policy=str(args.get("z_policy", "max")),
        )
        return {
            "kind": "file_metadata",
            "acquisition": meta.to_dict(),
            "memory_plan": {
                "recommended_mode": plan.recommended_mode,
                "output_shape": list(plan.output_shape),
                "output_float32_mb": round(plan.output_float32_bytes / (1024**2), 3),
                "chunk_frames": int(plan.chunk_frames),
                "staging_dir": plan.staging_dir,
            },
        }

    if name == "list_workflows":
        items = list_workflow_templates()
        return {
            "presets": [
                {
                    **item,
                    "defaults": WORKFLOW_PRESETS[item["name"]]["defaults"],
                    "jobs": WORKFLOW_PRESETS[item["name"]]["jobs"],
                }
                for item in items
            ]
        }

    if name == "list_pipeline_stages":
        return {"stages": list_pipeline_stages()}

    if name == "generate_workflow_toml":
        composable = bool(args.get("composable", False))
        toml_str = get_workflow_template(
            name=args["preset"],
            images=args["images"],
            masks=args.get("masks"),
            output=args["output"],
            overrides=args.get("overrides"),
            composable=composable,
        )
        written_to = None
        if args.get("output_path"):
            p = write_workflow_template(
                name=args["preset"],
                output_path=args["output_path"],
                images=args["images"],
                masks=args.get("masks"),
                output=args["output"],
                overrides=args.get("overrides"),
                composable=composable,
            )
            written_to = str(p)
        return {"toml": toml_str, "written_path": written_to, "composable": composable}

    if name == "validate_pipeline_toml":
        cfg = load_job_config(args["config_path"], validate=True)
        defaults = dict(cfg.get("defaults", {}))
        eff_output_mode = resolve_output_mode(defaults)
        defaults.pop("keep_raw_timeseries", None)
        defaults.pop("output_mode", None)

        enabled_jobs: List[Dict[str, Any]] = []
        skipped_jobs: List[Dict[str, Any]] = []
        for idx, job in enumerate(cfg["jobs"], start=1):
            if bool(job.get("enabled", True)):
                enabled_jobs.append(job)
            else:
                skipped_jobs.append(
                    {
                        "index": idx,
                        "job_type": str(job.get("type", "")).lower(),
                        "name": str(job.get("name") or job.get("type", "")),
                    }
                )

        jobs = _maybe_prepend_implicit_ingest(enabled_jobs, defaults, eff_output_mode)
        resolved = []
        prev: Optional[str] = None
        for job in jobs:
            clean_job = {k: v for k, v in job.items() if k != "_implicit"}
            jt, mode, params = resolve_job_params(clean_job, defaults, prev)
            resolved.append({"job_type": jt, "mode": mode, "params": params})
            if mode == "zarr":
                prev = str(params.get("input", prev or ""))
            elif mode == "folder" and (params.get("crop_zarrs", False) or jt in ("preprocess", "ingest")):
                if params.get("crop_output_path"):
                    prev = str(params["crop_output_path"])
                elif params.get("output"):
                    prev = str(params["output"])
                elif params.get("images"):
                    img_p = Path(params["images"])
                    base_p = img_p if img_p.is_dir() else img_p.parent
                    prev = str(base_p / "ingest_zarr") if jt == "ingest" else str(img_p.parent)
        return {
            "valid": True,
            "output_mode": eff_output_mode,
            "jobs": resolved,
            "skipped_jobs": skipped_jobs,
        }

    if name == "run_pipeline_toml":
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_pipeline(args["config_path"], dry_run=bool(args.get("dry_run", False)))
        return {
            "status": "ok",
            "dry_run": bool(args.get("dry_run", False)),
            "config_path": str(args["config_path"]),
            "log": buf.getvalue(),
        }

    if name == "render_3d_volume":
        from .io import load_zarr
        import matplotlib.image as mpimg

        zarr_p = Path(args["zarr_path"])
        out_png = Path(args["output_png"])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        store = load_zarr(str(zarr_p))
        keys = set(store.keys())

        if "freq_mhz" in keys and "z_score" in keys:
            freq = store["freq_mhz"].numpy()
            z_sc = store["z_score"].numpy()
            struct = store["structural"].numpy() if "structural" in keys else None
            masks_3d = store["masks_3d"].numpy() if "masks_3d" in keys else None
        elif "data" in keys:
            arr = store["data"].numpy()
            freq = arr
            z_sc = arr
            struct = arr
            masks_3d = None
        else:
            first_key = "raw_timeseries" if "raw_timeseries" in keys else next(k for k in store.keys() if k != "_attrs")
            arr = store[first_key].numpy()
            if arr.ndim == 5:
                arr = arr[:, :, 0].mean(axis=0)
            elif arr.ndim == 4:
                arr = arr.mean(axis=0)
            freq = arr
            z_sc = arr
            struct = arr
            masks_3d = None

        attrs = store.attrs
        voxel_um: tuple = (2.5, 0.8, 0.8)
        if isinstance(attrs.get("voxel_um"), (list, tuple)) and len(attrs["voxel_um"]) == 3:
            voxel_um = tuple(float(v) for v in attrs["voxel_um"])
        elif isinstance(attrs.get("acquisition"), dict):
            vx = attrs["acquisition"].get("voxel_um") or {}
            if all(vx.get(ax) is not None for ax in ("z", "y", "x")):
                voxel_um = (float(vx["z"]), float(vx["y"]), float(vx["x"]))

        mode = str(args.get("mode", "full")).lower()
        az = float(args.get("azimuth_deg", -24.0))
        el = float(args.get("elevation_deg", 22.0))
        cut_deg = float(args.get("cutaway_deg", 90.0))

        if mode == "showcase":
            save_volumetric_showcase_card(
                out_png,
                freq_zyx=freq,
                z_score_zyx=z_sc,
                structural_zyx=struct,
                domain_labels_zyx=masks_3d,
                voxel_um=voxel_um,
            )
        elif mode == "slice":
            rgb = render_optical_slice_fm(freq, z_sc, structural_zyx=struct)
            mpimg.imsave(str(out_png), rgb)
        else:
            rgb = render_volumetric_raycast(
                scalar_zyx=freq if mode != "smoked_glass" else z_sc,
                weight_zyx=z_sc,
                structural_zyx=struct,
                domain_labels_zyx=masks_3d,
                voxel_um=voxel_um,
                azimuth_deg=az,
                elevation_deg=el,
                mode=mode,
                cutaway_deg=cut_deg,
                cmap="afmhot" if mode == "smoked_glass" else "turbo",
            )
            mpimg.imsave(str(out_png), rgb)

        return {"status": "ok", "mode": mode, "output_png": str(out_png), "voxel_um": list(voxel_um)}

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process a single parsed JSON-RPC 2.0 request/notification dictionary."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no `id` and expect no response
    if msg_id is None and method in ("notifications/initialized", "notifications/cancelled"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cellstream", "version": str(CELLSTREAM_VERSION)},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS_SPEC}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            payload = _call_tool(tool_name, tool_args)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        if msg_id is None:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    except Exception as exc:
        if msg_id is None:
            return None
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def serve_stdio() -> None:
    """Run blocking line-delimited JSON-RPC 2.0 MCP loop on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("content-length:"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, default=str) + "\n")
            sys.stdout.flush()
