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
from .runner import load_job_config, resolve_job_params, run_pipeline
from .workflows.templates import (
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
        "description": "List available built-in Coyle Lab workflow presets and their default parameters.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "generate_workflow_toml",
        "description": "Generate a declarative .toml configuration for one of the built-in workflow presets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Preset name (glp1r_coupling, opto_dmd_triage, stemcell_vocoder, nls_wave_navigator, zstack_3d_waves)."},
                "images": {"type": "string", "description": "Images file or directory path."},
                "output": {"type": "string", "description": "Output directory path."},
                "masks": {"type": "string", "description": "Optional masks file or directory path."},
                "overrides": {"type": "object", "description": "Optional [defaults] parameter overrides."},
                "output_path": {"type": "string", "description": "Optional path to write the generated .toml file."},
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

    if name == "generate_workflow_toml":
        toml_str = get_workflow_template(
            name=args["preset"],
            images=args["images"],
            masks=args.get("masks"),
            output=args["output"],
            overrides=args.get("overrides"),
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
            )
            written_to = str(p)
        return {"toml": toml_str, "written_path": written_to}

    if name == "validate_pipeline_toml":
        cfg = load_job_config(args["config_path"])
        defaults = cfg.get("defaults", {})
        resolved = []
        prev = None
        for job in cfg["jobs"]:
            jt, mode, params = resolve_job_params(job, defaults, prev)
            resolved.append({"job_type": jt, "mode": mode, "params": params})
            if params.get("output"):
                prev = params["output"]
        return {"valid": True, "jobs": resolved}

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
