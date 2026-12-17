"""
cellstream.cli

Command-line interface entry point for running declarative microscopy pipelines,
inspecting acquisition metadata, generating workflow templates, and serving MCP tools.
"""

from __future__ import annotations

import argparse
import sys


def _get_version() -> str:
    """Return the installed cellstream package version string."""
    from . import __version__

    return __version__


def main() -> None:
    """Parse command-line arguments and dispatch the requested cellstream subcommand."""
    parser = argparse.ArgumentParser(
        prog="cellstream",
        description="cellstream: PyTorch-accelerated single-cell signal processing tools",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"cellstream {_get_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Subcommand: cellstream run <config.toml>
    run_parser = subparsers.add_parser(
        "run",
        help="Run a processing job pipeline from a TOML configuration file",
    )
    run_parser.add_argument(
        "config",
        help="Path to the TOML job configuration file",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and display execution plan without running processing jobs",
    )
    run_parser.add_argument(
        "--output-mode",
        choices=["compact", "tables", "full"],
        default=None,
        help="Override [defaults].output_mode: 'compact' (tables/masks + compact .zarr without timeseries), "
        "'tables' (flat tables/masks only, no .zarr), or 'full' (archival .zarr with timeseries)",
    )

    # Subcommand: cellstream inspect <path>
    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect microscopy metadata (.nd2, .tif, .zarr) or build a folder manifest without loading pixels",
    )
    inspect_parser.add_argument("path", help="Path to a microscopy file, .zarr store, or folder")
    inspect_parser.add_argument("--output", "-o", default=None, help="Optional output path (.parquet or .csv) for folder manifest")
    inspect_parser.add_argument("--downsample-by", type=float, default=None, help="Optional spatial downsample factor for memory planning")
    inspect_parser.add_argument("--z-policy", default="max", help="Z-stack reduction policy for memory planning")

    # Subcommand: cellstream templates
    subparsers.add_parser(
        "templates",
        help="List built-in declarative workflow presets for `.toml` pipelines",
    )

    # Subcommand: cellstream stages
    subparsers.add_parser(
        "stages",
        help="List atomic composable `[[jobs]]` stage bricks and custom Python hook options",
    )

    # Subcommand: cellstream init <preset>
    init_parser = subparsers.add_parser(
        "init",
        help="Generate a ready-to-run .toml workflow configuration from a preset",
    )
    init_parser.add_argument("preset", help="Workflow preset name (see `cellstream templates`)")
    init_parser.add_argument("--output", "-o", default="pipeline.toml", help="Output .toml path (use '-' to print to stdout)")
    init_parser.add_argument("--images", default="./images", help="Images directory or file path")
    init_parser.add_argument("--masks", default=None, help="Optional masks directory or file path")
    init_parser.add_argument("--results-dir", default="./results", help="Output results directory path")
    init_parser.add_argument(
        "--composable",
        action="store_true",
        help="Emit the decomposed multi-stage `[[jobs]]` pipeline instead of the compact macro preset",
    )

    # Subcommand: cellstream mcp
    subparsers.add_parser(
        "mcp",
        help="Start the zero-dependency stdio MCP server exposing cellstream tools for agents",
    )

    args = parser.parse_args()

    # Dispatch subcommand handlers with lazy imports to keep CLI startup lightweight
    if args.command == "run":
        from .runner import run_pipeline

        try:
            run_pipeline(args.config, dry_run=args.dry_run, output_mode=args.output_mode)
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error executing pipeline: {e}", file=sys.stderr)
            sys.exit(1)
    elif args.command == "inspect":
        from pathlib import Path
        from .io import plan_memory_strategy
        from .metadata import build_folder_manifest, inspect_file_metadata

        target = Path(args.path)
        if not target.exists():
            print(f"Path not found: {target}", file=sys.stderr)
            sys.exit(1)

        # Build a tabular manifest for image folders, or print header metadata for a single dataset
        if target.is_dir() and target.suffix.lower() != ".zarr":
            df = build_folder_manifest(target, output_path=args.output)
            print(f"Manifested {len(df)} dataset(s) under {target}")
            if not df.empty:
                cols = [
                    c
                    for c in [
                        "filename",
                        "raw_axes",
                        "raw_shape",
                        "dt_s",
                        "max_channel_delay_s",
                        "n_stim_pulses",
                        "status",
                    ]
                    if c in df.columns
                ]
                print(df[cols].to_string(index=False))
        else:
            meta = inspect_file_metadata(target)
            plan = plan_memory_strategy(meta, downsample_by=args.downsample_by, z_policy=args.z_policy)
            print(f"Source: {meta.source_path} ({meta.format})")
            print(f"Axes/Shape: {meta.raw_axes} {meta.raw_shape} | dtype={meta.dtype}")
            print(f"Timing: dt_s={meta.dt_s} | fs_hz={meta.fs_hz} | duration_s={meta.duration_s:.2f}")
            print(f"Voxel (um): {meta.voxel_um}")
            print(f"Channels: {meta.channel_names} | delays_s={meta.channel_delays_s}")
            print(f"Epochs: {len(meta.epochs)} | DMD ROIs: {len(meta.dmd_rois)}")
            print(
                f"MemoryPlan: out_shape={plan.output_shape} ({plan.output_float32_bytes / (1024**2):.1f} MB float32) | "
                f"mode={plan.recommended_mode} | chunk_frames={plan.chunk_frames} | staging={plan.staging_dir}"
            )
            if meta.warnings:
                print("Warnings:")
                for w in meta.warnings:
                    print(f"  - {w}")
    elif args.command == "templates":
        from .workflows.templates import list_workflow_templates

        for item in list_workflow_templates():
            print(f"{item['name']}: {item['description']}")
    elif args.command == "stages":
        from .stages import list_pipeline_stages

        for st in list_pipeline_stages():
            modes = "/".join(st["modes"])
            print(f"{st['name']} [{st['category']} | {modes}]: {st['description']}")
    elif args.command == "init":
        from .workflows.templates import get_workflow_template, write_workflow_template

        if args.output == "-":
            print(
                get_workflow_template(
                    name=args.preset,
                    images=args.images,
                    masks=args.masks,
                    output=args.results_dir,
                    composable=args.composable,
                )
            )
        else:
            written = write_workflow_template(
                name=args.preset,
                output_path=args.output,
                images=args.images,
                masks=args.masks,
                output=args.results_dir,
                composable=args.composable,
            )
            print(f"Wrote workflow template '{args.preset}' to {written}")
    elif args.command == "mcp":
        from .mcp_server import serve_stdio

        serve_stdio()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
