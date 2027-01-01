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


def run_doctor(stream: object | None = None) -> dict[str, object]:
    """
    Inspect the local CellStream runtime environment and print a concise diagnostic report.

    Reports Python/OS versions, PyTorch availability + CUDA/MPS detection + 1 KB smoke tensor
    allocation, system RAM & GPU VRAM, core I/O backends (`zarr`, `nd2`, `tifffile`, `pyarrow`),
    and `napari_cellstream` plugin registration. Includes actionable Windows DLL/OpenMP
    remediation guidance when `import torch` raises `OSError`.
    """
    import importlib
    import importlib.metadata
    import platform
    import textwrap

    out = stream if stream is not None else sys.stdout

    def _emit(line: str = "") -> None:
        print(line, file=out)  # type: ignore[arg-type]

    info: dict[str, object] = {
        "cellstream_version": _get_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "ok": True,
        "torch_version": None,
        "torch_error": None,
        "windows_dll_hint": False,
        "device": "cpu",
        "cuda_available": False,
        "mps_available": False,
        "smoke_tensor_ok": False,
        "ram_total_gb": None,
        "ram_available_gb": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "packages": {},
        "napari_cellstream": {"installed": False, "version": None, "npe2_manifest": False},
    }

    _emit(f"cellstream doctor — v{info['cellstream_version']}")
    _emit(f"Python:   {info['python_version']} ({sys.executable})")
    _emit(f"Platform: {info['platform']}")

    # System RAM via psutil
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / (1024**3), 2)
        info["ram_available_gb"] = round(vm.available / (1024**3), 2)
        _emit(f"RAM:      {info['ram_available_gb']:.2f} GB free / {info['ram_total_gb']:.2f} GB total")
    except Exception as exc:
        _emit(f"RAM:      unavailable ({exc})")

    # PyTorch import + Windows DLL/OpenMP guard + CUDA/MPS + 1 KB smoke allocation
    try:
        torch = importlib.import_module("torch")
        info["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        cuda_ok = bool(torch.cuda.is_available())
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_ok = bool(mps_backend is not None and mps_backend.is_available())
        info["cuda_available"] = cuda_ok
        info["mps_available"] = mps_ok

        device_str = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
        info["device"] = device_str
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        _emit(
            f"PyTorch:  {info['torch_version']} | CUDA={cuda_ok} (build={cuda_ver}) | MPS={mps_ok} | active={device_str}"
        )

        if cuda_ok:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                free_b, total_b = torch.cuda.mem_get_info(0)
                info["vram_free_gb"] = round(free_b / (1024**3), 2)
                info["vram_total_gb"] = round(total_b / (1024**3), 2)
                _emit(
                    f"GPU:      {gpu_name} ({info['vram_free_gb']:.2f} GB free / {info['vram_total_gb']:.2f} GB total VRAM)"
                )
            except Exception as exc:
                _emit(f"GPU:      CUDA available, VRAM query failed ({exc})")

        try:
            # 256 float32 elements = 1 KB smoke allocation on the active compute device
            buf = torch.ones(256, dtype=torch.float32, device=device_str)
            chk = float(buf.sum().item())
            info["smoke_tensor_ok"] = abs(chk - 256.0) < 1e-4
            _emit(f"Smoke:    1 KB tensor allocation on '{device_str}' OK (sum={chk:.1f})")
        except Exception as exc:
            info["smoke_tensor_ok"] = False
            info["ok"] = False
            _emit(f"Smoke:    FAILED on '{device_str}': {exc}")
    except OSError as exc:
        info["ok"] = False
        info["torch_error"] = str(exc)
        err_low = str(exc).lower()
        is_dll_err = any(
            tok in err_low
            for tok in ("fbgemm.dll", "libiomp5md.dll", "c10.dll", "winerror", "dll", "openmp", "vcruntime", "msvcp")
        ) or sys.platform.startswith("win")
        info["windows_dll_hint"] = is_dll_err
        _emit(f"PyTorch:  FAILED to import (OSError: {exc})")
        if is_dll_err:
            _emit(
                textwrap.dedent(
                    """\
                    Windows DLL / OpenMP Remediation Hint:
                      1. Install/repair the latest Microsoft Visual C++ Redistributable (vc_redist.x64.exe).
                      2. Check for conflicting conda OpenMP/MKL packages alongside pip-installed PyTorch:
                           conda list | findstr /I "openmp mkl"
                         Recreate the environment using Conda strictly for Python + pip (`conda create -n cellstream python=3.11 pip`)
                         and install PyTorch + cellstream via pip wheels (no conda intel-openmp / llvm-openmp / mkl pins).
                    """
                ).rstrip()
            )
    except Exception as exc:
        info["ok"] = False
        info["torch_error"] = str(exc)
        _emit(f"PyTorch:  FAILED to import ({type(exc).__name__}: {exc})")

    # Core scientific & I/O dependencies
    pkgs: dict[str, str | None] = {}
    for pkg_name in ("zarr", "nd2", "tifffile", "pyarrow", "numpy", "scipy", "pandas"):
        ver: str | None = None
        try:
            mod = importlib.import_module(pkg_name)
            ver = str(getattr(mod, "__version__", None) or importlib.metadata.version(pkg_name))
        except Exception:
            try:
                ver = importlib.metadata.version(pkg_name)
            except Exception:
                ver = None
        pkgs[pkg_name] = ver
    info["packages"] = pkgs

    zarr_ver = pkgs.get("zarr")
    zarr_major = f" (v{zarr_ver.split('.')[0]})" if zarr_ver and zarr_ver[0].isdigit() else ""
    _emit(
        "Backends: "
        + ", ".join(
            f"{k}={v or 'MISSING'}{zarr_major if k == 'zarr' else ''}"
            for k, v in pkgs.items()
        )
    )

    # napari-cellstream plugin registration check
    nap_ver: str | None = None
    for dist_name in ("napari_cellstream", "napari-cellstream"):
        try:
            nap_ver = importlib.metadata.version(dist_name)
            break
        except Exception:
            pass
    has_manifest = False
    try:
        eps = importlib.metadata.entry_points()
        if hasattr(eps, "select"):
            nap_eps = list(eps.select(group="napari.manifest"))
        else:
            nap_eps = list(eps.get("napari.manifest", []))  # type: ignore[arg-type]
        has_manifest = any(ep.name in ("napari_cellstream", "napari-cellstream") for ep in nap_eps)
    except Exception:
        has_manifest = False

    nap_installed = nap_ver is not None or importlib.util.find_spec("napari_cellstream") is not None
    info["napari_cellstream"] = {
        "installed": nap_installed,
        "version": nap_ver,
        "npe2_manifest": has_manifest,
    }
    if nap_installed:
        _emit(
            f"Plugin:   napari-cellstream {nap_ver or '(editable/unversioned)'} "
            f"(napari.manifest registered={has_manifest})"
        )
    else:
        _emit("Plugin:   napari-cellstream not installed (optional for headless CLI usage)")

    return info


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
    run_parser.add_argument(
        "--allow-unknown-keys",
        action="store_true",
        help="Downgrade unknown TOML parameter errors to warnings instead of aborting",
    )
    run_parser.add_argument(
        "--images",
        default=None,
        help="Override [defaults].images path without editing the .toml protocol",
    )
    run_parser.add_argument(
        "--masks",
        default=None,
        help="Override [defaults].masks path without editing the .toml protocol",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Override [defaults].output directory without editing the .toml protocol",
    )
    run_parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable dotted override (e.g. --set dt_s=2.0 --set fft.min_freq_mhz=12.0)",
    )
    run_parser.add_argument(
        "--shard",
        default=None,
        metavar="INDEX/TOTAL",
        help="Deterministic sorted-item sharding for SLURM/HPC job arrays (0 <= INDEX < TOTAL)",
    )
    run_parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip movies whose .cellstream_state/<stem>.done.json matches config SHA256 and outputs exist",
    )
    run_parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Catch per-movie exceptions, record failures in batch_summary.csv, continue remaining FOVs, and exit non-zero if any failed",
    )
    run_parser.add_argument(
        "--report",
        action="store_true",
        help="Generate a self-contained batch HTML QC report (`qc_report.html`) in the output directory after execution",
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

    # Subcommand: cellstream report <output_dir>
    report_parser = subparsers.add_parser(
        "report",
        help="Generate a self-contained batch HTML QC report (`qc_report.html`) for an existing CellStream output folder",
    )
    report_parser.add_argument("output_dir", help="Batch output directory containing .zarr stores, cell tables, and/or batch_summary.csv")
    report_parser.add_argument("--output", "-o", default=None, help="Optional HTML output file path (default: <output_dir>/qc_report.html)")
    report_parser.add_argument("--title", default=None, help="Optional custom report title")
    report_parser.add_argument("--max-drift-px", type=float, default=8.0, help="Registration drift warning threshold in pixels (default: 8.0)")
    report_parser.add_argument("--min-snr-z", type=float, default=3.5, help="Median carrier CFAR Z-score warning threshold (default: 3.5)")

    # Subcommand: cellstream doctor
    subparsers.add_parser(
        "doctor",
        help="Diagnose Python, PyTorch, CUDA/MPS, RAM/VRAM, Zarr, I/O backends, and napari-cellstream plugin status",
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
            run_pipeline(
                args.config,
                dry_run=args.dry_run,
                output_mode=args.output_mode,
                allow_unknown_keys=args.allow_unknown_keys,
                images=args.images,
                masks=args.masks,
                output=args.output,
                set_overrides=args.set_overrides,
                shard=args.shard,
                skip_existing=args.skip_existing,
                continue_on_error=args.continue_on_error,
                report=args.report,
            )
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error executing pipeline: {e}", file=sys.stderr)
            sys.exit(1)
    elif args.command == "report":
        from .qc_report import generate_qc_report

        rep_p = generate_qc_report(
            args.output_dir,
            output_path=args.output,
            title=args.title,
            max_drift_px_warn=args.max_drift_px,
            min_snr_z_warn=args.min_snr_z,
        )
        print(f"Wrote QC report to {rep_p}")
    elif args.command == "doctor":
        report = run_doctor()
        if not report.get("ok", False):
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
