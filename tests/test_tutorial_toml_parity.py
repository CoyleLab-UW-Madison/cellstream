"""
Automated parity tests verifying:
  1. Single-source-of-truth canonical preset registry (`cellstream` <-> `napari-cellstream`).
  2. Minimal `.toml` dialect (implicit ingest, auto full-field, defaults-pruned exports).
  3. Structural & dry-run parity across all 6 `TUTORIALS/base_cases/*/pipeline.toml` files
     and canonical `examples/workflows/*.toml` files.
  4. End-to-end execution of minimal TOMLs (`fft + segment_domains`, `lag_align + fft +
     dual_phase_unmix`, and `lag_align + cwt (split_at, lock_in)`) in `compact` mode.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import zarr

from cellstream.io import load_dataframe_safely
from cellstream.runner import load_job_config, run_pipeline
from cellstream.workflows.templates import BASE_WORKFLOW_PRESETS, get_gui_starter_presets

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CASES_DIR = REPO_ROOT / "TUTORIALS" / "base_cases"
CASE_STUDIES_DIR = REPO_ROOT / "TUTORIALS" / "case_studies"
EXAMPLES_WF_DIR = REPO_ROOT / "examples" / "workflows"


def test_canonical_presets_and_examples_are_minimal_and_valid() -> None:
    """Every canonical preset and shipped `examples/workflows/*.toml` parses cleanly without boilerplate."""
    gui_presets = get_gui_starter_presets()
    assert len(gui_presets) == len(BASE_WORKFLOW_PRESETS) == 7

    for p in gui_presets:
        txt = p["toml"]
        assert "process_full_field" not in txt
        assert "save_full_spectra = false" not in txt
        assert 'type = "manifest"' not in txt
        assert 'output_mode = "compact"' in txt

    wf_tomls = sorted(EXAMPLES_WF_DIR.glob("*.toml"))
    assert {p.name for p in wf_tomls} == {f"{p['id']}.toml" for p in BASE_WORKFLOW_PRESETS}
    for tfp in wf_tomls:
        cfg = load_job_config(tfp)
        assert cfg.get("defaults", {}).get("output_mode") == "compact"
        assert len(cfg.get("jobs", [])) >= 2

    # If napari-cellstream is importable in the environment, assert exact 1:1 preset sharing
    nap_repo = REPO_ROOT.parent / "napari-cellstream"
    if nap_repo.exists() and str(nap_repo) not in sys.path:
        sys.path.insert(0, str(nap_repo))
    try:
        from napari_cellstream._workflow_replay import STARTER_WORKFLOW_PRESETS
    except Exception:
        STARTER_WORKFLOW_PRESETS = None
    if STARTER_WORKFLOW_PRESETS is not None:
        assert [p["id"] for p in STARTER_WORKFLOW_PRESETS] == [p["id"] for p in gui_presets]
        assert [p["toml"] for p in STARTER_WORKFLOW_PRESETS] == [p["toml"] for p in gui_presets]


def test_all_base_case_tutorial_tomls_match_canonical_presets_and_dry_run() -> None:
    """All 6 Base-Case `pipeline.toml` files parse cleanly, match built-in preset chains, and dry-run."""
    expected_map = {
        "01_fm_barcodes_and_vocoder": ("fm_barcodes_vocoder", ["fft", "segment_domains"]),
        "02_biosensor_lock_in_with_masks": ("biosensor_lock_in", ["lag_align", "fft"]),
        "03_dual_phase_unmixing": ("dual_phase_unmix", ["lag_align", "fft", "dual_phase_unmix"]),
        "04_dynamic_stimulus_cwt_lock_in": ("dynamic_cwt_lock_in", ["lag_align", "cwt"]),
        "05_long_movie_stft_and_fm_tracking": ("long_movie_stft_fm", ["ingest", "windowed_vocoder", "stft"]),
        "06_volumetric_3d_spheroid": ("volumetric_3d_waves", ["ingest", "register", "lag_align", "vocoder", "segment_domains"]),
    }

    for folder_name, (preset_id, expected_types) in expected_map.items():
        toml_p = BASE_CASES_DIR / folder_name / "pipeline.toml"
        assert toml_p.exists(), f"Missing {toml_p}"
        txt = toml_p.read_text(encoding="utf-8")
        assert "process_full_field" not in txt
        assert "save_full_spectra = false" not in txt
        assert 'type = "manifest"' not in txt
        assert 'output_mode = "compact"' in txt
        assert preset_id in txt

        cfg = load_job_config(toml_p)
        actual_types = [str(j["type"]).lower() for j in cfg["jobs"]]
        assert actual_types == expected_types, f"{folder_name}: {actual_types} != {expected_types}"

        # Full preflight dry-run when sample data is present; schema/chaining dry-run for external archives
        img_target = Path(cfg.get("defaults", {}).get("images", ""))
        run_pipeline(toml_p, dry_run=True, check_inputs=img_target.exists())


def test_minimal_tomls_execute_end_to_end_with_implicit_ingest(tmp_path: Path) -> None:
    """Minimal TOMLs without `type = 'ingest'` or `process_full_field` execute cleanly in compact mode."""
    T, H, W = 96, 32, 32
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    f0 = 0.045  # 45 mHz

    # Synthetic 2-channel movie with 2 oscillating cells (Cell 1 front-seat 0 deg, Cell 2 back-seat -34 deg)
    rng = np.random.default_rng(7)
    mov = 200.0 + rng.normal(0.0, 1.2, size=(T, 2, H, W)).astype(np.float32)
    masks = np.zeros((H, W), dtype=np.uint16)
    masks[4:14, 4:14] = 1
    masks[18:28, 18:28] = 2

    # Cell 1 (front seat 0 deg) & Cell 2 (back seat -34 deg)
    mov[:, 0, 4:14, 4:14] += 40.0 * np.cos(2.0 * np.pi * f0 * t)[:, None, None]
    mov[:, 1, 4:14, 4:14] += 25.0 * np.cos(2.0 * np.pi * f0 * t)[:, None, None]
    mov[:, 0, 18:28, 18:28] += 40.0 * np.cos(2.0 * np.pi * f0 * t)[:, None, None]
    mov[:, 1, 18:28, 18:28] += 25.0 * np.cos(2.0 * np.pi * f0 * t - np.deg2rad(34.0))[:, None, None]

    img_p = tmp_path / "synth_dual_phase.ome.tif"
    msk_p = tmp_path / "synth_dual_phase_masks.tif"
    tifffile.imwrite(
        str(img_p),
        np.clip(mov, 0, 65535).astype(np.uint16),
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": dt_s,
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["MinD", "Reporter"]},
            "Description": json.dumps({"channel_delays_s": [0.0, 0.05]}),
        },
    )
    tifffile.imwrite(str(msk_p), masks)

    # 1. Minimal Mask-Free FM Barcodes + Vocoder TOML (no `ingest`, no `process_full_field`)
    out_fm = tmp_path / "out_fm"
    toml_fm = tmp_path / "fm.toml"
    toml_fm.write_text(
        f"""
[defaults]
images = "{img_p}"
output = "{out_fm}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
lock_in = true

[[jobs]]
type = "segment_domains"
""",
        encoding="utf-8",
    )
    run_pipeline(toml_fm)
    z_fm = out_fm / "synth_dual_phase.zarr"
    assert z_fm.exists()
    r_fm = zarr.open(str(z_fm), mode="r")
    assert "raw_timeseries" not in r_fm and "processed" not in r_fm
    assert "masks" in r_fm and "fft" in r_fm and "cell_traces" in r_fm
    assert (out_fm / "synth_dual_phase_fm_masks.tif").exists()

    # 2. Minimal Dual-Phase Unmix TOML (no `ingest`, no `process_full_field`)
    out_dp = tmp_path / "out_dp"
    toml_dp = tmp_path / "dp.toml"
    toml_dp.write_text(
        f"""
[defaults]
images = "{img_p}"
masks = "{msk_p}"
output = "{out_dp}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "lag_align"

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
lock_in = true

[[jobs]]
type = "dual_phase_unmix"
readout_channel = 1
seat_2_angle_deg = -34.0
""",
        encoding="utf-8",
    )
    run_pipeline(toml_dp)
    tbl_dp = next(out_dp.glob("synth_dual_phase_fft_cells.*"))
    df_dp = load_dataframe_safely(tbl_dp)
    assert len(df_dp) == 2
    r1 = df_dp.loc[df_dp["cell_id"] == 1].iloc[0]
    r2 = df_dp.loc[df_dp["cell_id"] == 2].iloc[0]
    assert float(r1["seat_1_amp"]) > 15.0 and abs(float(r1["seat_2_amp"])) < 5.0
    assert float(r2["seat_2_amp"]) > 15.0 and abs(float(r2["seat_1_amp"])) < 5.0

    # 3. Minimal Dynamic CWT + split_at + Lock-In TOML
    out_cwt = tmp_path / "out_cwt"
    toml_cwt = tmp_path / "cwt.toml"
    toml_cwt.write_text(
        f"""
[defaults]
images = "{img_p}"
masks = "{msk_p}"
output = "{out_cwt}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "lag_align"

[[jobs]]
type = "cwt"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
split_at = 48
lock_in = true
""",
        encoding="utf-8",
    )
    run_pipeline(toml_cwt)
    tbl_cwt = next(out_cwt.glob("synth_dual_phase_cwt_cells.*"))
    df_cwt = load_dataframe_safely(tbl_cwt)
    assert len(df_cwt) == 2 * T
    assert any("lock_in" in c for c in df_cwt.columns)


def test_tutorial_python_scripts_have_complete_annotations() -> None:
    """All Base-Case and Case-Study scripts follow modern typing conventions."""
    py_files = sorted(BASE_CASES_DIR.glob("*/run_tutorial_*.py")) + sorted(
        CASE_STUDIES_DIR.glob("*/run_case_study_*.py")
    )
    assert len(py_files) == 11
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        assert "from __future__ import annotations" in src, f"Missing future annotations in {fp}"
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.returns is not None, f"Missing `->` return annotation on `{node.name}` in {fp}"


def test_no_unix_symlinks_in_tutorials_or_examples() -> None:
    """Prevent Unix git symlinks in tutorials/examples so Windows Git checkouts stay clean."""
    for folder in (REPO_ROOT / "TUTORIALS", REPO_ROOT / "examples"):
        symlinks = [p for p in folder.rglob("*") if p.is_symlink()]
        assert symlinks == [], f"Found Unix symlinks that break Windows checkouts: {symlinks}"
