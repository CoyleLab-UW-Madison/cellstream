"""
Wave 1 regression & safety tests:
  1.1 Two-level `.toml` schema validation, `enabled = false`, legacy alias DeprecationWarnings,
      `--allow-unknown-keys`, and honest `--dry-run` preflight.
  1.2 Multipoint `.nd2` (`P > 1`) safety guard, zero-dask `loop_indices` named-axis indexing
      (`TPCYX`, `PTZCYX`, separate `"C"` loop, aborted trailing timepoints), and `_axes_to_tzcyx_np`.
  1.3 MCP `validate_pipeline_toml` on all 7 canonical starter `.toml`s, `output_mode = "tables"`
      transient Zarr cleanup with trailing dataset stages, and clean UTF-8 environment YAML hygiene.
  1.4 `cellstream doctor` diagnostic output including mocked Windows DLL `OSError` remediation.
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import tifffile

from cellstream.cli import run_doctor
from cellstream.io import (
    MovieStream,
    _axes_to_tzcyx_np,
    load_dataframe_safely,
    load_image,
    open_stream,
)
from cellstream.mcp_server import TOOLS_SPEC, _call_tool
from cellstream.runner import (
    ALL_REGISTERED_STAGE_KEYS,
    GLOBAL_RUNNER_KEYS,
    JOB_DISPATCH,
    STAGE_PARAM_SPECS,
    load_job_config,
    run_pipeline,
)
from cellstream.workflows.templates import BASE_WORKFLOW_PRESETS

REPO_ROOT = Path(__file__).resolve().parents[1]


# =========================================================================
# 1.1 Strict two-level TOML validation, `enabled`, and honest `--dry-run`
# =========================================================================


def test_stage_param_specs_cover_all_dispatch_signatures() -> None:
    """Every registered JOB_DISPATCH target's explicit params are represented in STAGE_PARAM_SPECS."""
    internal_skip = {"progress_callback", "progress_cb", "rich_progress"}
    alias_keys = {"carrier_index", "filter_channel", "d_channel", "return_lock_in", "carrier_lock_outputs"}
    for stage_name, modes in JOB_DISPATCH.items():
        assert stage_name in STAGE_PARAM_SPECS, f"Missing STAGE_PARAM_SPECS entry for '{stage_name}'"
        spec = STAGE_PARAM_SPECS[stage_name]
        for mode_target in modes.values():
            if mode_target is None:
                continue
            mod = importlib.import_module(mode_target[0])
            fn = getattr(mod, mode_target[1])
            sig = inspect.signature(fn)
            for pname, param in sig.parameters.items():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    continue
                if pname in internal_skip or pname in alias_keys:
                    continue
                assert pname in spec, f"Missing param '{pname}' in STAGE_PARAM_SPECS['{stage_name}']"
    assert ALL_REGISTERED_STAGE_KEYS == set().union(*STAGE_PARAM_SPECS.values())
    assert "images" in GLOBAL_RUNNER_KEYS and "channel_names" in GLOBAL_RUNNER_KEYS


def test_toml_typo_in_job_raises_with_suggestion_normal_and_dry_run(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    cfg_p = tmp_path / "typo_job.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
output = "{tmp_path / 'out'}"

[[jobs]]
type = "fft"
min_freq_mHz = 10.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Unknown parameter 'min_freq_mHz' in job #1 \(type='fft'\).*min_freq_mhz"):
        load_job_config(cfg_p)

    with pytest.raises(ValueError, match=r"Unknown parameter 'min_freq_mHz'.*min_freq_mhz"):
        run_pipeline(cfg_p, dry_run=True)


def test_toml_typo_in_defaults_raises_with_suggestion(tmp_path: Path) -> None:
    cfg_p = tmp_path / "typo_defaults.toml"
    cfg_p.write_text(
        """
[defaults]
images = "./imgs"
carrier_chanel = 1

[[jobs]]
type = "fft"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Unknown parameter 'carrier_chanel' in \[defaults\].*carrier_channel"):
        load_job_config(cfg_p)


def test_defaults_unused_key_when_job_disabled_warns_not_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    tifffile.imwrite(str(img_dir / "mov.tif"), np.zeros((16, 2, 16, 16), dtype=np.uint16))

    cfg_p = tmp_path / "disabled_job.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
output = "{tmp_path / 'out'}"
output_mode = "compact"
smooth_sigma_frames = 3

[[jobs]]
type = "register"
enabled = false

[[jobs]]
type = "fft"
min_freq_mhz = 10.0
max_freq_mhz = 60.0
vocoder = true
""",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match=r"Parameter 'smooth_sigma_frames' in \[defaults\].*unused"):
        run_pipeline(cfg_p, dry_run=True)

    out = capsys.readouterr().out
    assert "Skipping disabled job #1" in out
    assert "enabled=false" in out
    assert "Preflight Input Inspection" in out
    assert "mov.tif" in out


def test_dry_run_missing_images_raises_file_not_found(tmp_path: Path) -> None:
    cfg_p = tmp_path / "missing_imgs.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{tmp_path / 'does_not_exist'}"
output = "{tmp_path / 'out'}"

[[jobs]]
type = "fft"
""",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Images path not found"):
        run_pipeline(cfg_p, dry_run=True)


def test_dry_run_flags_unmatched_masks_and_prints_memory_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()
    tifffile.imwrite(str(img_dir / "fov_a.tif"), np.zeros((20, 2, 16, 16), dtype=np.uint16))
    tifffile.imwrite(str(img_dir / "fov_b.tif"), np.zeros((20, 2, 16, 16), dtype=np.uint16))
    tifffile.imwrite(str(msk_dir / "fov_a_masks.tif"), np.ones((16, 16), dtype=np.uint16))

    cfg_p = tmp_path / "preflight.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{tmp_path / 'out'}"
output_mode = "compact"

[[jobs]]
type = "fft"
vocoder = true
""",
        encoding="utf-8",
    )
    run_pipeline(cfg_p, dry_run=True)
    out = capsys.readouterr().out
    assert "fov_a.tif" in out
    assert "fov_b.tif" in out
    assert "UNMATCHED" in out
    assert "MemoryPlan" in out and "MB" in out and "in_memory" in out


def test_allow_unknown_keys_downgrades_error_to_warning(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    cfg_p = tmp_path / "unknown_ok.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
output = "{tmp_path / 'out'}"
weird_custom_flag = 123

[[jobs]]
type = "fft"
min_freq_mHz = 12.0
""",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="Unknown parameter"):
        run_pipeline(cfg_p, dry_run=True, allow_unknown_keys=True)


def test_legacy_parameter_aliases_emit_deprecation_warning(tmp_path: Path) -> None:
    cfg_p = tmp_path / "legacy_aliases.toml"
    cfg_p.write_text(
        """
[defaults]
images = "./imgs"
carrier_index = 1

[[jobs]]
type = "fft"
return_lock_in = true
""",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_job_config(cfg_p)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any("carrier_index" in m and "carrier_channel" in m for m in dep_msgs)
    assert any("return_lock_in" in m and "lock_in" in m for m in dep_msgs)


# =========================================================================
# 1.2 Multipoint .nd2 (P > 1) safety guard & named-axis loop_indices
# =========================================================================


class _FakeND2Handle:
    """Minimal mock of `nd2.ND2File` supporting `sizes`, `loop_indices`, `read_frame`, and `frame_metadata`."""

    def __init__(
        self,
        sizes: Dict[str, int],
        loop_indices: List[Dict[str, int]],
        frames: List[np.ndarray],
        stage_xy_by_pos: Dict[int, tuple[float, float]] | None = None,
        dt_ms: float = 1000.0,
    ) -> None:
        self.sizes = dict(sizes)
        self.shape = tuple(sizes.values())
        self.dtype = frames[0].dtype if frames else np.dtype("uint16")
        self.loop_indices = tuple(loop_indices)
        self._frames = frames
        self._stage_xy = stage_xy_by_pos or {}
        self._dt_ms = dt_ms
        self.closed = False
        self.read_frame_calls: List[int] = []
        self.metadata = SimpleNamespace(channels=[])
        self.text_info: Dict[str, Any] = {}

    def __enter__(self) -> "_FakeND2Handle":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def voxel_size(self) -> Any:
        return SimpleNamespace(x=0.5, y=0.5, z=2.0)

    def events(self, orient: str = "records") -> List[Dict[str, Any]]:
        return []

    def frame_metadata(self, idx: int) -> Any:
        entry = self.loop_indices[int(idx)]
        t_i = int(entry.get("T", 0))
        p_i = int(entry.get("P", 0))
        sx, sy = self._stage_xy.get(p_i, (10.0 * p_i, 20.0 * p_i))
        ch_meta = SimpleNamespace(
            time=SimpleNamespace(relativeTimeMs=float(t_i * self._dt_ms)),
            position=SimpleNamespace(
                stagePositionUm=SimpleNamespace(x=sx, y=sy, z=0.0),
                name=f"XYPos_{p_i}",
            ),
        )
        return SimpleNamespace(channels=[ch_meta])

    def read_frame(self, idx: int) -> np.ndarray:
        assert idx is not None, "read_frame must never be called with None!"
        self.read_frame_calls.append(int(idx))
        return self._frames[int(idx)]

    def to_dask(self) -> Any:
        raise AssertionError("Zero-dask loop_indices indexing must not invoke to_dask()!")


def test_multipoint_nd2_tpcyx_guard_and_position_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 1: TPCYX (P=3, Z=1) raises without `position`, and isolates `position=1` cleanly."""
    T, P, C, Y, X = 4, 3, 2, 8, 8
    loop_indices: List[Dict[str, int]] = []
    frames: List[np.ndarray] = []
    for t in range(T):
        for p in range(P):
            loop_indices.append({"T": t, "P": p})
            fr = np.zeros((C, Y, X), dtype=np.uint16)
            for c in range(C):
                fr[c] = 1000 * p + 100 * t + 10 * c + 1
            frames.append(fr)

    fake_path = tmp_path / "multipoint_tpcyx.nd2"
    fake_path.write_bytes(b"fake_nd2")

    def _factory(_path: str) -> _FakeND2Handle:
        return _FakeND2Handle(
            sizes={"T": T, "P": P, "C": C, "Y": Y, "X": X},
            loop_indices=loop_indices,
            frames=frames,
            stage_xy_by_pos={0: (100.0, 200.0), 1: (350.5, 420.25), 2: (600.0, 800.0)},
        )

    import nd2

    monkeypatch.setattr(nd2, "ND2File", _factory)

    # Opening without position must raise ValueError reporting P=3
    with pytest.raises(ValueError, match=r"P=3.*position=0\.\.2"):
        open_stream(fake_path)

    with pytest.raises(ValueError, match=r"P=3"):
        load_image(fake_path)

    # Opening with position=1 returns exact position-1 frames with zero cross-position bleed
    ten = load_image(fake_path, position=1)
    assert tuple(ten.shape) == (T, C, Y, X)
    assert ten.metadata.position_index == 1
    assert ten.metadata.stage_telemetry["x_um"] == pytest.approx(350.5)
    assert ten.metadata.stage_telemetry["y_um"] == pytest.approx(420.25)
    for t in range(T):
        for c in range(C):
            expected = float(1000 * 1 + 100 * t + 10 * c + 1)
            assert float(ten[t, c, 0, 0]) == pytest.approx(expected)


def test_multipoint_nd2_ptzcyx_arbitrary_nesting_zero_dask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 2: PTZCYX (P=2, Z=3) nesting order works identically with zero dask calls."""
    P, T, Z, C, Y, X = 2, 3, 3, 2, 6, 6
    loop_indices: List[Dict[str, int]] = []
    frames: List[np.ndarray] = []
    for p in range(P):
        for t in range(T):
            for z in range(Z):
                loop_indices.append({"P": p, "T": t, "Z": z})
                fr = np.zeros((C, Y, X), dtype=np.uint16)
                for c in range(C):
                    fr[c] = 10000 * p + 1000 * t + 100 * z + 10 * c + 5
                frames.append(fr)

    fake_path = tmp_path / "multipoint_ptzcyx.nd2"
    fake_path.write_bytes(b"fake_nd2")

    import nd2

    monkeypatch.setattr(
        nd2,
        "ND2File",
        lambda _p: _FakeND2Handle(
            sizes={"P": P, "T": T, "Z": Z, "C": C, "Y": Y, "X": X},
            loop_indices=loop_indices,
            frames=frames,
        ),
    )

    ten = load_image(fake_path, position=1, z_policy="keep")
    assert tuple(ten.shape) == (T, Z, C, Y, X)
    assert ten.metadata.position_index == 1
    for t in range(T):
        for z in range(Z):
            for c in range(C):
                expected = float(10000 * 1 + 1000 * t + 100 * z + 10 * c + 5)
                assert float(ten[t, z, c, 0, 0]) == pytest.approx(expected)


def test_multipoint_nd2_separate_c_loop_stacks_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 3: Separate 'C' dimension in `loop_indices` stacks all channels without overwriting."""
    T, P, Z, C, Y, X = 3, 2, 2, 3, 6, 6
    loop_indices: List[Dict[str, int]] = []
    frames: List[np.ndarray] = []
    for t in range(T):
        for p in range(P):
            for z in range(Z):
                for c in range(C):
                    loop_indices.append({"T": t, "P": p, "Z": z, "C": c})
                    frames.append(np.full((Y, X), 1000 * p + 100 * t + 10 * z + c + 1, dtype=np.uint16))

    fake_path = tmp_path / "multipoint_c_loop.nd2"
    fake_path.write_bytes(b"fake_nd2")

    import nd2

    monkeypatch.setattr(
        nd2,
        "ND2File",
        lambda _p: _FakeND2Handle(
            sizes={"T": T, "P": P, "Z": Z, "C": C, "Y": Y, "X": X},
            loop_indices=loop_indices,
            frames=frames,
        ),
    )

    ten = load_image(fake_path, position=0, z_policy="keep")
    assert tuple(ten.shape) == (T, Z, C, Y, X)
    for t in range(T):
        for z in range(Z):
            for c in range(C):
                expected = float(100 * t + 10 * z + c + 1)
                assert float(ten[t, z, c, 0, 0]) == pytest.approx(expected)


def test_multipoint_nd2_aborted_trailing_timepoint_truncates_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 4: Aborted trailing timepoint (missing final z/c frame) truncates T with warning."""
    T, P, Z, C, Y, X = 4, 2, 2, 2, 6, 6
    loop_indices: List[Dict[str, int]] = []
    frames: List[np.ndarray] = []
    for t in range(T):
        for p in range(P):
            for z in range(Z):
                # Abort acquisition before z=1 of final timepoint t=3
                if t == T - 1 and z == Z - 1:
                    continue
                loop_indices.append({"T": t, "P": p, "Z": z})
                fr = np.zeros((C, Y, X), dtype=np.uint16)
                for c in range(C):
                    fr[c] = 500 * p + 50 * t + 10 * z + c + 1
                frames.append(fr)

    fake_path = tmp_path / "aborted.nd2"
    fake_path.write_bytes(b"fake_nd2")

    import nd2

    monkeypatch.setattr(
        nd2,
        "ND2File",
        lambda _p: _FakeND2Handle(
            sizes={"T": T, "P": P, "Z": Z, "C": C, "Y": Y, "X": X},
            loop_indices=loop_indices,
            frames=frames,
        ),
    )

    with MovieStream(fake_path, position=1) as stream:
        assert stream.metadata.sizes["T"] == 3
        assert any("Incomplete/aborted ND2" in w for w in stream.metadata.warnings)
        ten = stream.to_tensor(z_policy="keep")
    assert tuple(ten.shape) == (3, Z, C, Y, X)
    assert float(ten[2, 1, 1, 0, 0]) == pytest.approx(float(500 * 1 + 50 * 2 + 10 * 1 + 1 + 1))


def test_axes_to_tzcyx_np_squeezes_p1_and_rejects_p_gt_1() -> None:
    arr_p1 = np.zeros((5, 1, 2, 8, 8), dtype=np.float32)
    out = _axes_to_tzcyx_np(arr_p1, "TPCYX")
    assert out.shape == (5, 1, 2, 8, 8)

    arr_p3 = np.zeros((5, 3, 2, 8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match=r"Un-sliced multipoint axis 'P' \(size=3\)"):
        _axes_to_tzcyx_np(arr_p3, "TPCYX")


# =========================================================================
# 1.3 MCP validation, output_mode="tables" cleanup, and packaging hygiene
# =========================================================================


def test_mcp_validate_all_7_canonical_example_workflows_and_schema() -> None:
    """MCP validate_pipeline_toml succeeds on every canonical starter TOML in examples/workflows/."""
    gen_tool = next(t for t in TOOLS_SPEC if t["name"] == "generate_workflow_toml")
    preset_desc = gen_tool["inputSchema"]["properties"]["preset"]["description"]
    for preset in BASE_WORKFLOW_PRESETS:
        assert preset["id"] in preset_desc

    wf_dir = REPO_ROOT / "examples" / "workflows"
    tomls = sorted(wf_dir.glob("*.toml"))
    assert {p.name for p in tomls} == {f"{p['id']}.toml" for p in BASE_WORKFLOW_PRESETS}
    for tfp in tomls:
        res = _call_tool("validate_pipeline_toml", {"config_path": str(tfp)})
        assert res["valid"] is True, f"MCP validation failed on {tfp.name}"
        assert len(res["jobs"]) >= 2


def test_output_mode_tables_with_trailing_custom_stage_leaves_no_zarr(tmp_path: Path) -> None:
    """output_mode='tables' paired with a trailing dataset-level stage leaves zero .zarr dirs in output."""
    T, H, W = 64, 24, 24
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    rng = np.random.default_rng(11)
    mov = 150.0 + rng.normal(0.0, 1.0, size=(T, 2, H, W)).astype(np.float32)
    masks = np.zeros((H, W), dtype=np.uint16)
    masks[4:12, 4:12] = 1
    masks[14:22, 14:22] = 2
    mov[:, 0, 4:12, 4:12] += 35.0 * np.cos(2.0 * np.pi * 0.04 * t)[:, None, None]
    mov[:, 1, 4:12, 4:12] += 20.0 * np.cos(2.0 * np.pi * 0.04 * t)[:, None, None]
    mov[:, 0, 14:22, 14:22] += 35.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]
    mov[:, 1, 14:22, 14:22] += 20.0 * np.cos(2.0 * np.pi * 0.05 * t)[:, None, None]

    img_p = tmp_path / "synth_tbl.ome.tif"
    msk_p = tmp_path / "synth_tbl_masks.tif"
    tifffile.imwrite(
        str(img_p),
        np.clip(mov, 0, 65535).astype(np.uint16),
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": dt_s, "TimeIncrementUnit": "s"},
    )
    tifffile.imwrite(str(msk_p), masks)

    hook_p = tmp_path / "summary_hook.py"
    hook_p.write_text(
        """
import pandas as pd

def summarize(stores, output=None):
    return pd.DataFrame([{"n_stores": len(stores or []), "tag": "tables_ok"}])
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "tables_out"
    cfg_p = tmp_path / "tables_custom.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_p}"
masks = "{msk_p}"
output = "{out_dir}"
output_mode = "tables"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
lock_in = true

[[jobs]]
type = "custom"
callable = "{hook_p}:summarize"
table_name = "cohort_hook_summary"
""",
        encoding="utf-8",
    )

    run_pipeline(cfg_p)

    # Zero .zarr stores remain in output, while flat tables were persisted cleanly
    assert list(out_dir.glob("*.zarr")) == []
    fft_tbls = list(out_dir.glob("synth_tbl_fft_cells.*"))
    hook_tbls = list(out_dir.glob("cohort_hook_summary.*"))
    assert len(fft_tbls) == 1
    assert len(hook_tbls) == 1
    hook_df = load_dataframe_safely(hook_tbls[0])
    assert int(hook_df.iloc[0]["n_stores"]) == 1
    assert str(hook_df.iloc[0]["tag"]) == "tables_ok"


def test_environment_ymls_bom_free_and_modern_pip_torch() -> None:
    """environment_*.yml files have no UTF-8 BOM, no deprecated pytorch conda channel, and no OpenMP/MKL conflicts."""
    for fname in ("environment_cuda.yml", "environment_cpu.yml"):
        raw = (REPO_ROOT / fname).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {fname}"
        txt = raw.decode("utf-8")
        non_comment = "\n".join(
            ln for ln in txt.splitlines() if not ln.lstrip().startswith("#")
        ).lower()
        assert "\n  - pytorch\n" not in non_comment
        assert "pytorch-cuda=" not in non_comment
        assert "intel-openmp" not in non_comment
        assert "llvm-openmp" not in non_comment
        assert "mkl" not in non_comment


def test_relocated_steady_state_fft_lock_in_toml_validates_without_duplicate_vocoder() -> None:
    moved = REPO_ROOT / "examples" / "fft" / "steady_state_fft_lock_in.toml"
    assert moved.exists()
    assert not (REPO_ROOT / "examples" / "workflows" / "steady_state_fft_lock_in.toml").exists()
    cfg = load_job_config(moved)
    types = [str(j["type"]).lower() for j in cfg["jobs"]]
    assert "vocoder" not in types
    assert "fft" in types and "segment_domains" in types
    assert types.index("fft") < types.index("segment_domains")


# =========================================================================
# 1.4 `cellstream doctor` diagnostic command
# =========================================================================


def test_cellstream_doctor_healthy() -> None:
    buf = io.StringIO()
    report = run_doctor(stream=buf)
    text = buf.getvalue()
    assert report["ok"] is True
    assert report["smoke_tensor_ok"] is True
    assert report["torch_version"] is not None
    assert "cellstream doctor" in text
    assert "1 KB tensor allocation" in text
    assert "zarr=" in text
    assert "nd2=" in text


def test_cellstream_doctor_windows_dll_oserror_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "torch":
            raise OSError("[WinError 126] Error loading 'fbgemm.dll' or one of its dependencies.")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)
    buf = io.StringIO()
    report = run_doctor(stream=buf)
    text = buf.getvalue()
    assert report["ok"] is False
    assert report["windows_dll_hint"] is True
    assert "Visual C++ Redistributable" in text
    assert "intel-openmp" in text
