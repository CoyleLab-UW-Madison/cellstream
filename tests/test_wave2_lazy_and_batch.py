"""
Wave 2 tests:
  2.1 PEP 562 lazy top-level imports & CLI startup < 0.25 s (`cellstream/__init__.py`).
  2.2 Cellpose-native mask discovery & loading (`_cp_masks.{tif,tiff,png}`, `_seg.npy`,
      `mask_pattern`, `include_glob`, `exclude_glob`, `recursive`).
  2.3 Production batch CLI/runner features: `--images/--masks/--output/--set`, `--shard`,
      `--skip-existing` (deleted-artifact rerun & config-hash invalidation), `--continue-on-error`,
      `dt_s`/`voxel_um`/`channel_names` overrides across mixed cohorts, multipoint `.nd2` fan-out,
      `batch_summary.csv`, `merge_tables`, and `sample_sheet`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from cellstream.io import (
    discover_image_and_mask_pairs,
    load_dataframe_safely,
    load_image,
    load_masks,
    load_masks_optional,
)
from cellstream.runner import (
    BatchPipelineError,
    parse_set_override,
    parse_shard_spec,
    run_pipeline,
)


def _make_synth_osc_movie(
    T: int = 64,
    H: int = 24,
    W: int = 24,
    dt_s: float = 2.0,
    freq_hz: float = 0.045,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(T, dtype=np.float32) * dt_s
    rng = np.random.default_rng(seed)
    mov = 200.0 + rng.normal(0.0, 1.0, size=(T, 2, H, W)).astype(np.float32)
    masks = np.zeros((H, W), dtype=np.uint16)
    masks[3:11, 3:11] = 1
    masks[13:21, 13:21] = 2
    mov[:, 0, 3:11, 3:11] += 40.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None, None]
    mov[:, 1, 3:11, 3:11] += 25.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None, None]
    mov[:, 0, 13:21, 13:21] += 40.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None, None]
    mov[:, 1, 13:21, 13:21] += 25.0 * np.cos(2.0 * np.pi * freq_hz * t)[:, None, None]
    return np.clip(mov, 0, 65535).astype(np.uint16), masks


# =========================================================================
# 2.1 PEP 562 lazy top-level imports & CLI startup < 0.25 s
# =========================================================================


def test_pep562_lazy_import_and_cli_help_under_250ms(tmp_path: Path) -> None:
    """`import cellstream` and `cellstream --help` both complete in < 0.25 s without loading torch."""
    t0 = time.perf_counter()
    res_imp = subprocess.run(
        [
            sys.executable,
            "-c",
            "import cellstream, sys; assert cellstream.__file__.endswith('__init__.py'); assert 'torch' not in sys.modules",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    dt_imp = time.perf_counter() - t0
    assert res_imp.returncode == 0
    assert dt_imp < 0.25, f"`import cellstream` took {dt_imp:.3f}s (expected < 0.25s)"

    t1 = time.perf_counter()
    res_cli = subprocess.run(
        [sys.executable, "-m", "cellstream.cli", "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    dt_cli = time.perf_counter() - t1
    assert "doctor" in res_cli.stdout and "run" in res_cli.stdout
    assert dt_cli < 0.25, f"`cellstream --help` took {dt_cli:.3f}s (expected < 0.25s)"


def test_pep562_wildcard_import_and_dir_preserve_all_exports(tmp_path: Path) -> None:
    """`from cellstream import *`, `dir(cellstream)`, and `_COMPAT_EXPORTS` work cleanly."""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import cellstream as cs\n"
                "d = dir(cs)\n"
                "for sym in cs.__all__:\n"
                "    assert sym in d, f'missing {sym} from dir()'\n"
                "ns = {}\n"
                "exec('from cellstream import *', ns)\n"
                "assert len(cs.__all__) >= 100\n"
                "assert callable(ns['load_image']) and callable(ns['run_pipeline'])\n"
                "assert cs.EpochSpec is not None\n"
            ),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


# =========================================================================
# 2.2 Cellpose-native mask discovery & loading
# =========================================================================


def test_cellpose_mask_loading_seg_npy_and_png(tmp_path: Path) -> None:
    """`load_masks` and `load_masks_optional` unwrap Cellpose `_seg.npy` dicts and integer `.png` masks."""
    lbl_u8 = np.zeros((16, 16), dtype=np.uint8)
    lbl_u8[2:7, 2:7] = 1
    lbl_u8[9:14, 9:14] = 7

    lbl_u16 = np.zeros((16, 16), dtype=np.uint16)
    lbl_u16[1:5, 1:5] = 300
    lbl_u16[6:10, 6:10] = 1024

    # 1. Cellpose *_seg.npy pickled dict
    seg_p = tmp_path / "fov1_seg.npy"
    np.save(str(seg_p), {"masks": lbl_u16, "outlines": np.zeros_like(lbl_u16), "filename": "fov1.tif"})
    t_seg = load_masks(seg_p)
    assert tuple(t_seg.shape) == (16, 16)
    assert int(t_seg[2, 2]) == 300 and int(t_seg[7, 7]) == 1024
    t_seg_opt = load_masks_optional(seg_p)
    assert t_seg_opt is not None and int(t_seg_opt[7, 7]) == 1024

    # 2. Missing "masks" key in dict .npy gives a clean error
    bad_seg = tmp_path / "bad_seg.npy"
    np.save(str(bad_seg), {"outlines": lbl_u8})
    with pytest.raises(ValueError, match="missing required key 'masks'"):
        load_masks(bad_seg)

    # 3. 8-bit and 16-bit integer PNG masks preserve exact integer cell IDs (not float-scaled)
    png8 = tmp_path / "fov1_cp_masks.png"
    Image.fromarray(lbl_u8).save(png8)
    t_p8 = load_masks(png8)
    assert int(t_p8[3, 3]) == 1 and int(t_p8[10, 10]) == 7

    png16 = tmp_path / "fov2_cp_masks.png"
    Image.fromarray(lbl_u16).save(png16)
    t_p16 = load_masks(png16)
    assert int(t_p16[2, 2]) == 300 and int(t_p16[7, 7]) == 1024


def test_discover_cellpose_masks_patterns_globs_and_recursive(tmp_path: Path) -> None:
    """Discovery recognizes `_cp_masks.*`, `_seg.npy`, `mask_pattern`, globs, and recursive folders."""
    img_dir = tmp_path / "data"
    sub_a = img_dir / "well_A"
    sub_b = img_dir / "well_B"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    dummy = np.zeros((4, 2, 8, 8), dtype=np.uint16)
    tifffile.imwrite(str(sub_a / "fov_01.tif"), dummy)
    tifffile.imwrite(str(sub_a / "fov_01_cp_masks.tif"), np.ones((8, 8), dtype=np.uint16))  # same dir!
    tifffile.imwrite(str(sub_a / "fov_test_skip.tif"), dummy)
    tifffile.imwrite(str(sub_b / "fov_02.tif"), dummy)
    np.save(str(sub_b / "fov_02_seg.npy"), {"masks": np.ones((8, 8), dtype=np.uint16)})

    # Recursive discovery + exclude_glob + Cellpose masks living right alongside images
    pairs = discover_image_and_mask_pairs(
        img_dir,
        masks_directory=img_dir,
        include_glob="fov_*.tif",
        exclude_glob="*test*",
        recursive=True,
    )
    assert [p.name for p, _ in pairs] == ["fov_01.tif", "fov_02.tif"]
    assert pairs[0][1] is not None and pairs[0][1].name == "fov_01_cp_masks.tif"
    assert pairs[1][1] is not None and pairs[1][1].name == "fov_02_seg.npy"

    # Explicit mask_pattern takes priority
    custom_msk = sub_a / "fov_01_custom_lbl.png"
    Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(custom_msk)
    pairs_pat = discover_image_and_mask_pairs(
        sub_a,
        masks_directory=sub_a,
        mask_pattern="{stem}_custom_lbl.png",
        exclude_glob="*test*",
    )
    assert len(pairs_pat) == 1
    assert pairs_pat[0][1] == custom_msk


# =========================================================================
# 2.3 Production batch CLI/runner: overrides, sharding, resume, fault isolation,
#     metadata overrides, multipoint fan-out, and cohort merging
# =========================================================================


def test_parse_set_and_shard_helpers() -> None:
    assert parse_set_override("dt_s=2.0") == ("dt_s", 2.0)
    assert parse_set_override("use_gpu=false") == ("use_gpu", False)
    assert parse_set_override('channel_names=["MinD", "MinE"]') == ("channel_names", ["MinD", "MinE"])
    assert parse_set_override("fft.phase_mode=in_phase") == ("fft.phase_mode", "in_phase")
    assert parse_shard_spec("1/4") == (1, 4)
    with pytest.raises(ValueError, match="INDEX must satisfy"):
        parse_shard_spec("4/4")
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_set_override("bad_override")


def test_cli_overrides_sharding_and_skip_existing_lifecycle(tmp_path: Path) -> None:
    """Tests --images/--masks/--output/--set, --shard, and --skip-existing (deleted artifact & hash invalidation)."""
    img_dir = tmp_path / "plate_imgs"
    msk_dir = tmp_path / "plate_masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    for idx, name in enumerate(["fov_a", "fov_b", "fov_c"]):
        mov, msk = _make_synth_osc_movie(seed=10 + idx)
        tifffile.imwrite(
            str(img_dir / f"{name}.ome.tif"),
            mov,
            ome=True,
            metadata={"axes": "TCYX", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
        )
        # Mix Cellpose mask formats across the batch
        if idx == 0:
            Image.fromarray(msk.astype(np.uint16)).save(msk_dir / f"{name}_cp_masks.png")
        elif idx == 1:
            np.save(str(msk_dir / f"{name}_seg.npy"), {"masks": msk})
        else:
            tifffile.imwrite(str(msk_dir / f"{name}_cp_masks.tif"), msk)

    # Reusable lab protocol with placeholder paths
    proto_toml = tmp_path / "lab_protocol.toml"
    proto_toml.write_text(
        """
[defaults]
images = "./placeholder_imgs"
output = "./placeholder_out"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
lock_in = true
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "batch_out"

    # 1. Shard 0/2 runs sorted items 0 and 2 (`fov_a`, `fov_c`); shard 1/2 runs item 1 (`fov_b`)
    run_pipeline(
        proto_toml,
        images=img_dir,
        masks=msk_dir,
        output=out_dir,
        set_overrides=["fft.min_freq_mhz=22.0"],
        shard="0/2",
    )
    sum0 = pd.read_csv(out_dir / "batch_summary.csv")
    assert list(sum0["movie_stem"]) == ["fov_a", "fov_c"]
    assert list(sum0["status"]) == ["ok", "ok"]
    assert (out_dir / ".cellstream_state" / "fov_a.done.json").exists()
    assert not (out_dir / "fov_b.zarr").exists()

    run_pipeline(
        proto_toml,
        images=img_dir,
        masks=msk_dir,
        output=out_dir,
        set_overrides=["fft.min_freq_mhz=22.0"],
        shard="1/2",
    )
    assert (out_dir / "fov_b.zarr").exists()

    # 2. Full rerun with --skip-existing skips all 3 movies
    run_pipeline(
        proto_toml,
        images=img_dir,
        masks=msk_dir,
        output=out_dir,
        set_overrides=["fft.min_freq_mhz=22.0"],
        skip_existing=True,
    )
    sum_skip = pd.read_csv(out_dir / "batch_summary.csv")
    assert list(sum_skip["status"]) == ["skipped", "skipped", "skipped"]

    # 3. Deleting one primary artifact (`fov_b_fft_cells.parquet`) forces ONLY `fov_b` to rerun!
    for f in out_dir.glob("fov_b_fft_cells.*"):
        f.unlink()
    run_pipeline(
        proto_toml,
        images=img_dir,
        masks=msk_dir,
        output=out_dir,
        set_overrides=["fft.min_freq_mhz=22.0"],
        skip_existing=True,
    )
    sum_resumed = pd.read_csv(out_dir / "batch_summary.csv")
    status_map = dict(zip(sum_resumed["movie_stem"], sum_resumed["status"]))
    assert status_map == {"fov_a": "skipped", "fov_b": "ok", "fov_c": "skipped"}
    assert list(out_dir.glob("fov_b_fft_cells.*"))

    # 4. Changing config via `--set` invalidates config SHA256 -> reruns all 3
    run_pipeline(
        proto_toml,
        images=img_dir,
        masks=msk_dir,
        output=out_dir,
        set_overrides=["fft.min_freq_mhz=25.0"],
        skip_existing=True,
    )
    sum_invalid = pd.read_csv(out_dir / "batch_summary.csv")
    assert list(sum_invalid["status"]) == ["ok", "ok", "ok"]


def test_continue_on_error_isolates_corrupt_movie_and_exits_nonzero(tmp_path: Path) -> None:
    """`--continue-on-error` finishes healthy movies, logs failure in batch_summary.csv, and raises BatchPipelineError."""
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    mov, msk = _make_synth_osc_movie(seed=3)
    tifffile.imwrite(
        str(img_dir / "good_movie.ome.tif"),
        mov,
        ome=True,
        metadata={"axes": "TCYX", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
    )
    tifffile.imwrite(str(msk_dir / "good_movie_masks.tif"), msk)
    (img_dir / "corrupt_movie.tif").write_bytes(b"NOT_A_VALID_TIFF_PAYLOAD")

    out_dir = tmp_path / "out"
    cfg_p = tmp_path / "batch_err.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_dir}"
output_mode = "tables"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
""",
        encoding="utf-8",
    )

    with pytest.raises(BatchPipelineError, match=r"1/2 failed"):
        run_pipeline(cfg_p, continue_on_error=True)

    summary = pd.read_csv(out_dir / "batch_summary.csv")
    smap = dict(zip(summary["movie_stem"], summary["status"]))
    assert smap == {"corrupt_movie": "failed", "good_movie": "ok"}
    err_row = summary.loc[summary["movie_stem"] == "corrupt_movie"].iloc[0]
    assert isinstance(err_row["error"], str) and len(err_row["error"]) > 0
    assert list(out_dir.glob("good_movie_fft_cells.*"))


def test_metadata_overrides_mixed_cohort_merge_and_sample_sheet(tmp_path: Path) -> None:
    """`dt_s`, `voxel_um`, and `channel_names` unify stripped-header TIFF + OME-TIFF cohorts and left-join `sample_sheet`."""
    img_dir = tmp_path / "mixed"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    mov_a, msk_a = _make_synth_osc_movie(dt_s=2.0, freq_hz=0.045, seed=21)
    mov_b, msk_b = _make_synth_osc_movie(dt_s=2.0, freq_hz=0.045, seed=22)

    # Movie A: OME-TIFF with different original channel names ("Orig0", "Orig1")
    tifffile.imwrite(
        str(img_dir / "well_A1.ome.tif"),
        mov_a,
        ome=True,
        metadata={
            "axes": "TCYX",
            "TimeIncrement": 1.0,  # deliberately wrong header to verify dt_s override wins
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["Orig0", "Orig1"]},
        },
    )
    tifffile.imwrite(str(msk_dir / "well_A1_masks.tif"), msk_a)

    # Movie B: Stripped-header Fiji/ImageJ TIFF (TCYX shape, no dt_s, no voxel_um, no channel names)
    tifffile.imwrite(str(img_dir / "well_B1.tif"), mov_b, imagej=True, metadata={"axes": "TCYX"})
    tifffile.imwrite(str(msk_dir / "well_B1_masks.tif"), msk_b)

    sheet_p = tmp_path / "conditions.csv"
    sheet_p.write_text(
        "movie_stem,condition,dose_nm\n"
        "well_A1,vehicle,0\n"
        "well_B1,agonist,100\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "cohort_out"
    cfg_p = tmp_path / "cohort.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_dir}"
output_mode = "tables"
carrier_channel = 0
dt_s = 2.0
voxel_um = [0.65, 0.65]
channel_names = ["MinD", "Reporter"]
merge_tables = true
sample_sheet = "conditions.csv"
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 20.0
max_freq_mhz = 80.0
vocoder = true
lock_in = true
""",
        encoding="utf-8",
    )

    run_pipeline(cfg_p)

    cohort_p = next(out_dir.glob("cohort_cells.*"))
    cohort = load_dataframe_safely(cohort_p)
    assert set(cohort["movie_stem"]) == {"well_A1", "well_B1"}
    assert set(cohort["condition"]) == {"vehicle", "agonist"}
    assert set(cohort["dose_nm"]) == {0, 100}
    # Identical channel-named columns across both OME and stripped TIFF
    freq_cols = [c for c in cohort.columns if c.startswith("MinD_") and "freq" in c]
    assert freq_cols, f"Expected MinD_* frequency columns, got {list(cohort.columns)}"
    assert cohort[freq_cols[0]].notna().all()
    # Both movies resolve to ~45 mHz under overridden dt_s = 2.0s
    assert float(cohort[freq_cols[0]].median()) == pytest.approx(45.0, abs=3.0)

    # Mismatched channel_names length raises clear ValueError
    with pytest.raises(ValueError, match=r"channel_names override has length 3.*C=2"):
        load_image(img_dir / "well_B1.tif", channel_names=["A", "B", "C"])


def test_multipoint_nd2_batch_fanout_and_cohort_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Folder batch mode automatically fans out multipoint `.nd2` (`P=2`) into `_pos000` & `_pos001`."""
    T, P, C, H, W = 64, 2, 2, 24, 24
    dt_s = 2.0
    mov0, msk0 = _make_synth_osc_movie(T=T, H=H, W=W, dt_s=dt_s, freq_hz=0.030, seed=31)
    mov1, msk1 = _make_synth_osc_movie(T=T, H=H, W=W, dt_s=dt_s, freq_hz=0.055, seed=32)

    loop_indices: List[Dict[str, int]] = []
    frames: List[np.ndarray] = []
    for t_i in range(T):
        for p_i, mov in enumerate((mov0, mov1)):
            loop_indices.append({"T": t_i, "P": p_i})
            frames.append(mov[t_i])

    class _MockMultipointND2:
        def __init__(self, _path: str) -> None:
            self.sizes = {"T": T, "P": P, "C": C, "Y": H, "X": W}
            self.shape = (T, P, C, H, W)
            self.dtype = np.dtype("uint16")
            self.loop_indices = tuple(loop_indices)
            self.metadata = SimpleNamespace(channels=[])
            self.text_info: Dict[str, Any] = {}

        def __enter__(self) -> "_MockMultipointND2":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def close(self) -> None:
            return None

        def voxel_size(self) -> Any:
            return SimpleNamespace(x=0.65, y=0.65, z=None)

        def events(self, orient: str = "records") -> List[Dict[str, Any]]:
            return []

        def frame_metadata(self, idx: int) -> Any:
            entry = self.loop_indices[int(idx)]
            t_i = int(entry["T"])
            p_i = int(entry["P"])
            return SimpleNamespace(
                channels=[
                    SimpleNamespace(
                        time=SimpleNamespace(relativeTimeMs=float(t_i * dt_s * 1000.0)),
                        position=SimpleNamespace(
                            stagePositionUm=SimpleNamespace(x=100.0 * p_i, y=200.0 * p_i, z=0.0),
                            name=f"Pos_{p_i}",
                        ),
                    )
                ]
            )

        def read_frame(self, idx: int) -> np.ndarray:
            return frames[int(idx)]

    import nd2

    monkeypatch.setattr(nd2, "ND2File", _MockMultipointND2)

    img_dir = tmp_path / "nd2_plate"
    msk_dir = tmp_path / "nd2_masks"
    img_dir.mkdir()
    msk_dir.mkdir()
    (img_dir / "plate1.nd2").write_bytes(b"fake_multipoint_nd2")
    Image.fromarray(msk0.astype(np.uint16)).save(msk_dir / "plate1_pos000_cp_masks.png")
    np.save(str(msk_dir / "plate1_pos001_seg.npy"), {"masks": msk1})

    out_dir = tmp_path / "nd2_out"
    cfg_p = tmp_path / "mp_batch.toml"
    cfg_p.write_text(
        f"""
[defaults]
images = "{img_dir}"
masks = "{msk_dir}"
output = "{out_dir}"
output_mode = "tables"
carrier_channel = 0
channel_names = ["MinD", "MinE"]
split_positions = true
merge_tables = true
use_gpu = false

[[jobs]]
type = "fft"
min_freq_mhz = 15.0
max_freq_mhz = 80.0
vocoder = true
""",
        encoding="utf-8",
    )

    run_pipeline(cfg_p)

    summary = pd.read_csv(out_dir / "batch_summary.csv")
    assert list(summary["movie_stem"]) == ["plate1_pos000", "plate1_pos001"]
    assert list(summary["position"]) == [0, 1]
    assert list(summary["status"]) == ["ok", "ok"]

    cohort = load_dataframe_safely(next(out_dir.glob("cohort_cells.*")))
    assert set(cohort["movie_stem"]) == {"plate1_pos000", "plate1_pos001"}
    fcol = next(c for c in cohort.columns if c.startswith("MinD_") and "freq" in c)
    f_pos0 = float(cohort.loc[cohort["position"] == 0, fcol].median())
    f_pos1 = float(cohort.loc[cohort["position"] == 1, fcol].median())
    assert f_pos0 == pytest.approx(30.0, abs=3.0)
    assert f_pos1 == pytest.approx(55.0, abs=3.0)
