"""
Wave 4B.1 regression tests:
- Unified 2D/3D Phase Vocoder core (`type = "vocoder"` and `type = "fft"` with `vocoder = true`)
- Map reuse in `segment_domains`, `segment_fm_barcodes`, and `process_image_cellstreams` (zero redundant vocoder runs)
- True mean + circular phase statistics in `_build_and_save_domain_table`
- Canonical v0.3.0 `/tables/cells` schema (zero duplicate `cells` + `fft_cells`)
- `resolve_column_alias`, `to_legacy_columns`, and `read_cell_table` legacy Zarr roundtrip
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
import zarr

import cellstream as cs
from cellstream.io import (
    CANONICAL_SCHEMA_VERSION,
    create_zarr_array,
    load_dataframe_safely,
    memory_zarr_session,
    read_cell_table,
    read_dataframe_from_zarr_group,
    resolve_column_alias,
    sanitize_channel_names,
    to_legacy_columns,
    write_dataframe_to_zarr_group,
)
from cellstream.manifolds import apply_manifold_demodulation, fit_reference_manifold
from cellstream.metadata import AcquisitionMetadata
from cellstream.stages.registry import _build_and_save_domain_table
from cellstream.workflows.stemcell_manifold import compute_spatial_coherence_and_geometry


def _make_2ch_osc_movie(T: int = 80, H: int = 24, W: int = 24, dt_s: float = 2.0):
    t = np.arange(T, dtype=np.float32) * dt_s
    rng = np.random.default_rng(77)
    mov = rng.normal(0.0, 0.08, size=(T, 2, H, W)).astype(np.float32) + 120.0
    masks = np.zeros((H, W), dtype=np.int32)
    masks[2:10, 2:10] = 1
    masks[13:21, 13:21] = 2

    # Cell 1: 30 mHz; Cell 2: 52 mHz
    sig1_c0 = 12.0 * np.cos(2.0 * np.pi * 0.030 * t)
    sig1_c1 = 6.0 * np.cos(2.0 * np.pi * 0.030 * t - 0.5)
    sig2_c0 = 12.0 * np.cos(2.0 * np.pi * 0.052 * t)
    sig2_c1 = 6.0 * np.cos(2.0 * np.pi * 0.052 * t + 0.4)

    mov[:, 0, 2:10, 2:10] += sig1_c0[:, None, None]
    mov[:, 1, 2:10, 2:10] += sig1_c1[:, None, None]
    mov[:, 0, 13:21, 13:21] += sig2_c0[:, None, None]
    mov[:, 1, 13:21, 13:21] += sig2_c1[:, None, None]

    meta = AcquisitionMetadata(
        source_path="synth_4b1.tif",
        format="tiff",
        raw_axes="TCYX",
        raw_shape=(T, 2, H, W),
        sizes={"T": T, "C": 2, "Y": H, "X": W},
        dtype="float32",
        dt_s=dt_s,
        fs_hz=1.0 / dt_s,
        channel_names=["MinD", "MinE"],
    )
    return mov, masks, meta


def test_sanitize_channel_names_and_canonical_legacy_roundtrip():
    assert sanitize_channel_names(["MinD", "MinE"], 2) == ["MinD", "MinE"]
    assert sanitize_channel_names(["GFP (488)", "RFP (561)"], 2) == ["GFP_488", "RFP_561"]
    assert sanitize_channel_names(["GFP", "GFP"], 2) == ["ch0", "ch1"]
    assert sanitize_channel_names(["Channel 0", "Channel 1"], 2) == ["ch0", "ch1"]
    assert sanitize_channel_names(None, 3) == ["ch0", "ch1", "ch2"]

    mov, masks, meta = _make_2ch_osc_movie()
    df_v3 = cs.fft.process_image_cellstreams(
        cs.CellStreamTensor(mov, metadata=meta),
        masks=masks,
        carrier_index=0,
        vocoder=True,
        lock_in=True,
        min_freq_mhz=12.0,
        max_freq_mhz=90.0,
        image_filename="fov_roundtrip.tif",
    )
    assert df_v3.attrs.get("schema_version") == CANONICAL_SCHEMA_VERSION
    expected_v3 = {
        "movie_stem",
        "source_file",
        "cell_id",
        "carrier_channel",
        "carrier_freq_mhz",
        "carrier_z_score",
        "carrier_amp",
        "MinD_mean_adu",
        "MinD_freq_mhz",
        "MinD_z_score",
        "MinD_amp",
        "MinD_phase_rad",
        "MinE_lock_in",
        "MinE_lock_in_x",
        "MinE_lock_in_y",
        "MinE_lock_in_phase_rad",
        "MinE_lock_in_z",
        "MinE_lock_in_coupling_pct",
    }
    assert expected_v3 <= set(df_v3.columns)

    # Opt-in legacy conversion + bidirectional alias resolution
    df_v2 = to_legacy_columns(df_v3)
    assert "freq_mhz_mean" in df_v2.columns
    assert "MinD_frequencies_mhz_mean" in df_v2.columns
    assert "MinD_levels_mean" in df_v2.columns
    assert "MinD_queried_z_score_mean" in df_v2.columns
    assert "MinE_lock_in_mean" in df_v2.columns
    assert "MinE_lock_in_phase_mean" in df_v2.columns

    # Canonical names resolve cleanly on legacy DataFrame
    assert resolve_column_alias(df_v2, "carrier_freq_mhz") == "freq_mhz_mean"
    assert resolve_column_alias(df_v2, "carrier_z_score") == "z_score_mean"
    assert resolve_column_alias(df_v2, "carrier_amp") == "amp_phys_mean"
    assert resolve_column_alias(df_v2, "MinD_mean_adu") == "MinD_levels_mean"
    assert resolve_column_alias(df_v2, "MinD_freq_mhz") == "MinD_frequencies_mhz_mean"
    assert resolve_column_alias(df_v2, "MinE_lock_in") == "MinE_lock_in_mean"
    assert resolve_column_alias(df_v2, "lock_in_z", channel=1) == "MinE_lock_in_z_mean"

    # Legacy names also resolve cleanly on canonical v0.3 DataFrame
    assert resolve_column_alias(df_v3, "freq_mhz_mean") == "carrier_freq_mhz"
    assert resolve_column_alias(df_v3, "MinD_frequencies_mhz_mean") == "MinD_freq_mhz"
    assert resolve_column_alias(df_v3, "MinE_lock_in_mean") == "MinE_lock_in"


def test_domain_table_uses_true_mean_and_circular_phase_statistics(tmp_path: Path):
    """`_build_and_save_domain_table` computes true arithmetic means and circular phase means across ±180°."""
    H, W = 10, 10
    masks = np.zeros((H, W), dtype=np.int32)
    masks[1:6, 1:6] = 1  # 25 pixels

    # Skewed frequency array inside cell 1: 20 pixels at 20 mHz + 5 pixels at 50 mHz -> median=20, true mean=26.0!
    freq_c0 = np.full((H, W), 20.0, dtype=np.float32)
    freq_c0[1, 1:6] = 50.0
    freq_arr = np.stack([freq_c0, freq_c0], axis=0)
    z_arr = np.full((2, H, W), 10.0, dtype=np.float32)
    amp_arr = np.full((2, H, W), 5.0, dtype=np.float32)

    # Phase straddling ±180°: 12 pixels at +175° and 13 pixels at -175° -> linear mean ≈ -7°, circular mean ≈ ±180°!
    dphi_c1 = np.full((H, W), 175.0, dtype=np.float32)
    dphi_c1[3:6, 1:6] = -175.0  # 15 pixels at -175°, 10 pixels at +175°
    dphi_arr = np.stack([np.zeros((H, W), dtype=np.float32), dphi_c1], axis=0)

    ts = torch.full((8, 2, H, W), 100.0, dtype=torch.float32)
    ts[:, 1] = 200.0
    meta = AcquisitionMetadata(
        source_path="skewed_phase.tif",
        format="tiff",
        raw_axes="TCYX",
        raw_shape=(8, 2, H, W),
        sizes={"T": 8, "C": 2, "Y": H, "X": W},
        dtype="float32",
        dt_s=1.0,
        fs_hz=1.0,
        channel_names=["MinD", "MinE"],
    )

    vp = tmp_path / "skewed_phase.zarr"
    with memory_zarr_session(vp, persist_sidecars=False) as root:
        vg = root.require_group("vocoder")
        create_zarr_array(vg, name="freq_mhz", data=freq_arr, overwrite=True)
        create_zarr_array(vg, name="z_score", data=z_arr, overwrite=True)
        create_zarr_array(vg, name="amp_phys", data=amp_arr, overwrite=True)
        create_zarr_array(vg, name="dphi_deg", data=dphi_arr, overwrite=True)

        df = _build_and_save_domain_table(vp, root, ts, masks, meta, d_channel=0, e_channel=1)
        assert len(df) == 1
        row = df.iloc[0]
        # True arithmetic mean = (20*20 + 5*50) / 25 = 26.0 (NOT median 20.0)
        assert float(row["carrier_freq_mhz"]) == pytest.approx(26.0, abs=1e-4)
        assert float(row["MinD_freq_mhz"]) == pytest.approx(26.0, abs=1e-4)
        # Circular phase mean across +175° / -175° must sit near ±pi rad (NOT near 0 rad)
        ph_rad = float(row["MinE_phase_rad"])
        assert abs(abs(ph_rad) - math.pi) < 0.15
        assert "cells" in root["tables"]


def test_vocoder_map_reuse_eliminates_redundant_computation():
    """Passing `vocoder_features` to `segment_fm_barcodes` and `process_image_cellstreams` calls vocoder only once."""
    mov, masks, meta = _make_2ch_osc_movie()
    img_t = cs.CellStreamTensor(mov, metadata=meta)

    voc_maps = cs.spectral.generate_vocoder_features(
        img_t,
        dt_s=2.0,
        min_freq_mhz=12.0,
        max_freq_mhz=90.0,
        carrier_channel=0,
        carrier_lock_outputs=True,
        metadata=meta,
    )

    with patch("cellstream.spectral.generate_vocoder_features", side_effect=AssertionError("Should NOT recompute vocoder!")):
        auto_masks = cs.segment_fm_barcodes(
            img_t,
            carrier_channel=0,
            min_freq_mhz=12.0,
            max_freq_mhz=90.0,
            vocoder_features=voc_maps,
            metadata=meta,
        )
        assert int(auto_masks.max()) >= 1
        df = cs.fft.process_image_cellstreams(
            img_t,
            masks=auto_masks,
            carrier_index=0,
            min_freq_mhz=12.0,
            max_freq_mhz=90.0,
            vocoder=True,
            vocoder_features=voc_maps,
            lock_in=True,
            metadata=meta,
        )
        assert "carrier_freq_mhz" in df.columns


def test_legacy_zarr_fft_cells_fallback_and_downstream_compatibility(tmp_path: Path):
    """Legacy v0.2 Zarr store with `/tables/fft_cells` and legacy columns loads into readers, manifolds, and coherence."""
    zp = tmp_path / "legacy_v02.zarr"
    root = zarr.open_group(str(zp), mode="w")
    df_legacy = pd.DataFrame(
        {
            "cell_id": [1, 2, 3, 4, 5],
            "centroid_y": [10.0, 20.0, 30.0, 40.0, 50.0],
            "centroid_x": [10.0, 15.0, 25.0, 35.0, 45.0],
            "D_mean": [100.0, 120.0, 140.0, 160.0, 180.0],
            "E_mean": [80.0, 150.0, 110.0, 220.0, 130.0],
            "log2_ED": [-0.32, 0.32, -0.35, 0.46, -0.47],
            "channel_0_frequencies_mhz_mean": [24.0, 28.0, 31.0, 35.0, 38.0],
            "channel_0_queried_z_score_mean": [9.0, 10.0, 11.0, 12.0, 13.0],
            "channel_0_levels_mean": [100.0, 120.0, 140.0, 160.0, 180.0],
        }
    )
    write_dataframe_to_zarr_group(root, "fft_cells", df_legacy)

    loaded = read_cell_table(root)
    assert loaded is not None and len(loaded) == 5

    # Both canonical (`carrier_freq_mhz`) and legacy (`freq_mhz_mean`) callers work seamlessly
    man = fit_reference_manifold(loaded, target_col="carrier_freq_mhz", bins=6)
    demod = apply_manifold_demodulation(loaded, man)
    assert "dF_manifold" in demod.columns

    coh = compute_spatial_coherence_and_geometry(demod, freq_col="carrier_freq_mhz", radius_um=40.0)
    assert "c_all" in coh.columns and np.isfinite(coh["c_all"]).any()


def test_unified_3d_vocoder_via_fft_stage_with_z_policy_keep(tmp_path: Path):
    """`type = "fft"` with `vocoder = true` and `z_policy = "keep"` on 5D data uses the unified 3D Phase Vocoder core."""
    T, Z, C, H, W = 32, 3, 2, 16, 16
    dt_s = 2.0
    t = np.arange(T, dtype=np.float32) * dt_s
    rng = np.random.default_rng(11)
    vol = rng.normal(0.0, 0.05, size=(T, Z, C, H, W)).astype(np.float32) + 80.0
    vol[:, :, 0, 3:11, 3:11] += 15.0 * np.cos(2.0 * np.pi * 0.045 * t)[:, None, None, None]

    img_p = tmp_path / "vol5d.tif"
    tifffile.imwrite(str(img_p), vol, imagej=True, metadata={"axes": "TZCYX", "finterval": dt_s})
    out_dir = tmp_path / "out3d"
    toml_p = tmp_path / "fft3d.toml"
    toml_p.write_text(
        f"""
[defaults]
images = "{img_p}"
output = "{out_dir}"
output_mode = "compact"
carrier_channel = 0
use_gpu = false

[[jobs]]
type = "ingest"
z_policy = "keep"

[[jobs]]
type = "fft"
vocoder = true
z_policy = "keep"
min_freq_mhz = 15.0
max_freq_mhz = 90.0

[[jobs]]
type = "segment_domains"
segment_method = "isofreq"
z_thresh = 3.0
min_voxels = 10
""",
        encoding="utf-8",
    )
    cs.run_pipeline(toml_p)
    root = zarr.open(str(out_dir / "vol5d.zarr"), mode="r")
    assert "vocoder" in root and "freq_mhz" in root
    assert root["freq_mhz"].ndim == 3  # 3D (Z, H, W) preserved!
    assert "masks_3d" in root
    assert "tables" in root and "cells" in root["tables"]
    df3d = read_dataframe_from_zarr_group(root["tables"]["cells"])
    assert df3d is not None and len(df3d) >= 1
    assert {"n_voxels", "centroid_z", "carrier_freq_mhz", "carrier_z_score"} <= set(df3d.columns)


def test_include_background_default_false_and_true_at_dataframe_boundary():
    """`extract_single_cell_data` preserves 0..max_label tensors while `create_dataframe` and `process_image_cellstreams` default to foreground-only (`include_background=False`)."""
    mov, masks, meta = _make_2ch_osc_movie(T=48, H=24, W=24, dt_s=2.0)
    img_t = cs.CellStreamTensor(mov, metadata=meta)

    # 1. `extract_single_cell_data` still returns 0..max_label (3 slots: 0, 1, 2)
    dummy_feats = {"queried_amplitude": torch.ones(2, 24, 24), "queried_z_score": torch.ones(2, 24, 24) * 5.0}
    sc = cs.extract_single_cell_data({"all": torch.from_numpy(masks)}, dummy_feats)
    assert sc["all"]["queried_amplitude"].shape == (2, 3)

    # 2. `create_dataframe` defaults to include_background=False -> [1, 2]
    df_fg = cs.create_dataframe(sc, channel_names=["MinD", "MinE"])
    assert list(df_fg["cell_id"]) == [1, 2]
    df_bg = cs.create_dataframe(sc, channel_names=["MinD", "MinE"], include_background=True)
    assert list(df_bg["cell_id"]) == [0, 1, 2]

    # 3. `process_image_cellstreams` defaults to include_background=False -> [1, 2], opt-in True -> [0, 1, 2]
    df_proc_fg = cs.fft.process_image_cellstreams(
        img_t, masks=masks, carrier_index=0, vocoder=True, min_freq_mhz=12.0, max_freq_mhz=90.0
    )
    assert list(df_proc_fg["cell_id"]) == [1, 2]
    df_proc_bg = cs.fft.process_image_cellstreams(
        img_t, masks=masks, carrier_index=0, vocoder=True, min_freq_mhz=12.0, max_freq_mhz=90.0, include_background=True
    )
    assert list(df_proc_bg["cell_id"]) == [0, 1, 2]

    # 4. `reshape_to_longform` parses canonical v0.3 columns cleanly
    long_df = cs.reshape_to_longform(df_proc_fg)
    assert {"channel", "feature", "stat", "mask_type", "value"} <= set(long_df.columns)
    assert "MinD" in set(long_df["channel"].dropna())
    assert "freq_mhz" in set(long_df["feature"].dropna())


def test_unified_vectorized_paint_masks_and_map_data_onto_mask():
    """`paint_masks_with_property` and `map_data_onto_mask` share one vectorized LUT core with `background=np.nan`."""
    mask = np.zeros((10, 10), dtype=np.int32)
    mask[1:4, 1:4] = 1
    mask[5:9, 5:9] = 4  # intentionally non-contiguous ID!
    mask[0, 9] = 7      # unmapped label -> should receive background fill

    prop_dict = {"cell_1": 25.5, 4: 42.25}
    painted_np = cs.paint_masks_with_property(mask, prop_dict)
    assert isinstance(painted_np, np.ndarray)
    assert painted_np.dtype == np.float32
    assert np.isnan(painted_np[0, 0])
    assert np.isnan(painted_np[0, 9])
    assert np.allclose(painted_np[1:4, 1:4], 25.5)
    assert np.allclose(painted_np[5:9, 5:9], 42.25)

    # `map_data_onto_mask` delegates to the same LUT, resolves aliases, returns torch.Tensor with NaN background by default
    df = pd.DataFrame({"cell_id": [1, 4], "carrier_freq_mhz": [25.5, 42.25], "area_px": [9, 16]})
    mapped_t = cs.map_data_onto_mask(torch.from_numpy(mask), df, "freq_mhz_mean")
    assert isinstance(mapped_t, torch.Tensor)
    assert torch.isnan(mapped_t[0, 0])
    assert torch.isnan(mapped_t[0, 9])
    assert np.allclose(mapped_t.numpy()[1:4, 1:4], painted_np[1:4, 1:4])
    assert np.allclose(mapped_t.numpy()[5:9, 5:9], painted_np[5:9, 5:9])

    # Integer column automatically promotes to float32 when background=np.nan, and respects background=0.0
    mapped_int_nan = cs.map_data_onto_mask(mask, df, "area_px")
    assert torch.isnan(mapped_int_nan[0, 0])
    assert float(mapped_int_nan[2, 2]) == 9.0
    mapped_zero = cs.map_data_onto_mask(mask, df, "carrier_freq_mhz", background=0.0)
    assert float(mapped_zero[0, 0]) == 0.0
    assert float(mapped_zero[6, 6]) == pytest.approx(42.25)


def test_ergonomic_config_dataclasses_and_standardized_param_names():
    """`VocoderConfig`, `LockInConfig`, and `FMSegmentConfig` work in Python API and share fields with `@register_stage` TOML schemas."""
    from cellstream.stages import STAGE_PARAM_SPECS

    voc_cfg = cs.VocoderConfig(carrier_channel=0, min_freq_mhz=12.0, max_freq_mhz=90.0)
    li_cfg = cs.LockInConfig(lock_in=True, phase_mode="in_phase", spatial_weight="carrier")
    fm_cfg = cs.FMSegmentConfig(carrier_channel=0, min_freq_mhz=12.0, max_freq_mhz=90.0, z_thresh=3.5)

    # Dataclass fields are registered in `@register_stage` TOML parameter schemas
    assert cs.VocoderConfig.schema_fields() <= STAGE_PARAM_SPECS["vocoder"]
    assert cs.LockInConfig.schema_fields() <= STAGE_PARAM_SPECS["vocoder"]
    assert cs.FMSegmentConfig.schema_fields() <= STAGE_PARAM_SPECS["segment_domains"]

    # `from_mapping` resolves deprecated aliases with DeprecationWarning
    with pytest.warns(DeprecationWarning, match="d_channel"):
        parsed_voc = cs.VocoderConfig.from_mapping({"d_channel": 1, "min_freq_mhz": 15.0})
    assert parsed_voc.carrier_channel == 1 and parsed_voc.min_freq_mhz == 15.0
    with pytest.warns(DeprecationWarning, match="return_lock_in"):
        parsed_li = cs.LockInConfig.from_mapping({"return_lock_in": True, "phase_mode": "anti_phase"})
    assert parsed_li.lock_in is True and parsed_li.phase_mode == "anti_phase"

    mov, masks, meta = _make_2ch_osc_movie(T=48, H=24, W=24, dt_s=2.0)
    img_t = cs.CellStreamTensor(mov, metadata=meta)

    # 1. `generate_vocoder_features` accepts `config=voc_cfg, lock_in_config=li_cfg`
    v_out = cs.generate_vocoder_features(img_t, config=voc_cfg, lock_in_config=li_cfg)
    assert "lock_in" in v_out and v_out["_attrs"]["phase_mode"] == "in_phase"

    # Deprecated `carrier_lock_outputs` still works and emits DeprecationWarning
    with pytest.warns(DeprecationWarning, match="carrier_lock_outputs"):
        v_dep = cs.generate_vocoder_features(img_t, min_freq_mhz=12.0, max_freq_mhz=90.0, carrier_lock_outputs=True)
    assert "lock_in" in v_dep

    # 2. `segment_fm_barcodes` accepts `config=fm_cfg`
    m_cfg = cs.segment_fm_barcodes(img_t, config=fm_cfg, vocoder_features=v_out)
    assert int(m_cfg.max()) >= 1

    # 3. `process_image_cellstreams` accepts canonical `carrier_channel`, `lock_in`, and `config`/`lock_in_config`
    df_cfg = cs.fft.process_image_cellstreams(
        img_t,
        masks=masks,
        vocoder=True,
        vocoder_features=v_out,
        config=voc_cfg,
        lock_in_config=li_cfg,
    )
    assert list(df_cfg["cell_id"]) == [1, 2]
    assert "MinE_lock_in" in df_cfg.columns


