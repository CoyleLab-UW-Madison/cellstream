# CellStream Architecture (`cellstream3` / `v0.3.0`)

A 1-page map of how `cellstream` and `napari-cellstream` are organized, the physical invariants every engine preserves, how to add a custom analysis stage in 20 lines, and how to migrate `v0.2.x` scripts cleanly.

---

## 1. Four-Layer Architecture Map

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Interfaces & Interactive UI                                      │
│   cellstream/cli.py          (`cellstream run / init / inspect / doctor`) │
│   cellstream/mcp_server.py   (MCP tools for agentic pipeline execution)   │
│   napari_cellstream/         (`SpectralWidget`, `CellExplorerWidget`,     │
│                               thin `_workflow_replay.py` adapter)         │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Composable Stages, Runner & Workflows                            │
│   cellstream/stages/         (`@register_stage` single source of truth:   │
│                               ingest, segmentation, spectral, viz, custom)│
│   cellstream/runner.py       (in-memory per-movie streaming, batch CLI,   │
│                               sharding, skip-existing, progress/cancel)   │
│   cellstream/workflows/      (canonical TOML templates & study workflows) │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Core Signal-Processing & Segmentation Engines                    │
│   cellstream/spectral/       (2D/3D Phase Vocoder, lock-in phasors,       │
│                               Fourier lag alignment, inspector traces)    │
│   cellstream/fft/            (GPU rFFT cubes, peak querying, Zarr store)  │
│   cellstream/cwt/ & stft/    (split-at CWT & windowed STFT spectrograms)  │
│   cellstream/compartments/   (2D/3D FM barcodes, 4D LAP tracking, shells) │
│   cellstream/registration.py (wave-safe 2D/3D log-consensus drift + masks)│
│   cellstream/manifolds.py    (2D reference surface & additive demod.)     │
│   cellstream/configs.py      (`VocoderConfig`, `LockInConfig`,            │
│                               `FMSegmentConfig`)                          │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Memory-Bounded I/O, Metadata & Canonical Schema                  │
│   cellstream/io/             (`streams.py`, `zarr_io.py`, `discovery.py`, │
│                               `schema.py` v0.3.0 tables & alias bridge)   │
│   cellstream/metadata.py     (`AcquisitionMetadata`, `.nd2`/OME/TIFF)     │
│   cellstream/tensor.py       (`CellStreamTensor` metadata-carrying wrapper│
│   cellstream/datasets.py     (SHA256-verified tutorial dataset fetcher)   │
└───────────────────────────────────────────────────────────────────────────┘
```

**Design rules:**
- **Zero computational drift between CLI and Napari:** `napari_cellstream/_workflow_replay.py` hydrates a thread-safe `memory_zarr_session(..., persist_sidecars=False)` and executes stages through `cellstream.runner.execute_stages_on_zarr(...)`.
- **Fast CLI startup (< 0.25 s):** `cellstream/__init__.py` uses PEP 562 lazy `__getattr__` so `import cellstream` and `cellstream --help` do not import `torch`, `scipy`, or `napari`.

---

## 2. Tensor Axis & Biophysical Invariants

| Quantity | Canonical Convention |
| :--- | :--- |
| **2D Time-Series** | `(T, C, Y, X)` (`float32` for DSP; `CellStreamTensor` preserves `AcquisitionMetadata` across slicing/downsampling) |
| **3D Volumetric Time-Series** | `(T, Z, C, Y, X)` — preserve with `z_policy = "keep"` or reduce via `"max"` / `"spectral_3d"` |
| **Time & Frequency** | `dt_s` in seconds, `fs_hz = 1 / dt_s`, oscillation frequencies in **`mHz`** (`freq_mhz` in FFT/Vocoder tables and default CWT/STFT outputs; explicit `"freq"` in CWT/STFT honors `freq_unit`, default `"hz"`) |
| **Phase & Circular Stats** | Canonical `*_phase_rad` and `*_lock_in_phase_rad` wrapped consistently to signed **`[-π, π]`** radians, averaged on the unit circle `atan2(mean(sin), mean(cos))` |
| **Segmentation Masks** | Integer labels with `0` = background and `>= 1` = foreground cells. `extract_single_cell_data` returns dense `0..max_label` tensors; DataFrames (`process_image_cellstreams`, `process_cwt/stft_image_cellstreams`, `/tables/cells`) exclude background (`include_background=False`) AND absent gap IDs in non-contiguous masks by default, and attach vectorized `area_px`/`centroid_y`/`centroid_x` |
| **Spatial Lock-In Pooling** | Always rotate pixels into the carrier frame `(X = A cos dPhi, Y = A sin dPhi)` and pool in Cartesian `(X, Y)` before taking magnitude/angle; keep unmasked pixel smoothing unweighted (`weights=None`) and pool unsmoothed `(X, Y)` inside cell masks |
| **Canonical Table Contract** | One unified `/tables/cells` (`<stem>_cells.parquet`) with `movie_stem`, `source_file`, `cell_id`, geometry, `carrier_{channel,freq_mhz,z_score,amp}`, per-channel `{ch}_{mean_adu,freq_mhz,z_score,amp,phase_rad}`, optional `{ch}_lock_in*`, and in-place Dual-Phase `seat_1_amp`, `seat_2_amp`, `vif`, `seat_1_angle_deg`, `seat_2_angle_deg` |

---

## 3. 20-Line Custom Stage Recipe

### Option A: Project-Local Hook (No Fork Needed)

Write a plain Python function in your study folder (`./my_hook.py`):

```python
import pandas as pd
from cellstream.io import open_pipeline_zarr, read_cell_table, resolve_column_alias

def score_responder_ratio(zarr_path: str, threshold_mhz: float = 25.0) -> pd.DataFrame:
    root = open_pipeline_zarr(zarr_path, mode="r")
    df = read_cell_table(root)
    f_col = resolve_column_alias(df, "carrier_freq_mhz", raise_on_missing=True)
    out = df[["cell_id"]].copy()
    out["is_fast_oscillator"] = df[f_col] >= float(threshold_mhz)
    return out
```

Attach it at the end of any `.toml` pipeline:

```toml
[[jobs]]
type = "custom"
callable = "./my_hook.py:score_responder_ratio"
table_name = "fast_oscillators"
threshold_mhz = 30.0
```

### Option B: Core Pipeline Stage (`@register_stage`)

To graduate a general-purpose primitive into `cellstream/stages/`, decorate a single function with `@register_stage(...)` — `JOB_DISPATCH`, `STAGE_CATALOG`, `STAGE_PARAM_SPECS`, CLI validation, and MCP tool schemas update automatically:

```python
from cellstream.stages.registry import register_stage, iter_zarr_stores, _open_group_rw

@register_stage(
    "my_stage",
    category="Post-Analysis & Tracking",
    reads=["masks"],
    writes=["my_metric"],
    key_params=["alpha"],
    description="Compute a custom per-store metric.",
)
def run_my_stage(zarr_path, output=None, alpha: float = 1.0):
    for sp in iter_zarr_stores(zarr_path):
        root = _open_group_rw(sp)
        ...
    return {"alpha": alpha}
```

---

## 4. `v0.2` → `v0.3` (`cellstream3`) Migration Notes

Historical `v0.2.0` analyses remain tagged on branch `cellstream2-torch-cwt`. When updating active analyses onto `cellstream3`:

1. **Single unified table `/tables/cells` (`<stem>_cells.parquet`):** Both `type = "fft"` and `type = "vocoder"` / `segment_domains` now write one canonical `/tables/cells` table instead of separate `fft_cells` + `cells` tables. Old `v0.2` Zarr stores with `/tables/fft_cells` remain transparently readable via `cs.read_cell_table(root)` and `CellExplorerWidget`.
2. **Canonical column names + effortless legacy bridge:**
   - Use `carrier_freq_mhz`, `carrier_z_score`, `carrier_amp`, `{ch}_mean_adu`, `{ch}_freq_mhz`, `{ch}_z_score`, `{ch}_amp`, `{ch}_phase_rad`, `{ch}_lock_in*`, `seat_1_angle_deg`, `seat_2_angle_deg`.
   - Need to read old and new tables with one script? Use `col = cs.resolve_column_alias(df, "carrier_freq_mhz")`.
   - Need legacy `v0.2` column headers for an existing downstream R/Python plotting script? Run `df_legacy = cs.to_legacy_columns(df)`.
3. **Foreground-only DataFrames by default:** `create_dataframe` and `process_image_cellstreams` now default to `include_background=False` (`cell_id >= 1`), matching `cwt`, `stft`, and Zarr table extraction. Pass `include_background=True` if you explicitly need row `0`.
4. **Standardized parameters & typed configs:** Prefer `carrier_channel` (replaces `d_channel` / `carrier_index`) and `lock_in` (replaces `return_lock_in` / `carrier_lock_outputs`); deprecated aliases remain supported with `DeprecationWarning`. Reuse `VocoderConfig`, `LockInConfig`, `FMSegmentConfig`, and pass `vocoder_features=` to avoid redundant Phase Vocoder passes.
5. **Production batch CLI & HTML QC:** Run reusable protocol `.toml` files across any folder with `cellstream run proto.toml --images /data --output /out --set fft.min_freq_mhz=18 --skip-existing --continue-on-error --shard 0/4 --report` (or standalone `cellstream report /out` / `[[jobs]] type = "qc_report"` for a self-contained `qc_report.html`), and verify environments with `cellstream doctor`.
