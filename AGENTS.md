# AGENTS.md — `cellstream`

`cellstream` is a PyTorch-accelerated microscopy signal-processing and biophysical oscillation analysis library (`v0.3.0` / `cellstream3`), built around Zarr-backed composable pipelines, canonical `/tables/cells` schemas, and interactive Python/IPython primitives.

## 1. Core Operating Principles

1. **Inspect metadata before touching pixels.** Never call `tifffile.imread(...)` or `nd2.imread(...)` blindly on `.nd2`, `.tif/.tiff`, `.zarr`, or SPIM folders (datasets can be 10–100+ GB). Always inspect hardware metadata and compute a bounded-memory plan first:
   - CLI: `python -m cellstream.cli inspect <path>`
   - Python: `meta = cs.inspect_file_metadata(path)` + `plan = cs.plan_memory_strategy(meta, z_policy=..., downsample_by=...)`
2. **Stream or ingest into chunked `.zarr`.** Use `cs.open_stream(path)` (`MovieStream`, then `.to_tensor(z_policy=...)` or `.iter_temporal_windows(...)`) or a `.toml` `ingest` stage to populate shared `.zarr` workspaces (`cellstream.io` supports both Zarr v2 and Zarr v3).
3. **Preserve hardware units.** Propagate `AcquisitionMetadata` (`dt_s`, `fs_hz`, `voxel_um`, `channel_names`, `channel_delays_s`, `epochs`, `dmd_rois`) so spectra report in physical `mHz` and geometry in `µm`.
4. **Pure PyTorch & modular extensions.** All per-label reductions run natively in pure PyTorch (`cellstream.utils.scatter_mean_std`) with standard wheels. Keep study-specific gating or cohort rules in project-local `type = "custom"` `.toml` stage hooks rather than core `cellstream/`.

## 2. Strategy Decision Guide

| Experimental Scenario | Policy / Pipeline Brick | Primary Python Entry Points |
| :--- | :--- | :--- |
| **Monolayer / in-phase Z-stack** | `ingest` with `z_policy = "max"` \| `"mean"` \| `"focus_weighted"` | `cellstream.zstack.reduce_z_stack`, `compute_z_focus_weights` |
| **Out-of-phase 3D Z-stack** (waves cancel under MIP) | `vocoder` with `z_policy = "spectral_3d"` (compute spectral stats per Z before projecting) | `cellstream.zstack.project_spectral_across_z` |
| **True 3D volumetric / Flamingo SPIM** (`(T, Z, C, Y, X)`) | `ingest` (`z_policy = "keep"`, `auto_crop_tissue = true`, `pool_xy`, `dark_offset_percentile`) | `find_tissue_bbox_3d`, `pool_volume_xy`, `estimate_dark_offset` |
| **Filter-turret / Z-sweep inter-channel lag** | `lag_align` (`channel_delays_s` from hardware metadata) | `cellstream.spectral.shift_channel_lag_fourier` |
| **Traveling waves confounding stage drift** | `register` (`registration_mode = "auto"` \| `"2d"` \| `"3d"`; warps label masks nearest-neighbor) | `register_wave_safe` (`(dY, dX)`), `register_wave_safe_3d` (`(dZ, dY, dX)`), `warp_label_masks` |
| **Nuclear/cytoplasmic or DMD optogenetic zones** | `compartments` (`compartment_mode = "nuclear_cyto"` \| `"dmd"` \| `"both"`) | `partition_nuclear_cytoplasmic_masks`, `partition_dmd_zones`, `rasterize_dmd_rois` |
| **Mask-free oscillatory domain segmentation** | `segment_domains` (`segment_method = "auto"` \| `"isofreq"` \| `"foreground"`) | `segment_isofreq_objects`, `segment_isofreq_objects_3d`, `segment_oscillatory_foreground` |
| **Steady-state FM barcode, SNR & cross-channel phase** | `vocoder` (`carrier_channel`, `d_channel`, `e_channel`, `min_freq_mhz`, `max_freq_mhz`) | `cellstream.spectral.generate_vocoder_features` |
| **Transient bursts & stim-coupled responders** | `coupled_cwt` (`coupling_mode = "morlet"` \| `"burst_null"`, `save_wave_channels = true`) | `compute_piecewise_coupled_cwt`, `verify_coupled_bursts_with_null`, `compute_wave_enhanced_channels_3d` |
| **Multi-hour frequency drift & state switching** | `windowed_vocoder` (`window_s`, `step_s`, Otsu cleaning, 5-state Markov, isochrons) | `clean_frequency_series_otsu`, `classify_fm_states_and_slow_mod`, `compute_coupled_limit_cycle_isochrons` |
| **3D oscillatory domain tracking over time** | `track_4d` (Hungarian linking in `(z, y, x, f*)` space) | `cellstream.compartments.track_isofreq_domains_4d` |
| **Expression/stoichiometry vs. frequency surface** | `manifold` then `coherence` (Crofton circularity & `c_all` / `c_aclonal` sync) | `fit_reference_manifold`, `apply_manifold_demodulation`, `compute_spatial_coherence_and_geometry` |
| **Spatial phase defects, velocity & FTLE ridges** | `crop_cells` (`include_analytic_phase = true` via Hilbert) -> `phase` | `crop_zarr_from_masks`, `winding_number`, `phase_velocity`, `cellstream.phase` |
| **Classical pixel / ROI transforms** | `fft`, `cwt`, `stft`, `pixels` | `cellstream.fft`, `cellstream.cwt`, `cellstream.stft`, `cellstream.pixels` |
| **Headless 3D volume visualization & Fiji export** | `viz3d` (`showcase`, `full`, `cutaway`, `smoked_glass`, `slice`), `export_hyperstack` | `render_volumetric_raycast`, `save_volumetric_showcase_card`, `export_imagej_hyperstack` |

## 3. Declarative `.toml` Pipelines & Custom Stages

Built-in presets can run as compact macro jobs or unpack into explicit composable `[[jobs]]` bricks:

```bash
python -m cellstream.cli templates
python -m cellstream.cli stages
python -m cellstream.cli init stemcell_vocoder --composable -o pipeline.toml
python -m cellstream.cli run pipeline.toml --dry-run
python -m cellstream.cli run pipeline.toml
```

Canonical base presets: `fm_barcodes_vocoder`, `biosensor_lock_in`, `dual_phase_unmix`, `dual_phase_unmix_live_3ch`, `dynamic_cwt_lock_in`, `long_movie_stft_fm`, `volumetric_3d_waves`. Extended/legacy presets (`fm_segment`, `glp1r_coupling`, `opto_dmd_triage`, `stemcell_vocoder`, `nls_wave_navigator`, `zstack_3d_waves`, `volumetric_3d`, plus aliases `spheroid_3d`, `lightsheet_3d`) remain supported. See [composable_hybrid_pipeline.toml](examples/legacy/workflows/composable_hybrid_pipeline.toml) for a multi-brick example mixing built-in stages with custom Python hooks.

### Shared Workspace Contract (`<output>/<stem>.zarr`)
- **Common arrays/groups**: `raw_timeseries`, `processed`, `masks`, `masks_3d`, `nuclear_masks`, `cyto_masks`, `dmd_in_roi`, `dmd_out_roi`, `dmd_dark_control`, `freq_mhz`, `z_score`, `amp_phys`, `phase`, `structural`, `vocoder/*`, `coupled_cwt/*`, `wave_enhanced_4ch`, `window_masks_3d`, `window_freqs_3d`, `tracked_masks_4d`, `cells/*`, and root `attrs["acquisition"]`.
- **Tabular I/O**: Use `cellstream.io.save_dataframe_safely` and `load_dataframe_safely` rather than calling `.to_parquet()` / `pd.read_parquet()` directly — they write `.parquet` when `pyarrow`/`fastparquet` is available and fall back transparently to `.csv`.

### Custom Python Hook (`type = "custom"`)
Insert study-specific calculations anywhere in a `.toml` pipeline:

```toml
[[jobs]]
type = "custom"
callable = "./my_metrics.py:score_cohort"   # or "my_pkg.hooks:score_cohort"
table_name = "cohort_scores"
custom_threshold = 2.0
```

`cellstream.stages.run_custom_stage` resolves relative `.py` paths against the `.toml` file's directory, injects requested parameters (`stores`, `zarr_path`, `images_directory`, `masks_directory`, `output`, plus matching TOML keys), and automatically saves any returned `pd.DataFrame` as `<stem>_<table_name>.parquet` (or `.csv`).

## 4. Environments, Testing & Optional MCP Server

- **Conda Environments**:
  - CUDA / Linux & Windows GPU: `conda env create -f environment_cuda.yml`
  - CPU / Apple Silicon (`mps`): `conda env create -f environment_cpu.yml`
- **Running CLI & Tests**:
  Run CLI commands via `cellstream ...` (or `python -m cellstream.cli ...`) and run the test suite via `python -m pytest tests/`.
- **MCP Server**:
  `python -m cellstream.cli mcp` starts a zero-dependency stdio JSON-RPC 2.0 server (`cellstream/mcp_server.py`) exposing `inspect_dataset`, `list_workflows`, `list_pipeline_stages`, `generate_workflow_toml`, `validate_pipeline_toml`, `run_pipeline_toml`, and `render_3d_volume`.
- **Interactive Tutorials & Biological Case Studies (`TUTORIALS/`)**:
  Self-contained GUI videos, `--gui` launchers, headless Python scripts, executed notebooks, and declarative `.toml` pipelines are organized into two tiers under `TUTORIALS/`:
  - **Base-Case Workflows (`TUTORIALS/base_cases/`):**
    - `TUTORIALS/base_cases/01_fm_barcodes_and_vocoder/` (mask-free FM barcodes, Phase Vocoder & Spatial Lock-In)
    - `TUTORIALS/base_cases/02_biosensor_lock_in_with_masks/` (biosensor lock-in on attached/Cellpose masks with lag alignment)
    - `TUTORIALS/base_cases/03_dual_phase_unmixing/` (2×2 front-seat vs. back-seat dual-phase unmixing)
    - `TUTORIALS/base_cases/04_dynamic_stimulus_cwt_lock_in/` (seam-safe stimulus-coupled CWT & Spatial Lock-In)
    - `TUTORIALS/base_cases/05_long_movie_stft_and_fm_tracking/` (22 h lazy streaming, windowed Vocoder scout, STFT & FM tracking)
    - `TUTORIALS/base_cases/06_volumetric_3d_spheroid/` (5D Flamingo SPIM loading, 3D registration, lag-align, 3D Vocoder & FM domains)
  - **Extended Biological Case Studies (`TUTORIALS/case_studies/`):**
    - `TUTORIALS/case_studies/01_stoichiometry_manifold_and_coherence/` (2D `(D, E)` stoichiometry manifold & aclonal coherence)
    - `TUTORIALS/case_studies/02_stimulus_responder_statistics/` (responder calling & spatial lock-in vs. 1D soma control)
    - `TUTORIALS/case_studies/03_opto_dmd_triage/` (optogenetic DMD ROI zone partitioning & PRE/ON/POST triage)
    - `TUTORIALS/case_studies/04_nuclear_cytoplasmic_isochrons/` (nuclear vs. cytoplasmic compartments & limit-cycle isochrons)
    - `TUTORIALS/case_studies/05_volumetric_3d_raycast_showcase/` (offscreen 3D Beer-Lambert raycasting, cutaways & showcase cards)
