# AGENTS.md — `cellstream`

`cellstream` is a PyTorch-accelerated microscopy signal-processing and biophysical oscillation analysis library (`v0.2.0`), built around Zarr-backed composable pipelines and interactive Python/IPython primitives.

## 1. Turn-0 Operating Rules

1. **Inspect metadata before touching pixels.** Never call `tifffile.imread(...)` or `nd2.imread(...)` blindly on `.nd2`, `.tif/.tiff`, `.zarr`, or SPIM folders (datasets can be 10–100+ GB). Always inspect hardware metadata and compute a bounded-memory plan first:
   - CLI: `python -m cellstream.cli inspect <path>`
   - Python: `meta = cs.inspect_file_metadata(path)` + `plan = cs.plan_memory_strategy(meta, z_policy=..., downsample_by=...)`
2. **Stream or ingest into chunked `.zarr`.** Use `cs.open_stream(path, z_policy=...)` (`MovieStream`) or a `.toml` `ingest` stage to populate shared `.zarr` workspaces (`cellstream.io` supports both Zarr v2 and Zarr v3).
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

Available presets: `glp1r_coupling`, `opto_dmd_triage`, `stemcell_vocoder`, `nls_wave_navigator`, `zstack_3d_waves`, `volumetric_3d` (aliases: `spheroid_3d`, `lightsheet_3d`). See [composable_hybrid_pipeline.toml](examples/workflows/composable_hybrid_pipeline.toml) for a multi-brick example mixing built-in stages with custom Python hooks.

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

`cellstream.stages.run_custom_stage` resolves relative `.py` paths against the `.toml` file's directory, injects requested parameters (`stores`, `zarr_path`, `output`, `params`, plus matching TOML keys), and automatically saves any returned `pd.DataFrame` as `<stem>_<table_name>.parquet` (or `.csv`).

## 4. Environments, Testing & Optional MCP Server

- **Local Conda Environments**:
  - `cellstreamer`: Python 3.10 environment with CUDA PyTorch, `zarr` v2, `pytest`, and `napari` (`conda activate cellstreamer`).
  - `cs`: Python 3.13 environment with `zarr` v3 and `pyarrow` (`conda activate cs`).
- **Running CLI & Tests**:
  Use `python -m cellstream.cli ...` and `MPLCONFIGDIR=/tmp/mpl_cache XDG_CONFIG_HOME=/tmp/xdg_config python -m pytest ...` (no standalone wrapper binaries needed).
- **MCP Server**:
  `python -m cellstream.cli mcp` starts a zero-dependency stdio JSON-RPC 2.0 server (`cellstream/mcp_server.py`) exposing `inspect_dataset`, `list_workflows`, `list_pipeline_stages`, `generate_workflow_toml`, `validate_pipeline_toml`, `run_pipeline_toml`, and `render_3d_volume`.
- **Interactive Video Tutorials (`TUTORIALS/`)**:
  Self-contained GUI videos, `--gui` launchers, headless Python scripts, and declarative `.toml` pipelines live under `TUTORIALS/`:
  - `tutorial_01_fft_and_cwt_barcodes/` (FFT frequency barcodes + CWT `freq`/`amp` overlay)
  - `tutorial_02_stimulus_coupled_cwt/` (stimulus-coupled CWT, wavelet `beta` tuning & Zarr export)
  - `tutorial_03_volumetric_3d_spheroid/` (Flamingo 5D SPIM loading, 3D `(dZ, dY, dX)` registration, FM barcodes & 90° cutaway raycast)
  - `tutorial_04_long_timeseries_fm_tracking/` (22 h lazy streaming, Wave Navigator Scout, ROI STFT/FM ridge tracker & responsive CWT flashes)
