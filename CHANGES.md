# Changelog

## v0.2.0 (`cellstream2`)

Building directly on `cellstream`'s GPU-accelerated DSP, phase-field, and single-cell extraction core, `v0.2.0` adds hardware-aware streaming I/O, Zarr v2/v3 portability, declarative workflows, an agent-ready MCP interface, and full 3D/5D lightsheet restoration.

### Pure-PyTorch CWT Engine & Cross-Platform Acceleration
* **Native PyTorch Wavelet Engine (`cellstream.cwt.engine`):** Implemented a self-contained PyTorch Continuous Wavelet Transform module (`gmw`, `morlet`, `bump`, `cmhat`, `hhhat`) with chunked FFT workspaces, fused subband reductions, and continuous/discrete frequency-to-scale mapping, removing external CWT/Numba/CuPy dependencies.
* **Unified CUDA, Apple Silicon (`mps`) & CPU Support (`cellstream.utils`):** Added automatic device selection (`get_compute_device`), cross-backend cache release (`empty_device_cache`), and live hardware/memory telemetry (`query_hardware_telemetry`).

### Hardware Metadata, `CellStreamTensor` & Bounded-Memory Streaming
* **Metadata-Carrying `CellStreamTensor` (`cellstream.tensor`):** `load_image`, `MovieStream.to_tensor`, `LazyMovieStream.extract_roi`, and Zarr movie loaders now return a `CellStreamTensor(torch.Tensor)` subclass that transparently carries `AcquisitionMetadata` across device moves, arithmetic, slicing/striding (`img[50:150]`, `img[::2]`, `img[:, [0, 2]]`), `downsample`, `register_wave_safe`, `shift_channel_lag_fourier`, `apply_fir_filter`, and `hilbert_transform`. Low-level FFT (`generate_fft_features`, `query_fft_features`), CWT, STFT, Vocoder, FM segmentation, and phase primitives all accept `CellStreamTensor`, `MovieStream`, `LazyMovieStream`, or plain `torch.Tensor` inputs, automatically applying physical `mHz` bands, voxel scales, and turret/Z-sweep channel lag compensation without double-correction.
* **Zero-Pixel Acquisition Inspection (`cellstream.metadata`):** Added `inspect_file_metadata` and `build_folder_manifest` across Nikon `.nd2` (multi-epoch timing, pixel calibration, DMD stimulation ROIs), OME-TIFF/ImageJ `.tif`, Flamingo SPIM sequence directories (with Z-sweep lag parsing and dropped-channel filtering), and Zarr v2/v3 stores (`TCZYX` / `TZCYX`).
* **Streaming & Memory Planning (`cellstream.io`, `cellstream.zstack`):** Added `plan_memory_strategy`, chunked `MovieStream` / `open_stream`, pure-PyTorch `scatter_mean_std`, unified Zarr v2/v3 read/write helpers, ImageJ `<4 GB` / BigTIFF hyperstack export, and configurable Z-stack reductions (`max`, `mean`, `focus_weighted`, `spectral_3d`, `keep`).

### Spectral Workflows, Compartments & Manifolds
* **Spectral Vocoder & Coupled CWT (`cellstream.spectral`):** Added `generate_vocoder_features`, split/coupled Morlet CWT responder detection (`compute_piecewise_coupled_cwt`), Fourier Z-sweep inter-channel lag restoration, 3D wave-enhanced channels, and empirical anti-phase/in-band noise surrogate verification.
* **Subcellular Compartments, 4D Tracking & Manifolds (`cellstream.compartments`, `cellstream.manifolds`):** Added scale-adaptive, mask-free 2D and anisotropic 3D FM-barcode auto-segmentation (`segment_fm_barcodes`, `extract_fm_maps_from_fft`, upgraded `"auto"` `segment_isofreq_objects` / `segment_isofreq_objects_3d` with Rayleigh CFAR SNR gating, frequency-gradient watershed, RAG standing-wave/harmonic healing, hollow-nucleus filling, and `min_object_radius_px` filtering), optional `masks=None` auto-segmentation across `fft`/`cwt`/`stft` pipelines and the `fm_segment` `.toml` preset, nuclear/cytoplasmic ring splitting, spatial coherence curves, Hungarian 4D `(z, y, x, f*)` domain tracking, stoichiometry-to-frequency 2D reference manifolds, Otsu bimodal cleaning, limit-cycle isochrons, and 5-state Markov portraits.

### 3D Registration & Volumetric Visualization
* **Wave-Safe Registration (`cellstream.registration`):** Added pure-PyTorch phase-correlation 2D registration (`register_wave_safe`), regularized 3D `(dZ, dY, dX)` registration (`register_wave_safe_3d`), and nearest-neighbor label mask warping (`warp_label_masks`, `warp_label_masks_3d`).
* **Offscreen 3D Visualization (`cellstream.viz3d`):** Added standalone pure-PyTorch/NumPy Beer-Lambert raycasting (`full`, 90-degree `cutaway`, `smoked_glass`), optical-slice FM rendering, isotropic resampling, and 2x2 showcase overview cards.

### Declarative `.toml` Runner, Composable Stages, CLI & MCP Server
* **CLI, Presets & Composable Stages (`cellstream.cli`, `cellstream.workflows`, `cellstream.runner`, `cellstream.stages`):** Added `cellstream inspect`, `cellstream templates`, `cellstream stages`, `cellstream init` (including `--composable`), preset workflows (`glp1r_coupling`, `opto_dmd_triage`, `stemcell_vocoder`, `nls_wave_navigator`, `zstack_3d_waves`, `volumetric_3d` with `spheroid_3d` / `lightsheet_3d` aliases), modular Zarr-backed pipeline bricks (`ingest`, `lag_align`, `register`, `compartments`, `vocoder`, `segment_domains`, `windowed_vocoder`, `track_4d`, `coupled_cwt`, `manifold`, `coherence`, `crop_cells`, `viz3d`, `export_hyperstack`), and a `custom` Python stage hook.
* **MCP Server (`cellstream.mcp_server`):** Added `cellstream mcp`, a zero-dependency stdio JSON-RPC 2.0 server exposing `inspect_dataset`, `list_workflows`, `list_pipeline_stages`, `generate_workflow_toml`, `validate_pipeline_toml`, `run_pipeline_toml`, and `render_3d_volume`.

### Companion `napari-cellstream` v0.2.0 Updates
* Metadata- & memory-aware `load_image` across `.nd2`, `.tif`, `.zarr` (v2/v3), and SPIM directories, automatic physical `mHz` Pixel Inspector axes when `dt_s` is known, and automatic physical 3D/5D `(Z, Y, X)` micron voxel `scale` propagation onto napari layers.

---

## Earlier Releases & Core Updates (Phase, FTLE, Streamlines & Spatial Cropping)

### Architecture & Restructuring
* **Phase & Flow Merge:** Unified the `flow/` and `phase/` modules under `cellstream.phase`, centralizing phase-field and flow analysis into a clean API.
* **Module & Schema Polish:** Consolidated `generate_phase_features` utilities, refined device defaults, and added shape validation for Zarr schema handling.

### Advanced Flow Dynamics (FTLE & Streamlines)
* **Streamline Tracing:** Added a GPU-accelerated particle streamline tracer for oscillatory vector fields.
* **FTLE Computation:** Added capabilities to compute both **Forward and Backward FTLE** (Finite-Time Lyapunov Exponent) fields.
* **Advanced Streamline Models:** Added phase-colored particles, static streamlines, and a birth-rate particle injection model with `stream_mask` support.

### Spatial Cropping & Zarr Integration
* **Spatial Cropping:** Added `crop_zarr_from_masks` along with per-cell thumbnail generation and `paint_masks_with_property`.
* **Raw Datastreams:** Integrated raw datastreams and mean expression levels directly into Zarr crop outputs.
* **Array & Root-Store Support:** Enhanced boolean masks, 4D CWT array discovery, and root-level Zarr store support.

### Performance & Optimization
* **CWT Decoupling:** Accelerated CWT metadata aggregation with vectorized tensor means before DataFrame export.
* **Lookups:** Pre-computed `scale_to_freq` lookups and used advanced indexing in `query_cwt_block`.

### `napari-cellstream` Interactive Enhancements
* **Phase Velocity & Image Tools UI:** Exposed GPU streamline tracing, **Transport Highways**, **Static Streamlines**, vector fields, and **Forward/Backward FTLE** toggles inside napari.
* **Phase Features Widget Consolidation:** Merged `phase_defects_widget` into a unified `phase_features_widget` backed directly by the `cellstream` core API.
* **Results Routing & Zarr Saving:** Routed velocity outputs through the central Results Tree with a direct `save_to_zarr` toggle.
