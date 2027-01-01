# cellstream (`0.3.0.dev0` / `cellstream3`)

Fast, PyTorch-accelerated digital signal processing, spectral restoration, and declarative workflows for single-cell and tissue microscopy.

`cellstream` provides GPU/CPU-accelerated tools for extracting frequency-domain and time-frequency features from live-cell and 3D volumetric fluorescence microscopy data. Originally developed for [programmable reaction-diffusion systems](https://www.cell.com/cell/fulltext/S0092-8674(23)01339-9?uuid=uuid%3Ab0fd3eba-81d4-4a72-86ea-1f65d8adf288) and [genetically-encoded oscillator circuits](https://www.biorxiv.org/content/10.1101/2025.02.28.640587v1) (GEOs), its modular pure-PyTorch DSP core (FFT, CWT, STFT, Hilbert, temporal filtering, and wave-safe registration) scales directly from 2D monolayer movies to multi-gigabyte 5D lightsheet time-series across CUDA, Apple Silicon (MPS), and CPU.

---

## Quick Start (Python API — Just Load & Transform)

`cs.load_image()` returns a `CellStreamTensor`—an ordinary `torch.Tensor` with your microscope's `AcquisitionMetadata` (`dt_s`, `fs_hz`, `voxel_um`, `channel_names`, and turret/Z-sweep `channel_delays_s`) automatically attached and updated across slicing (`img[:150]`, `img[150:]`, `img[::2]`, `img[:, [0, 2]]`) and downsampling.

### The 4-Tool Student Compass

| Tool | Best For | 1-Line Entry Point |
| :--- | :--- | :--- |
| **`cs.fft`** | Steady-state FM barcodes, sub-bin Phase Vocoder (`vocoder=True`), `(D, E)` stoichiometry profiling | `df = cs.fft.process_image_cellstreams(img, masks=None, vocoder=True)` |
| **`cs.cwt`** | Fast stimulus-coupled signaling transients, Carrier-Weighted Spatial Lock-In, seam-safe `split_at` / pre-post dicts | `df = cs.cwt.process_cwt_image_cellstreams({"pre": pre, "post": post}, masks=tracks, carrier_channel=0, channel_outputs={0:["amp","freq"], 1:["lock_in"]})` |
| **`cs.stft`** | Multi-hour sliding-window spectrograms & slow frequency drift | `df = cs.stft.process_stft_image_cellstreams(img, masks=tracks, n_fft=180, hop_length=30)` |
| **`cs.phase`** | Intracellular wave velocity, topological phase defects, & FTLE streamlines | `vel = cs.phase.phase_velocity(cwt[0]["phase"])` |

```python
import cellstream as cs

# 1. Load once — timing, pixel scale, channels & turret lag travel with the tensor
img = cs.load_image("experiment.nd2")
img = cs.register_wave_safe(img)                             # auto-uses dt_s, keeps metadata

# 2. Sub-bin Phase Vocoder FFT (or classic CUDA batched FFT when vocoder=False)
df_fft = cs.fft.process_image_cellstreams(img, masks=None, carrier_channel=0, min_freq_mhz=10, max_freq_mhz=80, vocoder=True)

# 3. Seam-safe stimulus-coupled CWT with Spatial Lock-In (no cross-jump wavelet bleed)
#    Use `split_at=150` (or `split_at="auto"`) for one movie, or `{"pre": pre, "post": post}` for separate files:
df_cwt = cs.cwt.process_cwt_image_cellstreams(
    img, masks=masks, carrier_channel=0, min_freq_mhz=10, max_freq_mhz=65,
    channel_outputs={0: ["amp", "freq"], 1: ["lock_in", "lock_in_phase"]},
    split_at=150,
)
cs.plot_trace_kymograph(df_cwt, channel=1, feature="lock_in", split_at_s=150 * img.dt_s)

# 4. Dynamic FM masks over time + lightweight 2D+T / 3D+T in-house FM tracking (custom masks/tracks always supported)
win_masks, win_info = cs.segment_fm_barcodes_timeseries(img, window_s=600, step_s=300)
tracks, tracks_df   = cs.track_fm_barcodes(win_masks, win_info, expand_to_frames=len(img))
```

*(Working with synthetic or custom arrays? Plain `torch.Tensor` and NumPy arrays pass cleanly into every function with zero boilerplate—metadata is always optional. External masks/tracks from Cellpose, Ultrack, or TrackMate are 100% first-class everywhere.)*

> **Interactive Tutorials & Case Studies:** The [`TUTORIALS/`](TUTORIALS/README.md) guide is organized into **6 Base-Case Workflows** ([`TUTORIALS/base_cases/`](TUTORIALS/base_cases/)) with exact 4-way Napari / preset / CLI / Jupyter parity and **5 Extended Biological Case Studies** ([`TUTORIALS/case_studies/`](TUTORIALS/case_studies/)) covering stoichiometry manifolds, responder statistics, DMD optogenetic triage, nuclear/cytoplasmic limit-cycle isochrons, and 3D Beer-Lambert raycasting.

---

## Key Capabilities

- **Pixel-to-Tissue Spectral & Wave Analysis**: Map oscillation frequencies, amplitudes, phases, and time-varying wave packets across every pixel, trace wave propagation highways and topological phase defects, and detect downstream signaling responses coupled to a dynamic carrier.
- **Single-Cell, Subcellular & Domain Profiling**: Extract per-cell and nuclear/cytoplasmic time-series from segmentation masks, segment and track coherent iso-frequency domains in 2D monolayers or 3D tissues, and map how protein stoichiometry shapes oscillation frequency.
- **Automatic Metadata & Out-of-Core Streaming**: Process multi-gigabyte Nikon `.nd2`, OME-TIFF/ImageJ `.tif`, lightsheet sequence folders, and Zarr datasets within available RAM/VRAM, automatically carrying forward frame intervals, physical micron scales, multi-epoch stitches, and optogenetic stimulation ROIs.
- **3D Z-Stack & Volumetric Lightsheet Restoration**: Analyze 3D Z-stacks without canceling out-of-phase waves across planes, correct 2D/3D sample drift while preserving traveling waves, align sequential Z-sweep channel delays, export ImageJ-ready hyperstacks, and render 3D volumetric, cutaway, and showcase views.
- **Declarative `.toml` Workflows & Agent Integration**: Run reproducible multi-step analyses from concise `.toml` configs (`cellstream run`), scaffold pipelines from built-in presets (`cellstream init`), or connect AI assistants via `cellstream mcp` to inspect datasets, configure workflows, and render 3D outputs.

---

## Installation

### Interactive Exploration
For interactive browsing and pixel-level diagnostics, pair `cellstream` with the **[napari-cellstream](https://github.com/CoyleLab-UW-Madison/napari-cellstream/tree/cellstream3)** plugin. Conda environment definitions are provided for single-command setup (pass `-n cellstream3-env` to install side-by-side with an existing `0.1.x`/`0.2.x` environment):

- **GPU / CUDA systems:**
  ```bash
  conda env create -f environment_cuda.yml -n cellstream3-env
  conda activate cellstream3-env
  ```

- **CPU-only / macOS systems:**
  ```bash
  conda env create -f environment_cpu.yml -n cellstream3-cpu
  conda activate cellstream3-cpu
  ```

### Headless Batch Processing
For compute servers and containerized jobs, use the included `Dockerfile` (`CELLSTREAM_BRANCH=cellstream3`) to run `cellstream` headlessly with CUDA acceleration.

### Pip Installation
`cellstream` runs entirely on standard prebuilt Python and PyTorch wheels (no custom C++/CUDA compilation required). Install [PyTorch](https://pytorch.org/) for your platform (CUDA, Apple Silicon MPS, or CPU) if you need a specific GPU wheel, then install `cellstream` directly with `pip`:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/cellstream.git@cellstream3
```

For interactive visualization, install the **[napari-cellstream](https://github.com/CoyleLab-UW-Madison/napari-cellstream/tree/cellstream3)** plugin:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/napari-cellstream.git@cellstream3
```

---

## CLI & Declarative `.toml` Workflows

Every major lab analysis pattern can be inspected, validated, and run directly from the `cellstream` CLI:

```bash
# Inspect hardware metadata, DMD ROIs, Z-sweep lag, and memory budget without loading pixels
cellstream inspect path/to/movie.nd2
cellstream inspect path/to/dataset_folder -o manifest.parquet

# List built-in workflow presets and scaffold a ready-to-run pipeline.toml
cellstream templates
cellstream init volumetric_3d_waves --images ./spim_dir --results-dir ./results -o pipeline.toml

# Dry-run validation (checks inputs and memory budget), then execute
cellstream run pipeline.toml --dry-run
cellstream run pipeline.toml
```

### Canonical Built-In Workflow Presets

These 7 minimal, `mHz`-calibrated starter presets are defined once in `cellstream.workflows.templates` and shared identically by `cellstream init`, `examples/workflows/*.toml`, `TUTORIALS/base_cases/`, and `napari-cellstream`'s `Load / Apply .toml` dropdown:

| Preset ID | Example Config | Matching Base Case | Purpose |
| :--- | :--- | :--- | :--- |
| `fm_barcodes_vocoder` | [fm_barcodes_vocoder.toml](examples/workflows/fm_barcodes_vocoder.toml) | [Base Case 01](TUTORIALS/base_cases/01_fm_barcodes_and_vocoder/) | Phase Vocoder + Spatial Lock-In followed by mask-free iso-frequency FM domain segmentation and single-cell table export |
| `biosensor_lock_in` | [biosensor_lock_in.toml](examples/workflows/biosensor_lock_in.toml) | [Base Case 02](TUTORIALS/base_cases/02_biosensor_lock_in_with_masks/) | Auto channel lag alignment followed by Phase Vocoder and Carrier-Weighted Spatial Lock-In on external or Cellpose masks |
| `dual_phase_unmix` | [dual_phase_unmix.toml](examples/workflows/dual_phase_unmix.toml) | [Base Case 03](TUTORIALS/base_cases/03_dual_phase_unmixing/) | Auto lag alignment + Phase Vocoder Lock-In followed by closed-form 2x2 front/back-seat unmixing (`0 deg` and `-34 deg`) |
| `dual_phase_unmix_live_3ch` | [dual_phase_unmix_live_3ch.toml](examples/workflows/dual_phase_unmix_live_3ch.toml) | [Base Case 03](TUTORIALS/base_cases/03_dual_phase_unmixing/) | Auto lag alignment + Phase Vocoder Lock-In followed by live per-cell 2x2 unmixing using a second carrier channel (`Ch2`) |
| `dynamic_cwt_lock_in` | [dynamic_cwt_lock_in.toml](examples/workflows/dynamic_cwt_lock_in.toml) | [Base Case 04](TUTORIALS/base_cases/04_dynamic_stimulus_cwt_lock_in/) | Auto lag alignment followed by seam-safe time-resolved CWT frequency and Carrier-Weighted Spatial Lock-In trajectories |
| `long_movie_stft_fm` | [long_movie_stft_fm.toml](examples/workflows/long_movie_stft_fm.toml) | [Base Case 05](TUTORIALS/base_cases/05_long_movie_stft_and_fm_tracking/) | Auto lag alignment followed by high-pass sliding-window STFT frequency and dual-phase Lock-In for multi-hour movies |
| `volumetric_3d_waves` | [volumetric_3d_waves.toml](examples/workflows/volumetric_3d_waves.toml) | [Base Case 06](TUTORIALS/base_cases/06_volumetric_3d_spheroid/) | 5D SPIM ingest, 3D wave-safe registration, Fourier channel lag alignment, 3D Phase Vocoder, and anisotropic 3D FM domains |

Extended application presets (`fm_segment`, `glp1r_coupling`, `opto_dmd_triage`, `stemcell_vocoder`, `nls_wave_navigator`, `zstack_3d_waves`, `volumetric_3d`) remain available through `cellstream init` for backwards compatibility. Archived legacy configs, classic job-chain templates, and older tutorials live in [`examples/legacy/`](examples/legacy/) (`examples/legacy/workflows/` and `examples/legacy/tomls/`).

### Designing Custom Workflows (Composable Stages)

Workflows can be assembled freely in `.toml` from modular Zarr-backed building blocks—and extended with your own Python functions—without editing `cellstream`:

```bash
# List every available stage brick and its inputs/outputs
cellstream stages

# Export any preset in decomposed multi-stage form to customize or reorder steps
cellstream init volumetric_3d --composable -o my_pipeline.toml
```

Mix restoration, compartment splitting, spectral transforms, 4D tracking, 3D visualization, or a `custom` Python hook (`callable = "my_metrics.py:score"`) directly inside `[[jobs]]` (see [pipeline_with_hook.toml](TUTORIALS/case_studies/01_stoichiometry_manifold_and_coherence/pipeline_with_hook.toml) and [composable_hybrid_pipeline.toml](examples/legacy/workflows/composable_hybrid_pipeline.toml)):

```toml
[defaults]
images = "./raw_movies"
output = "./results"

[[jobs]]
type = "ingest"

[[jobs]]
type = "register"
reg_channel = 0

[[jobs]]
type = "compartments"
compartment_mode = "nuclear_cyto"

[[jobs]]
type = "vocoder"

[[jobs]]
type = "custom"
callable = "./my_metrics.py:score"
```

---

## Python API & Examples

```python
import cellstream as cs

# Stream directly from disk (no manual dt_s / voxel_um unpacking required)
with cs.open_stream("path/to/spheroid.nd2") as stream:
    vol = stream.to_tensor(z_policy="keep")                  # 5D CellStreamTensor carrying dt_s & voxel_um
    vol = cs.shift_channel_lag_fourier(vol)                  # auto-compensates Z-sweep lag & zeroes delays
    vocoder = cs.generate_vocoder_features(vol, min_freq_mhz=8.0, max_freq_mhz=65.0, z_policy="keep")

vx = vol.voxel_um
voxel_zyx = (vx["z"] or 2.5, vx["y"] or 0.8, vx["x"] or 0.8)
rgb = cs.render_volumetric_raycast(
    scalar_zyx=vocoder["freq_mhz"][0],
    weight_zyx=vocoder["z_score"][0],
    voxel_um=voxel_zyx,
    mode="cutaway",
)
```

### Mask-Free FM Segmentation vs. Cellpose

When your cells carry a frequency-modulated oscillatory carrier (e.g., polyclonal MinDE circuits, Ca²⁺/ERK/PKA oscillators), `cellstream` can segment oscillating cells directly from their frequency barcodes in 2D or 3D—no Cellpose model, nuclear stain, or hand-drawn mask directory required:

| Use Case | Recommended Mode |
|---|---|
| **Oscillating cells only** (dense monolayers, touching cells, hollow-nucleus neurons, multi-resolution or downsampled movies, 3D spheroids) | **Mask-Free FM Segmentation** (`cs.segment_fm_barcodes`, `masks=None` in FFT/CWT/STFT, `fm_barcodes_vocoder` `.toml` preset, or `FM Auto-Segment (2D)` / `3D FM Barcode` in `napari-cellstream`). Scale-adaptive (`"auto"` thresholds) with frequency-cliff splitting, standing-wave node bridging, hollow-nucleus filling, and optional `min_object_radius_px` neurite filtering. |
| **Counting silent/non-oscillating cells** (responder-fraction denominators, tracking cells before waves turn on, or morphology-only compartments) | **Cellpose / External Masks** (pass `masks=...` / `masks_directory=...` as usual). You can also inspect and touch up auto-generated `FM_Auto_Masks` directly as an editable `Labels` layer in `napari-cellstream`. |

```python
import cellstream as cs

# One-call 2D or 3D mask-free FM auto-segmentation (no Cellpose needed)
masks_2d, feat = cs.segment_fm_barcodes(movie_tcyx, carrier_channel=1, dt_s=2.0, return_features=True)
masks_3d = cs.segment_fm_barcodes(movie_tzcyx, carrier_channel=0, dt_s=2.0, z_policy="keep")

# Or omit `masks` directly in FFT, CWT (including Lock-In), and STFT pipelines
df, auto_masks = cs.fft.process_image_cellstreams(movie_tcyx, masks=None, carrier_channel=1, return_masks=True)
```

Complete runnable scripts and sample data live under `examples/` (`examples/fft/`, `examples/cwt/`, `examples/stft/`, `examples/phase/`, `examples/pixels/`, `examples/spatial/`, `examples/workflows/`, and archived configs in `examples/legacy/`), including [cellstream_fft_example___auto_fm_segmentation.py](examples/fft/cellstream_fft_example___auto_fm_segmentation.py). End-to-end tutorials and biological case studies live under [`TUTORIALS/base_cases/`](TUTORIALS/base_cases/) and [`TUTORIALS/case_studies/`](TUTORIALS/case_studies/).

An interactive Google Colab notebook demonstrating core `cellstream` DSP features with example data is available [here](https://colab.research.google.com/drive/1IKTQLDbRJS1Yl-Au3Fsxp6Y7WZNqAvjs?usp=sharing).

---

## Agent Integration (MCP Server)

Start the built-in zero-dependency stdio Model Context Protocol (MCP) server:

```bash
cellstream mcp
```

Example MCP client entry:

```json
{
  "mcpServers": {
    "cellstream": {
      "command": "cellstream",
      "args": ["mcp"]
    }
  }
}
```

Exposed MCP tools:
- `inspect_dataset`: Read acquisition metadata and memory budgets for `.nd2`, `.tif`, `.zarr`, SPIM directories, or entire folders.
- `list_workflows`: Inspect all built-in workflow presets and their default parameters.
- `list_pipeline_stages`: List all atomic composable `[[jobs]]` pipeline bricks and `custom` hook parameters.
- `generate_workflow_toml`: Generate a tailored `.toml` workflow file with custom overrides (compact or `composable = true`).
- `validate_pipeline_toml`: Parse and dry-run validate a `.toml` pipeline without processing pixel arrays.
- `run_pipeline_toml`: Execute (or dry-run) any `.toml` job or preset pipeline.
- `render_3d_volume`: Render `full`, `cutaway`, `smoked_glass`, `slice`, or 2x2 `showcase` PNG cards from a `spectral3d` `.zarr` store.
