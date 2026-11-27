# cellstream (`0.2.0` / `cellstream2`)

Fast, PyTorch-accelerated digital signal processing, spectral restoration, and declarative workflows for single-cell and tissue microscopy.

`cellstream` provides GPU/CPU-accelerated tools for extracting frequency-domain and time-frequency features from live-cell and 3D volumetric fluorescence microscopy data. Originally developed for [programmable reaction-diffusion systems](https://www.cell.com/cell/fulltext/S0092-8674(23)01339-9?uuid=uuid%3Ab0fd3eba-81d4-4a72-86ea-1f65d8adf288) and [genetically-encoded oscillator circuits](https://www.biorxiv.org/content/10.1101/2025.02.28.640587v1) (GEOs), its modular DSP core now scales seamlessly from 2D monolayer movies to multi-gigabyte 5D lightsheet time-series. Continuous wavelet transforms (CWT) build on the excellent [ssqueezepy](https://github.com/OverLordGoldDragon/ssqueezepy) package, and GPU acceleration is supported on CUDA and Apple Silicon (MPS) while remaining fully runnable on CPU.

---

## Key Capabilities

- **Spectral & Phase-Field Signal Processing**: Fast FFT, CWT, STFT, Hilbert transforms, FIR/bandpass filter banks, Phase Vocoder FM barcode maps (`generate_vocoder_features`), piecewise/coupled CWT responder analysis, topological winding numbers, Forward/Backward FTLE, and GPU particle streamlines (`cellstream.phase`).
- **Single-Cell, Subcellular & Tissue Geometry**: Pure-PyTorch per-label time-series extraction (`scatter_mean_std`, `extract_single_cell_data`), nuclear/cytoplasmic compartment splitting (`cellstream.compartments`), 2D/3D iso-frequency domain segmentation & Hungarian 4D `(z, y, x, f*)` tracking, stoichiometry-to-frequency 2D manifolds & limit-cycle isochrons (`cellstream.manifolds`), and per-cell Zarr cropping (`cellstream.spatial`).
- **Hardware-Aware Metadata & Bounded-Memory Streaming**: Zero-pixel inspection (`inspect_file_metadata`, `build_folder_manifest`) across Nikon `.nd2` (including multi-epoch stitches and DMD stimulation ROIs), OME-TIFF/ImageJ `.tif`, Flamingo SPIM sequence directories, and Zarr v2/v3 stores; automatic RAM/VRAM planning (`plan_memory_strategy`) and chunked `MovieStream` iteration.
- **Z-Stacks, 3D SPIM Restoration & Volumetric Rendering**: Flexible Z-stack policies (`max`, `mean`, `focus_weighted`, post-spectral `spectral_3d`, and 5D `keep`), wave-safe 2D and 3D `(dZ, dY, dX)` registration with label-mask warping (`cellstream.registration`), Fourier inter-channel Z-sweep lag correction, ImageJ/BigTIFF hyperstack export, and standalone offscreen 3D raycast / cutaway wedge / smoked-glass showcase rendering (`cellstream.viz3d`).
- **Declarative `.toml` Workflows, CLI & MCP Server**: Reproducible pipelines via `cellstream run`, six built-in workflow presets (`cellstream templates` / `cellstream init`), and a zero-dependency stdio Model Context Protocol server (`cellstream mcp`) so coding agents can inspect acquisitions, author TOMLs, execute jobs, and render 3D views.

---

## Installation

### Interactive Exploration
For interactive browsing and pixel-level diagnostics, pair `cellstream` with the **[napari-cellstream](https://github.com/CoyleLab-UW-Madison/napari-cellstream)** plugin. Conda environment definitions are provided for single-command setup:

- **GPU / CUDA systems:**
  ```bash
  conda env create -f environment_cuda.yml
  conda activate cellstream-env
  ```

- **CPU-only / macOS systems:**
  ```bash
  conda env create -f environment_cpu.yml
  conda activate cellstream-cpu-env
  ```

### Headless Batch Processing
For compute servers and containerized jobs, use the included `Dockerfile` to run `cellstream` headlessly with CUDA acceleration.

### Manual Installation
Install PyTorch for your CPU, CUDA, or MPS setup (per-label reductions run natively in pure PyTorch with standard PyTorch wheels—no extra custom scatter extension builds are required), then install `cellstream`:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/cellstream
# Or with optional registration (pystackreg), profiling (psutil), and napari extras:
pip install "cellstream[all] @ git+https://github.com/CoyleLab-UW-Madison/cellstream"
```

And for the **[napari-cellstream](https://github.com/CoyleLab-UW-Madison/napari-cellstream)** plugin:

```bash
pip install git+https://github.com/CoyleLab-UW-Madison/napari-cellstream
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
cellstream init volumetric_3d --images ./spim_dir --results-dir ./results -o pipeline.toml

# Dry-run validation (checks inputs and memory budget), then execute
cellstream run pipeline.toml --dry-run
cellstream run pipeline.toml
```

### Built-In Workflow Presets

| Preset (`.toml` workflow) | Example Config | Purpose |
|---|---|---|
| `glp1r_coupling` | [glp1r_coupling.toml](examples/workflows/glp1r_coupling.toml) | Carrier-coupled split Morlet CWT responder analysis with empirical null gating |
| `opto_dmd_triage` | [opto_dmd_triage.toml](examples/workflows/opto_dmd_triage.toml) | Optogenetic DMD ROI partitioning, drift triage, and PRE/ON/POST Phase Vocoder states |
| `stemcell_vocoder` | [stemcell_vocoder.toml](examples/workflows/stemcell_vocoder.toml) | Dual-channel Phase Vocoder FM barcodes, iso-frequency domains, 2D manifold & spatial coherence |
| `nls_wave_navigator` | [nls_wave_navigator.toml](examples/workflows/nls_wave_navigator.toml) | Single-pass windowed navigator, nuclear/cytoplasmic compartment split & limit-cycle isochrons |
| `zstack_3d_waves` | [zstack_3d_waves.toml](examples/workflows/zstack_3d_waves.toml) | 5D `(T, Z, C, Y, X)` post-spectral Z-stack wave projection preserving out-of-phase 3D oscillations |
| `volumetric_3d` *(aliases: `spheroid_3d`, `lightsheet_3d`)* | [spheroid_3d_lightsheet.toml](examples/workflows/spheroid_3d_lightsheet.toml) | End-to-end 3D SPIM restoration, `(dZ, dY, dX)` wave-safe registration, 4D tracking & `viz3d` cards |

Classic job-chain configurations (`cwt`, `fft`, `stft`, `phase`, `crop`) remain supported alongside presets; see `examples/tomls/`.

---

## Python API & Examples

```python
import cellstream as cs

# Zero-pixel hardware inspection + bounded-memory streaming
meta = cs.inspect_file_metadata("path/to/movie.nd2")
with cs.open_stream("path/to/movie.nd2", z_policy="max") as stream:
    vol = stream.read_all()

# Phase Vocoder FM features & standalone offscreen 3D raycast rendering
vocoder = cs.generate_vocoder_features(vol, dt_s=meta.dt_s, min_freq_mhz=8.0, max_freq_mhz=65.0)
rgb = cs.render_volumetric_raycast(
    scalar_zyx=vocoder["freq_mhz"],
    weight_zyx=vocoder["z_score"],
    voxel_um=meta.voxel_um.as_tuple() if meta.voxel_um else (2.5, 0.8, 0.8),
    mode="cutaway",
)
```

Complete runnable scripts and sample data live under `examples/` (`examples/fft/`, `examples/cwt/`, `examples/stft/`, `examples/phase/`, `examples/pixels/`, `examples/spatial/`, `examples/tomls/`, and `examples/workflows/`).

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
- `generate_workflow_toml`: Generate a tailored `.toml` workflow file with custom overrides.
- `validate_pipeline_toml`: Parse and dry-run validate a `.toml` pipeline without processing pixel arrays.
- `run_pipeline_toml`: Execute (or dry-run) any `.toml` job or preset pipeline.
- `render_3d_volume`: Render `full`, `cutaway`, `smoked_glass`, `slice`, or 2x2 `showcase` PNG cards from a `spectral3d` `.zarr` store.
