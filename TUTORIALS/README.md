# `cellstream` & `napari-cellstream` Tutorials & Extended Case Studies

The tutorials are organized into two complementary categories:

1. **Base-Case Workflows (`base_cases/01..06`)**: Minimal, physically calibrated (`mHz`) starter workflows covering every core capability of `cellstream` and `napari-cellstream`.
2. **Extended Biological Case Studies (`case_studies/01..05`)**: Advanced downstream analyses showing how to go beyond a Base-Case `.toml` preset using specialized Python modules or a `[[jobs]] type = "custom"` pipeline hook.

---

## 4-Way Exact Parity for Base-Case Workflows

Every Base Case in `base_cases/01..06` follows a single-source-of-truth workflow design with exact 4-way parity:

**Build in Napari -> Export `.toml` -> Identical built-in preset -> CLI `cellstream run` & Jupyter notebook**

- **Interactive GUI (`napari-cellstream`)**: Load the movie, configure transforms interactively with the Pixel Inspector and `Sync Band -> Transforms`, or apply the matching built-in preset directly from the `Load / Apply .toml` dropdown. Clicking `Export .toml` emits the exact same declarative job specification.
- **Shared Built-In Preset Registry (`cellstream.workflows.templates`)**: Both `napari-cellstream`'s `Load / Apply .toml` dropdown and `cellstream init <preset>` serialize from the same canonical preset definitions (`examples/workflows/*.toml`).
- **Declarative CLI Pipeline (`pipeline.toml`)**: Run headlessly on single files or multi-movie folders via `cellstream run pipeline.toml` (with `--dry-run` validation).
- **Executed Notebook & Companion Script (`tutorial_0X.ipynb`, `run_tutorial_0X.py`)**: Step-by-step Python walkthrough reproducing the same workflow with inline plots and saved diagnostic outputs.

---

## Category 1 — Base-Case Workflows (`base_cases/01..06`)

| Base Case | Built-In Preset ID | Dataset & Core Focus | Declarative `.toml` | Notebook (`.ipynb`) | Python Script | GUI Video |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[01 — FM Barcodes & Phase Vocoder](./base_cases/01_fm_barcodes_and_vocoder/)** | `fm_barcodes_vocoder` | `example_timeseries_mini_0.tif` (`361 x 2 x 250 x 250`) — sub-bin Phase Vocoder + Spatial Lock-In and mask-free iso-frequency FM domain segmentation | [pipeline.toml](./base_cases/01_fm_barcodes_and_vocoder/pipeline.toml) | [tutorial_01.ipynb](./base_cases/01_fm_barcodes_and_vocoder/tutorial_01.ipynb) | [run_tutorial_01.py](./base_cases/01_fm_barcodes_and_vocoder/run_tutorial_01.py) | [tutorial_01.mp4](./base_cases/01_fm_barcodes_and_vocoder/tutorial_01.mp4) |
| **[02 — Biosensor Lock-In with Masks](./base_cases/02_biosensor_lock_in_with_masks/)** | `biosensor_lock_in` | `example_timeseries_mini_0.tif` + `example_timeseries_mini_0_masks.tif` — auto channel lag alignment + Phase Vocoder & Carrier-Weighted Spatial Lock-In on external masks | [pipeline.toml](./base_cases/02_biosensor_lock_in_with_masks/pipeline.toml) | [tutorial_02.ipynb](./base_cases/02_biosensor_lock_in_with_masks/tutorial_02.ipynb) | [run_tutorial_02.py](./base_cases/02_biosensor_lock_in_with_masks/run_tutorial_02.py) | [tutorial_02.mp4](./base_cases/02_biosensor_lock_in_with_masks/tutorial_02.mp4) |
| **[03 — Dual-Phase 2x2 Unmixing](./base_cases/03_dual_phase_unmixing/)** | `dual_phase_unmix` / `dual_phase_unmix_live_3ch` | `front_seat_pka_2ch.ome.tif` & `back_seat_pka_3ch.ome.tif` + masks — closed-form 2x2 front-seat (`MinD`) vs. back-seat (`MinE`) unmixing in fixed (`-34 deg`) and live 3-channel modes | [pipeline.toml](./base_cases/03_dual_phase_unmixing/pipeline.toml) | [tutorial_03.ipynb](./base_cases/03_dual_phase_unmixing/tutorial_03.ipynb) | [run_tutorial_03.py](./base_cases/03_dual_phase_unmixing/run_tutorial_03.py) | [tutorial_03.mp4](./base_cases/03_dual_phase_unmixing/tutorial_03.mp4) |
| **[04 — Dynamic Stimulus CWT Lock-In](./base_cases/04_dynamic_stimulus_cwt_lock_in/)** | `dynamic_cwt_lock_in` | `timeseries_for_cwt.tif` (`261 x 3 x 192 x 183`) + tracked masks — seam-safe `split_at` CWT frequency and Carrier-Weighted Spatial Lock-In trajectories across agonist addition | [pipeline.toml](./base_cases/04_dynamic_stimulus_cwt_lock_in/pipeline.toml) | [tutorial_04.ipynb](./base_cases/04_dynamic_stimulus_cwt_lock_in/tutorial_04.ipynb) | [run_tutorial_04.py](./base_cases/04_dynamic_stimulus_cwt_lock_in/run_tutorial_04.py) | [tutorial_04.mp4](./base_cases/04_dynamic_stimulus_cwt_lock_in/tutorial_04.mp4) |
| **[05 — Long-Movie STFT & FM Tracking](./base_cases/05_long_movie_stft_and_fm_tracking/)** | `long_movie_stft_fm` | `u2os_nls_minde_22h.ome.tif` (`9,901 x 1 x 240 x 240`, `22 h`) — lazy disk streaming, rolling high-pass STFT ridges, and dynamic FM-barcode segmentation + LAP tracking | [pipeline.toml](./base_cases/05_long_movie_stft_and_fm_tracking/pipeline.toml) | [tutorial_05.ipynb](./base_cases/05_long_movie_stft_and_fm_tracking/tutorial_05.ipynb) | [run_tutorial_05.py](./base_cases/05_long_movie_stft_and_fm_tracking/run_tutorial_05.py) | [tutorial_05.mp4](./base_cases/05_long_movie_stft_and_fm_tracking/tutorial_05.mp4) |
| **[06 — Volumetric 3D Spheroid Waves](./base_cases/06_volumetric_3d_spheroid/)** | `volumetric_3d_waves` | `d10_s2_starved_EGF_spim/` (`802 x 34 x 2 x 192 x 208` SPIM) — 5D ingest, 3D wave-safe registration, Fourier Z-sweep lag alignment, 3D Vocoder, and anisotropic 3D FM domains | [pipeline.toml](./base_cases/06_volumetric_3d_spheroid/pipeline.toml) | [tutorial_06.ipynb](./base_cases/06_volumetric_3d_spheroid/tutorial_06.ipynb) | [run_tutorial_06.py](./base_cases/06_volumetric_3d_spheroid/run_tutorial_06.py) | [tutorial_06.mp4](./base_cases/06_volumetric_3d_spheroid/tutorial_06.mp4) |

---

## Category 2 — Extended Biological Case Studies (`case_studies/01..05`)

Each case study builds on a Base-Case dataset or `.toml` preset to solve a specific biological analysis problem in Python (including `[[jobs]] type = "custom"` hook integration):

| Case Study | Extends Base Case | Biological Focus & Key Modules | Notebook (`.ipynb`) | Python Script | Extras |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[01 — Stoichiometry Manifold & Aclonal Coherence](./case_studies/01_stoichiometry_manifold_and_coherence/)** | Base Case `01` (+ masks from `02`) | Empirical 2D `(D, E) -> Frequency` reference manifold fitting, intrinsic/extrinsic residual demodulation (`cellstream.manifolds`), and aclonal spatial neighborhood coherence (`cellstream.workflows.stemcell_manifold`) | [case_study_01.ipynb](./case_studies/01_stoichiometry_manifold_and_coherence/case_study_01.ipynb) | [run_case_study_01.py](./case_studies/01_stoichiometry_manifold_and_coherence/run_case_study_01.py) | [pipeline_with_hook.toml](./case_studies/01_stoichiometry_manifold_and_coherence/pipeline_with_hook.toml) + [manifold_hook.py](./case_studies/01_stoichiometry_manifold_and_coherence/manifold_hook.py) |
| **[02 — Stimulus Responder Statistics](./case_studies/02_stimulus_responder_statistics/)** | Base Case `04` | Head-to-head comparison of Carrier-Weighted Spatial Lock-In (`compute_spatial_lock_in_coupling`, `process_cwt_image_cellstreams`) vs. whole-cell 1D soma averaging (`compute_piecewise_coupled_cwt`) and multi-tier responder calling (`quantify_net_coupling_and_responders`) in `cellstream.workflows.coupling` | [case_study_02.ipynb](./case_studies/02_stimulus_responder_statistics/case_study_02.ipynb) | [run_case_study_02.py](./case_studies/02_stimulus_responder_statistics/run_case_study_02.py) | — |
| **[03 — Optogenetic DMD Zone Triage](./case_studies/03_opto_dmd_triage/)** | Base Case `01` (+ masks from `02`) | Nikon-format DMD stimulation polygon rasterization (`rasterize_dmd_rois`), scatter guard-band partitioning (`partition_dmd_zones` in `cellstream.workflows.opto_triage`), and piecewise `PRE` / `ON` / `POST` frequency-shift phenotype triage | [case_study_03.ipynb](./case_studies/03_opto_dmd_triage/case_study_03.ipynb) | [run_case_study_03.py](./case_studies/03_opto_dmd_triage/run_case_study_03.py) | Standalone synthetic DMD ROIs |
| **[04 — Nuclear/Cytoplasmic Limit-Cycle Isochrons](./case_studies/04_nuclear_cytoplasmic_isochrons/)** | Base Case `05` | Nuclear vs. neighbor-safe cytoplasmic annulus mask construction (`cellstream.compartments`), Otsu/MAD trace despiking (`cellstream.manifolds`), coupled limit-cycle isochrons, and 5-state FM Markov modeling (`cellstream.workflows.wave_navigator`) | [case_study_04.ipynb](./case_studies/04_nuclear_cytoplasmic_isochrons/case_study_04.ipynb) | [run_case_study_04.py](./case_studies/04_nuclear_cytoplasmic_isochrons/run_case_study_04.py) | Automatic synthetic fallback |
| **[05 — Volumetric 3D Raycast Showcase](./case_studies/05_volumetric_3d_raycast_showcase/)** | Base Case `06` | Offscreen `cellstream.viz3d` optical slicing (`render_optical_slice_fm`), Beer-Lambert `full` / `cutaway` / `smoked_glass` raycasting (`render_volumetric_raycast`), 2x2 showcase cards (`save_volumetric_showcase_card`), and 3D cutaway wave-playback montages | [case_study_05.ipynb](./case_studies/05_volumetric_3d_raycast_showcase/case_study_05.ipynb) | [run_case_study_05.py](./case_studies/05_volumetric_3d_raycast_showcase/run_case_study_05.py) | Automatic synthetic 3D fallback |

---

## Interactive `napari-cellstream` Controls

All Base-Case workflows share the same interactive controls in `napari-cellstream`:
- **Unified `Open Movie` (`Auto | In-Memory | Lazy Stream | 3D / SPIM`) + editable `dt (s)` chip**: loads 4D movies, multi-hour lazy streams, and 5D SPIM folders in one bar with live frame-interval overrides.
- **Pixel Inspector + `Sync Band -> Transforms`**: pushes an inspected pixel's physical `mHz` window directly into FFT, CWT, STFT, and FM Auto-Segment widgets.
- **Shared `Load / Apply .toml` Dropdown & `Export .toml`**: applies any of the 7 canonical built-in presets directly to an active Napari Workspace or exports any interactive workflow into an identical `cellstream run` `.toml` pipeline.
- **Zarr v2/v3 & Table Export**: persists compact spectral outputs, single-cell `/tables`, and editable masks for downstream Python scripts or case-study notebooks.

Archived legacy tutorial folders and older configuration templates remain available under [`../examples/legacy/`](../examples/legacy/).
