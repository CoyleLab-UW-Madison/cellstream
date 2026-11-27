# `cellstream` & `napari-cellstream` Video Tutorials

Each directory below is self-contained and runnable three ways directly from its own folder: **GUI video / `--gui` launcher**, **headless Python post-GUI script**, and **declarative `.toml` CLI pipeline**:

| Tutorial | Dataset & Focus | GUI (`napari`) | Python Script (`outputs/`) | Declarative `.toml` (`outputs/toml_pipeline/`) |
| :--- | :--- | :--- | :--- | :--- |
| **[01 — FFT Barcodes & CWT Overlay](./tutorial_01_fft_and_cwt_barcodes/)** | `example_timeseries_mini_0.tif` (`361 × 2 × 250 × 250`, MinE/MinD) — frequency barcoding & `freq`/`amp` overlay | [Video](./tutorial_01_fft_and_cwt_barcodes/tutorial_01_fft_and_cwt_barcodes.mp4) · `python run_tutorial_01.py --gui` | [run_tutorial_01.py](./tutorial_01_fft_and_cwt_barcodes/run_tutorial_01.py) | [tutorial_01_pipeline.toml](./tutorial_01_fft_and_cwt_barcodes/tutorial_01_pipeline.toml) + [tutorial_01_hooks.py](./tutorial_01_fft_and_cwt_barcodes/tutorial_01_hooks.py) |
| **[02 — Stimulus-Coupled CWT & Export](./tutorial_02_stimulus_coupled_cwt/)** | `timeseries_for_cwt.tif` (`261 × 3 × 192 × 183`) + masks — agonist-induced `PKA`/`PKC` co-oscillation, wavelet `beta` (`60 → 6`), `cyan+magenta` composite & Zarr export | [Video](./tutorial_02_stimulus_coupled_cwt/tutorial_02_stimulus_coupled_cwt.mp4) · `python downstream_single_cell_analysis.py --gui` | [downstream_single_cell_analysis.py](./tutorial_02_stimulus_coupled_cwt/downstream_single_cell_analysis.py) | [tutorial_02_pipeline.toml](./tutorial_02_stimulus_coupled_cwt/tutorial_02_pipeline.toml) + [tutorial_02_hooks.py](./tutorial_02_stimulus_coupled_cwt/tutorial_02_hooks.py) |

See [TUTORIAL_VIDEOS_GUIDELINES.md](file:///home/smcoyle/CODEBASE/napari-cellstream/TUTORIAL_VIDEOS_GUIDELINES.md) in `napari-cellstream` for the Call-and-Response recording standards used to produce these walkthroughs.
