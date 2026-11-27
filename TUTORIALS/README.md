# `cellstream` & `napari-cellstream` Video Tutorials

Each directory below is self-contained and directly runnable from its own folder:

| Tutorial | Focus | Dataset | Key Files |
| :--- | :--- | :--- | :--- |
| **[01 — FFT Barcodes & CWT Overlay](./tutorial_01_fft_and_cwt_barcodes/)** | Grayscale playback & zoom, Pixel Inspector (`Shift + Click`), whole-field FFT bins filtering, segmentation-free `False-Color Spectra`, and CWT transparent `freq`-over-`amp` overlay | `example_timeseries_mini_0.tif` (`361 × 2 × 250 × 250`, MinE/MinD) | [Video](./tutorial_01_fft_and_cwt_barcodes/tutorial_01_fft_and_cwt_barcodes.mp4), [README](./tutorial_01_fft_and_cwt_barcodes/README.md), [run_tutorial_01.py](./tutorial_01_fft_and_cwt_barcodes/run_tutorial_01.py) |
| **[02 — Stimulus-Coupled CWT & Export](./tutorial_02_stimulus_coupled_cwt/)** | Constitutive `minD` carrier vs. agonist-induced `PKA`/`PKC` co-oscillation, wavelet `beta` time-vs-frequency tuning (`60 → 6`), carrier-locked CWT (`carrier_channel = 0`), dual-color additive composite, and Zarr export for single-cell masks | `timeseries_for_cwt.tif` (`261 × 3 × 192 × 183`) + `timeseries_masks_for_cwt.tif` | [Video](./tutorial_02_stimulus_coupled_cwt/tutorial_02_stimulus_coupled_cwt.mp4), [README](./tutorial_02_stimulus_coupled_cwt/README.md), [downstream_single_cell_analysis.py](./tutorial_02_stimulus_coupled_cwt/downstream_single_cell_analysis.py) |

See [TUTORIAL_VIDEOS_GUIDELINES.md](file:///home/smcoyle/CODEBASE/napari-cellstream/TUTORIAL_VIDEOS_GUIDELINES.md) in `napari-cellstream` for the Call-and-Response recording standards used to produce these walkthroughs.
