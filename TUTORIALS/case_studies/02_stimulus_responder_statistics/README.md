# Case Study 02: Stimulus Responder Statistics — Spatial Lock-In vs. 1D Soma Averaging

## Biological Question

When an agonist stimulates intracellular kinase signaling (such as PKC or PKA biosensors coupled to a MinD oscillatory carrier), large adherent cells often support **intracellular traveling waves** whose phase sweeps across the cell body.

If you average raw fluorescence across the whole cell mask *before* spectral analysis (1D soma averaging), opposite phases at the front and rear of the cell destructively cancel each other. This attenuates the apparent carrier amplitude, destabilizes coupling estimates, and causes missed or misclassified agonist responders.

This case study compares both approaches head-to-head on the real 3-channel dynamic stimulus movie from Base Case `04`:

1. **Carrier-Weighted Spatial Lock-In** (`compute_spatial_lock_in_coupling` and `cs.cwt.process_cwt_image_cellstreams(..., split_at=61)`): demodulates each pixel's biosensor signal against the local pixel-level carrier phase *before* spatially weighting and aggregating across the cell mask, preserving intracellular traveling waves.
2. **Whole-Cell 1D Soma Averaging** (`extract_cell_traces_from_stack` + `compute_piecewise_coupled_cwt` in `cellstream.workflows.coupling`): averages raw fluorescence over each mask before piecewise Morlet CWT.
3. **Statistical Responder Calling** (`quantify_net_coupling_and_responders`): subtracts the `NONOSC` noise floor, computes baseline-subtracted net coupling (`dk_net`), and assigns multi-tier responder classes (`DUAL_RESPONDER`, `CH1_RESPONDER`, `CH2_RESPONDER`, `CARRIER_STOP`, `NONRESP`, `NONOSC`) under both methods.

## Base Case Built On

- **Base Case `04` (`dynamic_cwt_lock_in`)**:
  - `../../base_cases/04_dynamic_stimulus_cwt_lock_in/timeseries_for_cwt.tif` (`261 x 3 x 192 x 183`, `dt = 2.997 s`, Ch0 = MinD carrier, Ch1 = PKC biosensor, Ch2 = PKA biosensor, agonist applied at frame `61`).
  - `../../base_cases/04_dynamic_stimulus_cwt_lock_in/timeseries_masks_for_cwt.tif` (6 tracked cells).

## How to Run

### 1. Standalone Headless Python Script

```bash
MPLCONFIGDIR=/tmp/mpl python run_case_study_02.py
```

Outputs written to `./outputs/`:
- `case_study_02_lock_in_vs_soma.png`: 4-panel diagnostic comparison showing wave-cancellation attenuation vs. cell area, exemplar large-cell `dk_net` trajectories, spatial lock-in population heatmap, and side-by-side responder calls.
- `case_study_02_responders.csv`: Per-cell comparison table of carrier amplitude preservation, peak/sustained `dk_net`, onset latency, phase coherence, and responder class for both methods.

### 2. Interactive Executed Notebook

Open [case_study_02.ipynb](./case_study_02.ipynb) to walk through each comparison step interactively with inline plots.
