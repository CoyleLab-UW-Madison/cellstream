# Case Study 04: Nuclear vs. Cytoplasmic Compartment Masks & Limit-Cycle Isochrons

## Biological Question

In multi-hour live-cell recordings of nuclear-localized `nls-MinDE` oscillators (`U2OS`, 22 h recording), slow intracellular transport and mitotic remodeling shift oscillator dynamics between distinct dynamical regimes:

- `Quiet` (sub-threshold amplitude)
- `Phase1_Flat` (steady nuclear oscillation)
- `Phase2_Throb` (active slow frequency modulation over 25 to 130 min periods)
- `Phase3_Flash` (cytoplasmic translocation bursts with elevated cytoplasmic oscillation amplitude)
- `Phase4_Div` (mitotic / cell-division windows)

Resolving how nuclear and cytoplasmic oscillations co-evolve requires:

1. **Compartment mask separation (`cellstream.compartments.partition_nuclear_cytoplasmic_masks`)**: builds paired nuclear masks (`M_nuc`) and neighbor-safe cytoplasmic annuli (`M_cyto`) separated by a guard-band dilation so nuclear and cytoplasmic signals never cross-contaminate.
2. **Rolling-window Phase Vocoder & Otsu/MAD despiking (`cellstream.manifolds.clean_frequency_series_otsu`)**: extracts nuclear and cytoplasmic frequency/amplitude trajectories over multi-hour streams while rejecting transient neighbor-bleed jumps.
3. **Coupled limit-cycle isochrons & 5-state FM Markov modeling (`cellstream.workflows.wave_navigator`)**: computes phase-binned nuclear and cytoplasmic `(amplitude, frequency)` limit cycles with isochronal coupling struts (`compute_coupled_limit_cycle_isochrons`) and classifies dynamical regimes plus transition probabilities (`classify_fm_states_and_slow_mod`).

## Base Case Built On

- **Base Case `05` (`long_movie_stft_fm`)**: `../../base_cases/05_long_movie_stft_and_fm_tracking/u2os_nls_minde_22h.ome.tif` (`9,901 x 1 x 240 x 240`, `dt = 8.0 s`, 22 h `nls-MinDE`).
- To run rapidly on disk without loading all 9,901 frames into RAM, `LazyMovieStream` streams an 8-hour active window (`frames 6000..9600`). If the large 22 h `.ome.tif` file is absent, the script automatically falls back to a synthetic multi-cell nuclear/cytoplasmic oscillator movie so the workflow remains runnable everywhere.

## How to Run

### 1. Standalone Headless Python Script

```bash
MPLCONFIGDIR=/tmp/mpl python run_case_study_04.py
```

Outputs written to `./outputs/`:
- `case_study_04_nc_isochrons.png`: 4-panel diagnostic figure (nuclear vs. cytoplasmic compartment masks, exemplar Otsu-cleaned frequency timeline with FM state bands, coupled `(Amplitude, Frequency)` limit-cycle isochrons with struts, and pooled 5-state Markov transition matrix).
- `case_study_04_isochrons_summary.csv`: Per-cell nuclear/cytoplasmic frequencies, state occupancies, and slow-modulation periods.

### 2. Interactive Executed Notebook

Open [case_study_04.ipynb](./case_study_04.ipynb) to walk through each analysis step interactively with embedded plots.
