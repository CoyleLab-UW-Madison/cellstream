"""
cellstream.workflows.stemcell_manifold

Stem-cell & polyclonal differentiation FM-vocoder manifold workflow:
- Dual-channel `(MinD, MinE)` Phase Vocoder via `cs.fft(..., vocoder=True)` / `generate_vocoder_features`
- Iso-frequency wave-node-bridged FM-barcode segmentation (`cs.segment_fm_barcodes`)
- 2D `(D, E) -> Frequency` empirical reference manifold fitting & `dF_stoich` / `dF_manifold` demodulation
- Crofton boundary geometry (`cs.compartments.compute_mask_geometry`) and aclonal spatial
  synchronization metrics (`c_all`, `c_aclonal`, `r_half_um`)
"""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch

from ..compartments import compute_mask_geometry
from .vocoder_atlas import run_vocoder_atlas_workflow

logger = logging.getLogger(__name__)


def compute_spatial_coherence_and_geometry(
    cell_df: pd.DataFrame,
    masks: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pixel_um: float = 1.0,
    radius_um: float = 45.0,
    freq_col: str = "carrier_freq_mhz",
    stoich_col: Optional[str] = "log2_ED",
    min_stoich_diff: float = 0.38,
    shell_edges_um: Sequence[float] = (0.0, 22.0, 38.0, 56.0, 78.0),
) -> pd.DataFrame:
    """
    Attach Crofton mask morphology (`area_px`, `perimeter_crofton_px`, `circularity`)
    via core `compute_mask_geometry` and polyclonal aclonal spatial frequency
    synchronization metrics (`c_all`, `c_aclonal` restricted to
    `|Delta stoich| > min_stoich_diff`, and radial half-decay `r_half_um`).
    """
    from ..io import resolve_column_alias

    out = compute_mask_geometry(cell_df, masks=masks) if masks is not None else cell_df.copy()
    if out.empty:
        return out

    eff_freq_col = resolve_column_alias(out, freq_col)
    if "centroid_y" not in out.columns or "centroid_x" not in out.columns or eff_freq_col is None:
        return out

    xy = np.column_stack([out["centroid_x"].to_numpy(float), out["centroid_y"].to_numpy(float)]) * float(pixel_um)
    freqs = out[eff_freq_col].to_numpy(float)
    n = len(out)

    eff_stoich_col = resolve_column_alias(out, stoich_col) if stoich_col is not None else None
    has_stoich = eff_stoich_col is not None and eff_stoich_col in out.columns
    stoich = out[eff_stoich_col].to_numpy(float) if has_stoich else np.zeros(n, dtype=float)

    c_all = np.full(n, np.nan, dtype=np.float32)
    c_aclonal = np.full(n, np.nan, dtype=np.float32)
    n_nbrs = np.zeros(n, dtype=np.int32)
    r_half = np.full(n, np.nan, dtype=np.float32)

    if n >= 2:
        df_scale = max(float(np.nanstd(freqs)), 2.5)
        dist = np.hypot(xy[:, 0:1] - xy[:, 0:1].T, xy[:, 1:2] - xy[:, 1:2].T)
        valid_f = np.isfinite(freqs)

        for i in range(n):
            if not valid_f[i]:
                continue
            nbr = valid_f & (dist[i] > 0.0) & (dist[i] <= float(radius_um))
            n_nbrs[i] = int(nbr.sum())
            if not np.any(nbr):
                continue
            sim = np.exp(-np.abs(freqs[nbr] - freqs[i]) / df_scale)
            c_all[i] = float(np.mean(sim))

            # Aclonal synchronization: restrict neighbor pairs to cells with distinct expression
            # stoichiometry (|Delta log2(E/D)| > min_stoich_diff) to separate active intercellular
            # coupling from shared sister-cell lineage protein levels.
            if has_stoich and np.isfinite(stoich[i]):
                ac_mask = nbr & np.isfinite(stoich) & (np.abs(stoich - stoich[i]) > float(min_stoich_diff))
                if np.any(ac_mask):
                    c_aclonal[i] = float(np.mean(np.exp(-np.abs(freqs[ac_mask] - freqs[i]) / df_scale)))

            edges = list(shell_edges_um)
            base_sim = c_all[i]
            r_h = float(edges[-1])
            for e0, e1 in zip(edges[:-1], edges[1:]):
                sh = valid_f & (dist[i] > float(e0)) & (dist[i] <= float(e1))
                if np.any(sh):
                    sh_sim = float(np.mean(np.exp(-np.abs(freqs[sh] - freqs[i]) / df_scale)))
                    if sh_sim <= 0.5 * max(base_sim, 1e-6):
                        r_h = 0.5 * (float(e0) + float(e1))
                        break
            r_half[i] = r_h

    out["n_neighbors"] = n_nbrs
    out["c_all"] = c_all
    out["c_aclonal"] = c_aclonal
    out["r_half_um"] = r_half
    return out


def run_stemcell_manifold_workflow(
    images_directory: Union[str, Path],
    masks_directory: Optional[Union[str, Path]] = None,
    output: Optional[Union[str, Path]] = None,
    carrier_channel: int = 0,
    e_channel: Optional[int] = 1,
    min_freq_mhz: float = 8.0,
    max_freq_mhz: float = 65.0,
    register: bool = True,
    z_thresh: float = 5.0,
    e_z_thresh: float = 4.0,
    segment_isofreq: bool = True,
    freq_cliff_mhz: float = 2.25,
    min_area_px: int = 16,
    reference_pattern: Optional[str] = None,
    manifold_bins: int = 20,
    coherence_radius_um: float = 45.0,
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
    save_pixel_table: bool = False,
    dataframe_output_path: Optional[str] = None,
    device: Optional[str] = None,
    d_channel: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute the stem-cell `(D, E)` Phase Vocoder, iso-frequency FM-barcode
    segmentation, 2D stoichiometry reference manifold demodulation, and aclonal
    spatial synchronization workflow.
    """
    if d_channel is not None:
        warnings.warn(
            "Parameter 'd_channel' in run_stemcell_manifold_workflow is deprecated; use 'carrier_channel' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        carrier_channel = int(d_channel)
    return run_vocoder_atlas_workflow(
        images_directory=images_directory,
        masks_directory=masks_directory,
        output=output,
        carrier_channel=carrier_channel,
        e_channel=e_channel,
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        register=register,
        z_thresh=z_thresh,
        e_z_thresh=e_z_thresh,
        segment_isofreq=segment_isofreq,
        freq_cliff_mhz=freq_cliff_mhz,
        min_area_px=min_area_px,
        reference_pattern=reference_pattern,
        manifold_bins=manifold_bins,
        coherence_radius_um=coherence_radius_um,
        downsample_by=downsample_by,
        z_policy=z_policy,
        save_pixel_table=save_pixel_table,
        dataframe_output_path=dataframe_output_path,
        device=device,
    )


__all__ = [
    "compute_spatial_coherence_and_geometry",
    "run_stemcell_manifold_workflow",
]
