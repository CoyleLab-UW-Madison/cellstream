"""Custom TOML pipeline hook extending Base Case 01 with manifold and coherence analysis.

Invoked automatically via `[[jobs]] type = "custom"` in `pipeline_with_hook.toml`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cellstream.io import load_dataframe_safely, open_pipeline_zarr
from cellstream.manifolds import apply_manifold_demodulation, fit_reference_manifold
from cellstream.workflows.stemcell_manifold import compute_spatial_coherence_and_geometry


def _clean_stem(path: Path) -> str:
    """Return the store stem without a trailing .zarr suffix."""
    return path.name[:-5] if path.name.lower().endswith(".zarr") else path.stem


def attach_manifold_and_coherence(
    stores: Sequence[Path],
    output: Optional[str] = None,
    z_min: float = 4.0,
    pixel_um: float = 0.65,
    radius_um: float = 35.0,
    min_stoich_diff: float = 0.35,
) -> pd.DataFrame:
    """Read Base Case 01 Zarr outputs, fit the (D, E) manifold, and compute spatial coherence."""
    store_path = Path(stores[0])
    out_dir = Path(output) if output else store_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _clean_stem(store_path)

    root = open_pipeline_zarr(store_path, mode="r")
    masks_2d = np.asarray(root["masks"][:], dtype=np.int32)
    if masks_2d.ndim == 3:
        masks_2d = masks_2d[0]

    tbl_hint = root.attrs.get("cells_table")
    df_path = Path(str(tbl_hint)) if tbl_hint else (out_dir / f"{stem}_cells.parquet")
    df = load_dataframe_safely(df_path)

    if "z_score_mean" in df.columns:
        osc = df[df["z_score_mean"] >= float(z_min)].copy()
        if len(osc) < 5:
            osc = df.copy()
    else:
        osc = df.copy()

    manifold = fit_reference_manifold(
        osc,
        x_col="D_mean",
        y_col="E_mean",
        target_col="freq_mhz_mean",
        bins=16,
        smooth_sigma=1.2,
    )
    demod = apply_manifold_demodulation(osc, manifold, out_prefix="dF")
    enriched = compute_spatial_coherence_and_geometry(
        demod,
        masks=masks_2d,
        pixel_um=float(pixel_um),
        radius_um=float(radius_um),
        freq_col="freq_mhz_mean",
        stoich_col="log2_ED",
        min_stoich_diff=float(min_stoich_diff),
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor="#0b0f17")
    for ax in axes:
        ax.set_facecolor("#111827")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)

    axes[0].scatter(
        enriched["log2_ED"],
        enriched["freq_mhz_mean"],
        c=enriched["dF_manifold"],
        cmap="coolwarm",
        s=36,
        edgecolors="#0f172a",
        linewidths=0.4,
    )
    axes[0].axhline(float(manifold["f_eq"]), color="#fbbf24", ls="--", lw=1.2)
    axes[0].set_title("Custom Hook: Stoichiometry vs. Frequency", color="#f8fafc", fontsize=10.5)
    axes[0].set_xlabel("log2(E / D)", color="#cbd5e1")
    axes[0].set_ylabel("Frequency (mHz)", color="#cbd5e1")

    valid_c = enriched["c_aclonal"].dropna()
    axes[1].hist(valid_c, bins=16, range=(0.0, 1.0), color="#38bdf8", edgecolor="#0f172a", alpha=0.88)
    if not valid_c.empty:
        axes[1].axvline(float(valid_c.median()), color="#fbbf24", ls="--", lw=1.4)
    axes[1].set_title("Custom Hook: Aclonal Coherence Distribution", color="#f8fafc", fontsize=10.5)
    axes[1].set_xlabel("c_aclonal", color="#cbd5e1")
    axes[1].set_ylabel("Cell Count", color="#cbd5e1")

    fig.tight_layout()
    png_path = out_dir / "hook_manifold_summary.png"
    fig.savefig(png_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[manifold_hook] Enriched {len(enriched)} domains; saved {png_path}")
    return enriched
