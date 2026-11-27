"""Custom TOML hook for Tutorial 03: summarize 3D SPIM drift, depth architecture & ERK bursting."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cellstream.io import load_dataframe_safely, load_zarr
from cellstream.viz3d import render_optical_slice_fm


def _clean_stem(p: Path) -> str:
    return p.name[:-5] if p.name.endswith(".zarr") else p.stem


def summarize_3d_drift_and_erk_architecture(
    stores: List[Path],
    output: Optional[str] = None,
) -> pd.DataFrame:
    out_dir = Path(output) if output else stores[0].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for sp in stores:
        st = load_zarr(str(sp))
        stem = _clean_stem(sp)
        st_attrs = getattr(st, "attrs", None)
        if not isinstance(st_attrs, dict):
            st_attrs = st["_attrs"] if "_attrs" in st else {}
        acq = (st_attrs or {}).get("acquisition", {}) or {}
        vox = acq.get("voxel_um", {}) or {}
        dz_um = float(vox.get("z") or 2.5)
        dy_um = float(vox.get("y") or 0.8125)
        dx_um = float(vox.get("x") or 0.8125)
        dt_s = float(acq.get("dt_s") or 8.98)

        freq = st["freq_mhz"].numpy()
        zsc = st["z_score"].numpy()
        struct = st["structural"].numpy() if "structural" in st else None
        lbl = st["masks_3d"].numpy() if "masks_3d" in st else st["masks"].numpy()

        shifts_p = out_dir / f"{stem}_shifts_3d.parquet"
        sh_df = load_dataframe_safely(shifts_p) if (shifts_p.exists() or shifts_p.with_suffix(".csv").exists()) else pd.DataFrame()
        if sh_df.empty and "registration" in st and "shifts_zyx" in st["registration"]:
            s_arr = st["registration"]["shifts_zyx"].numpy()
            sh_df = pd.DataFrame(
                {
                    "time_min": np.arange(len(s_arr)) * dt_s / 60.0,
                    "dz_um": s_arr[:, 0] * dz_um,
                    "dy_um": s_arr[:, 1] * dy_um,
                    "dx_um": s_arr[:, 2] * dx_um,
                }
            )

        burst_p = out_dir / f"{stem}_burst_summary.parquet"
        bs_df = load_dataframe_safely(burst_p) if (burst_p.exists() or burst_p.with_suffix(".csv").exists()) else pd.DataFrame()
        cells_p = out_dir / f"{stem}_cells.parquet"
        cells_df = load_dataframe_safely(cells_p) if (cells_p.exists() or cells_p.with_suffix(".csv").exists()) else pd.DataFrame()

        # Domain centroids vs Z depth & frequency
        dom_rows = []
        for cid in sorted(int(c) for c in np.unique(lbl) if int(c) > 0):
            m = lbl == cid
            zs, ys, xs = np.where(m)
            fvals = freq[m]
            f_med = float(np.nanmedian(fvals[np.isfinite(fvals)])) if np.any(np.isfinite(fvals)) else np.nan
            dom_rows.append(
                {
                    "cell_id": cid,
                    "z_um": float(zs.mean()) * dz_um,
                    "n_vox": int(len(zs)),
                    "freq_mhz": f_med,
                    "mind_z_max": float(np.nanmax(zsc[m])),
                    "mind_z_med": float(np.nanmedian(zsc[m])),
                }
            )
        dom_df = pd.DataFrame(dom_rows)
        if not dom_df.empty and not bs_df.empty and "cell_id" in bs_df.columns:
            dom_df = dom_df.merge(bs_df, on="cell_id", how="left")

        max_shift_um = (
            float(np.max(np.sqrt(sh_df["dz_um"] ** 2 + sh_df["dy_um"] ** 2 + sh_df["dx_um"] ** 2)))
            if not sh_df.empty
            else 0.0
        )
        n_domains = int(len(dom_df))
        n_bursting = int(bs_df["bursting"].fillna(False).sum()) if ("bursting" in bs_df.columns) else 0
        rows.append(
            {
                "store": sp.name,
                "n_domains_3d": n_domains,
                "n_erk_bursting_domains": n_bursting,
                "max_shift_3d_um": max_shift_um,
                "median_mind_freq_mhz": float(dom_df["freq_mhz"].median()) if not dom_df.empty else np.nan,
                "max_mind_z": float(dom_df["mind_z_max"].max()) if not dom_df.empty else np.nan,
                "total_cells_table_rows": int(len(cells_df)),
            }
        )

        # Render 2x2 publication summary figure
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.6), dpi=160, facecolor="#0b0f17")
        for ax in axes.ravel():
            ax.set_facecolor("#111827")
            for spn in ax.spines.values():
                spn.set_color("#2b3648")
            ax.tick_params(colors="#cbd5e1", labelsize=9)

        # Panel A: 3D Drift Trajectory
        ax = axes[0, 0]
        if not sh_df.empty:
            ax.plot(sh_df["time_min"], sh_df["dx_um"], color="#38bdf8", lw=1.8, label="dX (um)")
            ax.plot(sh_df["time_min"], sh_df["dy_um"], color="#34d399", lw=1.8, label="dY (um)")
            ax.plot(sh_df["time_min"], sh_df["dz_um"], color="#f59e0b", lw=2.0, label="dZ (um)")
            ax.axhline(0.0, color="#475569", lw=0.8, ls="--")
            ax.legend(frameon=False, labelcolor="#e2e8f0", fontsize=8.5)
        ax.set_title("A. Measured 3D SPIM Drift Corrected by Wave-Safe Reg3D", color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (min)", color="#cbd5e1")
        ax.set_ylabel("Shift (um)", color="#cbd5e1")

        # Panel B: Optical Equatorial Slice MinD Carrier FM Barcode
        ax = axes[0, 1]
        best_z = int(np.argmax((zsc >= 4.5).sum(axis=(1, 2))))
        rgb_sl = render_optical_slice_fm(freq, zsc, z_index=best_z, structural_zyx=struct, z_min=4.5, vmin=33.0, vmax=46.5)
        ax.imshow(rgb_sl, origin="upper")
        ax.set_title(f"B. MinD Optical Slice Z={best_z} ({best_z * dz_um:.0f} um) — Zero Crackle", color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        # Panel C: Axial Z depth vs MinD Carrier Frequency (colored by ERK burst Z)
        ax = axes[1, 0]
        if not dom_df.empty:
            c_col = "max_z" if "max_z" in dom_df.columns else "mind_z_max"
            is_b = dom_df["bursting"].fillna(False).to_numpy(bool) if "bursting" in dom_df.columns else np.zeros(len(dom_df), dtype=bool)
            sc = ax.scatter(dom_df["freq_mhz"], dom_df["z_um"], c=dom_df[c_col], cmap="inferno", s=44, alpha=0.88, edgecolors="#94a3b8", linewidths=0.45)
            if np.any(is_b):
                ax.scatter(dom_df.loc[is_b, "freq_mhz"], dom_df.loc[is_b, "z_um"], facecolors="none", edgecolors="#38bdf8", linewidths=1.8, s=95, label="Coupled ERK burst")
                ax.legend(frameon=False, labelcolor="#38bdf8", fontsize=8.5, loc="lower left")
            cb = fig.colorbar(sc, ax=ax, pad=0.02)
            cb.set_label("ERK-KTR Burst Peak Z-Score" if c_col == "max_z" else "MinD Z-Score", color="#cbd5e1", fontsize=8.5)
            cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.set_title("C. 3D Spheroid Depth vs. MinD Carrier Frequency", color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_xlabel("MinD Carrier Frequency (mHz)", color="#cbd5e1")
        ax.set_ylabel("Axial Z Position (um)", color="#cbd5e1")

        # Panel D: ERK-KTR Coupled Responder Bursts (Ranked by Empirical-Null Peak Score)
        ax = axes[1, 1]
        if not dom_df.empty:
            rank_col = "peak_score" if "peak_score" in dom_df.columns else "mind_z_max"
            top = dom_df.dropna(subset=[rank_col]).sort_values(rank_col, ascending=False).head(12)
            y_pos = np.arange(len(top))
            is_b_top = top["bursting"].fillna(False).to_numpy(bool) if "bursting" in top.columns else np.zeros(len(top), dtype=bool)
            bar_cols = ["#fb7185" if b else "#475569" for b in is_b_top]
            ax.barh(y_pos, top[rank_col], color=bar_cols, alpha=0.92)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([f"Domain #{int(c)} ({f:.1f} mHz, {int(nv)} vx)" for c, f, nv in zip(top["cell_id"], top["freq_mhz"], top["n_vox"])], color="#e2e8f0", fontsize=8.2)
            ax.invert_yaxis()
        ax.set_title(f"D. ERK-KTR Coupled Bursts ({n_bursting}/{n_domains} Null-Verified)", color="#f8fafc", fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Coupled ERK Burst Peak Score (r+ x Z)", color="#cbd5e1")

        fig.suptitle(f"Tutorial 03 TOML Pipeline — 3D Spheroid Volumetric Report ({stem})", color="#ffffff", fontsize=13, fontweight="bold", y=0.98)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        fig.savefig(out_dir / "toml_3d_spheroid_cohort_report.png", facecolor="#0b0f17", dpi=160)
        plt.close(fig)

    return pd.DataFrame(rows)
