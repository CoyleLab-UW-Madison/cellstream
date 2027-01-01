"""
cellstream.qc_report

Self-contained batch HTML QC report generator (`qc_report.html`) for rapid
plate-level triage: FM barcode thumbnails (base64 PNG), cell counts, median
carrier frequency (mHz) & CFAR Z-score, max registration drift (px / um),
and warning badges (`FAILED`, `ZERO MASKS`, `HIGH DRIFT`, `LOW SNR`, `OK`).
"""

from __future__ import annotations

import base64
import datetime
import html
import io
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .io import (
    load_dataframe_safely,
    open_pipeline_zarr,
    read_cell_table,
    resolve_column_alias,
)

logger = logging.getLogger(__name__)


@dataclass
class FOVQCRecord:
    """Per-FOV summary metrics, warning badges, and embedded thumbnail for `qc_report.html`."""

    movie_stem: str
    source_file: str = ""
    position: str = ""
    status: str = "ok"
    n_cells: int = 0
    median_freq_mhz: float = float("nan")
    iqr_freq_mhz: float = float("nan")
    median_z_score: float = float("nan")
    median_amp: float = float("nan")
    max_drift_px: float = float("nan")
    max_drift_um: float = float("nan")
    elapsed_s: float = float("nan")
    peak_ram_mb: float = float("nan")
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    thumbnail_b64: str = ""
    thumbnail_caption: str = ""


def _array_to_png_b64(rgb: np.ndarray) -> str:
    """Encode a `(H, W, 3)` uint8 RGB image to a base64 PNG string."""
    import matplotlib.image as mpimg

    buf = io.BytesIO()
    mpimg.imsave(buf, np.asarray(rgb, dtype=np.uint8), format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _downsample_2d_nn(arr: np.ndarray, max_dim: int = 220) -> np.ndarray:
    """Nearest-neighbor strided decimation keeping aspect ratio within `max_dim`."""
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if max(h, w) <= max_dim or h <= 0 or w <= 0:
        return arr
    step = max(1, int(math.ceil(max(h, w) / float(max_dim))))
    return arr[::step, ::step]


def _render_fm_thumbnail(
    freq_map: Optional[np.ndarray],
    z_map: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    backdrop: Optional[np.ndarray] = None,
    *,
    z_thresh: float = 3.5,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    max_dim: int = 220,
) -> Tuple[str, str]:
    """Render a compact base64 PNG FM barcode thumbnail (or colored mask fallback)."""
    import matplotlib

    def _collapse_2d(a: Optional[np.ndarray], ref_z: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if a is None:
            return None
        arr = np.squeeze(np.asarray(a))
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3:
            # Collapse 3D (Z, H, W) using peak Z-score slice when available, else max
            if ref_z is not None:
                rz = np.squeeze(np.asarray(ref_z))
                if rz.ndim == 3 and rz.shape == arr.shape:
                    best_z = np.argmax(np.nan_to_num(rz, nan=0.0), axis=0)
                    yy, xx = np.indices(arr.shape[1:])
                    return arr[best_z, yy, xx]
            return np.nanmax(arr, axis=0)
        return None

    f2d = _collapse_2d(freq_map, ref_z=z_map)
    z2d = _collapse_2d(z_map, ref_z=z_map)
    m2d = _collapse_2d(masks)
    b2d = _collapse_2d(backdrop)

    # Case 1: FM frequency + SNR barcode thumbnail (with optional grayscale backdrop & mask outlines)
    if f2d is not None:
        f2d = _downsample_2d_nn(f2d.astype(np.float32, copy=False), max_dim=max_dim)
        h, w = f2d.shape
        rgb = np.full((h, w, 3), 18.0 / 255.0, dtype=np.float32)

        if b2d is not None:
            b2d_s = _downsample_2d_nn(b2d.astype(np.float32, copy=False), max_dim=max_dim)
            if b2d_s.shape == (h, w):
                fin_b = b2d_s[np.isfinite(b2d_s)]
                if fin_b.size > 0:
                    lo_b, hi_b = np.percentile(fin_b, [2.0, 99.0])
                    gray = np.clip((b2d_s - lo_b) / max(float(hi_b - lo_b), 1e-6), 0.0, 1.0) * 0.45
                    rgb[..., 0] = gray
                    rgb[..., 1] = gray
                    rgb[..., 2] = gray

        active = np.isfinite(f2d) & (f2d > 0.0)
        if z2d is not None:
            z2d_s = _downsample_2d_nn(z2d.astype(np.float32, copy=False), max_dim=max_dim)
            if z2d_s.shape == (h, w):
                active &= np.isfinite(z2d_s) & (z2d_s >= float(z_thresh))

        if np.any(active):
            vals = f2d[active]
            vmin = float(min_freq_mhz) if min_freq_mhz is not None else float(np.percentile(vals, 2.0))
            vmax = float(max_freq_mhz) if max_freq_mhz is not None else float(np.percentile(vals, 98.0))
            if vmax <= vmin + 1e-3:
                vmin, vmax = max(0.0, vmin - 5.0), vmax + 5.0
            norm = np.clip((f2d - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
            cmap = matplotlib.colormaps["turbo"]
            rgba = cmap(norm).astype(np.float32)
            rgb[active] = rgba[active, :3]
            caption = f"FM barcode ({vmin:.0f}–{vmax:.0f} mHz, Z≥{z_thresh:g})"
        else:
            caption = f"FM map (no px Z≥{z_thresh:g})"

        if m2d is not None:
            m2d_s = _downsample_2d_nn(m2d.astype(np.int32, copy=False), max_dim=max_dim)
            if m2d_s.shape == (h, w) and np.any(m2d_s > 0):
                edge = np.zeros((h, w), dtype=bool)
                edge[:-1, :] |= m2d_s[:-1, :] != m2d_s[1:, :]
                edge[:, :-1] |= m2d_s[:, :-1] != m2d_s[:, 1:]
                edge &= (m2d_s > 0)
                rgb[edge] = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        return _array_to_png_b64(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)), caption

    # Case 2: Mask-only fallback (e.g., `output_mode = "tables"` with `<stem>_fm_masks.tif`)
    if m2d is not None:
        m2d_s = _downsample_2d_nn(m2d.astype(np.int32, copy=False), max_dim=max_dim)
        h, w = m2d_s.shape
        rgb = np.full((h, w, 3), 20, dtype=np.uint8)
        max_id = int(m2d_s.max()) if m2d_s.size > 0 else 0
        if max_id > 0:
            rng = np.random.default_rng(42)
            hues = rng.uniform(0.0, 1.0, size=max_id + 1)
            hsv = np.stack([hues, np.full_like(hues, 0.72), np.full_like(hues, 0.90)], axis=-1)
            pal = (matplotlib.colors.hsv_to_rgb(hsv) * 255.0).astype(np.uint8)
            pal[0] = np.array([20, 24, 34], dtype=np.uint8)
            fg = m2d_s > 0
            rgb[fg] = pal[m2d_s[fg]]
            edge = np.zeros((h, w), dtype=bool)
            edge[:-1, :] |= m2d_s[:-1, :] != m2d_s[1:, :]
            edge[:, :-1] |= m2d_s[:, :-1] != m2d_s[:, 1:]
            rgb[edge & fg] = 245
        return _array_to_png_b64(rgb), "Segmentation masks"

    return "", "No spatial map"


def _extract_zarr_maps_and_meta(
    zarr_path: Path,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
    """Load `(freq_map, z_map, masks, backdrop, pixel_um)` from a compact or full `.zarr` store."""
    if not zarr_path.exists():
        return None, None, None, None, None
    try:
        root = open_pipeline_zarr(zarr_path, mode="r")
    except Exception as exc:
        logger.debug("Could not open %s for QC thumbnail: %s", zarr_path, exc)
        return None, None, None, None, None

    car_ch = int(root.attrs.get("carrier_channel", 0) or 0)
    acq = root.attrs.get("acquisition") if isinstance(root.attrs.get("acquisition"), dict) else {}
    vox = acq.get("voxel_um") if isinstance(acq, dict) else None
    px_um = float(vox["x"]) if (isinstance(vox, dict) and vox.get("x")) else None

    freq_map = z_map = masks = backdrop = None
    if "freq_mhz" in root and "z_score" in root:
        freq_map = np.asarray(root["freq_mhz"][:])
        z_map = np.asarray(root["z_score"][:])
    elif "vocoder" in root and "freq_mhz" in root["vocoder"] and "z_score" in root["vocoder"]:
        fa = np.asarray(root["vocoder"]["freq_mhz"][:])
        za = np.asarray(root["vocoder"]["z_score"][:])
        c_idx = min(car_ch, fa.shape[0] - 1) if fa.ndim >= 3 else 0
        freq_map = fa[c_idx] if fa.ndim >= 3 else fa
        z_map = za[c_idx] if za.ndim >= 3 else za
    elif "fft" in root:
        for fk in ("processed", "raw_timeseries"):
            if fk in root["fft"]:
                fg = root["fft"][fk]
                if "frequencies_mhz" in fg and "queried_z_score" in fg:
                    fa = np.squeeze(np.asarray(fg["frequencies_mhz"][:]))
                    za = np.squeeze(np.asarray(fg["queried_z_score"][:]))
                    c_idx = min(car_ch, fa.shape[0] - 1) if fa.ndim >= 3 else 0
                    freq_map = fa[c_idx] if fa.ndim >= 3 else fa
                    z_map = za[c_idx] if za.ndim >= 3 else za
                    if "mean_levels" in fg:
                        ml = np.squeeze(np.asarray(fg["mean_levels"][:]))
                        backdrop = ml[min(car_ch, ml.shape[0] - 1)] if ml.ndim >= 3 else ml
                    break

    if backdrop is None and "structural" in root:
        backdrop = np.asarray(root["structural"][:])
    if "masks" in root:
        masks = np.asarray(root["masks"][:])
    elif "masks_3d" in root:
        masks = np.asarray(root["masks_3d"][:])

    return freq_map, z_map, masks, backdrop, px_um


def _read_max_drift(out_dir: Path, stem: str, pixel_um: Optional[float] = None) -> Tuple[float, float]:
    """Read maximum Euclidean registration drift `(max_drift_px, max_drift_um)` for `stem`."""
    shift_cands = [
        out_dir / f"{stem}_shifts_2d.parquet",
        out_dir / f"{stem}_shifts_2d.csv",
        out_dir / f"{stem}_shifts_3d.parquet",
        out_dir / f"{stem}_shifts_3d.csv",
    ]
    df_s = None
    for cp in shift_cands:
        if cp.is_file():
            try:
                df_s = load_dataframe_safely(cp)
                break
            except Exception:
                continue

    if df_s is None or df_s.empty:
        return float("nan"), float("nan")

    cols = set(df_s.columns)
    d2 = np.zeros(len(df_s), dtype=np.float64)
    found_axis = False
    for ax_c in ("dy_px", "dx_px", "dz_px", "shift_y", "shift_x", "shift_z", "dy", "dx"):
        if ax_c in cols:
            vals = pd.to_numeric(df_s[ax_c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            d2 += vals * vals
            found_axis = True
    if not found_axis:
        return float("nan"), float("nan")

    max_px = float(np.sqrt(np.max(d2)))
    max_um = (max_px * float(pixel_um)) if (pixel_um is not None and pixel_um > 0) else float("nan")
    return max_px, max_um


def _collect_qc_records(
    output_dir: Path,
    *,
    max_drift_px_warn: float = 8.0,
    max_drift_um_warn: float = 5.0,
    min_snr_z_warn: float = 3.5,
    z_thresh_thumb: float = 3.5,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    thumb_px: int = 220,
) -> List[FOVQCRecord]:
    """Collect per-FOV QC metrics, warning badges, and FM barcode thumbnails from `output_dir`."""
    summary_by_stem: Dict[str, Dict[str, Any]] = {}
    ordered_stems: List[str] = []

    bs_path = output_dir / "batch_summary.csv"
    if bs_path.is_file():
        try:
            bs_df = pd.read_csv(bs_path)
            for _, r in bs_df.iterrows():
                st = str(r.get("movie_stem") or "").strip()
                if not st:
                    continue
                summary_by_stem[st] = dict(r)
                if st not in ordered_stems:
                    ordered_stems.append(st)
        except Exception as exc:
            logger.warning("Could not parse %s for QC report: %s", bs_path, exc)

    # Also discover any Zarr stores or cell tables not listed in batch_summary.csv
    for zp in sorted(output_dir.glob("*.zarr")):
        st = zp.name[:-5]
        if st not in ordered_stems:
            ordered_stems.append(st)
    for suf in ("_cells.parquet", "_cells.csv", "_fft_cells.parquet", "_fft_cells.csv"):
        for tp in sorted(output_dir.glob(f"*{suf}")):
            st = tp.name[: -len(suf)]
            if st and st != "cohort" and st not in ordered_stems:
                ordered_stems.append(st)

    records: List[FOVQCRecord] = []
    for stem in ordered_stems:
        srow = summary_by_stem.get(stem, {})
        raw_status = str(srow.get("status") or "ok").strip().lower()
        err_val = srow.get("error", "")
        err_str = "" if (pd.isna(err_val) or str(err_val).strip().lower() == "nan") else str(err_val).strip()
        pos_val = srow.get("position", "")
        pos_str = "" if (pd.isna(pos_val) or str(pos_val).strip().lower() == "nan") else str(pos_val).strip()

        def _fval(v: Any) -> float:
            try:
                f = float(v)
                return f if math.isfinite(f) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        rec = FOVQCRecord(
            movie_stem=stem,
            source_file=str(srow.get("source_file") or f"{stem}.zarr"),
            position=pos_str,
            status=raw_status,
            elapsed_s=_fval(srow.get("elapsed_s")),
            peak_ram_mb=_fval(srow.get("peak_ram_mb")),
            error=err_str,
        )

        # Load Zarr spatial maps & metadata if present
        zpath = output_dir / f"{stem}.zarr"
        freq_map, z_map, masks_arr, backdrop, px_um = _extract_zarr_maps_and_meta(zpath)
        if masks_arr is None:
            tif_m = output_dir / f"{stem}_fm_masks.tif"
            if tif_m.is_file():
                try:
                    import tifffile

                    masks_arr = np.asarray(tifffile.imread(str(tif_m)))
                except Exception:
                    masks_arr = None

        # Load single-cell table (canonical `/tables/cells` or disk `*_cells.*`, with legacy fallback)
        z_root = None
        if zpath.exists():
            try:
                z_root = open_pipeline_zarr(zpath, mode="r")
            except Exception:
                z_root = None
        cell_df = read_cell_table(z_root, fallback_dir=output_dir, stem=stem)
        if cell_df is not None and not cell_df.empty:
            if "cell_id" in cell_df.columns:
                fg_df = cell_df[cell_df["cell_id"] > 0]
                rec.n_cells = int(fg_df["cell_id"].nunique()) if len(fg_df) > 0 else 0
            else:
                fg_df = cell_df
                rec.n_cells = int(len(fg_df))

            f_col = resolve_column_alias(fg_df, "carrier_freq_mhz")
            z_col = resolve_column_alias(fg_df, "carrier_z_score")
            a_col = resolve_column_alias(fg_df, "carrier_amp")
            if f_col is not None and len(fg_df) > 0:
                fv = pd.to_numeric(fg_df[f_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if fv.size > 0:
                    rec.median_freq_mhz = float(np.median(fv))
                    rec.iqr_freq_mhz = float(np.percentile(fv, 75.0) - np.percentile(fv, 25.0))
            if z_col is not None and len(fg_df) > 0:
                zv = pd.to_numeric(fg_df[z_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if zv.size > 0:
                    rec.median_z_score = float(np.median(zv))
            if a_col is not None and len(fg_df) > 0:
                av = pd.to_numeric(fg_df[a_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if av.size > 0:
                    rec.median_amp = float(np.median(av))
        elif srow.get("n_cells") is not None and not pd.isna(srow.get("n_cells")):
            try:
                rec.n_cells = int(srow["n_cells"])
            except (TypeError, ValueError):
                rec.n_cells = 0

        rec.max_drift_px, rec.max_drift_um = _read_max_drift(output_dir, stem, pixel_um=px_um)

        # Render FM barcode thumbnail (skip if item completely failed with no arrays)
        if freq_map is not None or masks_arr is not None:
            try:
                rec.thumbnail_b64, rec.thumbnail_caption = _render_fm_thumbnail(
                    freq_map,
                    z_map,
                    masks_arr,
                    backdrop=backdrop,
                    z_thresh=z_thresh_thumb,
                    min_freq_mhz=min_freq_mhz,
                    max_freq_mhz=max_freq_mhz,
                    max_dim=thumb_px,
                )
            except Exception as exc:
                logger.debug("Thumbnail rendering skipped for %s: %s", stem, exc)

        # Compute warning badges for rapid plate triage
        if rec.status == "failed" or rec.error:
            rec.warnings.append("FAILED")
        else:
            if rec.n_cells <= 0:
                rec.warnings.append("ZERO MASKS")
            high_drift_px = math.isfinite(rec.max_drift_px) and rec.max_drift_px >= float(max_drift_px_warn)
            high_drift_um = math.isfinite(rec.max_drift_um) and rec.max_drift_um >= float(max_drift_um_warn)
            if high_drift_px or high_drift_um:
                rec.warnings.append("HIGH DRIFT")
            if math.isfinite(rec.median_z_score) and rec.median_z_score < float(min_snr_z_warn):
                rec.warnings.append("LOW SNR")

        records.append(rec)

    return records


def _fmt_num(val: float, fmt: str = ".1f", suffix: str = "") -> str:
    if not math.isfinite(val):
        return "—"
    return f"{val:{fmt}}{suffix}"


def _badge_html(label: str) -> str:
    cls_map = {
        "OK": "badge-ok",
        "FAILED": "badge-err",
        "ZERO MASKS": "badge-err",
        "HIGH DRIFT": "badge-warn",
        "LOW SNR": "badge-warn",
    }
    cls = cls_map.get(label, "badge-warn")
    return f'<span class="badge {cls}">{html.escape(label)}</span>'


def _render_qc_html(
    output_dir: Path,
    records: Sequence[FOVQCRecord],
    *,
    title: Optional[str] = None,
    max_drift_px_warn: float = 8.0,
    min_snr_z_warn: float = 3.5,
) -> str:
    """Build a self-contained HTML5 QC report string with inline CSS/JS and base64 PNG thumbnails."""
    n_total = len(records)
    n_failed = sum(1 for r in records if "FAILED" in r.warnings)
    n_warn = sum(1 for r in records if r.warnings and "FAILED" not in r.warnings)
    n_ok = n_total - n_failed - n_warn
    total_cells = sum(r.n_cells for r in records)

    all_freqs = [r.median_freq_mhz for r in records if math.isfinite(r.median_freq_mhz)]
    all_zs = [r.median_z_score for r in records if math.isfinite(r.median_z_score)]
    all_drifts = [r.max_drift_px for r in records if math.isfinite(r.max_drift_px)]

    coh_freq = float(np.median(all_freqs)) if all_freqs else float("nan")
    coh_z = float(np.median(all_zs)) if all_zs else float("nan")
    coh_drift = float(np.max(all_drifts)) if all_drifts else float("nan")

    report_title = title or f"CellStream Batch QC Report — {output_dir.name}"
    ts_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    card_chunks: List[str] = []
    row_chunks: List[str] = []

    for r in records:
        state_cat = "failed" if "FAILED" in r.warnings else ("warn" if r.warnings else "ok")
        badges = "".join(_badge_html(w) for w in (r.warnings or ["OK"]))
        stem_esc = html.escape(r.movie_stem)
        pos_tag = f" [pos {html.escape(r.position)}]" if r.position else ""
        drift_str = _fmt_num(r.max_drift_px, ".1f", " px")
        if math.isfinite(r.max_drift_um):
            drift_str += f" ({r.max_drift_um:.1f} µm)"

        if r.thumbnail_b64:
            thumb_html = (
                f'<img class="thumb" src="data:image/png;base64,{r.thumbnail_b64}" '
                f'alt="{stem_esc} thumbnail" title="{html.escape(r.thumbnail_caption)}" />'
            )
        else:
            thumb_html = '<div class="thumb thumb-empty">No spatial map</div>'

        err_box = (
            f'<div class="err-msg">{html.escape(r.error[:240])}</div>' if r.error else ""
        )

        card_chunks.append(
            f"""
            <div class="card" data-state="{state_cat}" data-stem="{stem_esc.lower()}">
              <div class="card-img-wrap">{thumb_html}<div class="thumb-cap">{html.escape(r.thumbnail_caption)}</div></div>
              <div class="card-body">
                <div class="card-title" title="{stem_esc}">{stem_esc}{pos_tag}</div>
                <div class="badge-row">{badges}</div>
                <div class="metrics">
                  <span><b>Cells:</b> {r.n_cells}</span>
                  <span><b>Freq:</b> {_fmt_num(r.median_freq_mhz, ".1f", " mHz")}</span>
                  <span><b>SNR Z:</b> {_fmt_num(r.median_z_score, ".1f")}</span>
                  <span><b>Max Drift:</b> {drift_str}</span>
                </div>
                {err_box}
              </div>
            </div>"""
        )

        row_chunks.append(
            f"""
            <tr data-state="{state_cat}" data-stem="{stem_esc.lower()}">
              <td><b>{stem_esc}</b>{pos_tag}</td>
              <td>{badges}</td>
              <td class="num">{r.n_cells}</td>
              <td class="num">{_fmt_num(r.median_freq_mhz, ".2f")}</td>
              <td class="num">{_fmt_num(r.iqr_freq_mhz, ".2f")}</td>
              <td class="num">{_fmt_num(r.median_z_score, ".2f")}</td>
              <td class="num">{drift_str}</td>
              <td class="num">{_fmt_num(r.elapsed_s, ".1f", "s")}</td>
              <td class="num">{_fmt_num(r.peak_ram_mb, ".0f", " MB")}</td>
              <td class="err-cell">{html.escape(r.error[:180])}</td>
            </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(report_title)}</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8;
    --ok: #10b981; --warn: #f59e0b; --err: #ef4444; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; line-height: 1.45; }}
  h1 {{ margin: 0 0 4px 0; font-size: 1.5rem; }}
  .sub {{ color: var(--muted); font-size: 0.88rem; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.35rem; font-weight: 700; margin-top: 2px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 18px; }}
  .btn {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.85rem; }}
  .btn.active {{ border-color: var(--accent); color: var(--accent); font-weight: 600; }}
  .search {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.85rem; min-width: 220px; }}
  .card-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(235px, 1fr)); gap: 14px; margin-bottom: 28px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card-img-wrap {{ background: #0b1120; padding: 8px; text-align: center; }}
  .thumb {{ width: 100%; max-height: 200px; object-fit: contain; border-radius: 4px; image-rendering: pixelated; }}
  .thumb-empty {{ height: 120px; display: flex; align-items: center; justify-content: center; color: var(--muted); font-size: 0.8rem; border: 1px dashed var(--border); }}
  .thumb-cap {{ font-size: 0.72rem; color: var(--muted); margin-top: 4px; }}
  .card-body {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }}
  .card-title {{ font-weight: 600; font-size: 0.92rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.70rem; font-weight: 700; letter-spacing: 0.03em; }}
  .badge-ok {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }}
  .badge-warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }}
  .badge-err {{ background: rgba(239,68,68,0.20); color: #f87171; border: 1px solid rgba(239,68,68,0.5); }}
  .metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3px 8px; font-size: 0.78rem; color: #cbd5e1; }}
  .err-msg {{ font-size: 0.74rem; color: #fca5a5; background: rgba(239,68,68,0.1); padding: 4px 6px; border-radius: 4px; word-break: break-word; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 0.84rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #0b1120; color: var(--muted); font-size: 0.76rem; text-transform: uppercase; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .err-cell {{ color: #fca5a5; font-size: 0.76rem; max-width: 260px; word-break: break-word; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
  <h1>{html.escape(report_title)}</h1>
  <div class="sub">Directory: <code>{html.escape(str(output_dir.resolve()))}</code> · Generated {ts_str} · Thresholds: Drift ≥ {max_drift_px_warn:g} px, SNR Z &lt; {min_snr_z_warn:g}</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-lbl">Total FOVs</div><div class="kpi-val">{n_total}</div></div>
    <div class="kpi"><div class="kpi-lbl">OK / Warn / Fail</div><div class="kpi-val"><span style="color:var(--ok)">{n_ok}</span> / <span style="color:var(--warn)">{n_warn}</span> / <span style="color:var(--err)">{n_failed}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">Total Cells</div><div class="kpi-val">{total_cells}</div></div>
    <div class="kpi"><div class="kpi-lbl">Median Freq</div><div class="kpi-val">{_fmt_num(coh_freq, ".1f", " mHz")}</div></div>
    <div class="kpi"><div class="kpi-lbl">Median CFAR Z</div><div class="kpi-val">{_fmt_num(coh_z, ".1f")}</div></div>
    <div class="kpi"><div class="kpi-lbl">Max Drift</div><div class="kpi-val">{_fmt_num(coh_drift, ".1f", " px")}</div></div>
  </div>

  <div class="controls">
    <button class="btn active" onclick="setFilter('all', this)">All ({n_total})</button>
    <button class="btn" onclick="setFilter('warn', this)">Warnings ({n_warn})</button>
    <button class="btn" onclick="setFilter('failed', this)">Failed ({n_failed})</button>
    <button class="btn" onclick="setFilter('ok', this)">OK ({n_ok})</button>
    <input id="searchBox" class="search" type="text" placeholder="Filter by movie stem..." oninput="applyFilters()" />
  </div>

  <div class="card-grid">
    {"".join(card_chunks)}
  </div>

  <table>
    <thead>
      <tr>
        <th>Movie Stem</th>
        <th>QC Status</th>
        <th style="text-align:right">Cells</th>
        <th style="text-align:right">Med Freq (mHz)</th>
        <th style="text-align:right">IQR (mHz)</th>
        <th style="text-align:right">Med SNR Z</th>
        <th style="text-align:right">Max Drift</th>
        <th style="text-align:right">Time</th>
        <th style="text-align:right">Peak RAM</th>
        <th>Error</th>
      </tr>
    </thead>
    <tbody>
      {"".join(row_chunks)}
    </tbody>
  </table>

<script>
  let currentState = 'all';
  function setFilter(state, btn) {{
    currentState = state;
    document.querySelectorAll('.controls .btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    applyFilters();
  }}
  function applyFilters() {{
    const q = (document.getElementById('searchBox').value || '').toLowerCase();
    document.querySelectorAll('[data-state]').forEach(el => {{
      const st = el.getAttribute('data-state');
      const stem = el.getAttribute('data-stem') || '';
      const okState = (currentState === 'all') || (st === currentState);
      const okQuery = !q || stem.includes(q);
      el.classList.toggle('hidden', !(okState && okQuery));
    }});
  }}
</script>
</body>
</html>
"""


def generate_qc_report(
    output_dir: Union[str, Path],
    *,
    output_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    max_drift_px_warn: float = 8.0,
    max_drift_um_warn: float = 5.0,
    min_snr_z_warn: float = 3.5,
    z_thresh_thumb: float = 3.5,
    min_freq_mhz: Optional[float] = None,
    max_freq_mhz: Optional[float] = None,
    thumb_px: int = 220,
) -> Path:
    """
    Generate a self-contained plate/batch HTML QC triage report (`qc_report.html`)
    for `output_dir` with base64-embedded FM barcode thumbnails, per-FOV cell counts,
    carrier frequency/SNR medians, registration drift telemetry, and warning badges.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = Path(output_path) if output_path is not None else (out_dir / "qc_report.html")
    target.parent.mkdir(parents=True, exist_ok=True)

    records = _collect_qc_records(
        out_dir,
        max_drift_px_warn=max_drift_px_warn,
        max_drift_um_warn=max_drift_um_warn,
        min_snr_z_warn=min_snr_z_warn,
        z_thresh_thumb=z_thresh_thumb,
        min_freq_mhz=min_freq_mhz,
        max_freq_mhz=max_freq_mhz,
        thumb_px=thumb_px,
    )
    html_str = _render_qc_html(
        out_dir,
        records,
        title=title,
        max_drift_px_warn=max_drift_px_warn,
        min_snr_z_warn=min_snr_z_warn,
    )
    target.write_text(html_str, encoding="utf-8")
    logger.info("Wrote CellStream batch QC report (%d FOVs) -> %s", len(records), target)
    return target


__all__ = [
    "FOVQCRecord",
    "generate_qc_report",
]
