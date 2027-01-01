"""
cellstream.io.schema

Canonical v0.3.0 single-cell table schema, legacy column alias resolution,
opt-in legacy column conversion, and unified Zarr `/tables/cells` readers.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

CANONICAL_SCHEMA_VERSION: str = "0.3.0"

# Mapping from legacy `extract_single_cell_data` / `create_dataframe` base keys
# to canonical v0.3.0 per-channel metric names.
_LEGACY_BASE_TO_CANONICAL: Dict[str, str] = {
    "levels": "mean_adu",
    "mean": "mean_adu",
    "frequencies_mhz": "freq_mhz",
    "freq_mhz": "freq_mhz",
    "frequencies": "freq_hz",
    "queried_z_score": "z_score",
    "z_score_locked": "z_score",
    "z_score": "z_score",
    "queried_amplitude": "amp",
    "amp_phys_locked": "amp",
    "amp_phys": "amp",
    "amp": "amp",
    "queried_normalized_amplitude": "norm_amp",
    "queried_phase_difference": "phase_rad",
    "phase_diff_rad": "phase_rad",
    "phase_rad": "phase_rad",
    "lock_in": "lock_in",
    "lock_in_x": "lock_in_x",
    "lock_in_y": "lock_in_y",
    "lock_in_phase": "lock_in_phase_rad",
    "lock_in_phase_rad": "lock_in_phase_rad",
    "lock_in_z": "lock_in_z",
    "lock_in_coupling_pct": "lock_in_coupling_pct",
    "lock_in_null_sigma": "lock_in_null_sigma",
    "carrier_weighted_amp": "carrier_weighted_amp",
    "argmaxes": "argmax_bin",
}

# Canonical metric -> legacy `create_dataframe` base key (used by `to_legacy_columns`).
_CANONICAL_TO_LEGACY_BASE: Dict[str, str] = {
    "mean_adu": "levels",
    "freq_mhz": "frequencies_mhz",
    "freq_hz": "frequencies",
    "z_score": "queried_z_score",
    "amp": "queried_amplitude",
    "norm_amp": "queried_normalized_amplitude",
    "phase_rad": "queried_phase_difference",
    "lock_in": "lock_in",
    "lock_in_x": "lock_in_x",
    "lock_in_y": "lock_in_y",
    "lock_in_phase_rad": "lock_in_phase",
    "lock_in_z": "lock_in_z",
    "lock_in_coupling_pct": "lock_in_coupling_pct",
    "lock_in_null_sigma": "lock_in_null_sigma",
    "carrier_weighted_amp": "carrier_weighted_amp",
    "argmax_bin": "argmaxes",
}

# Equivalent per-channel suffix families (ordered canonical-first, then legacy).
_METRIC_SUFFIX_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "mean_adu": ("mean_adu", "levels_mean", "mean"),
    "freq_mhz": ("freq_mhz", "frequencies_mhz_mean", "freq_mhz_mean"),
    "freq_hz": ("freq_hz", "frequencies_mean"),
    "z_score": ("z_score", "queried_z_score_mean", "z_score_mean"),
    "amp": ("amp", "queried_amplitude_mean", "amp_phys_mean"),
    "norm_amp": ("norm_amp", "queried_normalized_amplitude_mean"),
    "phase_rad": ("phase_rad", "queried_phase_difference_mean", "phase_diff_rad"),
    "lock_in": ("lock_in", "lock_in_mean"),
    "lock_in_x": ("lock_in_x", "lock_in_x_mean"),
    "lock_in_y": ("lock_in_y", "lock_in_y_mean"),
    "lock_in_phase_rad": ("lock_in_phase_rad", "lock_in_phase_mean", "lock_in_phase"),
    "lock_in_z": ("lock_in_z", "lock_in_z_mean"),
    "lock_in_coupling_pct": ("lock_in_coupling_pct", "lock_in_coupling_pct_mean"),
    "lock_in_null_sigma": ("lock_in_null_sigma", "lock_in_null_sigma_mean"),
    "carrier_weighted_amp": ("carrier_weighted_amp", "carrier_weighted_amp_mean"),
    "argmax_bin": ("argmax_bin", "argmaxes_mean"),
}

# Reverse lookup from any suffix (canonical or legacy) to its canonical metric family key.
_ANY_SUFFIX_TO_FAMILY: Dict[str, str] = {}
for _fam, _sufs in _METRIC_SUFFIX_FAMILIES.items():
    for _s in _sufs:
        _ANY_SUFFIX_TO_FAMILY[_s] = _fam

# Sorted longest-first so compound suffixes (e.g. `lock_in_phase_mean`) match before `phase` / `lock_in`.
_SORTED_ALL_SUFFIXES: Tuple[str, ...] = tuple(
    sorted(_ANY_SUFFIX_TO_FAMILY.keys(), key=len, reverse=True)
)
_SORTED_CANONICAL_METRICS: Tuple[str, ...] = tuple(
    sorted(_CANONICAL_TO_LEGACY_BASE.keys(), key=len, reverse=True)
)

_GENERIC_CH_RE = re.compile(r"^(?:channel|ch)[ _-]*(\d+)$", re.IGNORECASE)
_CH_INDEX_RE = re.compile(r"^(?:channel[ _-]*|ch)(\d+)$", re.IGNORECASE)


def circular_mean_rad(angles_rad: Any) -> float:
    """Compute the circular mean angle in `[-pi, pi]` radians via unit-circle averaging."""
    arr = np.asarray(angles_rad, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.arctan2(np.mean(np.sin(valid)), np.mean(np.cos(valid))))


def circular_mean_deg(angles_deg: Any) -> float:
    """Compute the circular mean angle in `[-180, 180]` degrees via unit-circle averaging."""
    arr = np.asarray(angles_deg, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return float("nan")
    rad = np.deg2rad(valid)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))


def _clean_movie_stem(name: Any) -> str:
    """Strip common microscopy/Zarr extensions to produce a clean `movie_stem`."""
    base = os.path.basename(str(name).rstrip("/\\"))
    low = base.lower()
    for ext in (".ome.tiff", ".ome.tif", ".zarr", ".nd2", ".tiff", ".tif", ".parquet", ".csv"):
        if low.endswith(ext):
            return base[: -len(ext)]
    return Path(base).stem


def sanitize_channel_names(
    channel_names: Optional[Sequence[str]],
    n_channels: int,
) -> List[str]:
    """
    Sanitize channel names for canonical v0.3.0 column prefixes (`{ch}_*`).

    Uses sanitized `[defaults].channel_names` / hardware channel names whenever they
    are non-empty and unique across all `n_channels`; otherwise falls back to
    `['ch0', 'ch1', ...]`. Generic placeholder names (`Channel 0`, `channel_0`) are
    normalized to `ch0`, `ch1`, ...
    """
    n_ch = max(0, int(n_channels))
    fallback = [f"ch{i}" for i in range(n_ch)]
    if n_ch == 0 or channel_names is None:
        return fallback
    raw = list(channel_names)
    if len(raw) != n_ch:
        return fallback

    cleaned: List[str] = []
    for i, nm in enumerate(raw):
        s = str(nm or "").strip()
        m_gen = _GENERIC_CH_RE.match(s)
        if m_gen is not None and int(m_gen.group(1)) == i:
            cleaned.append(f"ch{i}")
            continue
        tok = re.sub(r"[^0-9A-Za-z_]+", "_", s)
        tok = re.sub(r"_+", "_", tok).strip("_")
        if not tok:
            return fallback
        cleaned.append(tok)

    if len(set(cleaned)) != n_ch:
        return fallback
    return cleaned


def _split_mask_suffix(col: str) -> Tuple[str, str]:
    """Split optional sub-mask suffix (`___<mask_name>`) from a column header."""
    if "___" in col:
        head, tail = col.split("___", 1)
        return head, f"___{tail}"
    return col, ""


def _parse_channel_metric_col(col: str) -> Optional[Tuple[str, str, bool, str]]:
    """
    Parse a per-channel column name into `(channel_prefix, canonical_family, is_sd, mask_suffix)`.
    Supports both canonical (`MinD_freq_mhz`, `ch1_lock_in_sd`) and legacy
    (`MinD_frequencies_mhz_mean`, `channel_1_lock_in_sd`) column formats.
    """
    head, mask_sfx = _split_mask_suffix(col)
    is_sd = False
    work = head
    if work.endswith("_sd"):
        is_sd = True
        work_base = work[:-3]
        # Match against legacy base keys OR canonical metric names
        for key in sorted(
            set(_LEGACY_BASE_TO_CANONICAL.keys()) | set(_CANONICAL_TO_LEGACY_BASE.keys()),
            key=len,
            reverse=True,
        ):
            suf = f"_{key}"
            if work_base.endswith(suf) and len(work_base) > len(suf):
                ch_pref = work_base[: -len(suf)]
                fam = _LEGACY_BASE_TO_CANONICAL.get(key, key)
                if fam in _METRIC_SUFFIX_FAMILIES:
                    return ch_pref, fam, True, mask_sfx
        return None

    for suf in _SORTED_ALL_SUFFIXES:
        token = f"_{suf}"
        if work.endswith(token) and len(work) > len(token):
            ch_pref = work[: -len(token)]
            # Avoid misparsing carrier summary or stoichiometry columns as channels
            if ch_pref in ("carrier", "D", "E", "seat_1", "seat_2"):
                return None
            return ch_pref, _ANY_SUFFIX_TO_FAMILY[suf], False, mask_sfx
    return None


def _infer_carrier_channel_index(df: pd.DataFrame) -> int:
    """Infer integer `carrier_channel` from `df` column or `df.attrs`, defaulting to `0`."""
    if "carrier_channel" in df.columns and len(df) > 0:
        vals = df["carrier_channel"].dropna()
        if len(vals) > 0:
            try:
                return int(vals.iloc[0])
            except (TypeError, ValueError):
                pass
    attrs = getattr(df, "attrs", {}) or {}
    for k in ("carrier_channel", "carrier_index"):
        if attrs.get(k) is not None:
            try:
                return int(attrs[k])
            except (TypeError, ValueError):
                pass
    return 0


def _infer_ordered_channels(df: pd.DataFrame) -> List[str]:
    """Infer ordered unique channel prefixes present in `df`."""
    attrs = getattr(df, "attrs", {}) or {}
    ch_attr = attrs.get("channel_names")
    if isinstance(ch_attr, (list, tuple)) and ch_attr:
        return [str(c) for c in ch_attr]
    seen: List[str] = []
    for col in df.columns:
        parsed = _parse_channel_metric_col(str(col))
        if parsed is not None:
            ch_pref = parsed[0]
            if ch_pref not in seen:
                seen.append(ch_pref)
    return seen


def resolve_column_alias(
    df: pd.DataFrame,
    canonical_name: str,
    *,
    channel: Optional[Union[int, str]] = None,
    raise_on_missing: bool = False,
) -> Optional[str]:
    """
    Resolve a canonical v0.3.0 (or legacy v0.2.x) column name against `df.columns`.

    Transparently bridges canonical names (`carrier_freq_mhz`, `{ch}_mean_adu`,
    `{ch}_freq_mhz`, `{ch}_z_score`, `{ch}_amp`, `{ch}_phase_rad`, `{ch}_lock_in*`,
    `seat_2_angle_deg`, `movie_stem`, `source_file`) and legacy names
    (`freq_mhz_mean`, `channel_{c}_frequencies_mhz_mean`, `{ch}_levels_mean`,
    `{ch}_queried_z_score_mean`, `{ch}_lock_in_mean`, `seat_2_theta_deg`, etc.)
    in both directions so older Zarr/Parquet archives and older scripts work seamlessly.
    """
    if df is None or not hasattr(df, "columns"):
        if raise_on_missing:
            raise KeyError(f"Cannot resolve column '{canonical_name}' on non-DataFrame input.")
        return None

    cols = list(df.columns)
    col_set = set(cols)

    # 1. Exact match (only when `channel` is not explicitly overriding the prefix)
    if channel is None and canonical_name in col_set:
        return canonical_name

    # 2. If `channel` is supplied separately, try `{prefix}_{suffix}` across family aliases
    if channel is not None:
        head, mask_sfx = _split_mask_suffix(canonical_name)
        is_sd = head.endswith("_sd")
        metric_tok = head[:-3] if is_sd else head
        fam = _ANY_SUFFIX_TO_FAMILY.get(metric_tok, _LEGACY_BASE_TO_CANONICAL.get(metric_tok, metric_tok))
        ch_prefixes: List[str] = []
        ordered_chs = _infer_ordered_channels(df)
        if isinstance(channel, int):
            if 0 <= channel < len(ordered_chs):
                ch_prefixes.append(ordered_chs[channel])
            ch_prefixes.extend([f"ch{channel}", f"channel_{channel}", f"Channel {channel}"])
        else:
            s_ch = str(channel)
            ch_prefixes.append(s_ch)
            s_san = re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z_]+", "_", s_ch.strip())).strip("_")
            if s_san and s_san != s_ch:
                ch_prefixes.append(s_san)
            m_idx = _CH_INDEX_RE.match(s_ch)
            if m_idx is not None:
                ci = int(m_idx.group(1))
                if 0 <= ci < len(ordered_chs):
                    ch_prefixes.append(ordered_chs[ci])
                ch_prefixes.extend([f"ch{ci}", f"channel_{ci}", f"Channel {ci}"])

        suffixes: List[str] = []
        if is_sd:
            leg_b = _CANONICAL_TO_LEGACY_BASE.get(fam, fam)
            suffixes.extend([f"{fam}_sd", f"{leg_b}_sd", f"{metric_tok}_sd"])
        else:
            suffixes.extend(_METRIC_SUFFIX_FAMILIES.get(fam, (metric_tok,)))

        for pref in ch_prefixes:
            for suf in suffixes:
                cand = f"{pref}_{suf}{mask_sfx}"
                if cand in col_set:
                    return cand

        # Positional fallback for integer channel index across matching family columns
        if isinstance(channel, int):
            fam_matches: List[str] = []
            for c in cols:
                parsed = _parse_channel_metric_col(str(c))
                if parsed is not None and parsed[1] == fam and parsed[2] == is_sd and parsed[3] == mask_sfx:
                    fam_matches.append(c)
            if 0 <= channel < len(fam_matches):
                return fam_matches[channel]

        if raise_on_missing:
            raise KeyError(
                f"Column '{canonical_name}' (channel={channel!r}) not found in DataFrame columns: {cols}"
            )
        return None

    # 3. Direct identity / dual-phase / stoichiometry scalar aliases
    direct_aliases: Dict[str, Tuple[str, ...]] = {
        "movie_stem": ("movie_stem", "store_stem", "image_filename"),
        "store_stem": ("store_stem", "movie_stem", "image_filename"),
        "source_file": ("source_file", "filename", "image_filename"),
        "filename": ("filename", "source_file", "image_filename"),
        "image_filename": ("image_filename", "source_file", "movie_stem", "filename"),
        "seat_2_angle_deg": ("seat_2_angle_deg", "seat_2_theta_deg"),
        "seat_2_theta_deg": ("seat_2_theta_deg", "seat_2_angle_deg"),
    }
    if canonical_name in direct_aliases:
        for cand in direct_aliases[canonical_name]:
            if cand in col_set:
                return cand

    # 4. Carrier summary bidirectional aliases (`carrier_freq_mhz` <-> `freq_mhz_mean` <-> `{car}_freq_mhz`)
    car_idx = _infer_carrier_channel_index(df)
    carrier_map: Dict[str, Tuple[str, Tuple[str, ...]]] = {
        "carrier_freq_mhz": ("freq_mhz", ("carrier_freq_mhz", "freq_mhz_mean", "dom_freq_mhz")),
        "freq_mhz_mean": ("freq_mhz", ("freq_mhz_mean", "carrier_freq_mhz", "dom_freq_mhz")),
        "carrier_z_score": ("z_score", ("carrier_z_score", "z_score_mean", "fft_z_score")),
        "z_score_mean": ("z_score", ("z_score_mean", "carrier_z_score", "fft_z_score")),
        "carrier_amp": ("amp", ("carrier_amp", "amp_phys_mean", "fft_amp")),
        "amp_phys_mean": ("amp", ("amp_phys_mean", "carrier_amp", "fft_amp")),
    }
    if canonical_name in carrier_map:
        fam, direct_cands = carrier_map[canonical_name]
        for cand in direct_cands:
            if cand in col_set:
                return cand
        hit = resolve_column_alias(df, fam, channel=car_idx)
        if hit is not None:
            return hit
        # Fall back to any column in that metric family
        for c in cols:
            parsed = _parse_channel_metric_col(str(c))
            if parsed is not None and parsed[1] == fam and not parsed[2] and parsed[3] == "":
                return c

    # 5. Stoichiometry aliases (`D_mean`, `E_mean`)
    if canonical_name == "D_mean":
        hit = resolve_column_alias(df, "mean_adu", channel=car_idx)
        if hit is not None:
            return hit
    elif canonical_name == "E_mean":
        other_idx = 1 if car_idx == 0 else 0
        hit = resolve_column_alias(df, "mean_adu", channel=other_idx)
        if hit is not None:
            return hit

    # 6. Per-channel column name (canonical or legacy) -> resolve across channel & metric aliases
    parsed = _parse_channel_metric_col(canonical_name)
    if parsed is not None:
        ch_pref, fam, is_sd, mask_sfx = parsed
        metric_req = f"{fam}_sd{mask_sfx}" if is_sd else f"{fam}{mask_sfx}"
        # Try exact prefix first, then integer channel index if `ch_pref` is `ch{i}` / `channel_{i}`
        hit = resolve_column_alias(df, metric_req, channel=ch_pref)
        if hit is not None:
            return hit
        m_idx = _CH_INDEX_RE.match(ch_pref)
        if m_idx is not None:
            hit = resolve_column_alias(df, metric_req, channel=int(m_idx.group(1)))
            if hit is not None:
                return hit

    if raise_on_missing:
        raise KeyError(f"Column '{canonical_name}' could not be resolved in DataFrame columns: {cols}")
    return None


def canonicalize_cell_table(
    df: pd.DataFrame,
    *,
    channel_names: Optional[Sequence[str]] = None,
    carrier_channel: int = 0,
    movie_stem: Optional[str] = None,
    source_file: Optional[str] = None,
    position: Optional[int] = None,
    include_sd: bool = True,
) -> pd.DataFrame:
    """
    Convert a single-cell DataFrame (e.g. from `create_dataframe` or domain extraction)
    into the canonical v0.3.0 schema defined for `/tables/cells` and `<stem>_cells.parquet`.

    Preserves all measurement values, sub-mask suffixes (`___<mask>`), optional `*_sd`
    columns, and any custom/downstream columns while standardizing identity, carrier
    summary, per-channel spectral/expression, spatial lock-in, and dual-phase headers.
    """
    if df is None:
        return pd.DataFrame()

    raw_cols = list(df.columns)
    orig_attrs = dict(getattr(df, "attrs", {}) or {})

    # Determine original channel prefixes present in the table
    orig_channels: List[str] = []
    for col in raw_cols:
        parsed = _parse_channel_metric_col(str(col))
        if parsed is not None and parsed[0] not in orig_channels:
            orig_channels.append(parsed[0])

    n_ch = len(channel_names) if channel_names is not None else len(orig_channels)
    canon_channels = sanitize_channel_names(
        channel_names if channel_names is not None else (orig_channels or None),
        n_ch,
    )
    ch_rename_map: Dict[str, str] = {}
    for idx, orig_ch in enumerate(orig_channels):
        if idx < len(canon_channels):
            ch_rename_map[orig_ch] = canon_channels[idx]
        else:
            ch_rename_map[orig_ch] = orig_ch

    car_idx = min(max(0, int(carrier_channel)), max(0, len(canon_channels) - 1)) if canon_channels else int(carrier_channel)
    car_ch_name = canon_channels[car_idx] if 0 <= car_idx < len(canon_channels) else f"ch{car_idx}"

    # Build renamed column dict (keeping first value if an alias collides)
    out_data: Dict[str, Any] = {}
    consumed: set[str] = set()

    # Identity columns
    raw_src = source_file
    if raw_src is None:
        for k in ("source_file", "filename", "image_filename"):
            if k in df.columns:
                vals = df[k].dropna()
                raw_src = str(vals.iloc[0]) if len(vals) > 0 else None
                break
    raw_stem = movie_stem
    if raw_stem is None:
        for k in ("movie_stem", "store_stem"):
            if k in df.columns:
                vals = df[k].dropna()
                raw_stem = str(vals.iloc[0]) if len(vals) > 0 else None
                break
    if raw_stem is None and raw_src is not None:
        raw_stem = _clean_movie_stem(raw_src)

    if "epoch" in df.columns:
        out_data["epoch"] = df["epoch"].to_numpy()
        consumed.add("epoch")

    if raw_stem is not None or "movie_stem" in df.columns or "store_stem" in df.columns or "image_filename" in df.columns:
        if "movie_stem" in df.columns:
            out_data["movie_stem"] = df["movie_stem"].to_numpy()
        elif "store_stem" in df.columns:
            out_data["movie_stem"] = df["store_stem"].to_numpy()
        else:
            out_data["movie_stem"] = raw_stem
    if raw_src is not None or "source_file" in df.columns or "filename" in df.columns or "image_filename" in df.columns:
        if "source_file" in df.columns:
            out_data["source_file"] = df["source_file"].to_numpy()
        elif "filename" in df.columns:
            out_data["source_file"] = df["filename"].to_numpy()
        elif raw_src is not None:
            out_data["source_file"] = os.path.basename(str(raw_src))
        else:
            out_data["source_file"] = None
    consumed.update({"movie_stem", "store_stem", "source_file", "filename", "image_filename"})

    if position is not None:
        out_data["position"] = int(position)
        consumed.add("position")
    elif "position" in df.columns:
        out_data["position"] = df["position"].to_numpy()
        consumed.add("position")

    for geom_k in ("cell_id", "area_px", "n_voxels", "centroid_z", "centroid_y", "centroid_x"):
        if geom_k in df.columns:
            out_data[geom_k] = df[geom_k].to_numpy()
            consumed.add(geom_k)

    # First collect canonical per-channel columns so carrier summary can reference them directly
    per_ch_data: Dict[str, Any] = {}
    for col in raw_cols:
        if col in consumed:
            continue
        parsed = _parse_channel_metric_col(str(col))
        if parsed is None:
            continue
        orig_ch, fam, is_sd, mask_sfx = parsed
        consumed.add(col)
        if is_sd and not include_sd:
            continue
        canon_ch = ch_rename_map.get(orig_ch, orig_ch)
        new_col = f"{canon_ch}_{fam}_sd{mask_sfx}" if is_sd else f"{canon_ch}_{fam}{mask_sfx}"
        if new_col not in per_ch_data:
            vals_arr = df[col].to_numpy()
            if not is_sd and fam in ("phase_rad", "lock_in_phase_rad"):
                v_f = np.asarray(vals_arr, dtype=np.float64)
                wrapped = np.where(np.isfinite(v_f), np.arctan2(np.sin(v_f), np.cos(v_f)), v_f)
                vals_arr = wrapped.astype(
                    np.float32 if np.issubdtype(np.asarray(vals_arr).dtype, np.floating) else np.float64
                )
            per_ch_data[new_col] = vals_arr

    # Ensure canonical `{ch}_lock_in_coupling_pct` exists whenever `{ch}_lock_in` is present
    car_amp_key = f"{car_ch_name}_amp"
    car_amp_vals = per_ch_data.get(car_amp_key)
    for ch_nm in canon_channels:
        li_k = f"{ch_nm}_lock_in"
        cp_k = f"{ch_nm}_lock_in_coupling_pct"
        if li_k in per_ch_data and cp_k not in per_ch_data:
            li_v = np.asarray(per_ch_data[li_k], dtype=np.float64)
            if car_amp_vals is not None:
                denom = np.maximum(np.asarray(car_amp_vals, dtype=np.float64), 1e-6)
                per_ch_data[cp_k] = (100.0 * li_v / denom).astype(np.float32)
            elif f"{ch_nm}_mean_adu" in per_ch_data:
                denom = np.maximum(np.abs(np.asarray(per_ch_data[f"{ch_nm}_mean_adu"], dtype=np.float64)), 1e-6)
                per_ch_data[cp_k] = (100.0 * li_v / denom).astype(np.float32)

    # Carrier summary columns
    out_data["carrier_channel"] = int(car_idx)
    consumed.add("carrier_channel")

    def _pick_carrier(canon_col: str, legacy_col: str, ch_metric: str) -> Optional[np.ndarray]:
        if canon_col in df.columns:
            consumed.add(canon_col)
            return df[canon_col].to_numpy()
        if f"{car_ch_name}_{ch_metric}" in per_ch_data:
            return per_ch_data[f"{car_ch_name}_{ch_metric}"]
        if legacy_col in df.columns:
            consumed.add(legacy_col)
            return df[legacy_col].to_numpy()
        return None

    for c_col, l_col, ch_m in (
        ("carrier_freq_mhz", "freq_mhz_mean", "freq_mhz"),
        ("carrier_z_score", "z_score_mean", "z_score"),
        ("carrier_amp", "amp_phys_mean", "amp"),
    ):
        vals = _pick_carrier(c_col, l_col, ch_m)
        if vals is not None:
            out_data[c_col] = vals
        consumed.add(l_col)

    # Append per-channel columns ordered cleanly (primary metrics before secondary/SDs)
    primary_order = (
        "mean_adu",
        "freq_mhz",
        "z_score",
        "amp",
        "phase_rad",
        "lock_in",
        "lock_in_x",
        "lock_in_y",
        "lock_in_phase_rad",
        "lock_in_z",
        "lock_in_coupling_pct",
    )
    placed_ch: set[str] = set()
    for ch_nm in canon_channels:
        for met in primary_order:
            k = f"{ch_nm}_{met}"
            if k in per_ch_data:
                out_data[k] = per_ch_data[k]
                placed_ch.add(k)
    for k, v in per_ch_data.items():
        if k not in placed_ch:
            out_data[k] = v

    # Dual-phase unmixing columns (canonical names)
    dp_rename = {"seat_2_theta_deg": "seat_2_angle_deg"}
    for dp_k in (
        "seat_1_amp",
        "seat_2_amp",
        "vif",
        "seat_1_angle_deg",
        "seat_2_angle_deg",
        "seat_2_theta_deg",
        "seat_1_dff_pct",
        "seat_2_dff_pct",
    ):
        if dp_k in df.columns:
            target_k = dp_rename.get(dp_k, dp_k)
            if target_k not in out_data:
                out_data[target_k] = df[dp_k].to_numpy()
            consumed.add(dp_k)

    # Stoichiometry & any remaining extra columns preserved intact
    for col in raw_cols:
        if col not in consumed and col not in out_data:
            out_data[col] = df[col].to_numpy()

    out = pd.DataFrame(out_data)
    out.attrs.update(orig_attrs)
    out.attrs["schema_version"] = CANONICAL_SCHEMA_VERSION
    out.attrs["carrier_channel"] = int(car_idx)
    if canon_channels:
        out.attrs["channel_names"] = list(canon_channels)
    return out


def to_legacy_columns(
    df: pd.DataFrame,
    *,
    channel_prefix: str = "channel_",
) -> pd.DataFrame:
    """
    Explicit opt-in helper converting a canonical v0.3.0 single-cell DataFrame back to
    legacy v0.2.x column names (`freq_mhz_mean`, `{ch}_frequencies_mhz_mean`,
    `{ch}_levels_mean`, `{ch}_queried_z_score_mean`, `{ch}_lock_in_mean`,
    `seat_2_theta_deg`, etc.) for compatibility with older downstream user scripts.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()

    rename_map: Dict[str, str] = {}
    used_targets: set[str] = set()

    scalar_map = {
        "movie_stem": "image_filename",
        "source_file": "filename",
        "carrier_freq_mhz": "freq_mhz_mean",
        "carrier_z_score": "z_score_mean",
        "carrier_amp": "amp_phys_mean",
        "seat_2_angle_deg": "seat_2_theta_deg",
    }

    for col in df.columns:
        col_s = str(col)
        if col_s in scalar_map:
            tgt = scalar_map[col_s]
            if tgt not in df.columns and tgt not in used_targets:
                rename_map[col_s] = tgt
                used_targets.add(tgt)
            continue

        head, mask_sfx = _split_mask_suffix(col_s)
        is_sd = head.endswith("_sd")
        work = head[:-3] if is_sd else head

        matched_canon = None
        for met in _SORTED_CANONICAL_METRICS:
            tok = f"_{met}"
            if work.endswith(tok) and len(work) > len(tok):
                ch_pref = work[: -len(tok)]
                if ch_pref not in ("carrier", "D", "E", "seat_1", "seat_2"):
                    matched_canon = (ch_pref, met)
                    break

        if matched_canon is not None:
            ch_pref, met = matched_canon
            # Map generic `ch0` -> `channel_0` when `channel_prefix="channel_"`, preserving named channels
            m_ch = re.match(r"^ch(\d+)$", ch_pref)
            leg_ch = f"{channel_prefix}{m_ch.group(1)}" if (m_ch is not None and channel_prefix) else ch_pref
            leg_base = _CANONICAL_TO_LEGACY_BASE.get(met, met)
            stat = "_sd" if is_sd else "_mean"
            tgt = f"{leg_ch}_{leg_base}{stat}{mask_sfx}"
            if tgt not in df.columns and tgt not in used_targets:
                rename_map[col_s] = tgt
                used_targets.add(tgt)

    out = df.rename(columns=rename_map).copy()
    out.attrs = dict(getattr(df, "attrs", {}) or {})
    out.attrs["schema_version"] = "0.2-legacy"
    return out


def find_cell_table_key(
    root: Any,
    preferred_keys: Sequence[str] = ("cells", "fft_cells", "cwt_cells", "stft_cells"),
) -> Optional[str]:
    """Return the first available table key under `root['tables']`, prioritizing canonical `'cells'`."""
    if root is None or not hasattr(root, "__contains__") or "tables" not in root:
        return None
    t_grp = root["tables"]
    for k in preferred_keys:
        if k in t_grp:
            return str(k)
    return None


def read_cell_table(
    root: Any,
    *,
    fallback_dir: Optional[Union[str, Path]] = None,
    stem: Optional[str] = None,
    preferred_keys: Sequence[str] = ("cells", "fft_cells"),
) -> Optional[pd.DataFrame]:
    """
    Read the primary single-cell DataFrame from a Zarr store, checking canonical
    `/tables/cells` first and transparently falling back to legacy `/tables/fft_cells`
    and companion `<stem>_cells.{parquet,csv}` / `<stem>_fft_cells.{parquet,csv}` files.
    """
    from .zarr_io import load_dataframe_safely, read_dataframe_from_zarr_group

    if root is not None and hasattr(root, "__contains__") and "tables" in root:
        t_grp = root["tables"]
        for k in preferred_keys:
            if k in t_grp:
                df = read_dataframe_from_zarr_group(t_grp[k])
                if df is not None and len(df) > 0:
                    return df

    attrs = dict(getattr(root, "attrs", {}) or {}) if root is not None else {}
    for attr_k in ("cells_table", "fft_cells_table"):
        p_raw = attrs.get(attr_k)
        if p_raw:
            p = Path(str(p_raw))
            if p.exists():
                return load_dataframe_safely(p)

    if fallback_dir is not None and stem:
        fdir = Path(fallback_dir)
        for suffix in ("_cells.parquet", "_cells.csv", "_fft_cells.parquet", "_fft_cells.csv"):
            cand = fdir / f"{stem}{suffix}"
            if cand.exists():
                return load_dataframe_safely(cand)
    return None


__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "canonicalize_cell_table",
    "circular_mean_deg",
    "circular_mean_rad",
    "find_cell_table_key",
    "read_cell_table",
    "resolve_column_alias",
    "sanitize_channel_names",
    "to_legacy_columns",
]
