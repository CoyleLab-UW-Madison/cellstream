"""
cellstream.analysis

Tools for aggregating per-pixel spectral maps and fluorescence movies into
single-cell statistics, region-of-interest (ROI) traces, and tidy DataFrames.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .utils import scatter_circular_mean_std, scatter_mean_std, scatter_weighted_mean_std


def extract_single_cell_data(
    masks_dict: Mapping[str, torch.Tensor],
    feature_maps: Mapping[str, Any],
    mean_levels_image: torch.Tensor | None = None,
    *,
    carrier_index: int | None = None,
    phase_mode: str | None = None,
    phase_offset_deg: float | None = None,
    spatial_weight: str | None = None,
    full_fft_features: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Aggregate per-pixel feature maps `(F, C, Y, X)` or `(C, Y, X)` into per-label
    spatial means and standard deviations using 2D integer segmentation masks `(Y, X)`.

    When Cartesian lock-in maps (`lock_in_x`, `lock_in_y`) are present in `feature_maps`,
    performs carrier-weighted spatial lock-in: signed `(X_p, Y_p)` components are first
    averaged across each cell weighted by pixelwise carrier oscillation amplitude, then
    projected onto `phase_mode` (`"dual_phase"`, `"in_phase"`, `"anti_phase"`, or
    `"custom_angle"` at `phase_offset_deg` degrees) to yield coherent `lock_in_phase`
    (radians), `lock_in_coupling_pct` (%), and off-carrier matched-filter `lock_in_z`.

    Note: Label `0` (`cell_id == 0` in `create_dataframe`) represents background
    pixels outside segmented cells (`label >= 1`).

    Returns
    -------
    dict[str, dict[str, torch.Tensor]]
        Mapping `{mask_name: {feature_name: tensor_of_shape_(C_or_FC, num_labels)}}`.
    """
    # Resolve carrier channel, phase projection mode, and spatial weighting options
    attrs = feature_maps.get("_attrs") if isinstance(feature_maps.get("_attrs"), dict) else {}
    eff_carrier_idx = int(carrier_index if carrier_index is not None else attrs.get("carrier_index", 0))
    eff_phase_mode = str(phase_mode if phase_mode is not None else attrs.get("phase_mode", "dual_phase")).strip().lower()
    if eff_phase_mode == "seat_angle":
        eff_phase_mode = "custom_angle"
    if eff_phase_mode not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{eff_phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    eff_phase_offset_deg = float(phase_offset_deg if phase_offset_deg is not None else attrs.get("phase_offset_deg", 0.0))
    eff_spatial_weight = str(spatial_weight if spatial_weight is not None else attrs.get("spatial_weight", "carrier")).strip().lower()
    if eff_spatial_weight not in ("carrier", "uniform"):
        raise ValueError(f"Unsupported spatial_weight '{eff_spatial_weight}'. Expected 'carrier' or 'uniform'.")

    # Read spatial dimensions from the first tensor feature (ignoring metadata keys like '_attrs')
    tensor_items = [(k, v) for k, v in feature_maps.items() if k != "_attrs" and isinstance(v, torch.Tensor)]
    if not tensor_items:
        raise ValueError("feature_maps contains no tensor feature maps to extract.")
    first_feat = tensor_items[0][1]
    if first_feat.dim() == 4:  # (F, C, Y, X)
        F, C, X, Y = first_feat.shape
    elif first_feat.dim() == 3:  # (C, Y, X)
        C, X, Y = first_feat.shape
    else:
        raise ValueError(f"Unexpected feature dimension: {first_feat.dim()}")

    # Flatten the 2D image plane so all cell masks can be reduced in one vectorized pass
    reshaped_features = {
        key: val.reshape(-1, X * Y) for key, val in tensor_items
    }

    if mean_levels_image is not None:
        reshaped_mean_levels = mean_levels_image.reshape(-1, X * Y)

    # Check whether signed Cartesian lock-in maps are available for coherent phasor averaging
    has_lock_in_xy = (
        ("lock_in_x" in reshaped_features)
        and ("lock_in_y" in reshaped_features)
        and (reshaped_features["lock_in_x"].shape == reshaped_features["lock_in_y"].shape)
        and (reshaped_features["lock_in_x"].shape[0] == C)
    )
    car_idx_safe = min(max(0, eff_carrier_idx), max(0, C - 1))
    car_w_flat = None
    if eff_spatial_weight == "carrier" and "queried_amplitude" in reshaped_features:
        # Weight pixels by local carrier wave amplitude so oscillating regions dominate over quiescent interior
        qa_flat = reshaped_features["queried_amplitude"]
        if qa_flat.shape[0] > car_idx_safe:
            car_w_flat = qa_flat[car_idx_safe : car_idx_safe + 1].float().clamp(min=0.0)

    # Convert unscaled rFFT magnitudes to physical oscillation amplitude units when matching phase-vocoder lock-in maps
    full_phys_scale = 1.0
    if full_fft_features is not None and attrs.get("vocoder_mode") == "phase_vocoder_2subwin":
        ff_attrs = full_fft_features.get("_attrs") if isinstance(full_fft_features.get("_attrs"), dict) else {}
        t_n = int(ff_attrs.get("n_frames") or (attrs.get("sampling") or {}).get("N") or 0)
        if t_n >= 2:
            w_name = str(ff_attrs.get("window") or "hann").strip().lower()
            w_t = torch.hann_window(t_n, periodic=False, dtype=torch.float32)
            if w_name in ("hann2", "hann_sq"):
                w_t = w_t * w_t
            elif w_name in ("none", "rect", "boxcar"):
                w_t = torch.ones(t_n, dtype=torch.float32)
            full_phys_scale = 2.0 / (float(t_n) * max(float(w_t.mean().item()), 1e-12))

    _lock_in_handled = {
        "lock_in",
        "lock_in_x",
        "lock_in_y",
        "lock_in_x_smooth",
        "lock_in_y_smooth",
        "lock_in_phase",
        "lock_in_z",
        "lock_in_null_sigma",
        "lock_in_coupling_pct",
    }

    def compute_stats(mask_flat: torch.Tensor, dim_size: int) -> dict[str, torch.Tensor]:
        """Compute per-cell spatial mean and standard deviation across a flattened 2D label mask."""
        stats: dict[str, torch.Tensor] = {}
        for key, val in reshaped_features.items():
            if has_lock_in_xy and key in _lock_in_handled:
                continue
            key_low = str(key).lower()
            if key_low == "carrier_weighted_amp":
                mean_t, std_t = scatter_weighted_mean_std(
                    val, car_w_flat, mask_flat, dim=-1, dim_size=dim_size
                )
            elif "phase" in key_low:
                # Use circular trigonometry so angles straddling 0 / 2*pi radians do not average to pi
                wrap_mode = "2pi" if "difference" in key_low else "signed"
                mean_t, std_t = scatter_circular_mean_std(
                    val, mask_flat, dim=-1, dim_size=dim_size, wrap=wrap_mode
                )
            else:
                mean_t, std_t = scatter_mean_std(val, mask_flat, dim=-1, dim_size=dim_size, unbiased=True)
            stats[key] = mean_t
            stats[f"{key}_sd"] = std_t

        if has_lock_in_xy:
            from .spectral import project_lock_in_phasor

            # Average signed (X, Y)phasor components across the cell before projecting amplitude and phase
            # so out-of-phase shot noise cancels rather than rectified-biasing amplitude upward
            lx_f = reshaped_features["lock_in_x"].float()
            ly_f = reshaped_features["lock_in_y"].float()
            x_mean, x_std = scatter_weighted_mean_std(lx_f, car_w_flat, mask_flat, dim=-1, dim_size=dim_size)
            y_mean, y_std = scatter_weighted_mean_std(ly_f, car_w_flat, mask_flat, dim=-1, dim_size=dim_size)

            li_mean = project_lock_in_phasor(
                x_mean, y_mean, phase_mode=eff_phase_mode, phase_offset_deg=eff_phase_offset_deg
            )
            if eff_phase_mode == "dual_phase":
                li_std = torch.hypot(x_std, y_std) * (2.0 ** -0.5)
            elif eff_phase_mode in ("in_phase", "anti_phase"):
                li_std = x_std
            else:
                th_r = math.radians(eff_phase_offset_deg)
                li_std = torch.sqrt((x_std * math.cos(th_r)) ** 2 + (y_std * math.sin(th_r)) ** 2)

            ph_mean = torch.atan2(y_mean, x_mean)
            r_inst = torch.hypot(x_mean, y_mean).clamp(min=1e-6)
            ph_std = (torch.hypot(x_std, y_std) * (2.0 ** -0.5) / r_inst).clamp(max=float(math.pi))

            stats["lock_in"] = li_mean
            stats["lock_in_sd"] = li_std
            stats["lock_in_x"] = x_mean
            stats["lock_in_x_sd"] = x_std
            stats["lock_in_y"] = y_mean
            stats["lock_in_y_sd"] = y_std
            stats["lock_in_phase"] = ph_mean
            stats["lock_in_phase_sd"] = ph_std

            # Express coupled modulation depth as a percentage of the carrier channel's own oscillation amplitude
            if "queried_amplitude" in reshaped_features and reshaped_features["queried_amplitude"].shape[0] > car_idx_safe:
                car_a = reshaped_features["queried_amplitude"][car_idx_safe : car_idx_safe + 1].float().clamp(min=0.0)
                car_cw, _ = scatter_weighted_mean_std(car_a, car_w_flat, mask_flat, dim=-1, dim_size=dim_size)
                denom_c = car_cw.clamp(min=1e-6)
                stats["lock_in_coupling_pct"] = 100.0 * li_mean / denom_c
                stats["lock_in_coupling_pct_sd"] = 100.0 * li_std / denom_c

            # Estimate cell-level off-carrier background noise floor (sigma_1d_cell) for lock-in Z-scoring
            sig_cell = None
            if (
                full_fft_features is not None
                and "full_amplitude" in full_fft_features
                and "phase" in full_fft_features
                and "argmaxes" in feature_maps
            ):
                from .fft.utils import compute_fft_lock_in_null_sigma_cell

                sig_cell = compute_fft_lock_in_null_sigma_cell(
                    full_fft_features["full_amplitude"],
                    full_fft_features["phase"],
                    feature_maps["argmaxes"],
                    carrier_index=car_idx_safe,
                    mask_flat=mask_flat,
                    weights_flat=car_w_flat,
                    num_labels=dim_size,
                    cutoff_bin=int(attrs.get("cutoff_frequency_bin", 2)),
                    phys_scale=full_phys_scale,
                )
            if sig_cell is None and "lock_in_null_sigma" in reshaped_features:
                # Analytical error propagation fallback across independent pixels: sqrt(sum(w_i^2 * sig_i^2)) / sum(w_i)
                sig_p = reshaped_features["lock_in_null_sigma"].float().clamp(min=0.0)
                dev = sig_p.device
                idx_l = mask_flat.to(device=dev, dtype=torch.long).unsqueeze(0).expand_as(sig_p)
                ones = torch.ones_like(sig_p)
                cnt = torch.zeros((C, dim_size), dtype=torch.float32, device=dev)
                cnt.scatter_add_(-1, idx_l, ones)
                u_s2 = torch.zeros((C, dim_size), dtype=torch.float32, device=dev)
                u_s2.scatter_add_(-1, idx_l, sig_p.square())
                sig_u = torch.sqrt(u_s2.clamp(min=0.0)) / cnt.clamp(min=1.0)
                if car_w_flat is not None:
                    w_exp = car_w_flat.to(device=dev).expand_as(sig_p)
                    w_sum = torch.zeros((C, dim_size), dtype=torch.float32, device=dev)
                    w2_s2 = torch.zeros((C, dim_size), dtype=torch.float32, device=dev)
                    w_sum.scatter_add_(-1, idx_l, w_exp)
                    w2_s2.scatter_add_(-1, idx_l, (w_exp * sig_p).square())
                    sig_w = torch.sqrt(w2_s2.clamp(min=0.0)) / w_sum.clamp(min=1e-12)
                    sig_cell = torch.where(w_sum > 1e-12, sig_w, sig_u)
                else:
                    sig_cell = sig_u

            if sig_cell is not None:
                sig_cell = sig_cell.to(device=li_mean.device, dtype=li_mean.dtype)
                denom_z = (math.sqrt(2.0) * sig_cell) if eff_phase_mode == "dual_phase" else sig_cell
                z_cell = torch.where(sig_cell > 1e-11, li_mean / denom_z.clamp(min=1e-8), torch.zeros_like(li_mean))
                stats["lock_in_null_sigma"] = sig_cell
                stats["lock_in_null_sigma_sd"] = torch.zeros_like(sig_cell)
                stats["lock_in_z"] = z_cell
                stats["lock_in_z_sd"] = torch.zeros_like(z_cell)

        # Optionally include baseline fluorescence expression level per channel
        if mean_levels_image is not None:
            lvl_mean, _ = scatter_mean_std(reshaped_mean_levels, mask_flat, dim=-1, dim_size=dim_size, unbiased=True)
            stats["levels"] = lvl_mean
        return stats

    results: dict[str, dict[str, torch.Tensor]] = {}
    num_labels = max(int(mask.max().item()) for mask in masks_dict.values()) + 1
    for name, mask in masks_dict.items():
        mask_flat = mask.reshape(X * Y)
        results[name] = compute_stats(mask_flat, num_labels)

    return results


def create_dataframe(
    results: Mapping[str, Mapping[str, torch.Tensor]],
    channel_names: Sequence[str] | None = None,
    image_filename: str | None = None,
    masks_filename: str | None = None,
    *,
    include_background: bool = False,
    valid_ids: Sequence[int] | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Convert per-cell tensor summaries from `extract_single_cell_data` into a wide-form
    `pandas.DataFrame` with one row per segmented label (`cell_id`) and columns
    `<channel>_<feature>_{mean,sd}` (plus `___<mask_name>` for non-default masks).

    Parameters
    ----------
    include_background : bool, default False
        If `False` (default), excludes background label `cell_id == 0` so single-cell
        tables contain foreground cells (`cell_id >= 1`) only. Set `True` to include
        row `0` for background diagnostics.
    valid_ids : sequence of int or ndarray, optional
        Optional sorted label IDs actually present in the segmentation mask(s). When
        supplied, absent gap IDs in non-contiguous masks (e.g. hand-edited or area-filtered
        masks) are omitted rather than emitted as phantom zero-pixel rows.
    """
    first_mask_key = next(iter(results))
    first_stat_key = next(iter(results[first_mask_key]))
    num_cells = results[first_mask_key][first_stat_key].shape[1]

    if channel_names is None:
        num_channels = results[first_mask_key][first_stat_key].shape[0]
        channel_names = [f"Channel {i}" for i in range(num_channels)]

    if valid_ids is not None:
        id_arr = np.asarray(valid_ids, dtype=np.int64).ravel()
        min_id = 0 if include_background else 1
        id_arr = id_arr[(id_arr >= min_id) & (id_arr < num_cells)]
        if include_background and num_cells > 0 and (id_arr.size == 0 or int(id_arr[0]) != 0):
            id_arr = np.concatenate([np.array([0], dtype=np.int64), id_arr])
        id_arr = np.unique(id_arr)
        row_idx: Any = torch.as_tensor(id_arr, dtype=torch.long)
        cell_id_col = id_arr
    else:
        row_idx = slice(0, num_cells) if include_background else slice(1, num_cells)
        cell_id_col = torch.arange(num_cells)[row_idx].detach().cpu().numpy()

    df_data: dict[str, Any] = {
        "cell_id": cell_id_col,
        "image_filename": image_filename,
        "mask_filename": masks_filename,
    }

    # Unpack each (C, num_cells) tensor into per-channel mean/sd columns
    for mask_name, result in results.items():
        suffix = "" if mask_name == "all" else f"___{mask_name}"
        for key, tensor in result.items():
            is_sd = key.endswith("_sd")
            base = key[:-3] if is_sd else key
            stat_suffix = "_sd" if is_sd else "_mean"
            for ch_idx, ch_name in enumerate(channel_names):
                colname = f"{ch_name}_{base}{stat_suffix}{suffix}"
                sel = tensor[ch_idx, row_idx.to(tensor.device) if isinstance(row_idx, torch.Tensor) else row_idx]
                df_data[colname] = sel.detach().cpu().numpy()

    return pd.DataFrame(df_data)


def reshape_to_longform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Melt a wide-form single-cell `pandas.DataFrame` from `create_dataframe` or
    `process_image_cellstreams` into tidy long-form with explicit `channel`,
    `feature`, `stat` (`mean` or `sd`), `mask_type`, and `value` columns.
    """
    from .io.schema import _parse_channel_metric_col

    candidate_id_vars = [
        "epoch",
        "movie_stem",
        "source_file",
        "position",
        "cell_id",
        "area_px",
        "n_voxels",
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "carrier_channel",
        "carrier_freq_mhz",
        "carrier_z_score",
        "carrier_amp",
        "image_filename",
        "mask_filename",
    ]
    id_vars = [c for c in candidate_id_vars if c in df.columns]
    value_vars = [col for col in df.columns if col not in id_vars]

    long_df = df.melt(id_vars=id_vars, value_vars=value_vars, var_name="measurement", value_name="value")

    legacy_pat = re.compile(r"^(?P<channel>.+?)_(?P<feature>.+?)_(?P<stat>mean|sd)(?:___(?P<mask_type>.*))?$")
    channels: list[Any] = []
    features: list[Any] = []
    stats_out: list[Any] = []
    mask_types: list[str] = []
    for m_str in long_df["measurement"].astype(str).tolist():
        parsed = _parse_channel_metric_col(m_str)
        if parsed is not None:
            ch_p, fam, is_sd, m_sfx = parsed
            channels.append(ch_p)
            features.append(fam)
            stats_out.append("sd" if is_sd else "mean")
            mask_types.append(m_sfx[3:] if m_sfx.startswith("___") and len(m_sfx) > 3 else "all")
            continue
        m_leg = legacy_pat.match(m_str)
        if m_leg is not None:
            channels.append(m_leg.group("channel"))
            features.append(m_leg.group("feature"))
            stats_out.append(m_leg.group("stat"))
            mask_types.append(m_leg.group("mask_type") or "all")
        else:
            channels.append(np.nan)
            features.append(m_str)
            stats_out.append("mean")
            mask_types.append("all")

    long_df = long_df.drop(columns="measurement")
    long_df["channel"] = channels
    long_df["feature"] = features
    long_df["stat"] = stats_out
    long_df["mask_type"] = mask_types
    return long_df


def extract_cell_traces_from_stack(
    img_4d: torch.Tensor | np.ndarray,
    masks: torch.Tensor | np.ndarray,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate a 4D `(T, C, Y, X)` (or 3D `(T, Y, X)`) fluorescence movie over static 2D
    `(Y, X)` or tracked 3D `(T, Y, X)` integer cell masks (`label >= 1`) in pure PyTorch.

    Returns
    -------
    tuple[list[int], np.ndarray, np.ndarray, np.ndarray]
        `(cell_ids, traces_N_C_T, area_px_N, centroids_yx_N_2)` where `traces_N_C_T` has
        shape `(N_cells, C, T)`, `area_px_N` is cell area in pixels, and `centroids_yx_N_2`
        gives `(y, x)` pixel centroids.
    """
    src_t = torch.as_tensor(np.asarray(img_4d) if not isinstance(img_4d, torch.Tensor) else img_4d)
    if src_t.dim() == 3:
        src_t = src_t.unsqueeze(1)
    if src_t.dim() != 4:
        raise ValueError(f"Expected 3D (T, H, W) or 4D (T, C, H, W) tensor, got {tuple(src_t.shape)}")
    T, C, H, W = src_t.shape

    m_t = torch.as_tensor(np.asarray(masks) if not isinstance(masks, torch.Tensor) else masks, dtype=torch.int64)
    if m_t.dim() == 4:
        m_t = m_t.squeeze(1)

    pos = m_t[m_t > 0]
    if pos.numel() == 0:
        return [], np.empty((0, C, T), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    # Map potentially non-contiguous cell IDs onto contiguous [0, N) indices via a lookup table
    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=src_t.device)
    lut[uniq.to(src_t.device)] = torch.arange(N, dtype=torch.int64, device=src_t.device)

    traces = np.full((N, C, T), np.nan, dtype=np.float32)
    m_dev = m_t.to(src_t.device)

    if m_dev.dim() == 2:
        # Static 2D mask: reduce all frames and channels simultaneously in one scatter pass
        idx_flat = lut[m_dev.clamp(min=0, max=max_id).reshape(-1)]
        idx_safe = torch.where(idx_flat >= 0, idx_flat, N)
        src = src_t.float().reshape(T * C, H * W)
        mean_tc, _ = scatter_mean_std(src, idx_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
        traces = mean_tc[:, :N].reshape(T, C, N).permute(2, 1, 0).detach().cpu().numpy().astype(np.float32)

        areas = torch.bincount(idx_flat[idx_flat >= 0], minlength=N).cpu().numpy().astype(np.float32)
        ys, xs = torch.where(idx_flat.view(H, W) >= 0)
        lbls = idx_flat.view(H, W)[ys, xs].cpu()
        sum_y = torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
        sum_x = torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
        centroids = np.column_stack([sum_y / np.maximum(areas, 1.0), sum_x / np.maximum(areas, 1.0)]).astype(np.float32)
        return cell_ids, traces, areas, centroids

    if m_dev.dim() == 3:
        # Time-varying tracked 3D mask: aggregate frame-by-frame and take median area over visible frames
        if m_dev.shape[0] != T:
            raise ValueError(f"3D mask temporal dim {m_dev.shape[0]} does not match image T={T}")
        areas_t = np.zeros((N, T), dtype=np.float32)
        cy_acc = np.zeros(N, dtype=np.float64)
        cx_acc = np.zeros(N, dtype=np.float64)
        pix_acc = np.zeros(N, dtype=np.float64)
        for t in range(T):
            idx_t = lut[m_dev[t].clamp(min=0, max=max_id).reshape(-1)]
            valid_t = idx_t >= 0
            if not torch.any(valid_t):
                continue
            idx_t_safe = torch.where(valid_t, idx_t, N)
            mean_c, _ = scatter_mean_std(
                src_t[t].float().reshape(C, H * W),
                idx_t_safe,
                dim=-1,
                dim_size=N + 1,
                unbiased=False,
                empty_fill=float("nan"),
            )
            traces[:, :, t] = mean_c[:, :N].T.detach().cpu().numpy().astype(np.float32)
            cnt_t = torch.bincount(idx_t[valid_t], minlength=N).cpu().numpy().astype(np.float32)
            areas_t[:, t] = cnt_t
            ys, xs = torch.where(idx_t.view(H, W) >= 0)
            lbls = idx_t.view(H, W)[ys, xs].cpu()
            cy_acc += torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
            cx_acc += torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
            pix_acc += cnt_t

        areas = np.nanmedian(np.where(areas_t > 0, areas_t, np.nan), axis=1).astype(np.float32)
        centroids = np.column_stack([cy_acc / np.maximum(pix_acc, 1.0), cx_acc / np.maximum(pix_acc, 1.0)]).astype(np.float32)
        return cell_ids, traces, areas, centroids

    raise ValueError(f"Expected 2D or 3D mask tensor, got {m_dev.dim()}D.")


def extract_cell_traces_from_volume(
    vol_5d: torch.Tensor | np.ndarray,
    masks: torch.Tensor | np.ndarray,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate a 5D `(T, Z, C, Y, X)` volumetric movie over static 3D `(Z, Y, X)` or
    tracked 4D `(T, Z, Y, X)` integer cell masks (`label >= 1`) in pure PyTorch.

    Returns
    -------
    tuple[list[int], np.ndarray, np.ndarray, np.ndarray]
        `(cell_ids, traces_N_C_T, vox_counts_N, centroids_zyx_N_3)` where `traces_N_C_T`
        has shape `(N_cells, C, T)`, `vox_counts_N` is cell volume in voxels, and
        `centroids_zyx_N_3` gives `(z, y, x)` voxel centroids.
    """
    src_t = torch.as_tensor(np.asarray(vol_5d) if not isinstance(vol_5d, torch.Tensor) else vol_5d)
    if src_t.dim() != 5:
        raise ValueError(f"Expected 5D (T, Z, C, H, W) tensor, got {tuple(src_t.shape)}")
    T, Z, C, H, W = src_t.shape
    m_t = torch.as_tensor(np.asarray(masks) if not isinstance(masks, torch.Tensor) else masks, dtype=torch.int64)
    if m_t.dim() == 5:
        m_t = m_t.squeeze(2)

    pos = m_t[m_t > 0]
    if pos.numel() == 0:
        return [], np.empty((0, C, T), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    # Build a dense label lookup table so sparse 3D segmentation IDs reduce without wasted bins
    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=src_t.device)
    lut[uniq.to(src_t.device)] = torch.arange(N, dtype=torch.int64, device=src_t.device)
    m_dev = m_t.to(src_t.device)
    n_vox = Z * H * W

    if m_dev.dim() == 3:
        # Static 3D volume mask: vectorize across all timepoints and channels simultaneously
        idx_flat = lut[m_dev.clamp(min=0, max=max_id).reshape(-1)]
        idx_safe = torch.where(idx_flat >= 0, idx_flat, N)
        src = src_t.permute(0, 2, 1, 3, 4).float().reshape(T * C, n_vox)
        mean_tc, _ = scatter_mean_std(src, idx_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
        traces = mean_tc[:, :N].reshape(T, C, N).permute(2, 1, 0).detach().cpu().numpy().astype(np.float32)

        counts = torch.bincount(idx_flat[idx_flat >= 0], minlength=N).cpu().numpy().astype(np.float32)
        zs, ys, xs = torch.where(idx_flat.view(Z, H, W) >= 0)
        lbls = idx_flat.view(Z, H, W)[zs, ys, xs].cpu()
        sz = torch.bincount(lbls, weights=zs.float().cpu(), minlength=N).numpy()
        sy = torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
        sx = torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
        centroids = np.column_stack([sz / np.maximum(counts, 1.0), sy / np.maximum(counts, 1.0), sx / np.maximum(counts, 1.0)]).astype(np.float32)
        return cell_ids, traces, counts, centroids

    if m_dev.dim() == 4:
        # Tracked 4D volume mask: reduce each 3D Z-stack timepoint sequentially
        if m_dev.shape[0] != T:
            raise ValueError(f"4D mask temporal dim {m_dev.shape[0]} does not match volume T={T}")
        traces = np.full((N, C, T), np.nan, dtype=np.float32)
        vox_t = np.zeros((N, T), dtype=np.float32)
        cz_acc = np.zeros(N, dtype=np.float64)
        cy_acc = np.zeros(N, dtype=np.float64)
        cx_acc = np.zeros(N, dtype=np.float64)
        vox_acc = np.zeros(N, dtype=np.float64)

        for t in range(T):
            idx_t = lut[m_dev[t].clamp(min=0, max=max_id).reshape(-1)]
            valid_t = idx_t >= 0
            if not torch.any(valid_t):
                continue
            idx_t_safe = torch.where(valid_t, idx_t, N)
            src_t_sl = src_t[t].permute(1, 0, 2, 3).float().reshape(C, n_vox)
            mean_c, _ = scatter_mean_std(src_t_sl, idx_t_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
            traces[:, :, t] = mean_c[:, :N].T.detach().cpu().numpy().astype(np.float32)
            cnt_t = torch.bincount(idx_t[valid_t], minlength=N).cpu().numpy().astype(np.float32)
            vox_t[:, t] = cnt_t
            zs, ys, xs = torch.where(idx_t.view(Z, H, W) >= 0)
            lbls = idx_t.view(Z, H, W)[zs, ys, xs].cpu()
            cz_acc += torch.bincount(lbls, weights=zs.float().cpu(), minlength=N).numpy()
            cy_acc += torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
            cx_acc += torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
            vox_acc += cnt_t

        counts = np.nanmedian(np.where(vox_t > 0, vox_t, np.nan), axis=1).astype(np.float32)
        centroids = np.column_stack(
            [cz_acc / np.maximum(vox_acc, 1.0), cy_acc / np.maximum(vox_acc, 1.0), cx_acc / np.maximum(vox_acc, 1.0)]
        ).astype(np.float32)
        return cell_ids, traces, counts, centroids

    raise ValueError(f"Expected 3D or 4D mask tensor, got {m_dev.dim()}D.")


def extract_roi_timeseries(
    image: Any,
    masks: torch.Tensor | np.ndarray,
    *,
    channel_names: Sequence[str] | str | None = None,
    dt_s: float | None = None,
    as_dataframe: bool = False,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray] | pd.DataFrame:
    """
    Unified vectorized ROI fluorescence trace extractor supporting 3D `(T, Y, X)`,
    4D `(T, C, Y, X)`, and 5D `(T, Z, C, Y, X)` movies (including `CellStreamTensor`
    with attached frame interval `dt_s` in seconds) over static `(Y, X)` / `(Z, Y, X)`
    or tracked `(T, Y, X)` / `(T, Z, Y, X)` integer masks.

    Returns
    -------
    tuple[list[int], np.ndarray, np.ndarray, np.ndarray] | pd.DataFrame
        `(cell_ids, traces_N_C_T, sizes_N, centroids)` by default, or a tidy long-form
        `pandas.DataFrame` with `cell_id`, `channel`, `frame`, `mean`, and optional
        `time_s` (seconds) columns when `as_dataframe=True`.
    """
    from .tensor import extract_metadata

    meta = extract_metadata(image, copy_obj=False)
    arr_t = torch.as_tensor(np.asarray(image) if not isinstance(image, torch.Tensor) else image)
    if arr_t.dim() == 5:
        cell_ids, traces, sizes, centroids = extract_cell_traces_from_volume(arr_t, masks)
    else:
        cell_ids, traces, sizes, centroids = extract_cell_traces_from_stack(arr_t, masks)

    if not as_dataframe:
        return cell_ids, traces, sizes, centroids

    # Assemble tidy long-form trace table using physical frame interval dt_s (seconds) when available
    N, C, T = traces.shape
    eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0) else (
        float(meta.dt_s) if (meta is not None and meta.dt_s) else None
    )
    if isinstance(channel_names, str) and channel_names.strip().lower() == "auto":
        ch_names = list(meta.channel_names) if (meta is not None and len(meta.channel_names) == C) else [f"channel_{c}" for c in range(C)]
    elif channel_names is not None:
        ch_names = list(channel_names)
    else:
        ch_names = [f"channel_{c}" for c in range(C)]

    rows = []
    frames = np.arange(T, dtype=np.int64)
    time_s = frames.astype(np.float64) * eff_dt if eff_dt is not None else None
    for idx, cid in enumerate(cell_ids):
        for c in range(C):
            d: dict[str, Any] = {
                "cell_id": int(cid),
                "channel": ch_names[c],
                "frame": frames,
                "mean": traces[idx, c],
            }
            if time_s is not None:
                d["time_s"] = time_s
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["cell_id", "channel", "frame", "mean"])
