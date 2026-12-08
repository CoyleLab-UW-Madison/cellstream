"""
cellstream.analysis

Tools for aggregating per-pixel data into single-cell statistics and dataframes.
"""

import pandas as pd
import torch
import re

from .utils import scatter_circular_mean_std, scatter_mean_std

def extract_single_cell_data(masks_dict, feature_maps, mean_levels_image=None):
    """
    Aggregate per-pixel feature maps `(F, C, Y, X)` or `(C, Y, X)` into per-label
    spatial means and standard deviations using 2D integer segmentation masks.

    Note: Label `0` (`cell_id == 0` in `create_dataframe`) represents background
    pixels outside segmented cells (`label >= 1`).
    """
    # Get spatial dimensions from first tensor feature (skip metadata keys like '_attrs')
    tensor_items = [(k, v) for k, v in feature_maps.items() if k != "_attrs" and isinstance(v, torch.Tensor)]
    if not tensor_items:
        raise ValueError("feature_maps contains no tensor feature maps to extract.")
    first_feat = tensor_items[0][1]
    if first_feat.dim() == 4: # (F, C, X, Y)
        F, C, X, Y = first_feat.shape
    elif first_feat.dim() == 3: # (C, X, Y)
        C, X, Y = first_feat.shape
    else:
        raise ValueError(f"Unexpected feature dimension: {first_feat.dim()}")

    # Flatten X, Y
    reshaped_features = {
        key: val.reshape(-1, X * Y) for key, val in tensor_items
    }

    if mean_levels_image is not None:
        reshaped_mean_levels = mean_levels_image.reshape(-1, X * Y)

    def compute_stats(mask_flat, dim_size):
        stats = {}
        for key, val in reshaped_features.items():
            key_low = str(key).lower()
            if "phase" in key_low:
                wrap_mode = "2pi" if "difference" in key_low else "signed"
                mean_t, std_t = scatter_circular_mean_std(
                    val, mask_flat, dim=-1, dim_size=dim_size, wrap=wrap_mode
                )
            else:
                mean_t, std_t = scatter_mean_std(val, mask_flat, dim=-1, dim_size=dim_size, unbiased=True)
            stats[key] = mean_t
            stats[f"{key}_sd"] = std_t

        if mean_levels_image is not None:
            lvl_mean, _ = scatter_mean_std(reshaped_mean_levels, mask_flat, dim=-1, dim_size=dim_size, unbiased=True)
            stats["levels"] = lvl_mean
        return stats

    results = {}
    num_labels = max(int(mask.max().item()) for mask in masks_dict.values()) + 1
    for name, mask in masks_dict.items():
        mask_flat = mask.reshape(X * Y)
        results[name] = compute_stats(mask_flat, num_labels)

    return results

def create_dataframe(results, channel_names=None, image_filename=None, masks_filename=None):
    """
    Convert aggregation results into a structured pandas DataFrame.
    """
    first_mask_key = next(iter(results))
    first_stat_key = next(iter(results[first_mask_key]))
    num_cells = results[first_mask_key][first_stat_key].shape[1]

    if channel_names is None:
        num_channels = results[first_mask_key][first_stat_key].shape[0]
        channel_names = [f"Channel {i}" for i in range(num_channels)]

    df_data = {
        "cell_id": torch.arange(num_cells).detach().cpu().numpy(),
        "image_filename": image_filename,
        "mask_filename": masks_filename,
    }

    for mask_name, result in results.items():
        suffix = "" if mask_name == "all" else f"___{mask_name}"
        for key, tensor in result.items():
            is_sd = key.endswith("_sd")
            base = key[:-3] if is_sd else key
            stat_suffix = "_sd" if is_sd else "_mean"
            for ch_idx, ch_name in enumerate(channel_names):
                colname = f"{ch_name}_{base}{stat_suffix}{suffix}"
                df_data[colname] = tensor[ch_idx].detach().cpu().numpy()

    return pd.DataFrame(df_data)

def reshape_to_longform(df):
    """
    Reshape wide-form DataFrame to tidy long-form.
    """
    id_vars = ["cell_id", "image_filename", "mask_filename"]
    value_vars = [col for col in df.columns if col not in id_vars]

    long_df = df.melt(id_vars=id_vars, value_vars=value_vars, var_name="measurement", value_name="value")

    pattern = re.compile(r"(?P<channel>.+?)_(?P<feature>.+?)_(?P<stat>mean|sd)(?:___(?P<mask_type>.*))?")
    extracted = long_df["measurement"].str.extract(pattern)
    long_df = pd.concat([long_df, extracted], axis=1).drop(columns="measurement")
    long_df["mask_type"] = long_df["mask_type"].fillna("all")

    return long_df


def extract_cell_traces_from_stack(img_4d, masks):
    """
    Aggregate a `(T, C, H, W)` (or `(T, H, W)`) movie over static 2D `(H, W)` or
    tracked 3D `(T, H, W)` integer masks in pure PyTorch using `scatter_mean_std`.

    Returns `(cell_ids, traces_N_C_T, area_px_N, centroids_yx_N_2)`.
    """
    import numpy as np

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

    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=src_t.device)
    lut[uniq.to(src_t.device)] = torch.arange(N, dtype=torch.int64, device=src_t.device)

    traces = np.full((N, C, T), np.nan, dtype=np.float32)
    m_dev = m_t.to(src_t.device)

    if m_dev.dim() == 2:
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


def extract_cell_traces_from_volume(vol_5d, masks):
    """
    Aggregate a 5D `(T, Z, C, H, W)` volume over static 3D `(Z, H, W)` or tracked
    4D `(T, Z, H, W)` integer masks in pure PyTorch using `scatter_mean_std`.

    Returns `(cell_ids, traces_N_C_T, vox_counts_N, centroids_zyx_N_3)`.
    """
    import numpy as np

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

    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=src_t.device)
    lut[uniq.to(src_t.device)] = torch.arange(N, dtype=torch.int64, device=src_t.device)
    m_dev = m_t.to(src_t.device)
    n_vox = Z * H * W

    if m_dev.dim() == 3:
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
    image,
    masks,
    *,
    channel_names=None,
    dt_s=None,
    as_dataframe: bool = False,
):
    """
    Unified vectorized ROI trace extractor supporting 3D `(T, Y, X)`, 4D `(T, C, Y, X)`,
    and 5D `(T, Z, C, Y, X)` movies (including `CellStreamTensor`) over static `(Y, X)` /
    `(Z, Y, X)` or tracked `(T, Y, X)` / `(T, Z, Y, X)` integer masks.

    Returns `(cell_ids, traces_N_C_T, sizes_N, centroids)` by default, or a tidy
    long-form `pandas.DataFrame` when `as_dataframe=True`.
    """
    import numpy as np
    from .tensor import extract_metadata

    meta = extract_metadata(image, copy_obj=False)
    arr_t = torch.as_tensor(np.asarray(image) if not isinstance(image, torch.Tensor) else image)
    if arr_t.dim() == 5:
        cell_ids, traces, sizes, centroids = extract_cell_traces_from_volume(arr_t, masks)
    else:
        cell_ids, traces, sizes, centroids = extract_cell_traces_from_stack(arr_t, masks)

    if not as_dataframe:
        return cell_ids, traces, sizes, centroids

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
            d = {
                "cell_id": int(cid),
                "channel": ch_names[c],
                "frame": frames,
                "mean": traces[idx, c],
            }
            if time_s is not None:
                d["time_s"] = time_s
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["cell_id", "channel", "frame", "mean"])
