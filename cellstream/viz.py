"""
cellstream.viz

Visualization utilities for false-color spectral projections, napari PyTorch
interoperability, FM-barcode spatial maps, single-cell kymographs, and 2D
stoichiometry manifold portraits.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import torch

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def color_by_axis(
    img: Any,
    axis: int = 0,
    cmap: str = "turbo",
    proj: str = "max",
    minmax_norm: bool = True,
) -> torch.Tensor:
    """
    Encode a non-spatial axis (such as FFT frequency bins `F` in `(F, C, Y, X)` or
    filter banks `B` in `(T, B, Y, X)`) as false-color RGB hues from `cmap`, collapsing
    that axis via `'max'` or `'sum'` intensity projection.

    Returns
    -------
    torch.Tensor
        RGB float tensor with `axis` removed and a trailing `3` `(R, G, B)` dimension
        appended (for example, `(F, C, Y, X)` -> `(C, Y, X, 3)`).
    """
    from .utils import _coerce_tensor

    img = _coerce_tensor(img, float_for_dsp=True)

    if axis < 0:
        axis = img.ndim + axis

    if axis >= img.ndim - 2:
        raise ValueError("Cannot color along the spatial dimensions (last two dimensions).")

    # Optionally rescale intensities to [0, 1] before weighting RGB hues
    if minmax_norm:
        img_min = img.min()
        img_max = img.max()
        img = (img - img_min) / (img_max - img_min + 1e-8)

    # Move the colored axis (e.g. frequency bin) to axis 0 for uniform broadcasting
    img_moved = img.movedim(axis, 0)
    F = img_moved.shape[0]
    X, Y = img_moved.shape[-2], img_moved.shape[-1]

    # Flatten any intermediate axes (e.g. time or channel) so planes render sequentially without OOM
    other_dims = list(img_moved.shape[1:-2])
    import numpy as np

    C = int(np.prod(other_dims)) if len(other_dims) > 0 else 1
    img_reshaped = img_moved.reshape(F, C, X, Y)

    # Sample one RGB triplet per bin along the chosen colormap
    colors = torch.tensor(plt.get_cmap(cmap).resampled(F)(range(F)), dtype=img.dtype, device=img.device)[:, :3]
    colors = colors[:, None, None, :]  # (F, 1, 1, 3)

    out = torch.zeros((C, X, Y, 3), dtype=img.dtype, device=img.device)

    from tqdm.auto import tqdm

    for c in tqdm(range(C), desc="Coloring frames", leave=False):
        channel_img = img_reshaped[:, c, :, :]  # (F, Y, X)
        color_stack = colors * channel_img[:, :, :, None]  # (F, Y, X, 3)

        if proj == "max":
            out[c] = color_stack.max(dim=0).values
        elif proj == "sum":
            out[c] = color_stack.sum(dim=0)
        else:
            raise ValueError("proj must be 'max' or 'sum'")

    # Restore original leading dimensions with trailing RGB axis
    out = out.reshape(*other_dims, X, Y, 3)

    return out


def patch_napari_for_torch() -> None:
    """Monkey-patch `napari.Viewer` layer methods so GPU/CPU `torch.Tensor` inputs detach to NumPy automatically."""
    try:
        import napari
    except ImportError:
        logger.debug("napari not installed; skipping PyTorch layer patch.")
        return

    if getattr(napari.Viewer, "_cellstream_torch_patched", False):
        return

    def _to_numpy(x: Any) -> Any:
        """Detach a PyTorch tensor to CPU NumPy, leaving non-tensor inputs untouched."""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return x

    def _wrap(method: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap an instance Viewer.add_* method to coerce tensor layer data."""
        @functools.wraps(method)
        def wrapper(self: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
            return method(self, _to_numpy(data), *args, **kwargs)

        return wrapper

    def _wrap_func(func: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a top-level napari.view_* helper to coerce tensor layer data."""
        @functools.wraps(func)
        def wrapper(data: Any, *args: Any, **kwargs: Any) -> Any:
            return func(_to_numpy(data), *args, **kwargs)

        return wrapper

    for meth_name in ("add_image", "add_labels", "add_points", "add_shapes"):
        if hasattr(napari.Viewer, meth_name):
            setattr(napari.Viewer, meth_name, _wrap(getattr(napari.Viewer, meth_name)))

    for fn_name in ("view_image", "view_labels", "view_points", "view_shapes"):
        if hasattr(napari, fn_name):
            setattr(napari, fn_name, _wrap_func(getattr(napari, fn_name)))

    napari.Viewer._cellstream_torch_patched = True
    logger.debug("Patched napari Viewer for PyTorch tensors.")


def map_data_onto_mask(
    mask: torch.Tensor | Any,
    df: pd.DataFrame,
    column: str,
    *,
    background: float = float("nan"),
) -> torch.Tensor:
    """
    Paint per-cell scalar measurements from `df[column]` back onto a 2D `(Y, X)` or
    3D `(T, Y, X)` / `(Z, Y, X)` integer segmentation `mask` via the shared vectorized
    LUT implementation (`cellstream.spatial.paint_masks_with_property`).

    Parameters
    ----------
    mask : torch.Tensor or array-like
        Integer segmentation label mask (`0` = background, `>= 1` = cell IDs).
    df : pandas.DataFrame
        Single-cell table indexed by `cell_id` (or containing a `'cell_id'` column).
    column : str
        Column name to paint (resolves canonical/legacy aliases automatically).
    background : float, default `np.nan`
        Fill value for non-cell background pixels and unmapped labels (`np.nan`
        renders transparent in napari and matplotlib; pass `0.0` for zero fill).

    Returns
    -------
    torch.Tensor
        Spatial tensor matching `mask.shape` filled with each cell's `df[column]` value.
    """
    import numpy as np

    from .io import resolve_column_alias
    from .spatial.overlay import paint_masks_with_property

    col_eff = resolve_column_alias(df, column, raise_on_missing=True)
    assert col_eff is not None

    work = df.set_index("cell_id") if "cell_id" in df.columns else df
    vals_ser = work[col_eff]
    raw_dtype = np.asarray(vals_ser.to_numpy()).dtype
    out_dtype = raw_dtype if (np.issubdtype(raw_dtype, np.floating) or not np.isnan(background)) else np.float32
    prop_map = dict(zip(work.index.to_numpy(), vals_ser.to_numpy()))

    painted = paint_masks_with_property(mask, prop_map, background=background, dtype=out_dtype)
    return torch.from_numpy(np.ascontiguousarray(painted))


def plot_fm_barcode(
    freq_map: Any,
    z_map: Any = None,
    masks: Any = None,
    *,
    z_thresh: float = 3.5,
    carrier_channel: int = 0,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "turbo",
    pixel_um: float | None = None,
    scalebar_um: float | None = None,
    title: str = "FM Barcode Map",
    colorbar_label: str = "Frequency (mHz)",
    contour_color: str = "white",
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6.5, 5.5),
) -> tuple[Figure, Axes]:
    """
    Render a 2D `(Y, X)` SNR-gated spatial frequency-modulation (FM) barcode map
    (in `mHz`) with optional cell-boundary contours and a calibrated `µm` scale bar.

    Accepts either a 2D `(Y, X)` / 3D `(C, Y, X)` frequency array or a feature
    dictionary from `segment_fm_barcodes(..., return_features=True)`,
    `generate_vocoder_features`, or `query_fft_features`.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib `(fig, ax)` pair.
    """
    import numpy as np

    if isinstance(freq_map, dict):
        d = freq_map
        f_raw = d.get("freq_mhz", d.get("frequencies_mhz"))
        if f_raw is None:
            raise ValueError("Input dict must contain 'freq_mhz' or 'frequencies_mhz'.")
        if z_map is None:
            z_map = d.get("z_score", d.get("queried_z_score"))
        if pixel_um is None:
            acq = (d.get("_attrs") or {}).get("acquisition") if isinstance(d.get("_attrs"), dict) else None
            if isinstance(acq, dict) and isinstance(acq.get("voxel_um"), dict) and acq["voxel_um"].get("x"):
                pixel_um = float(acq["voxel_um"]["x"])
        freq_map = f_raw

    f_arr = freq_map.detach().cpu().numpy() if isinstance(freq_map, torch.Tensor) else np.asarray(freq_map)
    if f_arr.ndim == 3:
        f_arr = f_arr[min(int(carrier_channel), f_arr.shape[0] - 1)]
    f_arr = f_arr.astype(np.float32, copy=True)

    # Mask non-oscillating background pixels below the spectral SNR cutoff z_thresh as dark NaNs
    if z_map is not None:
        z_arr = z_map.detach().cpu().numpy() if isinstance(z_map, torch.Tensor) else np.asarray(z_map)
        if z_arr.ndim == 3:
            z_arr = z_arr[min(int(carrier_channel), z_arr.shape[0] - 1)]
        f_arr[z_arr < float(z_thresh)] = np.nan

    valid = np.isfinite(f_arr)
    if vmin is None:
        vmin = float(np.nanpercentile(f_arr[valid], 2.0)) if np.any(valid) else 0.0
    if vmax is None:
        vmax = float(np.nanpercentile(f_arr[valid], 98.0)) if np.any(valid) else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#14161a")
    im = ax.imshow(f_arr, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)

    # Overlay inner segmentation boundaries when cell/domain masks are supplied
    if masks is not None:
        from skimage.segmentation import find_boundaries

        m_arr = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
        if m_arr.ndim == 3:
            m_arr = m_arr[0]
        bnd = find_boundaries(m_arr.astype(np.int32), mode="inner")
        if np.any(bnd):
            overlay = np.zeros((*bnd.shape, 4), dtype=np.float32)
            from matplotlib.colors import to_rgba

            rgba = to_rgba(contour_color, alpha=0.85)
            overlay[bnd] = rgba
            ax.imshow(overlay, interpolation="nearest")

    # Draw a physical scale bar in micrometers (µm) when pixel calibration is known
    if pixel_um is not None and float(pixel_um) > 0:
        H, W = f_arr.shape
        px_u = float(pixel_um)
        fov_um = W * px_u
        if scalebar_um is None:
            for cand in (5, 10, 20, 25, 50, 100, 200, 500):
                if cand <= 0.25 * fov_um:
                    scalebar_um = cand
            if scalebar_um is None:
                scalebar_um = max(1.0, round(0.2 * fov_um))
        bar_px = float(scalebar_um) / px_u
        x1 = W - max(6.0, 0.05 * W)
        x0 = max(4.0, x1 - bar_px)
        y0 = H - max(6.0, 0.05 * H)
        ax.plot([x0, x1], [y0, y0], color="white", lw=3.0, solid_capstyle="butt")
        ax.text(
            0.5 * (x0 + x1),
            y0 - max(3.0, 0.025 * H),
            f"{int(scalebar_um) if float(scalebar_um).is_integer() else scalebar_um} µm",
            color="white",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax


def plot_trace_kymograph(
    data: Any,
    time_s: Sequence[float] | Any = None,
    *,
    channel: str | int | None = None,
    feature: str | None = None,
    value_col: str = "mean",
    cell_col: str = "cell_id",
    time_col: str | None = None,
    exclude_background: bool = True,
    sort_by: str = "post_mean",
    split_at_s: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "magma",
    title: str | None = None,
    ylabel: str | None = None,
    trace_color: str = "#1f77b4",
    figsize: tuple[float, float] = (8.0, 5.6),
    axes: tuple[Axes, Axes] | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """
    Plot a stacked single-cell kymograph heatmap `(N_cells, T)` (top panel) alongside
    the population median and interquartile range (`25-75%`) trajectory over time in `s`
    or frames (bottom panel).

    Accepts either a tidy `pandas.DataFrame` (from `cellstream.cwt`, `cellstream.stft`,
    or `extract_roi_timeseries(..., as_dataframe=True)`) or a 2D `(N_cells, T)` matrix.

    Returns
    -------
    tuple[Figure, tuple[Axes, Axes]]
        `(fig, (ax_kymograph, ax_population_trace))`.
    """
    import numpy as np
    import pandas as pd

    # Pivot tidy single-cell DataFrame rows into a 2D (N_cells, T) cell-by-time matrix
    if isinstance(data, pd.DataFrame):
        sub = data.copy()
        if channel is not None and "channel" in sub.columns:
            sub = sub[sub["channel"] == channel]
        if feature is not None and "feature" in sub.columns:
            sub = sub[sub["feature"] == feature]
        if "filter_bank" in sub.columns and sub["filter_bank"].nunique() > 1:
            sub = sub[sub["filter_bank"] == sub["filter_bank"].min()]
        if exclude_background and cell_col in sub.columns and (sub[cell_col] == 0).any() and (sub[cell_col] > 0).any():
            sub = sub[sub[cell_col] > 0]
        if time_col is None:
            time_col = "time_s" if "time_s" in sub.columns else "frame"
        piv = sub.pivot_table(index=cell_col, columns=time_col, values=value_col, aggfunc="mean")
        mat = piv.to_numpy(dtype=np.float64)
        t_axis = piv.columns.to_numpy(dtype=np.float64) if time_s is None else np.asarray(time_s, dtype=np.float64)
        x_label = "Time (s)" if (time_col == "time_s" or time_s is not None) else "Frame"
        if ylabel is None:
            ylabel = str(feature) if feature is not None else str(value_col)
    else:
        mat = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[None, :]
        T_len = mat.shape[1]
        t_axis = np.arange(T_len, dtype=np.float64) if time_s is None else np.asarray(time_s, dtype=np.float64)
        x_label = "Time (s)" if time_s is not None else "Frame"
        if ylabel is None:
            ylabel = "Amplitude"

    # Rank cells vertically by post-perturbation response, peak level, or overall mean
    n_cells, n_t = mat.shape
    if n_cells > 1 and sort_by and str(sort_by).lower() not in ("none", "cell_id"):
        sb = str(sort_by).lower()
        with np.errstate(all="ignore"):
            if sb == "post_mean" and split_at_s is not None:
                post_m = t_axis >= float(split_at_s)
                score = np.nanmean(mat[:, post_m], axis=1) if np.any(post_m) else np.nanmean(mat, axis=1)
            elif sb == "post_mean":
                score = np.nanmean(mat[:, n_t // 2 :], axis=1)
            elif sb == "peak":
                score = np.nanmax(mat, axis=1)
            else:
                score = np.nanmean(mat, axis=1)
        order = np.argsort(np.nan_to_num(score, nan=-1e12))[::-1]
        mat = mat[order]

    if axes is None:
        fig, (ax_k, ax_t) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1.8, 1.0], "hspace": 0.08}
        )
    else:
        ax_k, ax_t = axes
        fig = ax_k.get_figure()  # type: ignore[assignment]

    fin = mat[np.isfinite(mat)]
    if vmin is None:
        vmin = float(np.percentile(fin, 2.0)) if fin.size > 0 else 0.0
    if vmax is None:
        vmax = float(np.percentile(fin, 98.0)) if fin.size > 0 else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#202226")
    t0 = float(t_axis[0]) if len(t_axis) > 0 else 0.0
    t1 = float(t_axis[-1]) if len(t_axis) > 0 else float(n_t)
    im = ax_k.imshow(
        mat,
        aspect="auto",
        cmap=cm,
        vmin=vmin,
        vmax=vmax,
        extent=[t0, t1, n_cells, 0],
        interpolation="nearest",
    )
    fig.colorbar(im, ax=[ax_k, ax_t], fraction=0.03, pad=0.02, label=ylabel)
    ax_k.set_ylabel(f"Cells (n={n_cells})")
    if title:
        ax_k.set_title(title)

    # Summarize population kinetics via median and 25th-75th percentile band
    with np.errstate(all="ignore"):
        med = np.nanmedian(mat, axis=0)
        q25 = np.nanpercentile(mat, 25.0, axis=0)
        q75 = np.nanpercentile(mat, 75.0, axis=0)

    if n_cells <= 16:
        for i in range(n_cells):
            ax_t.plot(t_axis, mat[i], color=trace_color, alpha=0.22, lw=0.8)
    ax_t.fill_between(t_axis, q25, q75, color=trace_color, alpha=0.28, label="IQR (25-75%)")
    ax_t.plot(t_axis, med, color=trace_color, lw=2.0, label="Median")
    ax_t.set_ylabel(ylabel)
    ax_t.set_xlabel(x_label)
    ax_t.grid(True, alpha=0.25)
    ax_t.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Mark optogenetic or pharmacological perturbation timestamp when specified
    if split_at_s is not None:
        for a in (ax_k, ax_t):
            a.axvline(float(split_at_s), color="white" if a is ax_k else "#d62728", ls="--", lw=1.4, alpha=0.9)

    return fig, (ax_k, ax_t)


def plot_manifold_portrait(
    df: pd.DataFrame,
    manifold: Mapping[str, Any] | None = None,
    *,
    x_col: str | None = None,
    y_col: str | None = None,
    color_col: str | None = None,
    cmap: str = "turbo",
    vmin: float | None = None,
    vmax: float | None = None,
    show_contours: bool = True,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    colorbar_label: str | None = None,
    point_size: float = 36.0,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6.5, 5.4),
) -> tuple[Figure, Axes]:
    """
    Plot a 2D empirical expression/stoichiometry reference manifold `(x_col, y_col) -> color_col`
    (such as oscillation frequency in `mHz` across two protein concentration axes, when
    `manifold` from `cellstream.manifolds.fit_reference_manifold` is supplied) overlaid
    with single-cell scatter measurements.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib `(fig, ax)` pair.
    """
    import numpy as np

    if x_col is None:
        x_col = manifold["x_col"] if isinstance(manifold, dict) and "x_col" in manifold else "D_mean"
    if y_col is None:
        y_col = manifold["y_col"] if isinstance(manifold, dict) and "y_col" in manifold else "E_mean"
    if color_col is None:
        color_col = manifold["target_col"] if isinstance(manifold, dict) and "target_col" in manifold else "freq_mhz_mean"

    sub = df[[x_col, y_col, color_col]].dropna()
    xv = sub[x_col].to_numpy(dtype=np.float64)
    yv = sub[y_col].to_numpy(dtype=np.float64)
    cv = sub[color_col].to_numpy(dtype=np.float64)

    # Share a unified color scale between the background reference surface and overlaid cell points
    all_vals = [cv]
    if isinstance(manifold, dict) and "grid" in manifold:
        all_vals.append(np.asarray(manifold["grid"], dtype=np.float64).ravel())
    cat = np.concatenate([v[np.isfinite(v)] for v in all_vals]) if any(len(v) > 0 for v in all_vals) else np.array([0.0, 1.0])
    if vmin is None:
        vmin = float(np.percentile(cat, 2.0)) if cat.size > 0 else 0.0
    if vmax is None:
        vmax = float(np.percentile(cat, 98.0)) if cat.size > 0 else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    # Render continuous reference surface and iso-frequency contour lines when a fitted manifold is provided
    mappable: Any = None
    if isinstance(manifold, dict) and "grid" in manifold:
        grid = np.asarray(manifold["grid"], dtype=np.float64)
        x0, x1 = manifold["x_bounds"]
        y0, y1 = manifold["y_bounds"]
        nb = grid.shape[0]
        gx = np.linspace(x0, x1, nb)
        gy = np.linspace(y0, y1, nb)
        mappable = ax.imshow(
            grid.T,
            origin="lower",
            aspect="auto",
            extent=[x0, x1, y0, y1],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=0.82,
        )
        if show_contours and np.isfinite(grid).any() and float(np.nanstd(grid)) > 1e-6:
            ax.contour(gx, gy, grid.T, levels=6, colors="white", linewidths=0.8, alpha=0.75)

    sc = ax.scatter(
        xv,
        yv,
        c=cv,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=point_size,
        edgecolors="#111111",
        linewidths=0.6,
        zorder=3,
    )
    if mappable is None:
        mappable = sc
    fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label or color_col)
    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel or y_col)
    ax.set_title(title or f"{color_col} across ({x_col}, {y_col})")
    ax.grid(True, alpha=0.2)
    return fig, ax
