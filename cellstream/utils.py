"""
cellstream.utils

Core tensor coercion, dimension standardization, pure-PyTorch spatial scatter
reductions, single-cell trace adapters, and hardware memory helpers.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def _promote_unsupported_uint(tensor: torch.Tensor, float_for_dsp: bool = False) -> torch.Tensor:
    """Promote PyTorch unsigned integer dtypes (`>= 16-bit`, e.g. camera `uint16`) that lack native reduction kernels."""
    uint_dtypes = tuple(
        dt for name in ("uint16", "uint32", "uint64") if (dt := getattr(torch, name, None)) is not None
    )
    if float_for_dsp:
        if not tensor.is_complex() and tensor.dtype not in (torch.float32, torch.float64):
            return tensor.float()
        return tensor
    if uint_dtypes and tensor.dtype in uint_dtypes:
        target = torch.int64 if tensor.dtype == getattr(torch, "uint64", None) else torch.int32
        return tensor.to(dtype=target)
    return tensor


def _coerce_tensor(image: Any, float_for_dsp: bool = False) -> torch.Tensor:
    """Coerce a `MovieStream`, `LazyMovieStream`, `CellStreamTensor`, NumPy/Zarr array, or tensor into a kernel-safe `torch.Tensor`."""
    from .tensor import CellStreamTensor

    if getattr(image, "is_lazy", False) and hasattr(image, "extract_roi"):
        tensor = image.extract_roi()
        if isinstance(tensor, CellStreamTensor):
            tensor = tensor.as_tensor()
        return _promote_unsupported_uint(tensor, float_for_dsp=float_for_dsp)

    if hasattr(image, "to_tensor") and hasattr(image, "metadata") and not isinstance(image, (torch.Tensor, np.ndarray)):
        tensor = image.to_tensor()
        if isinstance(tensor, CellStreamTensor):
            tensor = tensor.as_tensor()
        return _promote_unsupported_uint(tensor, float_for_dsp=float_for_dsp)

    if isinstance(image, CellStreamTensor):
        return _promote_unsupported_uint(image.as_tensor(), float_for_dsp=float_for_dsp)

    if isinstance(image, torch.Tensor):
        return _promote_unsupported_uint(image, float_for_dsp=float_for_dsp)

    arr = np.asarray(image)
    # Swap big-endian microscope TIFF buffers to native byte order before wrapping in PyTorch
    if arr.dtype.byteorder not in ("=", "|"):
        arr = arr.astype(arr.dtype.newbyteorder("="))
    if float_for_dsp:
        if not np.issubdtype(arr.dtype, np.complexfloating) and arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float32, copy=False)
    else:
        if arr.dtype == np.uint16:
            arr = arr.astype(np.int32, copy=False)
        elif arr.dtype in (np.uint32, np.uint64):
            arr = arr.astype(np.int64, copy=False)
    return torch.as_tensor(arr)


def normalize_dims(
    image: Any,
    channel_dim: int = 1,
    axes: str | None = None,
    z_policy: str = "max",
    **z_kwargs: Any,
) -> torch.Tensor:
    """
    Standardize an input array, tensor, or stream into canonical 4D `(T, C, Y, X)`
    layout (frames x channels x height x width), or 5D `(T, Z, C, Y, X)` when
    `z_policy='keep'`, preserving attached `AcquisitionMetadata` (`dt_s` in `s`,
    `voxel_um` in `µm`).

    - 3D `(T, Y, X)` inserts a singleton channel dimension at `channel_dim`.
    - 4D `(T, C, Y, X)` is returned unchanged unless `axes` specifies another order.
    - 5D `(T, Z, C, Y, X)` is projected along `Z` via `z_policy` (default `'max'`).
    - Explicit `axes` (e.g. `'TZCYX'`, `'TZYX'`, `'ZCYX'`, `'TCYX'`, `'TYX'`, `'CYX'`, `'YX'`)
      permutes and expands arbitrary axis orderings deterministically.

    Returns
    -------
    torch.Tensor
        Normalized 4D `(T, C, Y, X)` or 5D `(T, Z, C, Y, X)` tensor (or `CellStreamTensor`).
    """
    from .tensor import attach_metadata, extract_metadata

    src_meta = extract_metadata(image, copy_obj=False)
    if hasattr(image, "to_tensor") and hasattr(image, "metadata") and not isinstance(image, (torch.Tensor, np.ndarray)):
        raw_t, meta_d = image.to_tensor(z_policy=z_policy, return_metadata=True, **z_kwargs)
        return attach_metadata(raw_t, meta_d, copy_metadata=False)

    image = _coerce_tensor(image, float_for_dsp=False)

    if axes is not None:
        ax = str(axes).upper().replace("H", "Y").replace("W", "X")
        if len(ax) != image.dim():
            raise ValueError(f"axes='{axes}' length ({len(ax)}) does not match tensor ndim ({image.dim()}).")
        # Permute present axes into canonical (T, Z, C, Y, X) order and insert missing singleton dims
        present = {ch: i for i, ch in enumerate(ax)}
        if "Y" not in present or "X" not in present:
            raise ValueError(f"axes='{axes}' must include spatial axes 'Y' and 'X'.")

        order = [present[k] for k in ("T", "Z", "C", "Y", "X") if k in present]
        t = image.permute(*order)
        if "T" not in present:
            t = t.unsqueeze(0)
        if "Z" not in present:
            t = t.unsqueeze(1)
        if "C" not in present:
            t = t.unsqueeze(2)

        from .zstack import reduce_z_stack

        if t.shape[1] == 1 and str(z_policy).lower() != "keep":
            out = t.squeeze(1)
        else:
            out = reduce_z_stack(t, z_policy=z_policy, **z_kwargs)
        if src_meta is not None:
            m_out = src_meta.transformed(z_reduced=(out.dim() < 5), z_policy=z_policy)
            return attach_metadata(out, m_out, copy_metadata=False)
        return out

    if image.dim() == 4:
        return attach_metadata(image, src_meta, copy_metadata=False) if src_meta is not None else image
    elif image.dim() == 3:
        logger.info("Single-channel image detected; adding channel dimension...")
        out = image.unsqueeze(channel_dim)
        if src_meta is not None:
            m_out = src_meta.transformed(z_reduced=True)
            m_out.sizes["C"] = 1
            return attach_metadata(out, m_out, copy_metadata=False)
        return out
    elif image.dim() == 5:
        from .zstack import reduce_z_stack

        out = reduce_z_stack(image, z_policy=z_policy, **z_kwargs)
        if src_meta is not None:
            m_out = src_meta.transformed(z_reduced=(out.dim() < 5), z_policy=z_policy)
            return attach_metadata(out, m_out, copy_metadata=False)
        return out
    else:
        raise ValueError(
            f"Expected image with 3, 4, or 5 dimensions (or pass `axes`), got {image.dim()}."
        )


def scatter_mean_std(
    src: torch.Tensor | np.ndarray,
    index: torch.Tensor | np.ndarray,
    dim: int = -1,
    dim_size: int | None = None,
    unbiased: bool = True,
    empty_fill: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute grouped spatial mean and standard deviation along `dim` natively in pure
    PyTorch (`scatter_add_`), replacing legacy `torch_scatter` reductions without
    requiring any external compiled C++/CUDA extensions.

    Supports broadcastable integer mask `index` tensors (`uint16`, `int32`, `int64`)
    and custom `empty_fill` values (such as `float('nan')` for frames where a tracked
    cell is absent).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        `(mean, std)` tensors with `shape[dim] == dim_size`.
    """
    if not isinstance(src, torch.Tensor):
        src = torch.as_tensor(src)
    if not isinstance(index, torch.Tensor):
        index = torch.as_tensor(index)

    src_f = src if src.is_floating_point() else src.float()
    idx = index.to(device=src_f.device, dtype=torch.long)

    if dim < 0:
        dim = src_f.dim() + dim

    while idx.dim() < src_f.dim():
        idx = idx.unsqueeze(0)
    idx_exp = idx.expand_as(src_f)

    if dim_size is None:
        dim_size = int(idx.max().item()) + 1 if idx.numel() > 0 else 0

    out_shape = list(src_f.shape)
    out_shape[dim] = dim_size

    sums = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    counts = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)

    if dim_size == 0 or src_f.numel() == 0:
        empty = torch.full(out_shape, empty_fill, dtype=src_f.dtype, device=src_f.device)
        return empty, empty.clone()

    # First pass: accumulate per-label pixel sums and pixel counts
    ones = torch.ones((), dtype=src_f.dtype, device=src_f.device).expand_as(src_f)
    sums.scatter_add_(dim, idx_exp, src_f)
    counts.scatter_add_(dim, idx_exp, ones)

    safe_counts = counts.clamp(min=1.0)
    mean = sums / safe_counts

    # Second pass: accumulate centered squared residuals for numerical stability on high-offset intensities
    centered_sq = (src_f - mean.gather(dim, idx_exp)).square()
    var_sum = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    var_sum.scatter_add_(dim, idx_exp, centered_sq)

    if unbiased:
        denom = (counts - 1.0).clamp(min=1.0)
        std = torch.sqrt(var_sum / denom)
        std = torch.where(counts > 1.0, std, torch.zeros_like(std))
    else:
        std = torch.sqrt(var_sum / safe_counts)

    if empty_fill != 0.0:
        fill_t = torch.tensor(empty_fill, dtype=src_f.dtype, device=src_f.device)
        mean = torch.where(counts > 0.0, mean, fill_t)
        std = torch.where(counts > 0.0, std, fill_t)
    else:
        mean = torch.where(counts > 0.0, mean, torch.zeros_like(mean))
        std = torch.where(counts > 0.0, std, torch.zeros_like(std))

    return mean, std


def scatter_weighted_mean_std(
    src: torch.Tensor | np.ndarray,
    weights: torch.Tensor | np.ndarray | None,
    index: torch.Tensor | np.ndarray,
    dim: int = -1,
    dim_size: int | None = None,
    empty_fill: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute non-negatively weighted spatial mean and standard deviation grouped by
    integer mask `index` natively in pure PyTorch without external compiled extensions.

    Used by carrier-weighted spatial lock-in to weight cortical wave pixels by their
    local carrier oscillation amplitude `|W_carrier|` while down-weighting quiescent
    nuclear or interior pixels without hard threshold cutoffs. Falls back to the
    unweighted mean on any label whose weights sum to zero.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        `(weighted_mean, weighted_std)` tensors with `shape[dim] == dim_size`.
    """
    if weights is None:
        return scatter_mean_std(src, index, dim=dim, dim_size=dim_size, unbiased=True, empty_fill=empty_fill)

    if not isinstance(src, torch.Tensor):
        src = torch.as_tensor(src)
    if not isinstance(weights, torch.Tensor):
        weights = torch.as_tensor(weights)
    if not isinstance(index, torch.Tensor):
        index = torch.as_tensor(index)

    src_f = src if src.is_floating_point() else src.float()
    w_f = weights.to(device=src_f.device, dtype=src_f.dtype).clamp(min=0.0)
    if w_f.shape != src_f.shape:
        w_f = w_f.expand_as(src_f)
    idx = index.to(device=src_f.device, dtype=torch.long)

    if dim < 0:
        dim = src_f.dim() + dim

    while idx.dim() < src_f.dim():
        idx = idx.unsqueeze(0)
    idx_exp = idx.expand_as(src_f)

    if dim_size is None:
        dim_size = int(idx.max().item()) + 1 if idx.numel() > 0 else 0

    out_shape = list(src_f.shape)
    out_shape[dim] = dim_size
    if dim_size == 0 or src_f.numel() == 0:
        empty = torch.full(out_shape, empty_fill, dtype=src_f.dtype, device=src_f.device)
        return empty, empty.clone()

    # Accumulate both weighted and unweighted sums so zero-weight cells fall back cleanly
    ones = torch.ones((), dtype=src_f.dtype, device=src_f.device).expand_as(src_f)
    counts = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    w_sums = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    wx_sums = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    u_sums = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)

    counts.scatter_add_(dim, idx_exp, ones)
    w_sums.scatter_add_(dim, idx_exp, w_f)
    wx_sums.scatter_add_(dim, idx_exp, w_f * src_f)
    u_sums.scatter_add_(dim, idx_exp, src_f)

    has_w = w_sums > 1e-12
    mean_w = wx_sums / w_sums.clamp(min=1e-12)
    mean_u = u_sums / counts.clamp(min=1.0)
    mean = torch.where(has_w, mean_w, mean_u)

    # Accumulate weighted and unweighted squared deviations around the group mean
    diff_sq = (src_f - mean.gather(dim, idx_exp)).square()
    w_var = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    u_var = torch.zeros(out_shape, dtype=src_f.dtype, device=src_f.device)
    w_var.scatter_add_(dim, idx_exp, w_f * diff_sq)
    u_var.scatter_add_(dim, idx_exp, diff_sq)

    std_w = torch.sqrt((w_var / w_sums.clamp(min=1e-12)).clamp(min=0.0))
    std_u = torch.where(
        counts > 1.0,
        torch.sqrt((u_var / (counts - 1.0).clamp(min=1.0)).clamp(min=0.0)),
        torch.zeros_like(u_var),
    )
    std = torch.where(has_w, std_w, std_u)

    if empty_fill != 0.0:
        fill_t = torch.tensor(empty_fill, dtype=src_f.dtype, device=src_f.device)
        mean = torch.where(counts > 0.0, mean, fill_t)
        std = torch.where(counts > 0.0, std, fill_t)
    else:
        mean = torch.where(counts > 0.0, mean, torch.zeros_like(mean))
        std = torch.where(counts > 0.0, std, torch.zeros_like(std))

    return mean, std


def scatter_circular_mean_std(
    angles: torch.Tensor | np.ndarray,
    index: torch.Tensor | np.ndarray,
    weights: torch.Tensor | np.ndarray | None = None,
    dim: int = -1,
    dim_size: int | None = None,
    wrap: str = "signed",
    empty_fill: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute circular directional mean `atan2(<sin>, <cos>)` and circular standard
    deviation `sqrt(-2 * ln(R))` (both in radians) grouped by integer mask `index`.

    Averaging unit vectors `(cos(theta), sin(theta))` prevents wrap-around artifacts
    near `0` / `2*pi` radians (for example, pixels at `0.01` and `6.27` rad average
    to `0.00` rad rather than `pi`). `wrap="2pi"` maps the mean into `[0, 2*pi)`;
    `wrap="signed"` keeps `(-pi, pi]`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        `(circular_mean_rad, circular_std_rad)` tensors with `shape[dim] == dim_size`.
    """
    if not isinstance(angles, torch.Tensor):
        angles = torch.as_tensor(angles)
    ang_f = angles if angles.is_floating_point() else angles.float()

    # Average Cartesian unit-circle projections (cos, sin) across each cell mask
    cos_m, _ = scatter_weighted_mean_std(
        torch.cos(ang_f), weights, index, dim=dim, dim_size=dim_size, empty_fill=float("nan")
    )
    sin_m, _ = scatter_weighted_mean_std(
        torch.sin(ang_f), weights, index, dim=dim, dim_size=dim_size, empty_fill=float("nan")
    )
    valid = torch.isfinite(cos_m) & torch.isfinite(sin_m)

    mean_ang = torch.atan2(sin_m, cos_m)
    if str(wrap).lower() in ("2pi", "unsigned", "positive"):
        mean_ang = mean_ang % (2.0 * torch.pi)

    # Resultant vector length R in [0, 1] measures phase coherence across the cell (R=1: locked, R->0: dispersed)
    r_len = torch.hypot(cos_m, sin_m).clamp(min=1e-8, max=1.0)
    circ_std = torch.sqrt((-2.0 * torch.log(r_len)).clamp(min=0.0))

    fill_t = torch.tensor(empty_fill, dtype=ang_f.dtype, device=ang_f.device)
    mean_ang = torch.where(valid, mean_ang, fill_t)
    circ_std = torch.where(valid, circ_std, fill_t)
    return mean_ang, circ_std


def smooth_temporal_1d(tensor_nbt: torch.Tensor, window_frames: int | None) -> torch.Tensor:
    """
    Apply reflection-padded, NaN-safe 1D boxcar smoothing along the trailing time
    axis `T` of a `(N, B, T)` float32 tensor. Returns the input unchanged when
    `window_frames <= 1`.
    """
    w = int(window_frames) if window_frames is not None else 1
    if w <= 1 or tensor_nbt.numel() == 0 or tensor_nbt.shape[-1] < 2:
        return tensor_nbt
    t_len = tensor_nbt.shape[-1]
    half = min(w // 2, t_len - 1)
    if half < 1:
        return tensor_nbt
    k_eff = 2 * half + 1
    orig_shape = tensor_nbt.shape
    flat = tensor_nbt.reshape(-1, 1, t_len)
    if torch.isnan(flat).any():
        # Normalize by the local fraction of finite frames so missing tracking gaps do not bleed NaNs
        valid = torch.isfinite(flat)
        clean = torch.where(valid, flat, torch.zeros_like(flat))
        num = F.avg_pool1d(F.pad(clean, (half, half), mode="reflect"), kernel_size=k_eff, stride=1)
        den = F.avg_pool1d(F.pad(valid.to(flat.dtype), (half, half), mode="reflect"), kernel_size=k_eff, stride=1)
        smoothed = torch.where(valid & (den > 0.0), num / den.clamp(min=1e-8), flat)
        return smoothed.reshape(orig_shape)
    padded = F.pad(flat, (half, half), mode="reflect")
    smoothed = F.avg_pool1d(padded, kernel_size=k_eff, stride=1)
    return smoothed.reshape(orig_shape)


def resolve_savgol_window_frames(
    n_frames: int,
    *,
    detrend_window: int | None = None,
    detrend_window_s: float | str | None = None,
    dt_s: float | None = None,
    min_freq_mhz: float | None = None,
    polyorder: int = 2,
) -> int:
    """
    Resolve an odd Savitzky-Golay slow-drift window length (in frames) clamped safely
    to `[polyorder + 2, n_frames]` so slow photobleaching and boundary slope ramps are
    removed without attenuating biological carrier oscillations.

    When `detrend_window` (frames) is omitted, scales automatically in physical seconds
    (`detrend_window_s`, defaulting to `max(110.0, 1.15 * max_carrier_period_s)`).
    """
    t_len = max(1, int(n_frames))
    p_ord = max(0, int(polyorder))
    max_odd = t_len if (t_len % 2 == 1) else max(1, t_len - 1)
    min_odd = (p_ord + 2) if ((p_ord + 2) % 2 == 1) else (p_ord + 3)

    if detrend_window is not None and int(detrend_window) >= 3:
        raw_w = int(detrend_window)
    else:
        eff_dt = float(dt_s) if (dt_s is not None and float(dt_s) > 0.0) else 2.0
        if detrend_window_s is not None and not (
            isinstance(detrend_window_s, str) and detrend_window_s.strip().lower() == "auto"
        ):
            win_s = max(eff_dt * float(min_odd), float(detrend_window_s))
        else:
            max_period_s = (
                1000.0 / float(min_freq_mhz)
                if (min_freq_mhz is not None and float(min_freq_mhz) > 0.0)
                else 85.0
            )
            win_s = max(110.0, 1.15 * max_period_s)
        raw_w = max(min_odd, int(round(win_s / eff_dt)))

    if raw_w % 2 == 0:
        raw_w += 1
    if max_odd < min_odd:
        return max_odd
    return min(max(raw_w, min_odd), max_odd)


def savgol_smooth_1d(
    tensor: torch.Tensor | np.ndarray | Sequence[Any],
    window_frames: int | None = None,
    polyorder: int = 2,
    dim: int = -1,
    *,
    window_length: int | None = None,
) -> torch.Tensor:
    """
    Pure-PyTorch 1D Savitzky-Golay polynomial baseline estimator matching
    `scipy.signal.savgol_filter(..., mode='interp')` on CPU, CUDA, or Apple MPS.

    Fits exact local least-squares polynomials of degree `polyorder` right up to both
    segment boundaries (`mode='interp'`), eliminating both DC offset and local slope
    without reflection-padding cusps. Accepts `torch.Tensor`, NumPy arrays, or array-like
    sequences, and supports SciPy's `window_length=` alias for `window_frames`.
    """
    if window_frames is None:
        if window_length is None:
            raise TypeError("savgol_smooth_1d() missing required argument: 'window_frames' (or 'window_length').")
        window_frames = window_length
    t_in = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(np.asarray(tensor))
    x = t_in if t_in.is_floating_point() else t_in.float()
    if x.numel() == 0:
        return x.clone()

    ndim = x.dim()
    ax = dim if dim >= 0 else (ndim + dim)
    if ax != ndim - 1:
        perm = [i for i in range(ndim) if i != ax] + [ax]
        inv_perm = [0] * ndim
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        x_work = x.permute(*perm).contiguous()
    else:
        inv_perm = None
        x_work = x

    orig_shape = x_work.shape
    t_len = int(orig_shape[-1])
    if t_len <= 1:
        out = x_work.clone()
        return out.permute(*inv_perm).contiguous() if inv_perm is not None else out

    p_ord = max(0, min(int(polyorder), t_len - 1))
    max_odd = t_len if (t_len % 2 == 1) else (t_len - 1)
    w = int(window_frames)
    if w % 2 == 0:
        w += 1
    w = min(w, max_odd)

    flat = x_work.reshape(-1, t_len)
    has_nan = bool(torch.isnan(flat).any().item())
    if has_nan:
        nan_mask = torch.isnan(flat)
        row_means = torch.nanmean(flat, dim=-1, keepdim=True)
        row_means = torch.where(torch.isfinite(row_means), row_means, torch.zeros_like(row_means))
        flat = torch.where(nan_mask, row_means, flat)

    if w <= p_ord + 1 or t_len <= p_ord + 2:
        # Global polynomial fit across the entire short segment
        u = torch.linspace(-1.0, 1.0, t_len, dtype=torch.float64)
        vander = torch.stack([u**p for p in range(p_ord + 1)], dim=1)
        q_mat, _ = torch.linalg.qr(vander)
        proj = (q_mat @ q_mat.T).to(device=flat.device, dtype=flat.dtype)
        sm_flat = flat @ proj.T
    else:
        # Orthonormal QR projection matrix H = Q @ Q^T over [-1, 1] gives both the center
        # FIR kernel H[half, :] and exact boundary polynomial fits H[:half, :], H[half+1:, :].
        u = torch.linspace(-1.0, 1.0, w, dtype=torch.float64)
        vander = torch.stack([u**p for p in range(p_ord + 1)], dim=1)
        q_mat, _ = torch.linalg.qr(vander)
        proj = (q_mat @ q_mat.T).to(device=flat.device, dtype=flat.dtype)
        half = w // 2
        left = flat[:, :w] @ proj[:half, :].T
        mid = F.conv1d(flat.unsqueeze(1), proj[half, :].view(1, 1, w)).squeeze(1)
        right = flat[:, t_len - w :] @ proj[half + 1 :, :].T
        sm_flat = torch.cat([left, mid, right], dim=-1)

    if has_nan:
        sm_flat = torch.where(nan_mask, torch.full_like(sm_flat, float("nan")), sm_flat)

    out = sm_flat.reshape(orig_shape)
    return out.permute(*inv_perm).contiguous() if inv_perm is not None else out


def savgol_detrend_1d(
    tensor: torch.Tensor | np.ndarray | Sequence[Any],
    window_frames: int | None = None,
    polyorder: int = 2,
    dim: int = -1,
    *,
    window_length: int | None = None,
) -> torch.Tensor:
    """
    Subtract a pure-PyTorch 1D Savitzky-Golay slow baseline (`mode='interp'`) along `dim`
    to remove photobleaching and boundary slope cusps while preserving faster oscillations.
    Accepts `torch.Tensor`, NumPy arrays, or array-like sequences, and supports SciPy's
    `window_length=` alias for `window_frames`.
    """
    if window_frames is None:
        if window_length is None:
            raise TypeError("savgol_detrend_1d() missing required argument: 'window_frames' (or 'window_length').")
        window_frames = window_length
    t_in = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(np.asarray(tensor))
    x = t_in if t_in.is_floating_point() else t_in.float()
    return x - savgol_smooth_1d(x, window_frames=window_frames, polyorder=polyorder, dim=dim)


def traces_to_4d(
    traces: torch.Tensor | np.ndarray | Sequence[Any],
    time_dim: int = -1,
) -> tuple[torch.Tensor, dict[str, int]]:
    """
    Reshape 1D `(T,)`, 2D `(N_cells, T)` / `(T, N_cells)`, or 3D `(N_cells, C, T)` /
    `(T, C, N_cells)` single-cell ROI traces into a pseudo-movie `(T, C, N_cells, 1)`
    float32 tensor so any pixel-oriented spectral, FIR filter, or Hilbert function can
    run directly on extracted cell traces.

    Returns
    -------
    tuple[torch.Tensor, dict[str, int]]
        `(traces_4d, trace_meta)` where `trace_meta` records the original layout for `traces_from_4d`.
    """
    t = torch.as_tensor(traces, dtype=torch.float32)
    orig_ndim = t.dim()
    if orig_ndim == 1:
        t4 = t.view(-1, 1, 1, 1)
        meta = {"orig_ndim": 1, "time_dim": 0, "n_cells": 1, "n_channels": 1}
        return t4, meta

    td = time_dim if time_dim >= 0 else orig_ndim + time_dim
    if orig_ndim == 2:
        if td == 0:
            T, N = t.shape
            t4 = t.view(T, 1, N, 1)
        elif td == 1:
            N, T = t.shape
            t4 = t.permute(1, 0).contiguous().view(T, 1, N, 1)
        else:
            raise ValueError(f"Invalid time_dim={time_dim} for 2D traces.")
        meta = {"orig_ndim": 2, "time_dim": time_dim, "n_cells": N, "n_channels": 1}
        return t4, meta

    if orig_ndim == 3:
        if td == 0:
            T, C, N = t.shape
            t4 = t.view(T, C, N, 1)
        elif td == 2:
            N, C, T = t.shape
            t4 = t.permute(2, 1, 0).contiguous().view(T, C, N, 1)
        elif td == 1:
            N, T, C = t.shape
            t4 = t.permute(1, 2, 0).contiguous().view(T, C, N, 1)
        else:
            raise ValueError(f"Invalid time_dim={time_dim} for 3D traces.")
        meta = {"orig_ndim": 3, "time_dim": time_dim, "n_cells": N, "n_channels": C}
        return t4, meta

    raise ValueError(f"traces_to_4d expects 1D, 2D, or 3D traces, got {orig_ndim}D.")


def traces_from_4d(output: Any, trace_meta: Mapping[str, int]) -> Any:
    """
    Invert `traces_to_4d` across a tensor or nested feature dictionary produced by
    `generate_fft_features`, `query_fft_features`, `generate_cwt_image_cellstreams`,
    `hilbert_transform`, or `apply_fir_filter`, restoring the caller's original trace axes.
    """
    orig_ndim = trace_meta["orig_ndim"]
    time_dim = trace_meta["time_dim"]
    n_cells = trace_meta["n_cells"]
    n_channels = trace_meta["n_channels"]

    def _unpack_tensor(val: torch.Tensor) -> torch.Tensor:
        """Squeeze the dummy width axis and permute cell/channel/time axes back to original layout."""
        if not isinstance(val, torch.Tensor):
            return val
        if val.dim() >= 2 and val.shape[-1] == 1 and val.shape[-2] == n_cells:
            v = val.squeeze(-1)  # (..., N_cells)
        else:
            return val

        if orig_ndim == 1:
            # Remove N=1 dim and singleton channel dim if present
            v = v.squeeze(-1)
            if v.dim() >= 2 and v.shape[1] == 1:
                v = v.squeeze(1)
            elif v.dim() == 1 and n_channels == 1:
                pass
            return v

        if orig_ndim == 2:
            # Remove singleton channel dim when it matches (F, 1, N) or (1, N)
            if v.dim() == 3 and v.shape[1] == 1:
                v = v.squeeze(1)  # (F_or_T, N)
            elif v.dim() == 2 and v.shape[0] == 1 and n_cells > 1:
                v = v.squeeze(0)  # (N,)
            if time_dim != 0 and v.dim() == 2:
                v = v.permute(1, 0).contiguous()  # (N, F_or_T)
            elif time_dim != 0 and v.dim() == 3:
                v = v.permute(2, 1, 0).contiguous()  # (N, B, T)
            return v

        # orig_ndim == 3
        if time_dim != 0:
            if v.dim() == 3:
                v = v.permute(2, 1, 0).contiguous()  # (N, C_or_B, F_or_T)
            elif v.dim() == 2:
                v = v.permute(1, 0).contiguous()  # (N, C)
        return v

    def _walk(obj: Any) -> Any:
        """Recursively unpack tensors inside nested feature dictionaries or tuples."""
        if isinstance(obj, torch.Tensor):
            return _unpack_tensor(obj)
        if isinstance(obj, dict):
            return {k: (v if k == "_attrs" else _walk(v)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_walk(x) for x in obj)
        return obj

    return _walk(output)


def downsample(tensor: Any, scale: float, is_mask: bool = False) -> torch.Tensor:
    """
    Spatially resize a 2D `(Y, X)`, 3D `(T, Y, X)`, or 4D `(T, C, Y, X)` image or
    segmentation mask by factor `scale` (e.g. `0.5` halves `Y` and `X`), using area
    averaging for intensity images (to boost pixel SNR without aliasing) and
    nearest-neighbor sampling for integer label masks (`is_mask=True`). Automatically
    rescales `voxel_um` (`µm`) when `AcquisitionMetadata` is attached.
    """
    from .tensor import attach_metadata, extract_metadata

    src_meta = None if is_mask else extract_metadata(tensor, copy_obj=False)
    tensor = _coerce_tensor(tensor, float_for_dsp=not is_mask)
    original_dim = tensor.dim()
    dtype = tensor.dtype

    # Standardize shape to 4D (B, C, H, W) for PyTorch 2D spatial pooling/interpolation
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)

    _, _, H, W = tensor.shape
    new_H = max(1, int(round(H * scale)))
    new_W = max(1, int(round(W * scale)))
    target_size = (new_H, new_W)

    if is_mask:
        # Preserve exact integer cell IDs without blending adjacent cell labels at boundaries
        tensor = tensor.float()
        out = F.interpolate(tensor, size=target_size, mode="nearest")
        out = out.to(dtype)
    else:
        # Bin neighboring camera pixels by local mean to suppress photon shot noise
        out = F.adaptive_avg_pool2d(tensor, output_size=target_size)

    # Restore original dimensionality
    if original_dim == 2:
        out = out.squeeze(0).squeeze(0)
    elif original_dim == 3:
        out = out.squeeze(0)

    if src_meta is not None and out.dim() >= 3:
        m_out = src_meta.transformed(downsample_by=float(scale), z_reduced=(out.dim() < 5))
        m_out.sizes["Y"] = int(new_H)
        m_out.sizes["X"] = int(new_W)
        return attach_metadata(out, m_out, copy_metadata=False)
    return out


def filter_masks_by_area(
    masks: torch.Tensor | np.ndarray,
    min_area: int | float | None,
) -> torch.Tensor | np.ndarray:
    """
    Remove small debris regions (setting their label to `0`) from a 2D `(Y, X)` or
    3D `(T, Y, X)` integer segmentation mask whose pixel count is `< min_area`,
    returning the same container type and dtype as the input.
    """
    if min_area is None or min_area <= 0:
        return masks

    is_numpy = not isinstance(masks, torch.Tensor)
    orig_dtype = np.asarray(masks).dtype if is_numpy else masks.dtype
    masks_t = _coerce_tensor(masks, float_for_dsp=False)

    unique, counts = torch.unique(masks_t, return_counts=True)
    # Exclude background label 0 from area filtering
    valid = unique != 0
    unique = unique[valid]
    counts = counts[valid]

    to_remove = unique[counts < min_area]
    if len(to_remove) > 0:
        logger.info(f"Removing {len(to_remove)} cells with area < {min_area}")
        masks_t = masks_t.clone()
        mask_to_zero = torch.isin(masks_t, to_remove)
        masks_t[mask_to_zero] = 0
    elif not is_numpy:
        masks_t = masks_t.clone()

    if is_numpy:
        return masks_t.cpu().numpy().astype(orig_dtype, copy=True)
    if masks_t.dtype != orig_dtype:
        return masks_t.to(dtype=orig_dtype)
    return masks_t


def _normalize_compact_4d(image: Any, channel_dim: int = 1) -> np.ndarray | torch.Tensor:
    """Return a 4D `(T, C, Y, X)` NumPy array or Tensor while keeping compact camera dtypes (e.g. `uint16`) intact."""
    from .tensor import CellStreamTensor

    if getattr(image, "is_lazy", False) and hasattr(image, "extract_roi"):
        image = image.extract_roi(keep_dtype=True)
    elif hasattr(image, "to_tensor") and hasattr(image, "metadata") and not isinstance(image, (torch.Tensor, np.ndarray)):
        image = image.to_tensor()
    if isinstance(image, CellStreamTensor):
        image = image.as_tensor()
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="))
        if arr.ndim == 4:
            return arr
        if arr.ndim == 3:
            return np.expand_dims(arr, axis=channel_dim)
        # 5D Z-stacks or non-standard layouts delegate to normalize_dims
        out = normalize_dims(arr, channel_dim)
        return out.as_tensor() if isinstance(out, CellStreamTensor) else out
    if not isinstance(image, torch.Tensor):
        return _normalize_compact_4d(np.asarray(image), channel_dim=channel_dim)
    out = normalize_dims(image, channel_dim)
    return out.as_tensor() if isinstance(out, CellStreamTensor) else out


def compute_frame_norm_stats(
    image: np.ndarray | torch.Tensor,
    chunk_t: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-frame, per-channel spatial `(means, stds)` of shape `(T, C, 1)` in streaming time chunks without allocating a full float32 movie copy."""
    T, C, X, Y = image.shape
    means = torch.empty((T, C, 1), dtype=torch.float32)
    stds = torch.empty((T, C, 1), dtype=torch.float32)
    step = max(1, int(chunk_t))
    is_t = isinstance(image, torch.Tensor)
    dev = image.device if is_t else torch.device("cpu")
    for s in range(0, T, step):
        e = min(s + step, T)
        if is_t:
            blk = _promote_unsupported_uint(image[s:e], float_for_dsp=True)
        else:
            blk = torch.from_numpy(np.ascontiguousarray(image[s:e], dtype=np.float32))
        flat = blk.reshape(e - s, C, X * Y)
        means[s:e] = flat.mean(dim=2, keepdim=True).cpu()
        stds[s:e] = flat.std(dim=2, keepdim=True).cpu()
    if is_t and dev.type != "cpu":
        means = means.to(dev)
        stds = stds.to(dev)
    return means, stds


def normalize_histogram(image: Any) -> torch.Tensor:
    """
    Standardize fluorescence intensity per frame and per channel `(frame - mean) / std`
    across a `(T, C, Y, X)` movie to compensate for global photobleaching or lamp
    flicker, preserving attached `AcquisitionMetadata`.
    """
    from .tensor import attach_metadata, extract_metadata

    src_meta = extract_metadata(image, copy_obj=False)
    src = _normalize_compact_4d(image, 1)
    T, C, X, Y = src.shape
    total = int(T * C * X * Y)
    # Fast single-pass standardization for compact stacks
    if total <= 4_000_000 and isinstance(src, torch.Tensor):
        src_f = _promote_unsupported_uint(src, float_for_dsp=True)
        image_flat = src_f.reshape(T, C, X * Y)
        means = image_flat.mean(axis=2, keepdim=True)
        stds = image_flat.std(axis=2, keepdim=True)
        normed = (image_flat - means) / (stds + 1e-8)
        out_small = normed.reshape(T, C, X, Y)
        return attach_metadata(out_small, src_meta, copy_metadata=False) if src_meta is not None else out_small

    # Chunked frame standardization for large movies to avoid peak float32 duplication
    is_t = isinstance(src, torch.Tensor)
    dev = src.device if is_t else torch.device("cpu")
    out = torch.empty((T, C, X, Y), dtype=torch.float32, device=dev)
    step = max(1, min(32, T))
    for s in range(0, T, step):
        e = min(s + step, T)
        if is_t:
            blk = _promote_unsupported_uint(src[s:e], float_for_dsp=True)
        else:
            blk = torch.from_numpy(np.ascontiguousarray(src[s:e], dtype=np.float32))
        flat = blk.reshape(e - s, C, X * Y)
        means = flat.mean(dim=2, keepdim=True)
        stds = flat.std(dim=2, keepdim=True)
        out[s:e] = ((flat - means) / (stds + 1e-8)).reshape(e - s, C, X, Y)
    return attach_metadata(out, src_meta, copy_metadata=False) if src_meta is not None else out


def convolve_along_timeseries(
    video_tensor: Any,
    kernel_weights: Sequence[float] | torch.Tensor | np.ndarray,
    batch_size: int = 512,
) -> torch.Tensor:
    """
    Convolve a 1D temporal kernel `kernel_weights` along the frame axis (`dim=0`)
    of a `(T, C, Y, X)` movie in pixel batches, preserving `AcquisitionMetadata`.
    """
    from .tensor import attach_metadata, extract_metadata

    src_meta = extract_metadata(video_tensor, copy_obj=False)
    video_tensor = _coerce_tensor(video_tensor, float_for_dsp=True)
    video_tensor = normalize_dims(video_tensor, 1)
    T, C, H, W = video_tensor.shape
    # Flatten spatial and channel axes to (N_traces, 1, T) for batched 1D convolution
    input_reshaped = video_tensor.permute(1, 2, 3, 0).reshape(-1, 1, T)

    kernel_size = len(kernel_weights)
    padding = (kernel_size - 1) // 2

    conv = torch.nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
    conv.weight.data = torch.as_tensor(kernel_weights, dtype=video_tensor.dtype, device=video_tensor.device).view(1, 1, -1)
    conv.weight.requires_grad_(False)

    output_chunks = []
    for batch in tqdm(torch.split(input_reshaped, batch_size, dim=0)):
        with torch.no_grad():
            output_chunk = conv(batch)
        output_chunks.append(output_chunk)

    output = torch.cat(output_chunks, dim=0)
    # Restore convolved traces back to (T_out, C, Y, X)
    T_out = output.shape[-1]
    out_4d = output.reshape(C, H, W, T_out).permute(3, 0, 1, 2)
    return attach_metadata(out_4d, src_meta, copy_metadata=False) if src_meta is not None else out_4d


def corr_along_axis(
    series_a: Any,
    series_b: Any,
    window: int = 10,
    step: int = 1,
    norm_histogram: bool = True,
) -> torch.Tensor:
    """
    Compute pixelwise sliding-window temporal Pearson correlation `r` in `[-1, 1]`
    between two `(T, 1, Y, X)` (or `(T, C, Y, X)`) fluorescence movies over windows
    of `window` frames advancing by `step` frames.

    Returns
    -------
    torch.Tensor
        Correlation tensor of shape `(num_windows, C, Y, X)`.
    """
    if norm_histogram:
        series_a = normalize_histogram(series_a)
        series_b = normalize_histogram(series_b)
    else:
        series_a = _coerce_tensor(series_a, float_for_dsp=True)
        series_b = _coerce_tensor(series_b, float_for_dsp=True)

    # Extract overlapping temporal windows along axis 0: (num_windows, C, Y, X, window)
    a_unfold = series_a.unfold(0, window, step)
    b_unfold = series_b.unfold(0, window, step)

    # Mean-center each local window before evaluating Pearson covariance / std product
    a_centered = a_unfold - a_unfold.mean(dim=-1, keepdim=True)
    b_centered = b_unfold - b_unfold.mean(dim=-1, keepdim=True)

    pearson_num = (a_centered * b_centered).sum(dim=-1)

    a_var = torch.sum(a_centered ** 2, dim=-1)
    b_var = torch.sum(b_centered ** 2, dim=-1)
    pearson_denom = torch.sqrt(a_var * b_var)

    corr = pearson_num / (pearson_denom + 1e-8)
    return corr


def hann_image_series(img: Any, norm_histogram: bool = False) -> torch.Tensor:
    """
    Taper a `(T, C, Y, X)` movie along time (`T`) with a smooth Hann bell window
    to suppress spectral leakage from abrupt start/end frame discontinuities,
    preserving `AcquisitionMetadata`.
    """
    from .tensor import attach_metadata, extract_metadata

    src_meta = extract_metadata(img, copy_obj=False)
    if norm_histogram:
        img = normalize_histogram(img)
    else:
        img = normalize_dims(_coerce_tensor(img, float_for_dsp=True), 1)

    T = img.shape[0]
    hann = torch.hann_window(T, device=img.device, dtype=img.dtype)
    out = img * hann.view(T, 1, 1, 1)
    return attach_metadata(out, src_meta, copy_metadata=False) if src_meta is not None else out


def is_mps_available() -> bool:
    """Return True when Apple Silicon Metal Performance Shaders (`mps`) is available."""
    try:
        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def get_compute_device(
    use_gpu: bool = True,
    preferred: str | torch.device | None = None,
) -> torch.device:
    """
    Resolve the active PyTorch compute device (`cuda` -> `mps` -> `cpu`).

    If `preferred` is an explicit device string or `torch.device` (other than `'auto'`),
    checks hardware availability and falls back cleanly rather than raising on systems
    without CUDA or Apple MPS.
    """
    if preferred is not None and str(preferred).strip().lower() not in ("", "auto"):
        req = torch.device(preferred)
        if req.type == "cuda":
            if torch.cuda.is_available():
                return req
            return torch.device("mps") if (use_gpu and is_mps_available()) else torch.device("cpu")
        if req.type == "mps":
            return req if is_mps_available() else torch.device("cpu")
        return req

    if not use_gpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_device_cache(device: str | torch.device | None = None) -> None:
    """Release cached GPU memory blocks on CUDA and/or Apple MPS safely."""
    dev_type = None if device is None else torch.device(device).type
    if dev_type in (None, "cuda") and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if dev_type in (None, "mps") and is_mps_available():
        try:
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass


def query_hardware_telemetry(use_gpu: bool = True) -> dict[str, Any]:
    """
    Query accelerator availability (`CUDA` / `MPS` / `CPU`) and live memory usage
    in bytes (`VRAM`, `MPS` unified allocation, and host `RAM`).
    """
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = is_mps_available()
    has_gpu = bool(cuda_ok or mps_ok)

    if use_gpu and cuda_ok:
        active_backend = "cuda"
    elif use_gpu and mps_ok:
        active_backend = "mps"
    else:
        active_backend = "cpu"

    cuda_name = None
    vram_used = None
    vram_total = None
    if cuda_ok:
        try:
            cuda_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_name = "CUDA GPU"
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total = int(total_b)
            vram_used = max(0, int(total_b) - int(free_b))
        except Exception:
            try:
                props = torch.cuda.get_device_properties(0)
                vram_total = int(props.total_memory)
                vram_used = int(torch.cuda.memory_reserved(0))
            except Exception:
                pass

    mps_name = None
    mps_alloc = None
    if mps_ok:
        mps_name = "Apple Silicon GPU"
        try:
            if hasattr(torch, "mps"):
                if hasattr(torch.mps, "driver_allocated_memory"):
                    mps_alloc = int(torch.mps.driver_allocated_memory())
                elif hasattr(torch.mps, "current_allocated_memory"):
                    mps_alloc = int(torch.mps.current_allocated_memory())
        except Exception:
            mps_alloc = None

    ram_used = 0
    ram_total = 0
    ram_avail = 0
    ram_pct = 0.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total = int(vm.total)
        ram_avail = int(vm.available)
        ram_used = max(0, ram_total - ram_avail)
        ram_pct = float(vm.percent)
    except Exception:
        pass

    return {
        "cuda_available": cuda_ok,
        "cuda_device_name": cuda_name,
        "mps_available": mps_ok,
        "mps_device_name": mps_name,
        "has_gpu": has_gpu,
        "active_backend": active_backend,
        "vram_used_bytes": vram_used,
        "vram_total_bytes": vram_total,
        "mps_allocated_bytes": mps_alloc,
        "ram_used_bytes": ram_used,
        "ram_total_bytes": ram_total,
        "ram_avail_bytes": ram_avail,
        "ram_percent": ram_pct,
        "torch_version": str(torch.__version__),
    }


def get_auto_batch_size(
    tensor_shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    buffer_fraction: float = 0.5,
    bytes_per_element_multiplier: int = 10,
) -> int:
    """
    Estimate a safe flattened-pixel batch size for temporal transforms (FIR filtering,
    Hilbert transform) so intermediate buffers stay within `buffer_fraction` of free
    GPU VRAM or host RAM.
    """
    T = tensor_shape[0] if len(tensor_shape) > 0 else 1
    element_size = 4 if dtype == torch.float32 else 8
    if dtype in (torch.complex64,):
        element_size = 8

    bytes_per_pixel = max(1, T * element_size * bytes_per_element_multiplier)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        dev_idx = 0
        if isinstance(device, torch.device) and device.index is not None:
            dev_idx = device.index
        if hasattr(torch.cuda, "mem_get_info"):
            available_mem, _ = torch.cuda.mem_get_info(dev_idx)
        else:
            total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
            available_mem = total_mem - torch.cuda.memory_allocated(dev_idx)
    else:
        empty_device_cache(device)
        try:
            import psutil

            available_mem = psutil.virtual_memory().available
        except ImportError:
            available_mem = 2 * (1024 ** 3)  # Conservative 2 GiB fallback when psutil is absent

    mem_to_use = available_mem * buffer_fraction
    return max(1, int(mem_to_use / bytes_per_pixel))
