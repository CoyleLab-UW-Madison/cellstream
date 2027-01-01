"""
cellstream.fft.utils

Fast Fourier Transform (FFT) feature extraction and dominant-carrier peak
querying for time-resolved fluorescence microscopy.

Main Components
---------------
1. `generate_fft_features`:
    Computes per-pixel temporal rFFT spectra from 4D `(T, C, Y, X)` movies,
    returning raw amplitude, fraction-of-total-spectrum `normalized_amplitude`,
    per-pixel spectral SNR `z_score` (how many standard deviations a frequency
    bin rises above that pixel's spectral background), and Fourier `phase`.

2. `query_fft_features`:
    Finds the dominant oscillatory frequency bin (`>= cutoff_frequency_bin`) in
    `carrier_index` at every pixel and evaluates amplitude, normalized amplitude,
    z-score, and cross-channel phase difference (`[0, 2*pi)` radians) across all
    channels at that carrier frequency, while also recording each channel's own
    peak bin in `argmaxes` (and physical `Hz` / `mHz` in `frequencies` /
    `frequencies_mhz` when `sampling` or `dt_s` is provided).
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from ..analysis import extract_single_cell_data
from ..utils import downsample, normalize_dims, normalize_histogram as norm_hist

logger = logging.getLogger(__name__)

_FFT_LOCK_IN_TOKENS = ("lock_in", "lock_in_x", "lock_in_y", "lock_in_phase", "lock_in_z", "carrier_weighted_amp")
_RAW_FFT_FEATURE_KEYS = ("full_amplitude", "normalized_amplitude", "z_score", "phase")


def _want_fft_lock_in(
    fft_features_to_process: Sequence[str] | None,
    lock_in: bool = False,
    phase_mode: str = "dual_phase",
) -> bool:
    """Return True when carrier-locked Cartesian spatial lock-in maps should be computed."""
    if bool(lock_in):
        return True
    if str(phase_mode).strip().lower() != "dual_phase":
        return True
    if fft_features_to_process is not None:
        return any(str(k).strip().lower().startswith("lock_in") for k in fft_features_to_process)
    return False


def compute_fft_lock_in_null_sigma_cell(
    full_amplitude: torch.Tensor,
    phase: torch.Tensor,
    argmaxes: torch.Tensor,
    carrier_index: int,
    mask_flat: torch.Tensor,
    weights_flat: torch.Tensor | None,
    num_labels: int,
    *,
    cutoff_bin: int = 2,
    main_lobe_exclusion_bins: int = 2,
    phys_scale: float = 1.0,
) -> torch.Tensor | None:
    """
    Compute exact per-cell, PSF-aware matched-filter off-carrier 1D lock-in noise std
    `sigma_1d_cell` of shape `(C, num_labels)` directly from `(F, C, Y, X)` FFT spectra.

    For each off-carrier bin `k` (excluding DC, main lobe `|k - k_car| <= main_lobe_exclusion_bins`,
    and 2nd harmonic `|k - 2*k_car| <= 1`), demodulates channel `c`'s spectrum against the cell's
    spatial carrier phase map `phi_car(p)` using the exact same spatial carrier weights `w_p`,
    then returns `sqrt(0.5 * mean_k(X_k^2 + Y_k^2))`.
    """
    from ..utils import scatter_weighted_mean_std

    if full_amplitude.dim() != 4 or phase.dim() != 4:
        return None
    F_bins, C, H, W = full_amplitude.shape
    N_pix = H * W
    if F_bins <= 3 or N_pix == 0 or num_labels <= 0:
        return None

    dev = full_amplitude.device
    idx_flat = mask_flat.to(device=dev, dtype=torch.long).reshape(-1)
    w_flat = weights_flat.to(device=dev, dtype=torch.float32) if weights_flat is not None else None
    amp_flat = full_amplitude.float().reshape(F_bins, C, N_pix)
    ph_flat = phase.float().reshape(F_bins, C, N_pix)

    car_idx = min(max(0, int(carrier_index)), C - 1)
    car_k_px = argmaxes[car_idx].to(device=dev).reshape(-1).long().clamp(0, F_bins - 1)

    # Estimate each cell's representative carrier frequency bin (carrier-weighted mean rounded to nearest integer bin)
    k_car_mean, _ = scatter_weighted_mean_std(
        car_k_px.float().unsqueeze(0),
        w_flat,
        idx_flat,
        dim=-1,
        dim_size=num_labels,
    )
    k_car_cell = torch.round(k_car_mean.squeeze(0)).long().clamp(0, F_bins - 1)  # (num_labels,)

    # Gather each pixel's spatial carrier phase at its dominant carrier bin to preserve wave geometry under PSF blur
    pix_arange = torch.arange(N_pix, device=dev)
    phi_car = ph_flat[car_k_px, car_idx, pix_arange].unsqueeze(0)  # (1, N_pix)

    k_start = max(2, min(int(cutoff_bin), F_bins - 1))
    k_list = list(range(k_start, F_bins))
    if not k_list:
        return None

    # Demodulate every candidate frequency bin against the spatial carrier template and accumulate cell-level power
    r2_bins = torch.zeros((len(k_list), C, num_labels), dtype=torch.float32, device=dev)
    ps = float(phys_scale)
    for bi, k in enumerate(k_list):
        ak = amp_flat[k] * ps  # (C, N_pix)
        dpk = ph_flat[k] - phi_car  # (C, N_pix)
        xk_c, _ = scatter_weighted_mean_std(ak * torch.cos(dpk), w_flat, idx_flat, dim=-1, dim_size=num_labels)
        yk_c, _ = scatter_weighted_mean_std(ak * torch.sin(dpk), w_flat, idx_flat, dim=-1, dim_size=num_labels)
        r2_bins[bi] = xk_c.square() + yk_c.square()

    # Exclude the carrier main lobe and second harmonic so genuine signal energy does not inflate the background floor
    ks = torch.tensor(k_list, device=dev, dtype=torch.long).view(-1, 1)  # (K, 1)
    kc = k_car_cell.view(1, -1)  # (1, num_labels)
    ml = int(main_lobe_exclusion_bins)
    valid_strict = ((ks - kc).abs() > ml) & ((ks - 2 * kc).abs() > 1)
    valid_fb = (ks - kc).abs() > ml
    valid_fb2 = ks != kc

    cnt_strict = valid_strict.sum(dim=0)
    valid = torch.where(cnt_strict.unsqueeze(0) >= 3, valid_strict, valid_fb)
    cnt_fb = valid.sum(dim=0)
    valid = torch.where(cnt_fb.unsqueeze(0) >= 1, valid, valid_fb2)
    denom = valid.float().sum(dim=0).clamp(min=1.0).unsqueeze(0)  # (1, num_labels)

    r2_mean = (r2_bins * valid.unsqueeze(1).float()).sum(dim=0) / denom  # (C, num_labels)
    return torch.sqrt((0.5 * r2_mean).clamp(min=1e-12))


def _infer_batch_size(
    img_shape: Sequence[int],
    device: str | torch.device | None,
    fft_features_to_process: Sequence[str],
    max_bin: int | None,
    buffer_fraction: float = 0.5,
) -> int | None:
    """Estimate the maximum number of flattened pixels to process per rFFT batch within free GPU/CPU memory."""
    T, C, Y, X = img_shape
    mem_to_use = 0.0

    is_cuda = str(device).startswith("cuda")
    if is_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        dev_idx = 0
        if isinstance(device, torch.device) and device.index is not None:
            dev_idx = device.index
        if hasattr(torch.cuda, "mem_get_info"):
            available_mem, _ = torch.cuda.mem_get_info(dev_idx)
        else:
            total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
            available_mem = total_mem - torch.cuda.memory_allocated(dev_idx)
        mem_to_use = available_mem * buffer_fraction
    else:
        if is_cuda and not torch.cuda.is_available():
            warnings.warn("GPU not available, falling back to CPU-based batch size inference.")

        try:
            import psutil

            available_mem = psutil.virtual_memory().available
            mem_to_use = available_mem * buffer_fraction
        except ImportError:
            warnings.warn(
                "psutil not found. Cannot infer batch size for CPU. "
                "Please install psutil (`pip install psutil`) for this feature, "
                "or specify `batch_size` manually. Falling back to no batching."
            )
            return None

    F = T // 2 + 1
    if max_bin is None:
        max_bin = F

    # Per-pixel working bytes inside the rFFT loop: float32 trace + complex64 rFFT + float32 magnitude
    mem_per_pixel = (T * C * 4) + (F * C * 8) + (F * C * 4)

    if "normalized_amplitude" in fft_features_to_process:
        mem_per_pixel += F * C * 4
    if "z_score" in fft_features_to_process:
        mem_per_pixel += F * C * 4

    if mem_per_pixel == 0:
        mem_per_pixel = 1

    max_pixels_in_batch = max(1, int(mem_to_use / mem_per_pixel))
    return max_pixels_in_batch


def generate_fft_features(
    image: Any,
    normalize_histogram: bool = True,
    max_bin: int | None = None,
    batch_size: int | str | None = None,
    device: str | torch.device | None = None,
    fft_features_to_process: Sequence[str] | None = None,
    downsample_by: float | None = None,
    return_timeseries: bool = False,
    detrend_degree: int | None = None,
    window: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Compute per-pixel temporal rFFT feature cubes `(F, C, Y, X)` from a 4D `(T, C, Y, X)`
    microscopy time-series (or 5D Z-stack projected via `z_policy`).

    Parameters
    ----------
    image : torch.Tensor or array-like
        Time-series stack normalized to `(T, C, Y, X)`.
    normalize_histogram : bool, default True
        If True, standardizes each frame and channel `(frame - mean) / std` prior
        to FFT to compensate for global photobleaching or illumination drift.
    max_bin : int or None, default None
        Number of positive frequency bins `[:max_bin]` to retain (`None` keeps all `T // 2 + 1`).
    batch_size : int, `'auto'`, or None, default None
        Flattened pixel batch size used to bound GPU/CPU memory.
    device : str, torch.device, or None, default None
        Compute device (`'cuda'`, `'mps'`, `'cpu'`); unavailable accelerators fall back automatically.
    fft_features_to_process : Sequence[str] or None, default None
        Subset of `['full_amplitude', 'normalized_amplitude', 'z_score', 'phase']`.
    downsample_by : float or None, default None
        Optional spatial downsampling factor applied before FFT.
    return_timeseries : bool, default False
        If True, includes the preprocessed `(T, C, Y, X)` movie under `'timeseries'`.
    detrend_degree : int or None, default None
        If provided (e.g. `1` for linear detrend), removes an orthonormal polynomial trend
        along `T` per pixel prior to FFT instead of simple mean subtraction.
    window : str or None, default None
        Optional temporal taper (`None`, `'hann'`, or `'hann2'`) applied along `T` before rFFT
        to reduce spectral leakage from finite recording boundaries.

    Returns
    -------
    dict[str, Any]
        Dictionary of `(F, C, Y, X)` float32 tensors (`phase` in radians `[-pi, pi]`)
        plus `'_attrs'` acquisition/timing metadata (`dt_s` in `s`, `fs_hz` in `Hz`, `df_mhz` in `mHz`).
    """
    if fft_features_to_process is None:
        fft_features_list = ["full_amplitude", "normalized_amplitude", "z_score", "phase"]
    else:
        fft_features_list = list(fft_features_to_process)

    req_lock_in = _want_fft_lock_in(
        fft_features_list,
        lock_in=bool(kwargs.get("lock_in", False)),
        phase_mode=str(kwargs.get("phase_mode", "dual_phase")),
    )
    raw_fft_features = [f for f in fft_features_list if f in _RAW_FFT_FEATURE_KEYS]
    if req_lock_in:
        for req_k in ("full_amplitude", "phase"):
            if req_k not in raw_fft_features:
                raw_fft_features.append(req_k)
    if not raw_fft_features:
        raw_fft_features = list(_RAW_FFT_FEATURE_KEYS)
    fft_features_list = raw_fft_features

    # Validate requested accelerator device and fall back gracefully if unavailable
    if device is not None:
        from ..utils import get_compute_device, is_mps_available

        dev_str = str(device).strip().lower()
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            fallback_dev = get_compute_device(use_gpu=True)
            warnings.warn(
                f"Requested device '{device}' is not available; falling back to '{fallback_dev}'."
            )
            device = str(fallback_dev)
        elif dev_str.startswith("mps") and not is_mps_available():
            warnings.warn(
                f"Requested device '{device}' is not available; falling back to 'cpu'."
            )
            device = "cpu"

    if downsample_by is not None and 0.999 <= float(downsample_by) <= 1.001:
        downsample_by = None

    metadata_arg = kwargs.pop("metadata", None)
    acq_meta_arg = kwargs.pop("acquisition_metadata", None)
    dt_s_arg = kwargs.pop("dt_s", None)
    sampling_arg = kwargs.pop("sampling", None)
    min_freq_mhz = kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = kwargs.pop("max_freq_mhz", None)
    z_policy = kwargs.pop("z_policy", "max")

    from ..tensor import attach_metadata, resolve_image_and_metadata, sampling_from_metadata

    raw_img, resolved_meta, already_ds = resolve_image_and_metadata(
        image,
        metadata=metadata_arg,
        acquisition_metadata=acq_meta_arg,
        downsample_by=downsample_by,
        z_policy=z_policy,
        keep_dtype=(downsample_by is None and not return_timeseries),
    )
    eff_ds = None if already_ds else downsample_by

    # Keep camera uint16 arrays unexpanded in RAM when streaming batches directly to the FFT device
    use_compact_batch = (eff_ds is None) and (not return_timeseries)
    if use_compact_batch:
        from ..utils import _normalize_compact_4d, compute_frame_norm_stats

        src = _normalize_compact_4d(raw_img, 1)
    else:
        src = normalize_dims(raw_img, 1, z_policy=z_policy)
        if not src.is_complex() and src.dtype not in (torch.float32, torch.float64):
            src = src.float()
        if eff_ds is not None:
            logger.info(f"Downsampling image by {eff_ds} ...")
            src = downsample(src, eff_ds)
            if resolved_meta is not None:
                resolved_meta = resolved_meta.transformed(downsample_by=eff_ds, z_reduced=True)

    T, C, X, Y = src.shape
    F = T // 2 + 1
    if resolved_meta is not None:
        resolved_meta.sizes["T"] = int(T)
        resolved_meta.sizes["C"] = int(C)
        resolved_meta.sizes["Y"] = int(X)
        resolved_meta.sizes["X"] = int(Y)

    # Convert physical frequency bounds (mHz) into discrete rFFT bin cutoffs using frame interval dt_s
    eff_sampling = sampling_from_metadata(resolved_meta, T, dt_s=dt_s_arg, sampling=sampling_arg)
    default_cutoff_bin = None
    if min_freq_mhz is not None or max_freq_mhz is not None:
        if eff_sampling is None:
            raise ValueError(
                "`min_freq_mhz` / `max_freq_mhz` requires timing metadata (from `load_image` / `open_stream`), "
                "`dt_s`, or `sampling={'fs': ..., 'N': ...}`."
            )
        from ..metadata import freq_mhz_to_fft_bins

        lo_b, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=eff_sampling["fs"],
            n_frames=eff_sampling.get("N", T),
        )
        if min_freq_mhz is not None:
            default_cutoff_bin = int(lo_b)
        if max_freq_mhz is not None and max_bin is None and hi_b is not None:
            max_bin = min(F, int(hi_b))

    if batch_size == "auto":
        batch_size = _infer_batch_size(
            src.shape,
            device,
            fft_features_list,
            max_bin,
        )
        logger.info(f"Automatically determined batch size: {batch_size}")

    if max_bin is None:
        max_bin = F

    feature_map: dict[str, Any] = {}

    rich_progress = kwargs.pop("rich_progress", None)
    rich_sub_task = kwargs.pop("rich_sub_task", None)
    rich_cell_name = kwargs.pop("rich_cell_name", "cell")
    disable_tqdm = rich_progress is not None

    # Prebuild optional Hann / squared-Hann temporal taper to suppress boundary spectral leakage
    win_tensor = None
    if window is not None and str(window).strip().lower() not in ("", "none", "rect", "boxcar"):
        w_mode = str(window).strip().lower()
        w_base = torch.hann_window(T, periodic=False, dtype=torch.float32)
        if w_mode == "hann":
            win_tensor = w_base
        elif w_mode in ("hann2", "hann_sq"):
            win_tensor = w_base * w_base
        else:
            raise ValueError(f"Unsupported FFT window '{window}'. Expected None, 'hann', or 'hann2'.")

    def _detrend_and_window(arr_dev: torch.Tensor) -> torch.Tensor:
        """Remove slow per-pixel baseline drift (polynomial or DC mean) and apply temporal windowing."""
        if detrend_degree is not None:
            from ..spectral import orthonormal_poly_detrend

            out = orthonormal_poly_detrend(arr_dev, degree=int(detrend_degree))
        else:
            out = arr_dev - arr_dev.mean(dim=0, keepdim=True)
        if win_tensor is not None:
            w_view = win_tensor.to(device=out.device, dtype=out.dtype).view(T, *([1] * (out.dim() - 1)))
            out = out * w_view
        return out

    if batch_size is not None:
        b_sz = int(batch_size)
        means_dev = None
        stds_dev = None
        if normalize_histogram:
            if not use_compact_batch:
                src = norm_hist(src)
                preprocessed_timeseries: Any = src
                src_flat = src.reshape(T, C, X * Y)
            else:
                frame_means, frame_stds = compute_frame_norm_stats(src)
                means_dev = frame_means.to(device)
                stds_dev = frame_stds.to(device)
                src_flat = src.reshape(T, C, X * Y)
                preprocessed_timeseries = None
        else:
            src_flat = src.reshape(T, C, X * Y)
            preprocessed_timeseries = src if isinstance(src, torch.Tensor) else None

        if rich_progress:
            if rich_sub_task is not None:
                task = rich_sub_task
                rich_progress.update(task, description=f"[cyan]Computing FFT for {rich_cell_name}...", total=X * Y, completed=0)
            else:
                task = rich_progress.add_task(f"[cyan]Computing FFT for {rich_cell_name}...", total=X * Y)

        bar = tqdm(total=X * Y, desc="FFT Blocks", leave=False, dynamic_ncols=True, disable=disable_tqdm)

        logger.info("Pre-allocating output arrays...")
        buffers: dict[str, torch.Tensor] = {}
        for f in fft_features_list:
            buffers[f] = torch.empty((max_bin, C, X * Y))

        # Stream flattened pixel slices through rFFT and copy truncated spectra back to host RAM
        is_src_tensor = isinstance(src_flat, torch.Tensor)
        for start in range(0, X * Y, b_sz):
            end = min(start + b_sz, X * Y)
            if is_src_tensor:
                batch = src_flat[:, :, start:end].to(device=device, dtype=torch.float32)
            else:
                batch = torch.from_numpy(np.ascontiguousarray(src_flat[:, :, start:end], dtype=np.float32)).to(device)
            if means_dev is not None and stds_dev is not None:
                batch = (batch - means_dev) / (stds_dev + 1e-8)
            batch = _detrend_and_window(batch)
            fft_chunk = torch.fft.rfft(batch, axis=0)
            amp = fft_chunk.abs()

            if "full_amplitude" in fft_features_list:
                buffers["full_amplitude"][:, :, start:end] = amp[:max_bin].cpu()

            if "normalized_amplitude" in fft_features_list:
                norm_amp = amp / amp.sum(axis=0)
                buffers["normalized_amplitude"][:, :, start:end] = norm_amp[:max_bin].cpu()

            if "z_score" in fft_features_list:
                z = (amp - amp.mean(dim=0, keepdims=True)) / amp.std(dim=0, keepdims=True)
                buffers["z_score"][:, :, start:end] = z[:max_bin].cpu()

            if "phase" in fft_features_list:
                phase = fft_chunk.angle()
                buffers["phase"][:, :, start:end] = phase[:max_bin].cpu()

            bar.update(end - start)
            if rich_progress:
                rich_progress.advance(task, advance=end - start)

        for key in buffers:
            feature_map[key] = buffers[key].reshape(max_bin, C, X, Y)

        bar.close()
        if rich_progress:
            if rich_sub_task is None:
                rich_progress.remove_task(task)

    else:
        # Unbatched full-field rFFT when the entire movie fits comfortably in device memory
        image_f = src if isinstance(src, torch.Tensor) and src.is_floating_point() else normalize_dims(src, 1).float()
        if normalize_histogram:
            image_f = norm_hist(image_f)
        preprocessed_timeseries = image_f
        centered_image = _detrend_and_window(image_f.to(device))
        if rich_progress:
            if rich_sub_task is not None:
                task = rich_sub_task
                rich_progress.update(task, description=f"[cyan]Computing FFT for {rich_cell_name}...", total=None, completed=0)
            else:
                task = rich_progress.add_task(f"[cyan]Computing FFT for {rich_cell_name}...", total=None)

        fft = torch.fft.rfft(centered_image, axis=0)
        amp = fft.abs()

        if "full_amplitude" in fft_features_list:
            feature_map["full_amplitude"] = amp[:max_bin].cpu()

        if "normalized_amplitude" in fft_features_list:
            norm_amp = amp / amp.sum(axis=0)
            feature_map["normalized_amplitude"] = norm_amp[:max_bin].cpu()

        if "z_score" in fft_features_list:
            z = (amp - amp.mean(dim=0, keepdims=True)) / amp.std(dim=0, keepdims=True)
            feature_map["z_score"] = z[:max_bin].cpu()

        if "phase" in fft_features_list:
            phase = fft.angle()
            feature_map["phase"] = phase[:max_bin].cpu()

        if rich_progress:
            if rich_sub_task is None:
                rich_progress.remove_task(task)

    if return_timeseries:
        feature_map["timeseries"] = (
            attach_metadata(preprocessed_timeseries, resolved_meta, copy_metadata=False)
            if (resolved_meta is not None and isinstance(preprocessed_timeseries, torch.Tensor))
            else preprocessed_timeseries
        )

    attrs: dict[str, Any] = {
        "normalize_histogram": normalize_histogram,
        "max_bin": max_bin,
        "n_frames": int(T),
        "batch_size": batch_size,
        "device": str(device) if device is not None else None,
        "fft_features_to_process": fft_features_list,
        "downsample_by": downsample_by,
        "return_timeseries": return_timeseries,
        "detrend_degree": detrend_degree,
        "window": window,
    }
    if eff_sampling is not None:
        attrs["sampling"] = dict(eff_sampling)
        attrs["fs_hz"] = float(eff_sampling["fs"])
        attrs["dt_s"] = 1.0 / float(eff_sampling["fs"])
        attrs["df_mhz"] = (1000.0 * float(eff_sampling["fs"])) / float(eff_sampling.get("N", T))
    if min_freq_mhz is not None:
        attrs["min_freq_mhz"] = float(min_freq_mhz)
    if max_freq_mhz is not None:
        attrs["max_freq_mhz"] = float(max_freq_mhz)
    if default_cutoff_bin is not None:
        attrs["default_cutoff_bin"] = int(default_cutoff_bin)
    if resolved_meta is not None:
        attrs["acquisition"] = resolved_meta.to_dict()
    for k, v in kwargs.items():
        attrs[k] = v

    feature_map["_attrs"] = attrs
    return feature_map


def _vocoder_to_queried_fft_features(
    voc: Mapping[str, Any],
    *,
    fft_features_to_process: Sequence[str],
    cutoff_frequency_bin: int,
    carrier_index: int,
    eff_sampling: Mapping[str, Any] | None = None,
    resolved_meta: Any = None,
    want_lock_in: bool = False,
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    spatial_weight: str = "carrier",
) -> dict[str, Any]:
    """Adapt `generate_vocoder_features(..., carrier_lock_outputs=True)` outputs into `query_fft_features` key layout."""
    queried: dict[str, Any] = {}
    if "full_amplitude" in fft_features_to_process or want_lock_in or "carrier_weighted_amp" in fft_features_to_process:
        queried["queried_amplitude"] = voc.get("amp_phys_locked", voc["amp_phys"])
    if "carrier_weighted_amp" in fft_features_to_process:
        queried["carrier_weighted_amp"] = voc.get("amp_phys_locked", voc["amp_phys"])
    if "normalized_amplitude" in fft_features_to_process and "norm_amp_locked" in voc:
        queried["queried_normalized_amplitude"] = voc["norm_amp_locked"]
    if "z_score" in fft_features_to_process:
        queried["queried_z_score"] = voc.get("z_score_locked", voc["z_score"])
    if "phase" in fft_features_to_process or want_lock_in:
        if "phase_diff_locked" in voc:
            queried["queried_phase_difference"] = voc["phase_diff_locked"]
        elif "dphi_deg" in voc:
            queried["queried_phase_difference"] = (voc["dphi_deg"] * (torch.pi / 180.0)) % (2.0 * torch.pi)

    if want_lock_in:
        for k in (
            "lock_in",
            "lock_in_x",
            "lock_in_y",
            "lock_in_x_smooth",
            "lock_in_y_smooth",
            "lock_in_phase",
            "lock_in_z",
            "lock_in_null_sigma",
        ):
            if k in voc:
                queried[k] = voc[k]

    queried["argmaxes"] = voc["peak_bin"]
    queried["frequencies_mhz"] = voc["freq_mhz"]
    queried["frequencies"] = voc["freq_mhz"] * 1e-3

    v_attrs = voc.get("_attrs") or {}
    out_attrs: dict[str, Any] = {
        "cutoff_frequency_bin": int(v_attrs.get("k_min", cutoff_frequency_bin)),
        "carrier_index": int(carrier_index),
        "peak_method": "vocoder",
        "vocoder": True,
        "vocoder_mode": "phase_vocoder_2subwin",
        "channel_delays_compensated": bool(v_attrs.get("channel_delays_compensated", False)),
        "lock_in": bool(want_lock_in),
        "return_lock_in": bool(want_lock_in),
        "phase_mode": str(v_attrs.get("phase_mode", phase_mode)),
        "spatial_weight": str(spatial_weight),
        "phase_offset_sec": float(v_attrs.get("phase_offset_sec", 0.0)),
        "phase_offset_rad": float(v_attrs.get("phase_offset_rad", 0.0)),
        "phase_offset_deg": float(v_attrs.get("phase_offset_deg", phase_offset_deg)),
        "lock_in_smooth_px": float(v_attrs.get("lock_in_smooth_px", 0.0)),
    }
    if eff_sampling is not None:
        out_attrs["sampling"] = dict(eff_sampling)
        out_attrs["fs_hz"] = float(eff_sampling["fs"])
        out_attrs["dt_s"] = 1.0 / float(eff_sampling["fs"])
    elif v_attrs.get("dt_s") is not None:
        out_attrs["dt_s"] = float(v_attrs["dt_s"])
        out_attrs["fs_hz"] = float(v_attrs["fs_hz"])
    if resolved_meta is not None:
        out_attrs["acquisition"] = resolved_meta.to_dict()
    elif v_attrs.get("acquisition") is not None:
        out_attrs["acquisition"] = v_attrs["acquisition"]
    queried["_attrs"] = out_attrs
    return queried


def query_fft_features(
    fft_features: Mapping[str, Any],
    cutoff_frequency_bin: int | None = None,
    carrier_index: int = 0,
    sampling: Mapping[str, Any] | None = None,
    peak_method: str = "normalized_amplitude",
    fft_features_to_process: Sequence[str] | None = None,
    vocoder: bool = False,
    *,
    carrier_channel: int | None = None,
    lock_in: bool | None = None,
    config: Any = None,
    lock_in_config: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Locate each pixel's dominant oscillation peak (`>= cutoff_frequency_bin`) in
    `carrier_index` from `(F, C, Y, X)` FFT cubes and extract carrier-locked
    `(C, Y, X)` amplitude, normalized amplitude, SNR `z_score`, cross-channel phase
    difference (`[0, 2*pi)` radians), optional Cartesian lock-in maps, and physical
    frequencies (`Hz` in `frequencies`, `mHz` in `frequencies_mhz`).

    Automatically inherits `sampling`, `acquisition` metadata, and `channel_delays_s`
    (seconds, for sequential filter-turret or Z-sweep phase lag compensation) from
    `fft_features["_attrs"]` when available.

    Parameters
    ----------
    vocoder : bool, default False
        When True, upgrades peak frequency and SNR extraction from discrete FFT bins
        to sub-bin precision with main-lobe and 2nd-harmonic excluded CFAR `z_score`:
        - If raw movie `image=` is supplied (or `fft_features` contains `'timeseries'`),
          runs the full 2-subwindow Hann Phase Vocoder (`generate_vocoder_features`).
        - Otherwise, applies 3-point log-parabolic sub-bin interpolation and CFAR
          background exclusion directly to `fft_features` without recomputing FFTs.

    Returns
    -------
    dict[str, Any]
        Dictionary of `(C, Y, X)` spatial feature tensors plus `'_attrs'` metadata.
    """
    from ..configs import LockInConfig, VocoderConfig
    from ..tensor import extract_metadata, sampling_from_metadata

    if isinstance(config, VocoderConfig):
        kwargs.setdefault("min_freq_mhz", config.min_freq_mhz)
        kwargs.setdefault("max_freq_mhz", config.max_freq_mhz)
        kwargs.setdefault("detrend_degree", config.detrend_degree)
        kwargs.setdefault("main_lobe_exclusion_bins", config.main_lobe_exclusion_bins)
        kwargs.setdefault("subwindow_frac", config.subwindow_frac)
        kwargs.setdefault("demodulate_envelope", config.demodulate_envelope)
        kwargs.setdefault("window_mode", config.window_mode)
        kwargs.setdefault("compensate_channel_delays", config.compensate_channel_delays)
        if carrier_channel is None and carrier_index == 0 and config.carrier_channel != 0:
            carrier_channel = config.carrier_channel

    li_cfg = lock_in_config if isinstance(lock_in_config, LockInConfig) else (
        config if isinstance(config, LockInConfig) else None
    )
    if li_cfg is not None:
        if lock_in is None:
            lock_in = bool(li_cfg.lock_in)
        kwargs.setdefault("phase_mode", li_cfg.phase_mode)
        kwargs.setdefault("spatial_weight", li_cfg.spatial_weight)
        kwargs.setdefault("phase_offset_sec", li_cfg.phase_offset_sec)
        kwargs.setdefault("phase_offset_rad", li_cfg.phase_offset_rad)
        kwargs.setdefault("phase_offset_deg", li_cfg.phase_offset_deg)
        kwargs.setdefault("lock_in_smooth_px", li_cfg.lock_in_smooth_px)
        kwargs.setdefault("compensate_channel_delays", li_cfg.compensate_channel_delays)

    if carrier_channel is not None:
        carrier_index = int(carrier_channel)

    metadata_arg = kwargs.pop("metadata", None)
    acq_meta_arg = kwargs.pop("acquisition_metadata", None)
    dt_s_arg = kwargs.pop("dt_s", None)
    min_freq_mhz = kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = kwargs.pop("max_freq_mhz", None)
    compensate_channel_delays = bool(kwargs.pop("compensate_channel_delays", True))
    image_arg = kwargs.pop("image", None)
    main_lobe_exclusion_bins = int(kwargs.pop("main_lobe_exclusion_bins", 2))
    detrend_degree = int(kwargs.pop("detrend_degree", 1))
    window_mode = kwargs.pop("window_mode", kwargs.pop("window", "hann") or "hann")
    subwindow_frac = float(kwargs.pop("subwindow_frac", 0.75))
    demodulate_envelope = bool(kwargs.pop("demodulate_envelope", False))
    device_arg = kwargs.pop("device", None)
    batch_size_arg = kwargs.pop("batch_size", "auto")
    rich_progress_arg = kwargs.pop("rich_progress", None)
    ret_li_deprecated = kwargs.pop("return_lock_in", None)
    if ret_li_deprecated is not None and lock_in is None:
        warnings.warn(
            "Parameter 'return_lock_in' in query_fft_features is deprecated; use 'lock_in' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    lock_in_flag = bool(
        (lock_in if lock_in is not None else False)
        or bool(ret_li_deprecated)
        or kwargs.pop("return_lock_in_phase", False)
    )
    phase_mode = str(kwargs.pop("phase_mode", "dual_phase")).strip().lower()
    if phase_mode == "seat_angle":
        phase_mode = "custom_angle"
    if phase_mode not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    spatial_weight = str(kwargs.pop("spatial_weight", "carrier")).strip().lower()
    if spatial_weight not in ("carrier", "uniform"):
        raise ValueError(f"Unsupported spatial_weight '{spatial_weight}'. Expected 'carrier' or 'uniform'.")
    phase_offset_sec = float(kwargs.pop("phase_offset_sec", 0.0))
    phase_offset_rad = float(kwargs.pop("phase_offset_rad", 0.0))
    phase_offset_deg = float(kwargs.pop("phase_offset_deg", 0.0))
    lock_in_smooth_px = max(0.0, float(kwargs.pop("lock_in_smooth_px", 0.0) or 0.0))

    if fft_features_to_process is None:
        fft_features_list = ["full_amplitude", "normalized_amplitude", "z_score", "phase"]
    else:
        fft_features_list = list(fft_features_to_process)

    want_lock_in = _want_fft_lock_in(fft_features_list, lock_in=lock_in_flag, phase_mode=phase_mode)

    if peak_method not in fft_features_list or peak_method not in fft_features:
        requested = peak_method
        fallback = next(
            (k for k in ("normalized_amplitude", "z_score", "full_amplitude") if k in fft_features_list and k in fft_features),
            None,
        )
        if fallback is None:
            fallback = next(
                (k for k in ("normalized_amplitude", "z_score", "full_amplitude") if k in fft_features),
                None,
            )
        if fallback is None:
            logger.warning(f"{requested} not in features and no amplitude map available to locate frequency peak.")
            return {}
        peak_method = fallback
        if not vocoder:
            logger.warning(f"{requested} not in features; defaulting to {peak_method}...")

    src_attrs = fft_features.get("_attrs") if isinstance(fft_features.get("_attrs"), dict) else {}
    resolved_meta = extract_metadata(
        fft_features,
        metadata_arg if metadata_arg is not None else acq_meta_arg,
        copy_obj=False,
    )
    F_avail = int(fft_features[peak_method].shape[0])
    n_frames_est = int(src_attrs.get("n_frames") or (2 * max(F_avail - 1, 1)))
    eff_sampling_raw = sampling if sampling is not None else src_attrs.get("sampling")
    if eff_sampling_raw is None:
        eff_sampling = sampling_from_metadata(resolved_meta, n_frames_est, dt_s=dt_s_arg)
    else:
        eff_sampling = dict(eff_sampling_raw)
        eff_sampling.setdefault("N", n_frames_est)

    # Resolve the low-frequency high-pass bin cutoff so slow baseline drift is ignored during peak picking
    if cutoff_frequency_bin is None:
        if min_freq_mhz is not None:
            if eff_sampling is None:
                raise ValueError(
                    "`min_freq_mhz` requires timing metadata (carried in `fft_features['_attrs']`), "
                    "`dt_s`, or `sampling`."
                )
            from ..metadata import freq_mhz_to_fft_bins

            lo_b, _ = freq_mhz_to_fft_bins(
                min_freq_mhz=min_freq_mhz,
                fs_hz=eff_sampling["fs"],
                n_frames=eff_sampling.get("N", n_frames_est),
            )
            cutoff_frequency_bin = int(lo_b)
        elif src_attrs.get("default_cutoff_bin") is not None:
            cutoff_frequency_bin = int(src_attrs["default_cutoff_bin"])
        else:
            cutoff_frequency_bin = 0
    else:
        cutoff_frequency_bin = int(cutoff_frequency_bin)

    cutoff_frequency_bin = max(0, min(cutoff_frequency_bin, max(0, F_avail - 1)))

    # Full 2-subwindow Hann Phase Vocoder path when the time-series frames are directly accessible
    if vocoder:
        raw_ts = image_arg if image_arg is not None else fft_features.get("timeseries")
        if raw_ts is not None:
            from ..spectral import generate_vocoder_features

            eff_dt = (1.0 / float(eff_sampling["fs"])) if (eff_sampling is not None and eff_sampling.get("fs")) else (
                float(dt_s_arg) if (dt_s_arg is not None and float(dt_s_arg) > 0) else (
                    float(resolved_meta.dt_s) if (resolved_meta is not None and resolved_meta.dt_s) else 1.0
                )
            )
            df_mhz = 1000.0 / (float(max(1, n_frames_est)) * eff_dt)
            nyq_mhz = 500.0 / eff_dt
            f_min_voc = float(min_freq_mhz) if min_freq_mhz is not None else (
                float(src_attrs["min_freq_mhz"]) if src_attrs.get("min_freq_mhz") is not None else max(df_mhz, float(max(1, cutoff_frequency_bin)) * df_mhz)
            )
            f_max_voc = float(max_freq_mhz) if max_freq_mhz is not None else (
                float(src_attrs["max_freq_mhz"]) if src_attrs.get("max_freq_mhz") is not None else min(nyq_mhz * 0.98, float(max(cutoff_frequency_bin + 2, F_avail - 1)) * df_mhz)
            )
            voc = generate_vocoder_features(
                raw_ts,
                dt_s=eff_dt,
                min_freq_mhz=f_min_voc,
                max_freq_mhz=max(f_min_voc + df_mhz, f_max_voc),
                detrend_degree=detrend_degree,
                main_lobe_exclusion_bins=main_lobe_exclusion_bins,
                subwindow_frac=subwindow_frac,
                demodulate_envelope=demodulate_envelope,
                window_mode=window_mode,
                carrier_channel=int(carrier_index),
                batch_size=batch_size_arg,
                device=device_arg,
                metadata=resolved_meta,
                compensate_channel_delays=compensate_channel_delays,
                lock_in=True,
                phase_mode=phase_mode,
                phase_offset_sec=phase_offset_sec,
                phase_offset_rad=phase_offset_rad,
                phase_offset_deg=phase_offset_deg,
                lock_in_smooth_px=lock_in_smooth_px,
                rich_progress=rich_progress_arg,
            )
            return _vocoder_to_queried_fft_features(
                voc,
                fft_features_to_process=fft_features_list,
                cutoff_frequency_bin=cutoff_frequency_bin,
                carrier_index=int(carrier_index),
                eff_sampling=eff_sampling,
                resolved_meta=resolved_meta,
                want_lock_in=want_lock_in,
                phase_mode=phase_mode,
                spatial_weight=spatial_weight,
            )

    num_channels = fft_features[peak_method].shape[1]
    _, argmaxes = torch.max(fft_features[peak_method][cutoff_frequency_bin:], dim=0)

    # Lock amplitude, SNR, and phase queries across all channels to the carrier channel's
    # dominant frequency bin (`carrier_index`), while keeping each channel's own peak bin in `argmaxes`
    query_image = argmaxes.unsqueeze(0).clone().contiguous()
    carrier_argmax = query_image[:, carrier_index : carrier_index + 1, :, :].clone()
    non_carrier_mask = torch.ones(num_channels, dtype=torch.bool)
    non_carrier_mask[carrier_index] = False
    query_image[:, non_carrier_mask, :, :] = carrier_argmax.expand(
        -1, int(non_carrier_mask.sum().item()), -1, -1
    )
    query_image = query_image + cutoff_frequency_bin

    adjusted_argmaxes = argmaxes + cutoff_frequency_bin

    # Sub-bin log-parabolic peak refinement and peak-excluded CFAR background Z-score on precomputed FFT cubes
    subbin_all = None
    cfar_z_locked = None
    if vocoder:
        amp_src = fft_features.get("full_amplitude", fft_features[peak_method]).float()
        F_tot = int(amp_src.shape[0])
        pk_idx = adjusted_argmaxes.long()
        kp = (pk_idx - 1).clamp(min=1, max=max(1, F_tot - 1)).unsqueeze(0)
        kn = (pk_idx + 1).clamp(min=1, max=max(1, F_tot - 1)).unsqueeze(0)
        a_log = torch.log(torch.gather(amp_src, 0, kp).squeeze(0).clamp(min=1e-12))
        b_log = torch.log(torch.gather(amp_src, 0, pk_idx.unsqueeze(0)).squeeze(0).clamp(min=1e-12))
        g_log = torch.log(torch.gather(amp_src, 0, kn).squeeze(0).clamp(min=1e-12))
        denom = a_log - 2.0 * b_log + g_log
        can_interp = (pk_idx > 1) & (pk_idx < (F_tot - 1)) & (denom.abs() > 1e-12)
        delta_p = torch.where(can_interp, 0.5 * (a_log - g_log) / denom, torch.zeros_like(denom)).clamp(-0.5, 0.5)
        subbin_all = pk_idx.float() + delta_p

        if "z_score" in fft_features_list:
            # Exclude neighboring main-lobe and 2nd-harmonic bins so strong oscillations do not bias background noise upward
            bg_start = max(1, cutoff_frequency_bin) if (F_tot - max(1, cutoff_frequency_bin)) >= 8 else 1
            pos_mag = amp_src[bg_start:]
            bins_p = torch.arange(bg_start, F_tot, device=amp_src.device).view(-1, 1, 1, 1)
            car_pk_4d = query_image  # (1, C, Y, X)
            bm = ((bins_p - car_pk_4d).abs() > main_lobe_exclusion_bins) & ((bins_p - 2 * car_pk_4d).abs() > 1)
            cnt = bm.float().sum(dim=0)
            bm = torch.where(cnt.unsqueeze(0) >= 2.0, bm, bins_p != car_pk_4d)
            cnt = bm.float().sum(dim=0).clamp(min=1.0)
            mu = (pos_mag * bm.float()).sum(dim=0) / cnt
            sd = torch.sqrt((((pos_mag - mu.unsqueeze(0)) ** 2) * bm.float()).sum(dim=0) / cnt.clamp(min=2.0))
            lk_mag = torch.gather(amp_src, 0, query_image).squeeze(0)
            cfar_z_locked = (lk_mag - mu) / (sd + 1e-8)

    queried_features: dict[str, Any] = {}

    if ("full_amplitude" in fft_features_list or want_lock_in or "carrier_weighted_amp" in fft_features_list) and "full_amplitude" in fft_features:
        queried_features["queried_amplitude"] = torch.gather(
            fft_features["full_amplitude"], 0, query_image
        ).squeeze(0)
        if "carrier_weighted_amp" in fft_features_list:
            queried_features["carrier_weighted_amp"] = queried_features["queried_amplitude"]

    if (
        "normalized_amplitude" in fft_features_list
        and "normalized_amplitude" in fft_features
    ):
        queried_features["queried_normalized_amplitude"] = torch.gather(
            fft_features["normalized_amplitude"], 0, query_image
        ).squeeze(0)

    if "z_score" in fft_features_list:
        if cfar_z_locked is not None:
            queried_features["queried_z_score"] = cfar_z_locked
        elif "z_score" in fft_features:
            queried_features["queried_z_score"] = torch.gather(
                fft_features["z_score"], 0, query_image
            ).squeeze(0)

    # Compute cross-channel phase lag relative to the carrier channel and correct for sequential turret acquisition delays
    delays_compensated = False
    queried_pd_signed = None
    if ("phase" in fft_features_list or want_lock_in) and "phase" in fft_features:
        phase_raw = fft_features["phase"]
        phase_diff = phase_raw - phase_raw[:, carrier_index, :, :].unsqueeze(1)
        queried_pd = torch.gather(phase_diff, 0, query_image).squeeze(0)
        non_car_v = non_carrier_mask.to(device=queried_pd.device).view(num_channels, 1, 1)
        rel_t = torch.zeros((num_channels, 1, 1), device=queried_pd.device, dtype=queried_pd.dtype)
        if (
            compensate_channel_delays
            and resolved_meta is not None
            and resolved_meta.channel_delays_s
            and eff_sampling is not None
            and len(resolved_meta.channel_delays_s) >= num_channels
            and 0 <= int(carrier_index) < len(resolved_meta.channel_delays_s)
        ):
            ref_delay = float(resolved_meta.channel_delays_s[int(carrier_index)])
            rel_delays = [float(resolved_meta.channel_delays_s[c]) - ref_delay for c in range(num_channels)]
            if any(abs(d) > 1e-6 for d in rel_delays):
                rel_t = torch.tensor(rel_delays, device=queried_pd.device, dtype=queried_pd.dtype).view(num_channels, 1, 1)
                delays_compensated = True
        if abs(phase_offset_sec) > 1e-9:
            if eff_sampling is None:
                raise ValueError("`phase_offset_sec` requires `sampling={'fs': ..., 'N': ...}` or `dt_s` to convert seconds to radians.")
            rel_t = rel_t + torch.where(non_car_v, torch.full_like(rel_t, phase_offset_sec), torch.zeros_like(rel_t))
        if eff_sampling is not None and bool((rel_t.abs() > 1e-9).any()):
            fs_f = float(eff_sampling["fs"])
            N_f = float(eff_sampling["N"])
            if subbin_all is not None:
                car_freq_hz = subbin_all[carrier_index : carrier_index + 1] * (fs_f / N_f)
            else:
                car_freq_hz = adjusted_argmaxes[carrier_index : carrier_index + 1].float() * (fs_f / N_f)
            queried_pd = queried_pd - (2.0 * torch.pi) * car_freq_hz.to(device=queried_pd.device, dtype=queried_pd.dtype) * rel_t
        if abs(phase_offset_rad) > 1e-12:
            queried_pd = torch.where(non_car_v, queried_pd - phase_offset_rad, queried_pd)
        queried_pd = torch.where(non_car_v, queried_pd, torch.zeros_like(queried_pd))
        queried_pd_signed = queried_pd
        queried_features["queried_phase_difference"] = (queried_pd % (2 * torch.pi)).abs()

    # Project carrier-locked amplitude and phase offset into signed Cartesian lock-in maps (X = A*cos(dphi), Y = A*sin(dphi))
    if want_lock_in and "queried_amplitude" in queried_features and queried_pd_signed is not None:
        from ..spectral import project_lock_in_phasor, smooth_spatial_lock_in_xy

        amp_lk = queried_features["queried_amplitude"].float()
        dphi_lk = queried_pd_signed.float()
        li_x = amp_lk * torch.cos(dphi_lk)
        li_y = amp_lk * torch.sin(dphi_lk)

        # Estimate off-carrier pixelwise 1D lock-in noise floor sigma_1d from background bins
        amp_src_li = fft_features.get("full_amplitude", fft_features[peak_method]).float()
        F_tot_li = int(amp_src_li.shape[0])
        bg_s = max(1, cutoff_frequency_bin) if (F_tot_li - max(1, cutoff_frequency_bin)) >= 8 else 1
        pos_mag_li = amp_src_li[bg_s:]
        bins_li = torch.arange(bg_s, F_tot_li, device=amp_src_li.device).view(-1, 1, 1, 1)
        bm_li = ((bins_li - query_image).abs() > main_lobe_exclusion_bins) & ((bins_li - 2 * query_image).abs() > 1)
        cnt_li = bm_li.float().sum(dim=0)
        bm_li = torch.where(cnt_li.unsqueeze(0) >= 2.0, bm_li, (bins_li - query_image).abs() > main_lobe_exclusion_bins)
        cnt_li = bm_li.float().sum(dim=0)
        bm_li = torch.where(cnt_li.unsqueeze(0) >= 1.0, bm_li, bins_li != query_image)
        cnt_li = bm_li.float().sum(dim=0).clamp(min=1.0)
        bg_pow_li = ((pos_mag_li ** 2) * bm_li.float()).sum(dim=0) / cnt_li
        sig_1d_li = torch.sqrt((0.5 * bg_pow_li).clamp(min=0.0))

        # Optionally apply unweighted 2D Gaussian smoothing to (X, Y) before projecting pixel maps
        if lock_in_smooth_px > 0.0 and li_x.dim() >= 2:
            li_x_proj, li_y_proj, sig_proj = smooth_spatial_lock_in_xy(
                li_x,
                li_y,
                sigma_px=lock_in_smooth_px,
                weights=None,
                null_sigma=sig_1d_li,
            )
            assert sig_proj is not None
        else:
            li_x_proj, li_y_proj, sig_proj = li_x, li_y, sig_1d_li

        li_val = project_lock_in_phasor(li_x_proj, li_y_proj, phase_mode=phase_mode, phase_offset_deg=phase_offset_deg)
        queried_features["lock_in_x"] = li_x
        queried_features["lock_in_y"] = li_y
        if lock_in_smooth_px > 0.0:
            queried_features["lock_in_x_smooth"] = li_x_proj
            queried_features["lock_in_y_smooth"] = li_y_proj
        queried_features["lock_in"] = li_val
        queried_features["lock_in_phase"] = torch.atan2(li_y_proj, li_x_proj)
        queried_features["lock_in_null_sigma"] = sig_1d_li
        denom_z = (1.4142135623730951 * sig_proj) if phase_mode == "dual_phase" else sig_proj
        queried_features["lock_in_z"] = torch.where(sig_proj > 1e-12, li_val / (denom_z + 1e-8), torch.zeros_like(li_val))

    queried_features["argmaxes"] = adjusted_argmaxes

    # Map integer or sub-bin peak indices into physical oscillation frequencies (Hz and mHz)
    if eff_sampling is not None:
        fs = float(eff_sampling["fs"])
        N = int(eff_sampling["N"])
        if subbin_all is not None:
            queried_features["frequencies"] = subbin_all * (fs / float(N))
        else:
            freqs = torch.fft.rfftfreq(N, d=1.0 / fs).to(adjusted_argmaxes.device)
            queried_features["frequencies"] = freqs[adjusted_argmaxes]
        queried_features["frequencies_mhz"] = queried_features["frequencies"] * 1000.0

    out_attrs: dict[str, Any] = {
        "cutoff_frequency_bin": int(cutoff_frequency_bin),
        "carrier_index": int(carrier_index),
        "peak_method": peak_method,
        "vocoder": bool(vocoder),
        "vocoder_mode": "log_parabolic_cfar" if vocoder else "discrete_bin",
        "channel_delays_compensated": delays_compensated,
        "lock_in": bool(want_lock_in),
        "return_lock_in": bool(want_lock_in),
        "phase_mode": phase_mode,
        "spatial_weight": spatial_weight,
        "phase_offset_sec": float(phase_offset_sec),
        "phase_offset_rad": float(phase_offset_rad),
        "phase_offset_deg": float(phase_offset_deg),
        "lock_in_smooth_px": float(lock_in_smooth_px),
    }
    if eff_sampling is not None:
        out_attrs["sampling"] = dict(eff_sampling)
        out_attrs["fs_hz"] = float(eff_sampling["fs"])
        out_attrs["dt_s"] = 1.0 / float(eff_sampling["fs"])
    if resolved_meta is not None:
        out_attrs["acquisition"] = resolved_meta.to_dict()
    queried_features["_attrs"] = out_attrs

    return queried_features
