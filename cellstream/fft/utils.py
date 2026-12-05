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
    z-score, and cross-channel phase difference (`[0, 2*pi)`) across all channels
    at that carrier frequency, while also recording each channel's own peak bin
    in `argmaxes` (and physical Hz in `frequencies` when `sampling` is provided).
"""

import logging
logger = logging.getLogger(__name__)
import warnings
import numpy as np
from tqdm.auto import tqdm
import torch

from ..utils import normalize_dims, normalize_histogram as norm_hist, downsample
from ..analysis import extract_single_cell_data


def _infer_batch_size(
    img_shape,
    device,
    fft_features_to_process,
    max_bin,
    buffer_fraction=0.5,
):
    """
    Estimate the number of pixels to process per FFT batch within available memory.
    """
    T, C, Y, X = img_shape
    mem_to_use = 0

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
    
    # Peak memory usage within the loop for a single pixel:
    # input_batch (float32) + fft_chunk (complex64) + amp (float32)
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
    image,
    normalize_histogram=True,
    max_bin=None,
    batch_size=None,
    device=None,
    fft_features_to_process=None,
    downsample_by=None,
    return_timeseries=False,
    **kwargs,
):
    """
    Compute per-pixel FFT feature maps from a time-resolved microscopy stack.

    Parameters
    ----------
    image : torch.Tensor or array-like
        Time-series stack normalized to `(T, C, Y, X)`.
    normalize_histogram : bool
        If True, standardizes each frame and channel `(frame - mean) / std` prior
        to FFT to compensate for photobleaching or global illumination drift.
    max_bin : int or None
        Number of positive frequency bins `[:max_bin]` to retain (`None` keeps all `T // 2 + 1`).
    batch_size : int, `'auto'`, or None
        Flattened pixel batch size used to bound GPU/CPU memory.
    device : str, torch.device, or None
        Compute device (`'cuda'`, `'mps'`, `'cpu'`); unavailable accelerators fall back automatically.
    fft_features_to_process : list of str
        Subset of `['full_amplitude', 'normalized_amplitude', 'z_score', 'phase']`.
    downsample_by : float or None
        Optional spatial downsampling factor applied before FFT.
    return_timeseries : bool
        If True, includes the preprocessed `(T, C, Y, X)` movie under `'timeseries'`.

    Returns
    -------
    feature_map : dict
        Dictionary of `(F, C, Y, X)` tensors plus `'_attrs'` metadata.
    """

    if fft_features_to_process is None:
        fft_features_to_process = ["full_amplitude", "normalized_amplitude", "z_score", "phase"]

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

    if getattr(image, "is_lazy", False) and hasattr(image, "extract_roi"):
        image = image.extract_roi(
            downsample_by=downsample_by,
            keep_dtype=(downsample_by is None and not return_timeseries),
        )
        downsample_by = None

    use_compact_batch = (downsample_by is None) and (not return_timeseries)
    if use_compact_batch:
        from ..utils import _normalize_compact_4d, compute_frame_norm_stats

        src = _normalize_compact_4d(image, 1)
    else:
        src = normalize_dims(image, 1)
        if not src.is_complex() and src.dtype not in (torch.float32, torch.float64):
            src = src.float()
        if downsample_by is not None:
            logger.info(f"Downsampling image by {downsample_by} ...")
            src = downsample(src, downsample_by)

    if batch_size == "auto":
            batch_size = _infer_batch_size(
                src.shape,
                device,
                fft_features_to_process,
                max_bin,
            )
            logger.info(f"Automatically determined batch size: {batch_size}")

    T, C, X, Y = src.shape
    F = T // 2 + 1

    if max_bin is None:
        max_bin = F

    feature_map = {}

    rich_progress = kwargs.pop('rich_progress', None)
    rich_sub_task = kwargs.pop('rich_sub_task', None)
    rich_cell_name = kwargs.pop('rich_cell_name', 'cell')
    disable_tqdm = rich_progress is not None

    if batch_size is not None:
        means_dev = None
        stds_dev = None
        if normalize_histogram:
            if not use_compact_batch:
                src = norm_hist(src)
                preprocessed_timeseries = src
                src_flat = src.reshape(T, C, X * Y)
            else:
                frame_means, frame_stds = compute_frame_norm_stats(src)
                means_dev = frame_means.to(device)
                stds_dev = frame_stds.to(device)
                src_flat = src.reshape(T, C, X * Y)
        else:
            src_flat = src.reshape(T, C, X * Y)
            preprocessed_timeseries = src if isinstance(src, torch.Tensor) else None

        if rich_progress:
            if rich_sub_task is not None:
                task = rich_sub_task
                rich_progress.update(task, description=f"[cyan]Computing FFT for {rich_cell_name}...", total=X * Y, completed=0)
            else:
                task = rich_progress.add_task(f"[cyan]Computing FFT for {rich_cell_name}...", total=X * Y)

        bar = tqdm(total=X * Y, desc="FFT Blocks", leave=False, disable=disable_tqdm)

        # Allocate
        logger.info("Pre-allocating output arrays...")
        buffers = {}
        for f in fft_features_to_process:
            buffers[f] = torch.empty((max_bin, C, X * Y))

        is_src_tensor = isinstance(src_flat, torch.Tensor)
        for start in range(0, X * Y, batch_size):
            end = min(start + batch_size, X * Y)
            if is_src_tensor:
                batch = src_flat[:, :, start:end].to(device=device, dtype=torch.float32)
            else:
                batch = torch.from_numpy(np.ascontiguousarray(src_flat[:, :, start:end], dtype=np.float32)).to(device)
            if means_dev is not None and stds_dev is not None:
                batch = (batch - means_dev) / (stds_dev + 1e-8)
            batch = batch - batch.mean(dim=0, keepdim=True)
            fft_chunk = torch.fft.rfft(batch, axis=0)
            amp = fft_chunk.abs()

            if "full_amplitude" in fft_features_to_process:
                buffers["full_amplitude"][:, :, start:end] = amp[:max_bin].cpu()

            if "normalized_amplitude" in fft_features_to_process:
                norm_amp = amp / amp.sum(axis=0)
                buffers["normalized_amplitude"][:, :, start:end] = norm_amp[
                    :max_bin
                ].cpu()

            if "z_score" in fft_features_to_process:
                z = (amp - amp.mean(dim=0, keepdims=True)) / amp.std(
                    dim=0, keepdims=True
                )
                buffers["z_score"][:, :, start:end] = z[:max_bin].cpu()

            if "phase" in fft_features_to_process:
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
        image_f = src if isinstance(src, torch.Tensor) and src.is_floating_point() else normalize_dims(src, 1).float()
        if normalize_histogram:
            image_f = norm_hist(image_f)
        preprocessed_timeseries = image_f
        centered_image = image_f - image_f.mean(axis=0)
        if rich_progress:
            if rich_sub_task is not None:
                task = rich_sub_task
                rich_progress.update(task, description=f"[cyan]Computing FFT for {rich_cell_name}...", total=None, completed=0)
            else:
                task = rich_progress.add_task(f"[cyan]Computing FFT for {rich_cell_name}...", total=None)
            
        fft = torch.fft.rfft(centered_image.to(device), axis=0)
        amp = fft.abs()

        if "full_amplitude" in fft_features_to_process:
            feature_map["full_amplitude"] = amp[:max_bin].cpu()

        if "normalized_amplitude" in fft_features_to_process:
            norm_amp = amp / amp.sum(axis=0)
            feature_map["normalized_amplitude"] = norm_amp[:max_bin].cpu()

        if "z_score" in fft_features_to_process:
            z = (amp - amp.mean(dim=0, keepdims=True)) / amp.std(dim=0, keepdims=True)
            feature_map["z_score"] = z[:max_bin].cpu()

        if "phase" in fft_features_to_process:
            phase = fft.angle()
            feature_map["phase"] = phase[:max_bin].cpu()
            
        if rich_progress:
            if rich_sub_task is None:
                rich_progress.remove_task(task)

    if return_timeseries:
        feature_map["timeseries"] = preprocessed_timeseries

    attrs = {
        "normalize_histogram": normalize_histogram,
        "max_bin": max_bin,
        "batch_size": batch_size,
        "device": str(device) if device is not None else None,
        "fft_features_to_process": fft_features_to_process,
        "downsample_by": downsample_by,
        "return_timeseries": return_timeseries,
    }
    for k, v in kwargs.items():
        attrs[k] = v

    feature_map["_attrs"] = attrs
    return feature_map


def query_fft_features(
    fft_features,
    cutoff_frequency_bin,
    carrier_index,
    sampling=None,
    peak_method="normalized_amplitude",
    fft_features_to_process=None,
    **kwargs,
):
    """
    Identify dominant frequency bins and extract corresponding FFT features.

    Parameters:
    -----------
    fft_features : dict
        Dictionary of FFT feature tensors from `generate_fft_features`.
    cutoff_frequency_bin : int
        Index to start searching for peaks to avoid low-frequency bias.
    carrier_index : int
        Reference channel index for computing phase differences.
    sampling : dict or None
        Optional sampling info: {'fs': float, 'N': int}
        Used to convert FFT bins into frequency units.
    peak_method : str
        Which feature to use for locating the dominant frequency bin.
    fft_features_to_process : list of str
        Which features to return at the dominant frequency.

    Returns:
    --------
    queried_features : dict
        Contains queried amplitude, z-score, normalized amplitude, and phase difference
        at the peak frequency per pixel, along with the raw peak frequency index and optionally Hz.
    """

    if fft_features_to_process is None:
        fft_features_to_process = ["full_amplitude", "normalized_amplitude", "z_score", "phase"]

    if peak_method not in fft_features_to_process or peak_method not in fft_features:
        requested = peak_method
        fallback = next(
            (k for k in ("normalized_amplitude", "z_score", "full_amplitude") if k in fft_features_to_process and k in fft_features),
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
        logger.warning(f"{requested} not in features; defaulting to {peak_method}...")

    num_channels = fft_features[peak_method].shape[1]
    _, argmaxes = torch.max(fft_features[peak_method][cutoff_frequency_bin:], dim=0)

    # Evaluate amplitude, z-score, and phase difference across all channels at the
    # carrier channel's dominant frequency bin (`carrier_index`), while keeping each
    # channel's independent dominant bin in `argmaxes` / `frequencies` below.
    query_image = argmaxes.unsqueeze(0).clone().contiguous()
    carrier_argmax = query_image[:, carrier_index : carrier_index + 1, :, :].clone()
    non_carrier_mask = torch.ones(num_channels, dtype=torch.bool)
    non_carrier_mask[carrier_index] = False
    query_image[:, non_carrier_mask, :, :] = carrier_argmax.expand(
        -1, non_carrier_mask.sum().item(), -1, -1
    )
    query_image = query_image + cutoff_frequency_bin

    queried_features = {}

    if "full_amplitude" in fft_features_to_process and "full_amplitude" in fft_features:
        queried_features["queried_amplitude"] = torch.gather(
            fft_features["full_amplitude"], 0, query_image
        ).squeeze(0)

    if (
        "normalized_amplitude" in fft_features_to_process
        and "normalized_amplitude" in fft_features
    ):
        queried_features["queried_normalized_amplitude"] = torch.gather(
            fft_features["normalized_amplitude"], 0, query_image
        ).squeeze(0)

    if "z_score" in fft_features_to_process and "z_score" in fft_features:
        queried_features["queried_z_score"] = torch.gather(
            fft_features["z_score"], 0, query_image
        ).squeeze(0)

    if "phase" in fft_features_to_process and "phase" in fft_features:
        phase_diff = (
            (
                fft_features["phase"]
                - fft_features["phase"][:, carrier_index, :, :].unsqueeze(1)
            )
            % (2 * torch.pi)
        ).abs()
        queried_features["queried_phase_difference"] = torch.gather(
            phase_diff, 0, query_image
        ).squeeze(0)

    adjusted_argmaxes = argmaxes + cutoff_frequency_bin
    queried_features["argmaxes"] = adjusted_argmaxes

    if sampling is not None:
        fs = sampling["fs"]
        N = sampling["N"]
        freqs = torch.fft.rfftfreq(N, d=1.0 / fs).to(adjusted_argmaxes.device)
        queried_features["frequencies"] = freqs[adjusted_argmaxes]

    return queried_features
