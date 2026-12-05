"""
cellstream.stft.utils

Block-streamed Short-Time Fourier Transform (STFT) feature extraction and
carrier-locked multi-channel querying for non-stationary microscopy movies.

Biological Concept: Sliding-Window Spectral Tracking
----------------------------------------------------
For multi-hour recordings where cellular oscillation frequencies drift across
cell-cycle phases or pharmacological treatments, `generate_stft_image_cellstreams`
slides a Hann window of length `n_fft` (frequency resolution `df = fs / n_fft`)
in steps of `hop_length` frames across each pixel's trace, optionally subtracting
a rolling baseline of `detrend_window` frames first to remove slow photobleaching
or nuclear accumulation drift.
"""

import logging
import warnings

import numpy as np
import torch
from tqdm.auto import tqdm

from ..utils import (
    downsample,
    empty_device_cache,
    get_compute_device,
    is_mps_available,
    normalize_dims,
    normalize_histogram as norm_hist,
)

logger = logging.getLogger(__name__)


def query_stft_block(
    data,
    min_bin=0,
    max_bin=100,
    num_filter_banks=1,
    normalize_amplitudes=False,
    carrier_channel=None,
    channel_outputs=None,
    use_gpu=False,
    bank_method="max_pool",
    sampling=None,
    n_fft=256,
    win_length=None,
    hop_length=1,
    freq_unit="hz",
    **torch_stft_kwargs,
):
    """
    Compute windowed STFT spectra on a `(N, C, T)` pixel block and extract
    carrier-locked amplitude, normalized amplitude, z-score, phase, phase
    difference (`[0, 2*pi)`), and dominant frequency across `num_filter_banks`.
    """
    if channel_outputs is None:
        channel_outputs = {0: ["amp", "freq", "phase"]}

    hop_len = max(1, int(hop_length))
    BATCH_SIZE, C, T = data.shape
    target_device = get_compute_device(use_gpu=True) if use_gpu else data.device

    raw_window = torch_stft_kwargs.pop("window", None)
    win_len = win_length if win_length is not None else n_fft

    def _make_window(dev: torch.device) -> torch.Tensor:
        if raw_window is None:
            return torch.hann_window(win_len, dtype=torch.float32, device=dev)
        return raw_window.to(device=dev, dtype=torch.float32)

    window = _make_window(target_device)

    channels_to_compute = []
    if carrier_channel is not None:
        channels_to_compute.append(carrier_channel)
    for ch in channel_outputs.keys():
        if ch not in channels_to_compute:
            channels_to_compute.append(ch)

    def _extract_carrier(twx_sub):
        amp = twx_sub.abs()
        k_banks = max(1, min(int(num_filter_banks), amp.shape[1]))
        if bank_method == "max_pool":
            max_pooler = torch.nn.AdaptiveMaxPool1d(num_filter_banks, return_indices=True)
            amp = amp.permute(0, 2, 1)
            amp, freq = max_pooler(amp)
            amp = amp.permute(0, 2, 1)
            freq = freq.permute(0, 2, 1)
        elif bank_method == "sort":
            if k_banks == 1:
                amp, freq = torch.max(amp, dim=1, keepdim=True)
            else:
                amp, freq = torch.topk(amp, k=k_banks, dim=1, largest=True, sorted=True)
        else:
            raise ValueError(f"Unsupported bank_method '{bank_method}'. Expected 'max_pool' or 'sort'.")
        phase = torch.gather(twx_sub, 1, freq).angle()
        return amp, freq, phase

    freqs_lookup_tensor = None
    if sampling is not None:
        fs = float(sampling["fs"])
        num_bins = (n_fft // 2) + 1
        freqs_lookup = np.linspace(0, fs / 2.0, num_bins, dtype=np.float32)
        if str(freq_unit).lower() == "mhz":
            freqs_lookup = freqs_lookup * 1000.0
        freqs_lookup_tensor = torch.from_numpy(freqs_lookup)

    results = {c: {} for c in range(C)}
    global_carrier_amp, global_carrier_freq, global_carrier_phase = None, None, None
    T_out = None

    for channel in channels_to_compute:
        returns = channel_outputs.get(channel, ())
        input_data = data[:, channel, :].to(device=target_device, dtype=torch.float32)
        try:
            Twx = torch.stft(
                input_data,
                n_fft=n_fft,
                hop_length=hop_len,
                win_length=win_length,
                window=window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
                **torch_stft_kwargs,
            )
        except (NotImplementedError, RuntimeError):
            if target_device.type == "mps":
                warnings.warn("MPS lacked an STFT kernel on this PyTorch build; falling back to CPU.")
                target_device = torch.device("cpu")
                window = _make_window(target_device)
                input_data = data[:, channel, :].to(device=target_device, dtype=torch.float32)
                Twx = torch.stft(
                    input_data,
                    n_fft=n_fft,
                    hop_length=hop_len,
                    win_length=win_length,
                    window=window,
                    center=True,
                    pad_mode="reflect",
                    return_complex=True,
                    **torch_stft_kwargs,
                )
            else:
                raise

        if hop_len == 1:
            Twx = Twx[..., :T]
        if T_out is None:
            T_out = int(Twx.shape[-1])

        need_psum = bool(
            normalize_amplitudes
            or ("normalized_amp" in returns)
            or ("normalized_amplitude" in returns)
        )
        need_z = bool("z_score" in returns)
        psum, fmean, fstd = None, None, None
        if need_psum or need_z:
            full_abs = Twx.abs()
            if need_psum:
                psum = full_abs.sum(dim=1, keepdim=True)
            if need_z:
                fstd, fmean = torch.std_mean(full_abs, dim=1, keepdim=True)
            del full_abs

        Twx_sub = Twx[:, min_bin:max_bin, :].clone()
        del Twx

        if carrier_channel is not None and channel == carrier_channel:
            global_carrier_amp, global_carrier_freq, global_carrier_phase = _extract_carrier(Twx_sub)

        if channel in channel_outputs:
            if carrier_channel is None:
                ch_carrier_amp, ch_carrier_freq, ch_carrier_phase = _extract_carrier(Twx_sub)
            else:
                ch_carrier_amp, ch_carrier_freq, ch_carrier_phase = (
                    global_carrier_amp,
                    global_carrier_freq,
                    global_carrier_phase,
                )

            if sampling is not None:
                fl = freqs_lookup_tensor.to(ch_carrier_freq.device)
                ch_carrier_freq_converted = fl[ch_carrier_freq + min_bin]

            twx_sel = torch.gather(Twx_sub, 1, ch_carrier_freq)
            need_amp = (
                normalize_amplitudes
                or ("amp" in returns)
                or ("normalized_amp" in returns)
                or ("normalized_amplitude" in returns)
                or ("z_score" in returns)
            )
            if need_amp:
                ch_p_raw = twx_sel.abs()
                if need_psum:
                    ch_p_norm = ch_p_raw / psum
                ch_p = ch_p_norm if normalize_amplitudes else ch_p_raw

            if ("phase" in returns) or ("phase_difference" in returns):
                ch_ph = twx_sel.angle()

            if "phase" in returns:
                results[channel]["phase"] = ch_ph[:, :num_filter_banks, :].cpu()

            if "phase_difference" in returns:
                if carrier_channel is None:
                    results[channel]["phase_difference"] = torch.zeros_like(
                        ch_ph[:, :num_filter_banks, :]
                    ).cpu()
                else:
                    results[channel]["phase_difference"] = (
                        ((ch_ph - ch_carrier_phase) % (2 * torch.pi)).abs()
                    )[:, :num_filter_banks, :].cpu()

            if "amp" in returns:
                results[channel]["amp"] = ch_p[:, :num_filter_banks, :].cpu()

            if "normalized_amp" in returns or "normalized_amplitude" in returns:
                if "normalized_amp" in returns:
                    results[channel]["normalized_amp"] = ch_p_norm[:, :num_filter_banks, :].cpu()
                if "normalized_amplitude" in returns:
                    results[channel]["normalized_amplitude"] = ch_p_norm[:, :num_filter_banks, :].cpu()

            if "z_score" in returns:
                z = (ch_p - fmean) / fstd
                results[channel]["z_score"] = z[:, :num_filter_banks, :].cpu()

            if "freq" in returns:
                if sampling is not None:
                    results[channel]["freq"] = ch_carrier_freq_converted[:, :num_filter_banks, :].cpu()
                else:
                    results[channel]["freq"] = ch_carrier_freq[:, :num_filter_banks, :].cpu() + min_bin

        del Twx_sub, psum, fmean, fstd

    return results

def _infer_blocks(
    img_shape,
    use_gpu,
    channel_outputs,
    buffer_fraction=0.5,
    n_fft=256,
    hop_length=1,
    **torch_stft_kwargs,
):
    T, C, X, Y = img_shape
    total_pixels = X * Y
    hop_len = max(1, int(hop_length))
    T_eff = T if hop_len == 1 else max(1, (T // hop_len) + 1)

    if use_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "mem_get_info"):
            available_mem, _ = torch.cuda.mem_get_info(0)
        else:
            total_mem = torch.cuda.get_device_properties(0).total_memory
            available_mem = total_mem - torch.cuda.memory_allocated(0)
        mem_to_use = available_mem * buffer_fraction
    else:
        if use_gpu and is_mps_available():
            empty_device_cache("mps")
        elif use_gpu:
            warnings.warn(
                "GPU not available, falling back to CPU/system-memory block sizing."
            )
        try:
            import psutil
            available_mem = psutil.virtual_memory().available
            mem_to_use = available_mem * buffer_fraction
        except ImportError:
            warnings.warn("psutil not found, falling back to 10")
            return 10

    num_bins = (n_fft // 2) + 1

    mem_per_pixel_stft = num_bins * T_eff * 16
    num_channels_to_process = len(channel_outputs)
    total_mem_per_pixel = (mem_per_pixel_stft * 2) + (num_bins * T_eff * 8 * num_channels_to_process)
    max_pixels_in_block = mem_to_use / (total_mem_per_pixel + 1e-9)
    if use_gpu and T_eff > 1500:
        max_pixels_in_block = min(max_pixels_in_block, 256 if T_eff > 4000 else 1024)
    num_blocks = total_pixels / (max_pixels_in_block + 1e-9)
    num_blocks = max(1, num_blocks)

    return int(np.ceil(num_blocks))


def generate_stft_image_cellstreams(
    img,
    n_fft=256,
    min_bin=0,
    max_bin=100,
    num_filter_banks=1,
    normalize_amplitudes=False,
    blocks=10,
    use_gpu=False,
    bank_method="max_pool",
    downsample_by=None,
    normalize_histogram=True,
    mean_center=False,
    carrier_channel=None,
    channel_names=None,
    channel_outputs=None,
    sampling=None,
    return_timeseries=False,
    hop_length=1,
    detrend_window=None,
    freq_unit="hz",
    **torch_stft_kwargs,
):
    """
    Process image in blocks with selective outputs and kwargs forwarding
    Args:
        img: Input array or tensor of shape `(T, Y, X)` or `(T, C, Y, X)`.
        hop_length: STFT stride along time axis (`1` keeps full temporal resolution).
        detrend_window: Optional rolling-mean filter width (in frames) subtracted
            prior to STFT to remove slow baseline drift.
        freq_unit: ``"hz"`` (default) or ``"mhz"``.
        return_timeseries: If True, adds the preprocessed timeseries to the results dictionary.
        **torch_stft_kwargs: Forwarded to `torch.stft`.
    Returns:
        Dictionary of requested channel outputs as tensors, plus `"_attrs"` provenance metadata.
    """
    progress_cb = torch_stft_kwargs.pop("progress_cb", None)
    rich_progress = torch_stft_kwargs.pop("rich_progress", None)
    torch_stft_kwargs.pop("rich_sub_task", None)
    hop_len = max(1, int(hop_length))

    if channel_outputs is None:
        channel_outputs = {0: ["amp", "freq", "phase"]}

    if downsample_by is not None and 0.999 <= float(downsample_by) <= 1.001:
        downsample_by = None

    if getattr(img, "is_lazy", False) and hasattr(img, "extract_roi"):
        img = img.extract_roi(
            downsample_by=downsample_by,
            keep_dtype=(downsample_by is None and not return_timeseries),
        )
        downsample_by = None

    use_compact_stft = (downsample_by is None) and (not return_timeseries)
    if use_compact_stft:
        from ..utils import _normalize_compact_4d, compute_frame_norm_stats

        src = _normalize_compact_4d(img, 1)
    else:
        src = normalize_dims(img, 1)
        if not src.is_complex() and src.dtype not in (torch.float32, torch.float64):
            src = src.float()
        if downsample_by is not None:
            logger.info(f"Downsampling image by {downsample_by} ...")
            src = downsample(src, downsample_by)

    if not use_compact_stft:
        if normalize_histogram is not False:
            logger.info("Performing histogram normalization on image ...")
            src = norm_hist(src)

        if detrend_window is not None and int(detrend_window) >= 3:
            T_len, C_len, X_len, Y_len = src.shape
            pad = min(int(detrend_window) // 2, max(0, T_len - 1))
            if pad >= 1:
                k_eff = 2 * pad + 1
                flat = src.float().permute(1, 2, 3, 0).reshape(-1, 1, T_len)
                padded = torch.nn.functional.pad(flat, (pad, pad), mode="reflect")
                trend = torch.nn.functional.avg_pool1d(padded, kernel_size=k_eff, stride=1)
                src = (flat - trend).reshape(C_len, X_len, Y_len, T_len).permute(3, 0, 1, 2).contiguous()

        if mean_center is not False:
            logger.info("Mean centering timeseries ...")
            src = src - src.mean(axis=0)

        frame_means_blk, frame_stds_blk = None, None
        preprocessed_timeseries = src
    else:
        if normalize_histogram is not False:
            logger.info("Computing compact histogram normalization stats for STFT ...")
            frame_means, frame_stds = compute_frame_norm_stats(src)
            frame_means_blk = frame_means.permute(2, 1, 0)  # (1, C, T)
            frame_stds_blk = frame_stds.permute(2, 1, 0)
        else:
            frame_means_blk, frame_stds_blk = None, None
        preprocessed_timeseries = None

    if blocks == "auto":
            blocks = _infer_blocks(
                src.shape,
                use_gpu=use_gpu,
                channel_outputs=channel_outputs,
                n_fft=n_fft,
                hop_length=hop_len,
                **torch_stft_kwargs,
            )
            logger.info(f"Automatically determined block size: {blocks}")

    T, C, X, Y = src.shape
    if hop_len == 1:
        T_out = T
    else:
        win_len = torch_stft_kwargs.get("win_length", None)
        dummy_w = torch.hann_window(win_len if win_len is not None else n_fft)
        T_out = int(torch.stft(torch.zeros(T), n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=dummy_w, center=True, pad_mode="reflect", return_complex=True).shape[-1])
    src_flat = src.reshape(T, C, X * Y)

    # pre-allocate outputs
    logger.info("Pre-allocating output arrays...")
    final = {c: {} for c in channel_outputs}
    for c in channel_outputs:
        for k in channel_outputs[c]:
            final[c][k] = torch.zeros((X * Y, num_filter_banks, T_out), dtype=torch.float32)

    # setup blocked processing loop parameters
    total_pixels = X * Y
    blocks = min(blocks, total_pixels)
    block_size = total_pixels // blocks
    remainder = total_pixels % blocks

    logger.info("Generating STFT cellstreams")
    cursor = 0  # position in block to process
    is_src_tensor = isinstance(src_flat, torch.Tensor)

    for b in tqdm(range(blocks), desc="STFT Blocks", leave=False, disable=(rich_progress is not None)):
        this_block_size = block_size + (1 if b < remainder else 0)
        end = cursor + this_block_size
        if is_src_tensor:
            blk_tct = src_flat[:, :, cursor:end].float()
        else:
            blk_tct = torch.from_numpy(np.ascontiguousarray(src_flat[:, :, cursor:end], dtype=np.float32))
        block = blk_tct.permute(2, 1, 0).contiguous()  # (this_block_size, C, T)
        if use_compact_stft:
            if frame_means_blk is not None and frame_stds_blk is not None:
                block = (block - frame_means_blk) / (frame_stds_blk + 1e-8)
            if detrend_window is not None and int(detrend_window) >= 3:
                pad = min(int(detrend_window) // 2, max(0, T - 1))
                if pad >= 1:
                    k_eff = 2 * pad + 1
                    flat_b = block.reshape(-1, 1, T)
                    padded_b = torch.nn.functional.pad(flat_b, (pad, pad), mode="reflect")
                    trend_b = torch.nn.functional.avg_pool1d(padded_b, kernel_size=k_eff, stride=1)
                    block = (flat_b - trend_b).reshape(this_block_size, C, T)
            if mean_center is not False:
                block = block - block.mean(dim=-1, keepdim=True)

        block_result = query_stft_block(
            block,
            min_bin=min_bin,
            max_bin=max_bin,
            num_filter_banks=num_filter_banks,
            normalize_amplitudes=normalize_amplitudes,
            carrier_channel=carrier_channel,
            channel_outputs=channel_outputs,
            use_gpu=use_gpu,
            bank_method=bank_method,
            sampling=sampling,
            n_fft=n_fft,
            hop_length=hop_len,
            freq_unit=freq_unit,
            **torch_stft_kwargs,
        )
        # Fill in preallocated tensors
        for c in channel_outputs:
            for k in channel_outputs[c]:
                val = block_result[c][k]  # (this_block_size, num_filter_banks, T_out)
                final[c][k][cursor:end] = val
        cursor = end
        if progress_cb is not None:
            progress_cb(b + 1, blocks)

    # reshape
    for c in channel_outputs:
        for k in channel_outputs[c]:
            final[c][k] = (
                final[c][k].permute(2, 1, 0).reshape(T_out, num_filter_banks, X, Y)
            )

    # adjust to match channel names if need be
    if channel_names is not None:
        result = {channel_names[idx]: outdict for idx, outdict in final.items()}
    else:
        result = final

    if return_timeseries:
        result["timeseries"] = preprocessed_timeseries

    attrs = {
        "n_fft": n_fft,
        "hop_length": hop_len,
        "detrend_window": detrend_window,
        "freq_unit": freq_unit,
        "min_bin": min_bin,
        "max_bin": max_bin,
        "num_filter_banks": num_filter_banks,
        "normalize_amplitudes": normalize_amplitudes,
        "blocks": blocks,
        "use_gpu": use_gpu,
        "bank_method": bank_method,
        "downsample_by": downsample_by,
        "normalize_histogram": normalize_histogram,
        "mean_center": mean_center,
        "carrier_channel": carrier_channel,
        "channel_names": channel_names,
        "channel_outputs": channel_outputs,
        "sampling": sampling,
        "return_timeseries": return_timeseries,
        "output_T": T_out,
    }
    if sampling is not None and sampling.get("fs"):
        attrs["effective_dt_s"] = float(hop_len) / float(sampling["fs"])
    for k, v in torch_stft_kwargs.items():
        attrs[k] = v

    result["_attrs"] = attrs
    return result


def extract_stft_cellstreams(features, track_masks, nan_for_missing=False, time_chunk_size=64):
    """
    Aggregate per-pixel STFT feature movies `(T_out, B, Y, X)` into single-cell
    trajectories `(num_masks, B, T_out)` using 2D static or 3D tracked label masks
    (label `0` corresponds to background).
    """
    from ..utils import scatter_mean_std

    if features.dim() == 3:
        logger.info("Single-channel 3D (T, Y, X) tensor detected; adding singleton bank/channel axis...")
        features = features.unsqueeze(1)
    T, C, Y, X = features.shape
    features_flat = features.reshape(T, C, -1)

    if not isinstance(track_masks, torch.Tensor):
        track_masks = torch.as_tensor(track_masks)

    if track_masks.dim() == 2:
        masks_view = track_masks.reshape(1, 1, Y * X)
    elif track_masks.dim() == 3:
        masks_view = track_masks.reshape(T, 1, Y * X)
    elif track_masks.dim() == 4:
        masks_view = track_masks.reshape(T, -1, Y * X)
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D track_masks, got {track_masks.dim()}D.")

    num_masks = int(track_masks.max().item()) + 1
    empty_fill = float("nan") if nan_for_missing else 0.0

    if time_chunk_size is not None and T > time_chunk_size and masks_view.shape[0] == T:
        mean_chunks = []
        std_chunks = []
        for s in range(0, T, time_chunk_size):
            e = min(s + time_chunk_size, T)
            m_c, s_c = scatter_mean_std(
                features_flat[s:e],
                masks_view[s:e],
                dim=-1,
                dim_size=num_masks,
                unbiased=True,
                empty_fill=empty_fill,
            )
            mean_chunks.append(m_c)
            std_chunks.append(s_c)
        cellstreams_mean = torch.cat(mean_chunks, dim=0).permute(2, 1, 0)
        cellstreams_std = torch.cat(std_chunks, dim=0).permute(2, 1, 0)
    else:
        mean_t, std_t = scatter_mean_std(
            features_flat,
            masks_view,
            dim=-1,
            dim_size=num_masks,
            unbiased=True,
            empty_fill=empty_fill,
        )
        cellstreams_mean = mean_t.permute(2, 1, 0)
        cellstreams_std = std_t.permute(2, 1, 0)

    return cellstreams_mean, cellstreams_std
