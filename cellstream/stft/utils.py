"""
cellstream.stft.utils

Block-streamed Short-Time Fourier Transform (STFT) feature extraction and
carrier-locked multi-channel querying for non-stationary microscopy movies.

Biological Concept: Sliding-Window Spectral Tracking
----------------------------------------------------
For multi-hour recordings where cellular oscillation frequencies drift across
cell-cycle phases or pharmacological treatments, `generate_stft_image_cellstreams`
slides a Hann window of length `n_fft` (frequency resolution `df = fs / n_fft`
in `Hz`) in steps of `hop_length` frames across each pixel's trace, optionally
subtracting a rolling baseline of `detrend_window` frames first to remove slow
photobleaching or nuclear accumulation drift.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Mapping, Sequence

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
    data: torch.Tensor,
    min_bin: int = 0,
    max_bin: int = 100,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    carrier_channel: int | None = None,
    channel_outputs: Mapping[int, Sequence[str]] | None = None,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    sampling: Mapping[str, Any] | None = None,
    n_fft: int = 256,
    win_length: int | None = None,
    hop_length: int = 1,
    freq_unit: str = "hz",
    device: str | torch.device | None = None,
    **torch_stft_kwargs: Any,
) -> dict[int, dict[str, torch.Tensor]]:
    """
    Compute Hann-windowed STFT spectrograms on an `(N_pixels, C, T)` pixel batch and
    extract carrier-locked amplitude, normalized amplitude, spectral SNR `z_score`,
    phase (`[-pi, pi]` rad), cross-channel phase difference (`[0, 2*pi)` rad),
    Cartesian lock-in projections, and dominant frequency (`freq` in `Hz`/`mHz`,
    `freq_mhz` always in `mHz`) across `num_filter_banks`.

    Returns
    -------
    dict[int, dict[str, torch.Tensor]]
        Mapping `{channel_idx: {feature_name: tensor_of_shape_(N_pixels, num_filter_banks, T_out)}}`.
    """
    hop_len = max(1, int(hop_length))
    BATCH_SIZE, C, T = data.shape
    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(C)}
    target_device = (
        torch.device(device)
        if device is not None
        else (get_compute_device(use_gpu=True) if use_gpu else data.device)
    )

    raw_window = torch_stft_kwargs.pop("window", None)
    phase_mode = str(torch_stft_kwargs.pop("phase_mode", "dual_phase")).strip().lower()
    if phase_mode == "seat_angle":
        phase_mode = "custom_angle"
    if phase_mode not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    lock_in_smooth_frames = int(torch_stft_kwargs.pop("lock_in_smooth_frames", 3))
    phase_offset_sec = float(torch_stft_kwargs.pop("phase_offset_sec", 0.0))
    phase_offset_rad = float(torch_stft_kwargs.pop("phase_offset_rad", 0.0))
    phase_offset_deg = float(torch_stft_kwargs.pop("phase_offset_deg", 0.0))
    channel_delays_s = torch_stft_kwargs.pop("channel_delays_s", None)
    torch_stft_kwargs.pop("spatial_weight", None)
    if phase_offset_sec != 0.0 and sampling is None:
        raise ValueError("`phase_offset_sec` requires `sampling={'fs': ..., 'N': ...}` to convert seconds to radians.")
    win_len = win_length if win_length is not None else n_fft

    def _make_window(dev: torch.device) -> torch.Tensor:
        """Build or move the STFT Hann taper window onto the active compute device."""
        if raw_window is None:
            return torch.hann_window(win_len, dtype=torch.float32, device=dev)
        return raw_window.to(device=dev, dtype=torch.float32)

    window = _make_window(target_device)

    # Ensure the carrier channel is evaluated first so follower channels can lock onto its ridge
    channels_to_compute: list[int] = []
    if carrier_channel is not None:
        channels_to_compute.append(carrier_channel)
    for ch in channel_outputs.keys():
        if ch not in channels_to_compute:
            channels_to_compute.append(ch)

    def _extract_carrier(twx_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Locate the dominant frequency bin(s), magnitude, and phase across `[min_bin, max_bin)` at each time window."""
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

    # Precompute physical frequency lookup table (Hz or mHz) from sampling rate fs
    freqs_lookup_tensor = None
    if sampling is not None:
        fs = float(sampling["fs"])
        num_bins = (n_fft // 2) + 1
        freqs_lookup = np.linspace(0, fs / 2.0, num_bins, dtype=np.float32)
        if str(freq_unit).lower() == "mhz":
            freqs_lookup = freqs_lookup * 1000.0
        freqs_lookup_tensor = torch.from_numpy(freqs_lookup)

    results: dict[int, dict[str, torch.Tensor]] = {c: {} for c in range(C)}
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

        # Compute full-spectrum amplitude sum and mean/std per time step before slicing to [min_bin:max_bin]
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
                assert global_carrier_amp is not None and global_carrier_freq is not None and global_carrier_phase is not None
                ch_carrier_amp, ch_carrier_freq, ch_carrier_phase = (
                    global_carrier_amp,
                    global_carrier_freq,
                    global_carrier_phase,
                )

            if sampling is not None and freqs_lookup_tensor is not None:
                fl = freqs_lookup_tensor.to(ch_carrier_freq.device)
                ch_carrier_freq_converted = fl[ch_carrier_freq + min_bin]

            # Gather complex STFT coefficients at the instantaneous carrier frequency ridge
            twx_sel = torch.gather(Twx_sub, 1, ch_carrier_freq)
            lock_in_tokens = ("lock_in", "lock_in_phase", "lock_in_x", "lock_in_y")
            has_lock_in = any(tok in returns for tok in lock_in_tokens)
            need_amp = (
                normalize_amplitudes
                or ("amp" in returns)
                or ("carrier_weighted_amp" in returns)
                or ("normalized_amp" in returns)
                or ("normalized_amplitude" in returns)
                or ("z_score" in returns)
                or has_lock_in
            )
            if need_amp:
                ch_p_raw = twx_sel.abs()
                if need_psum and psum is not None:
                    ch_p_norm = ch_p_raw / psum
                ch_p = ch_p_norm if normalize_amplitudes else ch_p_raw

            if ("phase" in returns) or ("phase_difference" in returns) or has_lock_in:
                ch_ph = twx_sel.angle()

            if "phase" in returns:
                results[channel]["phase"] = ch_ph[:, :num_filter_banks, :].cpu()

            # Correct cross-channel phase lags for sequential filter-turret exposure delays (seconds)
            rel_delay_s = 0.0
            if (
                carrier_channel is not None
                and channel_delays_s is not None
                and sampling is not None
                and 0 <= int(channel) < len(channel_delays_s)
                and 0 <= int(carrier_channel) < len(channel_delays_s)
            ):
                rel_delay_s = float(channel_delays_s[int(channel)]) - float(channel_delays_s[int(carrier_channel)])
            eff_offset_sec = phase_offset_sec + rel_delay_s

            if "phase_difference" in returns:
                if carrier_channel is None or ch_carrier_phase is None:
                    results[channel]["phase_difference"] = torch.zeros_like(
                        ch_ph[:, :num_filter_banks, :]
                    ).cpu()
                else:
                    dphi_pd = (ch_ph - ch_carrier_phase)[:, :num_filter_banks, :]
                    if abs(rel_delay_s) > 1e-6:
                        freq_hz_pd = ch_carrier_freq_converted[:, :num_filter_banks, :]
                        if str(freq_unit).lower() == "mhz":
                            freq_hz_pd = freq_hz_pd * 1e-3
                        dphi_pd = dphi_pd - (2.0 * torch.pi * rel_delay_s) * freq_hz_pd
                    results[channel]["phase_difference"] = ((dphi_pd % (2 * torch.pi)).abs()).cpu()

            # Compute instantaneous Cartesian lock-in projections relative to the carrier phase
            if has_lock_in:
                from ..utils import smooth_temporal_1d

                if carrier_channel is None or ch_carrier_phase is None:
                    dphi = torch.zeros_like(ch_ph[:, :num_filter_banks, :])
                else:
                    dphi = (ch_ph - ch_carrier_phase)[:, :num_filter_banks, :]
                    if phase_offset_rad != 0.0:
                        dphi = dphi - phase_offset_rad
                    if abs(eff_offset_sec) > 1e-9:
                        freq_hz_sel = ch_carrier_freq_converted[:, :num_filter_banks, :]
                        if str(freq_unit).lower() == "mhz":
                            freq_hz_sel = freq_hz_sel * 1e-3
                        dphi = dphi - (2.0 * torch.pi * eff_offset_sec) * freq_hz_sel

                amp_b = ch_p[:, :num_filter_banks, :]
                lx = amp_b * torch.cos(dphi)
                ly = amp_b * torch.sin(dphi)

                if "lock_in_x" in returns:
                    results[channel]["lock_in_x"] = lx.cpu()
                if "lock_in_y" in returns:
                    results[channel]["lock_in_y"] = ly.cpu()

                if ("lock_in" in returns) or ("lock_in_phase" in returns):
                    from ..spectral import project_lock_in_phasor

                    lx_s = smooth_temporal_1d(lx, lock_in_smooth_frames)
                    ly_s = smooth_temporal_1d(ly, lock_in_smooth_frames)
                    if "lock_in" in returns:
                        li_val = project_lock_in_phasor(
                            lx_s, ly_s, phase_mode=phase_mode, phase_offset_deg=phase_offset_deg
                        )
                        results[channel]["lock_in"] = li_val.cpu()
                    if "lock_in_phase" in returns:
                        results[channel]["lock_in_phase"] = torch.atan2(ly_s, lx_s).cpu()

            if "amp" in returns:
                results[channel]["amp"] = ch_p[:, :num_filter_banks, :].cpu()
            if "carrier_weighted_amp" in returns:
                results[channel]["carrier_weighted_amp"] = ch_p[:, :num_filter_banks, :].cpu()

            if "normalized_amp" in returns or "normalized_amplitude" in returns:
                if "normalized_amp" in returns:
                    results[channel]["normalized_amp"] = ch_p_norm[:, :num_filter_banks, :].cpu()
                if "normalized_amplitude" in returns:
                    results[channel]["normalized_amplitude"] = ch_p_norm[:, :num_filter_banks, :].cpu()

            if "z_score" in returns and fmean is not None and fstd is not None:
                z = (ch_p - fmean) / fstd
                results[channel]["z_score"] = z[:, :num_filter_banks, :].cpu()

            if "freq" in returns:
                if sampling is not None:
                    results[channel]["freq"] = ch_carrier_freq_converted[:, :num_filter_banks, :].cpu()
                else:
                    results[channel]["freq"] = ch_carrier_freq[:, :num_filter_banks, :].cpu() + min_bin
            if "freq_mhz" in returns:
                if sampling is not None:
                    f_mhz_t = (
                        ch_carrier_freq_converted
                        if str(freq_unit).lower() == "mhz"
                        else (ch_carrier_freq_converted * 1000.0)
                    )
                    results[channel]["freq_mhz"] = f_mhz_t[:, :num_filter_banks, :].cpu()
                else:
                    results[channel]["freq_mhz"] = ch_carrier_freq[:, :num_filter_banks, :].cpu() + min_bin

        del Twx_sub, psum, fmean, fstd

    return results


def _infer_blocks(
    img_shape: Sequence[int],
    use_gpu: bool,
    channel_outputs: Mapping[int, Sequence[str]],
    buffer_fraction: float = 0.5,
    n_fft: int = 256,
    hop_length: int = 1,
    **torch_stft_kwargs: Any,
) -> int:
    """Estimate the number of spatial pixel blocks required to keep STFT spectrogram buffers within free memory."""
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
    num_blocks = max(1.0, num_blocks)

    return int(np.ceil(num_blocks))


def generate_stft_image_cellstreams(
    img: Any,
    n_fft: int = 256,
    min_bin: int = 0,
    max_bin: int = 100,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    blocks: int | str = 10,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    downsample_by: float | None = None,
    normalize_histogram: bool = True,
    mean_center: bool = False,
    carrier_channel: int | None = None,
    channel_names: Sequence[str] | str | None = None,
    channel_outputs: Mapping[int, Sequence[str]] | None = None,
    sampling: Mapping[str, Any] | None = None,
    return_timeseries: bool = False,
    hop_length: int = 1,
    detrend_window: int | None = None,
    freq_unit: str = "hz",
    device: str | torch.device | None = None,
    **torch_stft_kwargs: Any,
) -> dict[Any, Any]:
    """
    Compute block-streamed Short-Time Fourier Transform (STFT) feature movies
    `(T_out, num_filter_banks, Y, X)` across a `(T, Y, X)` or `(T, C, Y, X)`
    microscopy recording.

    Parameters
    ----------
    img : Any
        Input array, tensor, or stream normalized to `(T, C, Y, X)`.
    n_fft : int, default 256
        Sliding STFT window length in frames (sets frequency bin spacing `df = fs / n_fft`).
    hop_length : int, default 1
        Temporal step size in frames (`1` retains full frame-rate temporal resolution).
    detrend_window : int or None, default None
        Optional reflection-padded rolling-mean width (in frames) subtracted per pixel
        before STFT to remove slow photobleaching or baseline drift.
    freq_unit : {'hz', 'mhz'}, default 'hz'
        Physical unit for output `'freq'` maps (`Hz` or `mHz`).
    return_timeseries : bool, default False
        If True, includes the preprocessed `(T, C, Y, X)` movie under `'timeseries'`.
    **torch_stft_kwargs : Any
        Additional options forwarded to `query_stft_block` / `torch.stft`.

    Returns
    -------
    dict[Any, Any]
        Mapping of channel keys (indices or `channel_names`) to `{feature: (T_out, B, Y, X)}`
        tensors, plus `'_attrs'` provenance and timing metadata (`dt_s`, `effective_dt_s` in `s`).
    """
    progress_cb = torch_stft_kwargs.pop("progress_cb", None)
    rich_progress = torch_stft_kwargs.pop("rich_progress", None)
    torch_stft_kwargs.pop("rich_sub_task", None)
    metadata_arg = torch_stft_kwargs.pop("metadata", None)
    acq_meta_arg = torch_stft_kwargs.pop("acquisition_metadata", None)
    dt_s_arg = torch_stft_kwargs.pop("dt_s", None)
    min_freq_mhz = torch_stft_kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = torch_stft_kwargs.pop("max_freq_mhz", None)
    z_policy = torch_stft_kwargs.pop("z_policy", "max")
    compensate_channel_delays = bool(torch_stft_kwargs.pop("compensate_channel_delays", True))
    explicit_delays = torch_stft_kwargs.pop("channel_delays_s", None)
    lock_in_smooth_px = max(0.0, float(torch_stft_kwargs.pop("lock_in_smooth_px", 0.0) or 0.0))
    hop_len = max(1, int(hop_length))
    use_gpu_eff = (torch.device(device).type in ("cuda", "mps")) if device is not None else bool(use_gpu)

    if downsample_by is not None and 0.999 <= float(downsample_by) <= 1.001:
        downsample_by = None

    from ..tensor import attach_metadata, resolve_image_and_metadata, sampling_from_metadata

    raw_img, resolved_meta, already_ds = resolve_image_and_metadata(
        img,
        metadata=metadata_arg,
        acquisition_metadata=acq_meta_arg,
        downsample_by=downsample_by,
        z_policy=z_policy,
        keep_dtype=(downsample_by is None and not return_timeseries),
    )
    eff_ds = None if already_ds else downsample_by

    use_compact_stft = (eff_ds is None) and (not return_timeseries)
    if use_compact_stft:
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

    sampling = sampling_from_metadata(resolved_meta, int(src.shape[0]), dt_s=dt_s_arg, sampling=sampling)
    if resolved_meta is not None:
        resolved_meta.sizes["T"] = int(src.shape[0])
        resolved_meta.sizes["C"] = int(src.shape[1])
        resolved_meta.sizes["Y"] = int(src.shape[2])
        resolved_meta.sizes["X"] = int(src.shape[3])

    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(int(src.shape[1]))}

    # Translate physical frequency bounds (mHz) into discrete STFT bin indices for window length n_fft
    if min_freq_mhz is not None or max_freq_mhz is not None:
        if sampling is None:
            raise ValueError(
                "`min_freq_mhz` / `max_freq_mhz` requires timing metadata (from `load_image` / `open_stream`), "
                "`dt_s`, or `sampling={'fs': ..., 'N': ...}`."
            )
        from ..metadata import freq_mhz_to_fft_bins

        lo_b, hi_b = freq_mhz_to_fft_bins(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=int(n_fft),
        )
        if min_freq_mhz is not None and min_bin == 0:
            min_bin = int(lo_b)
        if max_freq_mhz is not None and hi_b is not None:
            max_bin = int(hi_b)

    eff_channel_delays = explicit_delays
    if eff_channel_delays is None and compensate_channel_delays and resolved_meta is not None and resolved_meta.channel_delays_s:
        if any(abs(float(d)) > 1e-6 for d in resolved_meta.channel_delays_s):
            eff_channel_delays = list(resolved_meta.channel_delays_s)
    if eff_channel_delays is not None:
        torch_stft_kwargs["channel_delays_s"] = eff_channel_delays

    if isinstance(channel_names, str) and channel_names.strip().lower() == "auto":
        if resolved_meta is not None and len(resolved_meta.channel_names) == int(src.shape[1]):
            resolved_ch_names: Sequence[str] | None = list(resolved_meta.channel_names)
        else:
            resolved_ch_names = None
    else:
        resolved_ch_names = channel_names

    # Preprocess full movie up front or defer per-frame normalization/detrending into compact pixel blocks
    if not use_compact_stft:
        if normalize_histogram is not False:
            logger.info("Performing histogram normalization on image ...")
            src = norm_hist(src)

        if detrend_window is not None and int(detrend_window) >= 3:
            # Subtract reflection-padded rolling baseline to remove slow photobleaching drift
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
        preprocessed_timeseries: Any = src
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
        n_blocks = _infer_blocks(
            src.shape,
            use_gpu=use_gpu_eff,
            channel_outputs=channel_outputs,
            n_fft=n_fft,
            hop_length=hop_len,
            **torch_stft_kwargs,
        )
        logger.info(f"Automatically determined block size: {n_blocks}")
    else:
        n_blocks = int(blocks)

    T, C, X, Y = src.shape
    if hop_len == 1:
        T_out = T
    else:
        win_len = torch_stft_kwargs.get("win_length", None)
        dummy_w = torch.hann_window(win_len if win_len is not None else n_fft)
        T_out = int(torch.stft(torch.zeros(T), n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=dummy_w, center=True, pad_mode="reflect", return_complex=True).shape[-1])
    src_flat = src.reshape(T, C, X * Y)

    # When spatial lock-in smoothing is requested, temporarily retain Cartesian (lock_in_x, lock_in_y)
    # so unweighted 2D Gaussian smoothing can run after reassembling (T_out, B, Y, X).
    exec_channel_outputs: dict[int, list[str]] = {int(c): list(v) for c, v in channel_outputs.items()}
    temp_spatial_keys: dict[int, list[str]] = {}
    if lock_in_smooth_px > 0.0:
        for c_i, feats_i in list(exec_channel_outputs.items()):
            if "lock_in" in feats_i or "lock_in_phase" in feats_i:
                for req_k in ("lock_in_x", "lock_in_y"):
                    if req_k not in feats_i:
                        feats_i.append(req_k)
                        temp_spatial_keys.setdefault(c_i, []).append(req_k)

    logger.info("Pre-allocating output arrays...")
    final: dict[int, dict[str, torch.Tensor]] = {c: {} for c in exec_channel_outputs}
    for c in exec_channel_outputs:
        for k in exec_channel_outputs[c]:
            final[c][k] = torch.zeros((X * Y, num_filter_banks, T_out), dtype=torch.float32)

    # Partition flattened pixels into balanced blocks so peak spectrogram memory stays bounded
    total_pixels = X * Y
    n_blocks = min(n_blocks, total_pixels)
    block_size = total_pixels // n_blocks
    remainder = total_pixels % n_blocks

    logger.info("Generating STFT cellstreams")
    cursor = 0
    is_src_tensor = isinstance(src_flat, torch.Tensor)

    for b in tqdm(range(n_blocks), desc="STFT Blocks", leave=False, dynamic_ncols=True, disable=(rich_progress is not None)):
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
            channel_outputs=exec_channel_outputs,
            use_gpu=use_gpu_eff,
            bank_method=bank_method,
            sampling=sampling,
            n_fft=n_fft,
            hop_length=hop_len,
            freq_unit=freq_unit,
            device=device,
            **torch_stft_kwargs,
        )
        for c in exec_channel_outputs:
            for k in exec_channel_outputs[c]:
                val = block_result[c][k]  # (this_block_size, num_filter_banks, T_out)
                final[c][k][cursor:end] = val
        cursor = end
        if progress_cb is not None:
            progress_cb(b + 1, n_blocks)

    # Reshape flattened pixel outputs back into 4D (T_out, num_filter_banks, Y, X) feature movies
    for c in exec_channel_outputs:
        for k in exec_channel_outputs[c]:
            final[c][k] = (
                final[c][k].permute(2, 1, 0).reshape(T_out, num_filter_banks, X, Y)
            )

    # Apply optional unweighted 2D Gaussian smoothing to Cartesian (X, Y) before projecting
    # pixel-level lock_in and lock_in_phase while keeping raw lock_in_x / lock_in_y unsmoothed for mask pooling.
    if lock_in_smooth_px > 0.0:
        from ..spectral import project_lock_in_phasor, smooth_spatial_lock_in_xy
        from ..utils import smooth_temporal_1d

        li_sm_frames = int(torch_stft_kwargs.get("lock_in_smooth_frames", 3))
        pm_eff = str(torch_stft_kwargs.get("phase_mode", "dual_phase"))
        po_deg_eff = float(torch_stft_kwargs.get("phase_offset_deg", 0.0))
        for c, feats_c in channel_outputs.items():
            if ("lock_in" in feats_c or "lock_in_phase" in feats_c) and "lock_in_x" in final[c] and "lock_in_y" in final[c]:
                lx_t = smooth_temporal_1d(final[c]["lock_in_x"].permute(2, 3, 1, 0), li_sm_frames).permute(3, 2, 0, 1)
                ly_t = smooth_temporal_1d(final[c]["lock_in_y"].permute(2, 3, 1, 0), li_sm_frames).permute(3, 2, 0, 1)
                lx_s, ly_s, _ = smooth_spatial_lock_in_xy(
                    lx_t, ly_t, sigma_px=lock_in_smooth_px, weights=None
                )
                if "lock_in" in feats_c:
                    final[c]["lock_in"] = project_lock_in_phasor(
                        lx_s, ly_s, phase_mode=pm_eff, phase_offset_deg=po_deg_eff
                    )
                if "lock_in_phase" in feats_c:
                    final[c]["lock_in_phase"] = torch.atan2(ly_s, lx_s)
        for c_tmp, t_keys in temp_spatial_keys.items():
            if c_tmp in final:
                for tk in t_keys:
                    final[c_tmp].pop(tk, None)
                if c_tmp not in channel_outputs and not final[c_tmp]:
                    final.pop(c_tmp, None)

    if resolved_ch_names is not None:
        result: dict[Any, Any] = {resolved_ch_names[idx]: outdict for idx, outdict in final.items()}
    else:
        result = dict(final)

    if return_timeseries:
        result["timeseries"] = (
            attach_metadata(preprocessed_timeseries, resolved_meta, copy_metadata=False)
            if (resolved_meta is not None and isinstance(preprocessed_timeseries, torch.Tensor))
            else preprocessed_timeseries
        )

    attrs: dict[str, Any] = {
        "n_fft": n_fft,
        "hop_length": hop_len,
        "detrend_window": detrend_window,
        "freq_unit": freq_unit,
        "min_bin": min_bin,
        "max_bin": max_bin,
        "num_filter_banks": num_filter_banks,
        "normalize_amplitudes": normalize_amplitudes,
        "blocks": n_blocks,
        "use_gpu": use_gpu,
        "bank_method": bank_method,
        "downsample_by": downsample_by,
        "normalize_histogram": normalize_histogram,
        "mean_center": mean_center,
        "carrier_channel": carrier_channel,
        "channel_names": resolved_ch_names,
        "channel_outputs": channel_outputs,
        "sampling": sampling,
        "return_timeseries": return_timeseries,
        "output_T": T_out,
        "channel_delays_compensated": bool(eff_channel_delays is not None and sampling is not None),
    }
    if min_freq_mhz is not None:
        attrs["min_freq_mhz"] = float(min_freq_mhz)
    if max_freq_mhz is not None:
        attrs["max_freq_mhz"] = float(max_freq_mhz)
    if sampling is not None and sampling.get("fs"):
        attrs["fs_hz"] = float(sampling["fs"])
        attrs["dt_s"] = 1.0 / float(sampling["fs"])
        attrs["effective_dt_s"] = float(hop_len) / float(sampling["fs"])
    if resolved_meta is not None:
        out_meta = resolved_meta.transformed(t_stride=hop_len, z_reduced=True) if hop_len > 1 else resolved_meta
        out_meta.sizes["T"] = int(T_out)
        attrs["acquisition"] = out_meta.to_dict()
    attrs["lock_in_smooth_px"] = float(lock_in_smooth_px)
    for k, v in torch_stft_kwargs.items():
        attrs[k] = v

    result["_attrs"] = attrs
    return result


def extract_stft_cellstreams(
    features: torch.Tensor | np.ndarray,
    track_masks: torch.Tensor | np.ndarray,
    nan_for_missing: bool = False,
    time_chunk_size: int = 64,
    weights: torch.Tensor | np.ndarray | None = None,
    circular: bool = False,
    circular_wrap: str = "signed",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate per-pixel STFT feature movies `(T_out, B, Y, X)` into single-cell
    trajectories `(num_masks, B, T_out)` of spatial mean and standard deviation using
    2D static `(Y, X)` or 3D tracked `(T_out, Y, X)` integer masks (label `0` is
    background). Supports optional carrier amplitude weights and circular radian
    statistics (`circular=True`).
    """
    from ..cwt.utils import extract_cwt_cellstreams

    return extract_cwt_cellstreams(
        features,
        track_masks,
        nan_for_missing=nan_for_missing,
        time_chunk_size=time_chunk_size,
        weights=weights,
        circular=circular,
        circular_wrap=circular_wrap,
    )


def extract_stft_lock_in_cellstreams(
    lock_in_x: torch.Tensor | np.ndarray,
    lock_in_y: torch.Tensor | np.ndarray,
    track_masks: torch.Tensor | np.ndarray,
    carrier_amp: torch.Tensor | np.ndarray | None = None,
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    spatial_weight: str = "carrier",
    lock_in_smooth_frames: int = 3,
    nan_for_missing: bool = False,
    time_chunk_size: int = 64,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """
    Aggregate pixelwise STFT Cartesian lock-in components `(lock_in_x, lock_in_y)` of
    shape `(T_out, B, Y, X)` into carrier-weighted single-cell lock-in trajectories
    `(num_masks, B, T_out)` for `'lock_in'`, `'lock_in_phase'` (radians), `'lock_in_x'`,
    and `'lock_in_y'`.
    """
    from ..cwt.utils import extract_lock_in_cellstreams

    return extract_lock_in_cellstreams(
        lock_in_x,
        lock_in_y,
        track_masks,
        carrier_amp=carrier_amp,
        phase_mode=phase_mode,
        phase_offset_deg=phase_offset_deg,
        spatial_weight=spatial_weight,
        lock_in_smooth_frames=lock_in_smooth_frames,
        nan_for_missing=nan_for_missing,
        time_chunk_size=time_chunk_size,
    )
