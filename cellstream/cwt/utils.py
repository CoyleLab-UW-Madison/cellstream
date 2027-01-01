"""
cellstream.cwt.utils

Block-streamed Continuous Wavelet Transform (CWT) feature extraction and
carrier-locked multi-channel querying for microscopy movies.

Biological Concept: Carrier-Locked Filter Banks
-----------------------------------------------
In multi-channel live-cell experiments (for example, an oscillatory reference
protein in Channel 0 and a downstream signaling reporter in Channel 1),
`query_cwt_block` locates the dominant instantaneous oscillation ridge at every
pixel and timepoint within `[min_scale, max_scale]` of `carrier_channel`:
  - `bank_method="max_pool"`: Partitions `[min_scale, max_scale]` into
    `num_filter_banks` subbands and takes the peak scale within each subband.
  - `bank_method="sort"`: Selects the top `num_filter_banks` highest-amplitude
    scales across the entire `[min_scale, max_scale]` range.
    (For `num_filter_banks=1`, both methods pick the single strongest carrier peak.)

All requested channels are then evaluated at those exact carrier scales so
cross-channel amplitude, z-score, and phase difference (`[0, 2*pi)` radians)
are measured at a matched instantaneous frequency.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from tqdm.auto import tqdm

from ..analysis import extract_single_cell_data
from ..utils import downsample, normalize_dims, normalize_histogram as norm_hist
from .engine import cwt_subband_and_stats, p2up, process_scales, scale_to_freq

logger = logging.getLogger(__name__)


def _select_cwt_device(use_gpu: bool, fallback_device: torch.device) -> torch.device:
    """Resolve the execution device (`cuda`, `mps`, or `fallback_device`) for block CWT evaluation."""
    if not use_gpu:
        return fallback_device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return fallback_device


def query_cwt_block(
    data: torch.Tensor,
    min_scale: int = 80,
    max_scale: int = 180,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    carrier_channel: Optional[int] = None,
    channel_outputs: Optional[Dict[int, Sequence[str]]] = None,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    sampling: Optional[Dict[str, Any]] = None,
    freqs_lookup: Optional[Union[np.ndarray, torch.Tensor]] = None,
    freq_unit: str = "hz",
    fg_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    detrend: Optional[str] = None,
    detrend_window: Optional[int] = None,
    detrend_window_s: Optional[Union[float, str]] = None,
    savgol_polyorder: int = 2,
    device: Optional[Union[str, torch.device]] = None,
    **cwt_kwargs: Any,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Evaluate Continuous Wavelet Transform features and optional carrier-locked
    demodulation on a block of pixel fluorescence traces.

    Args:
        data: Pixel trace tensor of shape `(N, C, T)` (`N` pixels, `C` channels, `T` frames).
        min_scale: Lower CWT scale index bounding the biological frequency passband.
        max_scale: Upper CWT scale index bounding the biological frequency passband.
        num_filter_banks: Number of dominant oscillatory subband ridges to extract.
        normalize_amplitudes: Divide subband amplitude by total broadband CWT amplitude.
        carrier_channel: Optional reference oscillator channel index (`0..C-1`) used
            to lock instantaneous scale and phase across all other channels.
        channel_outputs: Mapping `{channel_idx: [feature_names, ...]}` requesting any of
            `"amp"`, `"freq"`, `"phase"` (`[-pi, pi]` rad), `"phase_difference"` (`[0, 2*pi)` rad),
            `"z_score"`, `"normalized_amp"`, `"lock_in"`, `"lock_in_phase"`, `"lock_in_x"`,
            `"lock_in_y"`, `"lock_in_coupling_pct"`.
        use_gpu: Evaluate FFT filter banks on CUDA or Apple MPS when available.
        bank_method: Ridge selection policy across `[min_scale, max_scale]`:
            `"max_pool"` partitions scales into `num_filter_banks` subbands;
            `"sort"` selects the top `num_filter_banks` amplitude peaks globally.
        sampling: Optional timing dictionary `{"fs": fs_hz, "N": n_frames}` for physical
            frequency conversion (`Hz` or `mHz`) and sequential channel-delay compensation (`s`).
        freqs_lookup: Optional precomputed 1D scale-to-frequency lookup table.
        freq_unit: Physical frequency unit when `sampling` is provided (`"hz"` or `"mhz"`).
        fg_mask: Optional boolean/integer foreground mask of length `N` (or flattenable to `N`).
            When supplied, evaluates CWT strictly on foreground pixels (`fg_mask > 0`) and fills
            background slots with zeros.
        detrend: Optional per-trace pre-CWT baseline removal (`None`, `"mean"`, `"linear"`, or
            `"savgol"`). `"savgol"` subtracts a quadratic (`savgol_polyorder`) Savitzky-Golay
            slow baseline (`mode='interp'`), eliminating `padtype='reflect'` photobleaching cusps.
        detrend_window: Explicit Savitzky-Golay window length in frames when `detrend="savgol"`.
        detrend_window_s: Physical Savitzky-Golay window duration in seconds (or `"auto"`).
        savgol_polyorder: Polynomial degree for `detrend="savgol"` (default `2`).
        **cwt_kwargs: Wavelet and lock-in parameters (`wavelet`, `scales`, `nv`, `l1_norm`,
            `padtype`, `batch_chunk`, `phase_mode`, `lock_in_smooth_frames`, `phase_offset_deg`).

    Returns:
        Nested dictionary `{channel_idx: {feature_name: tensor}}` where each feature tensor
        has shape `(N, num_filter_banks, T)` on CPU.
    """
    cwt_kwargs.pop("show_progress", None)

    # Prepare shapes
    BATCH_SIZE, C, T = data.shape
    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(C)}
    if fg_mask is not None:
        fg_t = fg_mask if isinstance(fg_mask, torch.Tensor) else torch.as_tensor(np.asarray(fg_mask))
        fg_bool = (fg_t.reshape(-1) > 0).cpu()
        if int(fg_bool.numel()) != BATCH_SIZE:
            raise ValueError(
                f"`fg_mask` has {fg_bool.numel()} elements, expected N={BATCH_SIZE} matching `data.shape[0]`."
            )
        fg_idx = torch.where(fg_bool)[0]
        if int(fg_idx.numel()) < BATCH_SIZE:
            masked_results: Dict[int, Dict[str, torch.Tensor]] = {c: {} for c in range(C)}
            if int(fg_idx.numel()) == 0:
                for ch_k, outs_k in channel_outputs.items():
                    if 0 <= int(ch_k) < C:
                        for fk in outs_k:
                            dt_out = torch.long if (fk in ("freq", "freq_mhz") and sampling is None) else torch.float32
                            masked_results[int(ch_k)][fk] = torch.zeros(
                                (BATCH_SIZE, num_filter_banks, T), dtype=dt_out
                            )
                return masked_results

            sub_res = query_cwt_block(
                data[fg_idx.to(data.device)],
                min_scale=min_scale,
                max_scale=max_scale,
                num_filter_banks=num_filter_banks,
                normalize_amplitudes=normalize_amplitudes,
                carrier_channel=carrier_channel,
                channel_outputs=channel_outputs,
                use_gpu=use_gpu,
                bank_method=bank_method,
                sampling=sampling,
                freqs_lookup=freqs_lookup,
                freq_unit=freq_unit,
                fg_mask=None,
                detrend=detrend,
                detrend_window=detrend_window,
                detrend_window_s=detrend_window_s,
                savgol_polyorder=savgol_polyorder,
                device=device,
                **cwt_kwargs,
            )
            for ch_k, ch_d in sub_res.items():
                for fk, f_val in ch_d.items():
                    buf = torch.zeros((BATCH_SIZE, num_filter_banks, T), dtype=f_val.dtype)
                    buf[fg_idx] = f_val
                    masked_results.setdefault(ch_k, {})[fk] = buf
            return masked_results

    target_device = (
        torch.device(device)
        if device is not None
        else _select_cwt_device(bool(use_gpu), data.device)
    )
    detrend_mode = str(detrend).strip().lower() if detrend is not None else "none"
    if detrend_mode not in ("none", "", "false", "mean", "linear", "savgol"):
        raise ValueError(
            f"Unsupported CWT detrend='{detrend}'. Expected None, 'mean', 'linear', or 'savgol'."
        )
    savgol_win_frames: Optional[int] = None
    if detrend_mode == "savgol":
        from ..utils import resolve_savgol_window_frames

        dt_eff = (
            1.0 / float(sampling["fs"])
            if (sampling is not None and sampling.get("fs") and float(sampling["fs"]) > 0.0)
            else cwt_kwargs.get("dt_s")
        )
        savgol_win_frames = resolve_savgol_window_frames(
            T,
            detrend_window=detrend_window,
            detrend_window_s=detrend_window_s,
            dt_s=dt_eff,
            min_freq_mhz=cwt_kwargs.get("min_freq_mhz"),
            polyorder=savgol_polyorder,
        )

    wavelet = cwt_kwargs.get("wavelet", "gmw")
    scales_spec = cwt_kwargs.get("scales", "log-piecewise")
    nv_val = cwt_kwargs.get("nv", 32)
    l1_norm = cwt_kwargs.get("l1_norm", True)
    padtype = cwt_kwargs.get("padtype", "reflect")
    batch_chunk = cwt_kwargs.get("batch_chunk", 512)
    phase_mode = str(cwt_kwargs.get("phase_mode", "dual_phase")).strip().lower()
    if phase_mode == "seat_angle":
        phase_mode = "custom_angle"
    if phase_mode not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    lock_in_smooth_frames = int(cwt_kwargs.get("lock_in_smooth_frames", 5))
    phase_offset_sec = float(cwt_kwargs.get("phase_offset_sec", 0.0))
    phase_offset_rad = float(cwt_kwargs.get("phase_offset_rad", 0.0))
    phase_offset_deg = float(cwt_kwargs.get("phase_offset_deg", 0.0))
    channel_delays_s = cwt_kwargs.get("channel_delays_s", None)
    if phase_offset_sec != 0.0 and sampling is None:
        raise ValueError("`phase_offset_sec` requires `sampling={'fs': ..., 'N': ...}` to convert seconds to radians.")

    channels_to_compute = []
    if carrier_channel is not None:
        channels_to_compute.append(carrier_channel)
    for ch in channel_outputs.keys():
        if ch not in channels_to_compute:
            channels_to_compute.append(ch)

    def _compute_channel_subband(
        channel: int,
    ) -> Tuple[
        torch.Tensor,
        np.ndarray,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Evaluate the complex CWT subband `[min_scale, max_scale]` and optional broadband stats for `channel`."""
        nonlocal target_device
        returns_ch = channel_outputs.get(channel, ())
        need_power_sum = bool(
            normalize_amplitudes
            or ("normalized_amp" in returns_ch)
            or ("normalized_amplitude" in returns_ch)
        )
        need_mean_std = bool("z_score" in returns_ch)

        ch_in = data[:, channel, :].to(device=target_device, dtype=torch.float32)
        if detrend_mode == "savgol" and savgol_win_frames is not None:
            from ..utils import savgol_detrend_1d

            ch_in = savgol_detrend_1d(ch_in, window_frames=savgol_win_frames, polyorder=savgol_polyorder, dim=-1)
        elif detrend_mode == "linear":
            from ..spectral import orthonormal_poly_detrend

            ch_in = orthonormal_poly_detrend(ch_in.T, degree=1).T.contiguous()
        elif detrend_mode == "mean":
            ch_in = ch_in - ch_in.mean(dim=-1, keepdim=True)
        try:
            return cwt_subband_and_stats(
                ch_in,
                min_scale=min_scale,
                max_scale=max_scale,
                need_power_sum=need_power_sum,
                need_mean_std=need_mean_std,
                wavelet=wavelet,
                scales=scales_spec,
                nv=nv_val,
                l1_norm=l1_norm,
                padtype=padtype,
                batch_chunk=batch_chunk,
            )
        except (NotImplementedError, RuntimeError):
            if target_device.type == "mps":
                warnings.warn("MPS backend lacked a CWT FFT kernel; falling back to CPU.")
                target_device = torch.device("cpu")
                ch_in = data[:, channel, :].to(device=target_device, dtype=torch.float32)
                return cwt_subband_and_stats(
                    ch_in,
                    min_scale=min_scale,
                    max_scale=max_scale,
                    need_power_sum=need_power_sum,
                    need_mean_std=need_mean_std,
                    wavelet=wavelet,
                    scales=scales_spec,
                    nv=nv_val,
                    l1_norm=l1_norm,
                    padtype=padtype,
                    batch_chunk=batch_chunk,
                )
            raise

    def _extract_carrier(
        twx_sub: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Locate `(amp, scale_idx, phase)` along the dominant oscillatory ridge(s) of `twx_sub`."""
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

    results = {c: {} for c in range(C)}
    scale_offset = max(0, int(min_scale))

    freqs_lookup_tensor = None
    if sampling is not None:
        if freqs_lookup is None:
            fs = sampling["fs"]
            N = sampling["N"]
            scales_grid = process_scales(scales_spec, N=T, wavelet=wavelet, nv=nv_val)
            freqs_lookup = scale_to_freq(scales_grid, wavelet=wavelet, N=N, fs=fs, padtype=padtype).astype("float32")
            if str(freq_unit).lower() == "mhz":
                freqs_lookup = freqs_lookup * 1000.0

        if isinstance(freqs_lookup, np.ndarray):
            freqs_lookup_tensor = torch.from_numpy(freqs_lookup)
        else:
            freqs_lookup_tensor = freqs_lookup

    global_carrier_amp, global_carrier_freq, global_carrier_phase = None, None, None

    for channel in channels_to_compute:
        twx_sub, _, psum, fmean, fstd = _compute_channel_subband(channel)

        if carrier_channel is not None and channel == carrier_channel:
            global_carrier_amp, global_carrier_freq, global_carrier_phase = _extract_carrier(twx_sub)

        if channel in channel_outputs:
            returns = channel_outputs[channel]
            if carrier_channel is None:
                ch_carrier_amp, ch_carrier_freq, ch_carrier_phase = _extract_carrier(twx_sub)
            else:
                ch_carrier_amp, ch_carrier_freq, ch_carrier_phase = (
                    global_carrier_amp,
                    global_carrier_freq,
                    global_carrier_phase,
                )

            if sampling is not None:
                fl = freqs_lookup_tensor.to(ch_carrier_freq.device)
                ch_carrier_freq_converted = fl[ch_carrier_freq + scale_offset]

            # Sample this channel's complex CWT at the exact instantaneous scale ridge
            # selected by the carrier channel (carrier-locked demodulation).
            twx_sel = torch.gather(twx_sub, 1, ch_carrier_freq)

            lock_in_tokens = ("lock_in", "lock_in_phase", "lock_in_x", "lock_in_y", "lock_in_coupling_pct")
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
                if normalize_amplitudes or ("normalized_amp" in returns) or ("normalized_amplitude" in returns):
                    ch_p_norm = ch_p_raw / psum
                ch_p = ch_p_norm if normalize_amplitudes else ch_p_raw

            if ("phase" in returns) or ("phase_difference" in returns) or has_lock_in:
                ch_ph = twx_sel.angle()

            if "phase" in returns:
                results[channel]["phase"] = ch_ph[:, :num_filter_banks, :].cpu()

            # Subtract sequential multi-channel camera/filter-wheel delay so hardware acquisition
            # offset does not masquerade as a biological signaling phase lag.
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
                if carrier_channel is None:
                    results[channel]["phase_difference"] = torch.zeros_like(
                        ch_ph[:, :num_filter_banks, :]
                    ).cpu()
                else:
                    # Wrap phase difference to [0, 2*pi); circular statistics are used automatically
                    # by `extract_cwt_cellstreams(..., circular=True)` when aggregating over masks.
                    dphi_pd = (ch_ph - ch_carrier_phase)[:, :num_filter_banks, :]
                    if abs(rel_delay_s) > 1e-6:
                        freq_hz_pd = ch_carrier_freq_converted[:, :num_filter_banks, :]
                        if str(freq_unit).lower() == "mhz":
                            freq_hz_pd = freq_hz_pd * 1e-3
                        dphi_pd = dphi_pd - (2.0 * torch.pi * rel_delay_s) * freq_hz_pd
                    results[channel]["phase_difference"] = (dphi_pd % (2 * torch.pi)).cpu()

            if has_lock_in:
                from ..utils import smooth_temporal_1d

                if carrier_channel is None:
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

                # Project carrier-locked amplitude onto in-phase (cos) and quadrature (sin) axes
                # relative to the carrier wave so random-phase shot noise cancels upon spatial/temporal averaging.
                amp_b = ch_p[:, :num_filter_banks, :]
                lx = amp_b * torch.cos(dphi)
                ly = amp_b * torch.sin(dphi)

                if "lock_in_x" in returns:
                    results[channel]["lock_in_x"] = lx.cpu()
                if "lock_in_y" in returns:
                    results[channel]["lock_in_y"] = ly.cpu()

                if ("lock_in" in returns) or ("lock_in_phase" in returns) or ("lock_in_coupling_pct" in returns):
                    from ..spectral import project_lock_in_phasor

                    lx_s = smooth_temporal_1d(lx, lock_in_smooth_frames)
                    ly_s = smooth_temporal_1d(ly, lock_in_smooth_frames)
                    if ("lock_in" in returns) or ("lock_in_coupling_pct" in returns):
                        li_val = project_lock_in_phasor(
                            lx_s, ly_s, phase_mode=phase_mode, phase_offset_deg=phase_offset_deg
                        )
                        if "lock_in" in returns:
                            results[channel]["lock_in"] = li_val.cpu()
                        if "lock_in_coupling_pct" in returns:
                            car_denom = smooth_temporal_1d(
                                ch_carrier_amp[:, :num_filter_banks, :], lock_in_smooth_frames
                            ).clamp(min=1e-6)
                            results[channel]["lock_in_coupling_pct"] = (100.0 * li_val / car_denom).cpu()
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

            if "z_score" in returns:
                z = (ch_p - fmean) / fstd
                results[channel]["z_score"] = z[:, :num_filter_banks, :].cpu()

            if "freq" in returns:
                if sampling is not None:
                    results[channel]["freq"] = ch_carrier_freq_converted[:, :num_filter_banks, :].cpu()
                else:
                    results[channel]["freq"] = ch_carrier_freq[:, :num_filter_banks, :].cpu() + scale_offset
            if "freq_mhz" in returns:
                if sampling is not None:
                    f_mhz_t = (
                        ch_carrier_freq_converted
                        if str(freq_unit).lower() == "mhz"
                        else (ch_carrier_freq_converted * 1000.0)
                    )
                    results[channel]["freq_mhz"] = f_mhz_t[:, :num_filter_banks, :].cpu()
                else:
                    results[channel]["freq_mhz"] = ch_carrier_freq[:, :num_filter_banks, :].cpu() + scale_offset

        del twx_sub, psum, fmean, fstd

    return results

def _infer_blocks(
    img_shape: Sequence[int],
    use_gpu: bool,
    channel_outputs: Dict[int, Sequence[str]],
    buffer_fraction: float = 0.5,
    min_scale: Optional[int] = None,
    max_scale: Optional[int] = None,
    active_pixels: Optional[int] = None,
    **cwt_kwargs: Any,
) -> int:
    """
    Estimate the number of spatial pixel blocks required to evaluate CWT features
    within `buffer_fraction` of available GPU VRAM or system RAM.
    """
    T, C, X, Y = img_shape
    total_pixels = max(1, int(active_pixels)) if active_pixels is not None else (X * Y)

    if use_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "mem_get_info"):
            available_mem, _ = torch.cuda.mem_get_info(0)
        else:
            total_mem = torch.cuda.get_device_properties(0).total_memory
            available_mem = total_mem - torch.cuda.memory_allocated(0)
        mem_to_use = available_mem * buffer_fraction
    else:
        try:
            import psutil
            available_mem = psutil.virtual_memory().available
            mem_to_use = available_mem * buffer_fraction
        except ImportError:
            warnings.warn(
                "psutil not found. Cannot infer block size for CPU. "
                "Please install psutil (`pip install psutil`) for this feature, "
                "or specify `blocks` manually. Falling back to default block size of 10."
            )
            return 10

    cwt_kwargs.pop("show_progress", None)
    wavelet = cwt_kwargs.get("wavelet", "gmw")
    scales_spec = cwt_kwargs.get("scales", "log-piecewise")
    nv_val = cwt_kwargs.get("nv", 32)
    scales = process_scales(scales_spec, N=T, wavelet=wavelet, nv=nv_val)
    num_scales = len(scales)
    if min_scale is not None and max_scale is not None:
        sub_scales = max(1, min(int(max_scale), num_scales) - max(0, int(min_scale)))
    else:
        sub_scales = num_scales

    padded_T = p2up(T)[0]
    batch_chunk = int(cwt_kwargs.get("batch_chunk", 512))
    # Fixed sub-chunk FFT workspace inside `cwt_subband_and_stats`
    chunk_workspace_bytes = batch_chunk * num_scales * padded_T * 8 * 2
    usable_mem = max(mem_to_use - chunk_workspace_bytes, 64 * 1024 * 1024)

    # Single-channel streaming holds one channel's complex64 `twx_sub` (8B) + carrier abs/pool workspace (16B)
    total_mem_per_pixel = sub_scales * T * 24

    max_pixels_in_block = usable_mem / (total_mem_per_pixel + 1e-9)
    if use_gpu and T > 1500:
        max_pixels_in_block = min(max_pixels_in_block, 128 if T > 4000 else 512)

    num_blocks = max(1.0, total_pixels / (max_pixels_in_block + 1e-9))
    return int(np.ceil(num_blocks))

def _resolve_temporal_segments(
    src: Union[np.ndarray, torch.Tensor],
    split_at: Optional[Union[str, int, Sequence[int]]] = None,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
) -> Optional[List[Tuple[int, int]]]:
    """
    Resolve `split_at` (frame index, sequence of cut frames, or `'auto'` perturbation-gap
    detector) or explicit `segments` into sorted `(start_frame, end_frame)` intervals.
    """
    T = int(src.shape[0])
    if segments is not None:
        clean = []
        for seg in segments:
            i0, i1 = int(seg[0]), int(seg[1])
            i0 = max(0, min(T, i0))
            i1 = max(i0, min(T, i1))
            if i1 - i0 >= 2:
                clean.append((i0, i1))
        clean.sort(key=lambda x: x[0])
        return clean if clean else [(0, T)]

    if split_at is None:
        return None

    if isinstance(split_at, str):
        tok = split_at.strip().lower()
        if tok == "auto":
            from ..spectral import detect_perturbation_seam

            gap, _ = detect_perturbation_seam(src, pad_frames=2)
            if gap is not None:
                s0, s1 = int(gap[0]), int(gap[1])
                return [(0, s0), (s1, T)]
            return [(0, T)]
        raise ValueError(f"Unsupported split_at string '{split_at}'. Expected 'auto', int, or sequence of ints.")

    if isinstance(split_at, (int, np.integer)):
        pts = [int(split_at)]
    else:
        pts = [int(p) for p in split_at]

    cuts = sorted(set(p for p in pts if 0 < p < T))
    if not cuts:
        return [(0, T)]
    bounds = [0] + cuts + [T]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] - bounds[i] >= 2]


def generate_cwt_image_cellstreams(
    img: Any,
    min_scale: int = 80,
    max_scale: int = 180,
    num_filter_banks: int = 1,
    normalize_amplitudes: bool = False,
    blocks: Union[int, str] = 10,
    use_gpu: bool = False,
    bank_method: str = "max_pool",
    downsample_by: Optional[float] = None,
    normalize_histogram: bool = True,
    mean_center: bool = False,
    carrier_channel: Optional[int] = None,
    channel_names: Optional[Union[str, Sequence[str]]] = None,
    channel_outputs: Optional[Dict[int, Sequence[str]]] = None,
    sampling: Optional[Dict[str, Any]] = None,
    return_timeseries: bool = False,
    temporal_stride: int = 1,
    detrend_window: Optional[int] = None,
    detrend: Optional[str] = None,
    detrend_window_s: Optional[Union[float, str]] = None,
    savgol_polyorder: int = 2,
    fg_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    fg_stride: int = 1,
    freq_unit: str = "hz",
    split_at: Optional[Union[str, int, Sequence[int]]] = None,
    segments: Optional[Sequence[Tuple[int, int]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    **cwt_kwargs: Any,
) -> Dict[Union[int, str], Any]:
    """
    Process a `(T, Y, X)`, `(T, C, Y, X)`, or `(T, Z, C, Y, X)` microscopy movie in
    memory-bounded pixel blocks and assemble full-frame CWT feature tensors of shape
    `(T, num_filter_banks, Y, X)`.

    Supports physical passband selection via `min_freq_mhz` / `max_freq_mhz` (in `mHz`),
    sequential multi-channel exposure delay compensation (`s`), photobleaching removal
    via `detrend_window` (frames), and seam-safe piecewise CWT evaluation across
    drug-addition or optogenetic-stimulation boundaries (`split_at` / `segments`) so
    long wavelet envelopes never bleed across experimental transitions.

    Args:
        img: Input array, tensor, or lazy `ImageStream` of shape `(T, Y, X)`,
            `(T, C, Y, X)`, or `(T, Z, C, Y, X)` (reduced along `Z` via `z_policy`).
        min_scale: Lower CWT scale index (overridden when `min_freq_mhz` / `max_freq_mhz` is given).
        max_scale: Upper CWT scale index (overridden when `min_freq_mhz` / `max_freq_mhz` is given).
        num_filter_banks: Number of dominant oscillatory ridges extracted per pixel.
        normalize_amplitudes: Normalize subband amplitude by broadband CWT power sum.
        blocks: Number of spatial pixel chunks (`int` or `"auto"` memory-adaptive sizing).
        use_gpu: Run FFT filter banks on CUDA or Apple MPS when available.
        bank_method: Ridge extraction strategy (`"max_pool"` or `"sort"`).
        downsample_by: Optional spatial downsampling factor applied before CWT.
        normalize_histogram: Z-score each frame's spatial intensity distribution before CWT.
        mean_center: Subtract each pixel's temporal mean intensity before CWT.
        carrier_channel: Optional reference channel index used for carrier-locked demodulation.
        channel_names: Optional list of channel names (or `"auto"` from acquisition metadata).
        channel_outputs: Mapping `{channel_idx: [feature_names, ...]}`.
        sampling: Optional timing dictionary `{"fs": fs_hz, "N": n_frames}`.
        return_timeseries: Include `"timeseries"` (`(T, C, Y, X)`) in the returned dictionary.
        temporal_stride: Subsample every `temporal_stride`-th frame prior to CWT.
        detrend_window: Optional moving-average window length (frames) subtracted per pixel
            to remove slow photobleaching or baseline drift.
        freq_unit: Physical unit for `"freq"` output (`"hz"` or `"mhz"`).
        split_at: Optional cut frame(s) or `"auto"` gap detector for seam-safe piecewise CWT.
        segments: Optional explicit list of `(start_frame, end_frame)` intervals for piecewise CWT.
        **cwt_kwargs: Additional wavelet, metadata, and lock-in parameters (`min_freq_mhz`,
            `max_freq_mhz`, `dt_s`, `z_policy`, `wavelet`, `nv`, `phase_mode`, `phase_offset_deg`).

    Returns:
        Dictionary mapping each channel key to `{feature_name: tensor}` of shape
        `(T, num_filter_banks, Y, X)`, plus `"_attrs"` provenance metadata.
    """
    cwt_kwargs.pop("show_progress", None)

    w_val = cwt_kwargs.get("wavelet", None)
    if isinstance(w_val, str) and w_val.strip().startswith("("):
        import ast
        try:
            cwt_kwargs["wavelet"] = ast.literal_eval(w_val.strip())
        except Exception:
            pass

    rich_progress = cwt_kwargs.pop("rich_progress", None)
    rich_sub_task = cwt_kwargs.pop("rich_sub_task", None)
    rich_cell_name = cwt_kwargs.pop("rich_cell_name", "cell")
    progress_cb = cwt_kwargs.pop("progress_cb", None)
    metadata_arg = cwt_kwargs.pop("metadata", None)
    acq_meta_arg = cwt_kwargs.pop("acquisition_metadata", None)
    dt_s_arg = cwt_kwargs.pop("dt_s", None)
    min_freq_mhz = cwt_kwargs.pop("min_freq_mhz", None)
    max_freq_mhz = cwt_kwargs.pop("max_freq_mhz", None)
    z_policy = cwt_kwargs.pop("z_policy", "max")
    compensate_channel_delays = bool(cwt_kwargs.pop("compensate_channel_delays", True))
    explicit_delays = cwt_kwargs.pop("channel_delays_s", None)
    precomputed_norm_stats = cwt_kwargs.pop("_precomputed_norm_stats", None)
    disable_tqdm = rich_progress is not None
    t_stride = max(1, int(temporal_stride))
    use_gpu_eff = (torch.device(device).type in ("cuda", "mps")) if device is not None else bool(use_gpu)

    if downsample_by is not None and 0.999 <= float(downsample_by) <= 1.001:
        downsample_by = None

    from ..tensor import attach_metadata, resolve_image_and_metadata, sampling_from_metadata

    is_stream_like = (getattr(img, "is_lazy", False) and hasattr(img, "extract_roi")) or (
        hasattr(img, "to_tensor") and hasattr(img, "metadata") and not isinstance(img, (torch.Tensor, np.ndarray))
    )
    raw_img, resolved_meta, already_ds = resolve_image_and_metadata(
        img,
        metadata=metadata_arg,
        acquisition_metadata=acq_meta_arg,
        downsample_by=downsample_by,
        t_stride=(t_stride if is_stream_like else 1),
        z_policy=z_policy,
        keep_dtype=(downsample_by is None and not return_timeseries),
    )
    eff_ds = None if already_ds else downsample_by
    apply_t_stride = 1 if is_stream_like else t_stride

    use_compact_cwt = (eff_ds is None) and (not return_timeseries)
    if use_compact_cwt:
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

    fg_mask_work = fg_mask
    if fg_mask_work is not None and eff_ds is not None:
        fg_mask_work = downsample(fg_mask_work, eff_ds, is_mask=True)

    if sampling is not None and t_stride > 1:
        sampling = dict(sampling)
        sampling["fs"] = float(sampling["fs"]) / float(t_stride)

    if apply_t_stride > 1:
        logger.info(f"Applying temporal stride {apply_t_stride} before CWT ...")
        src = src[::apply_t_stride]
        if resolved_meta is not None:
            resolved_meta = resolved_meta.transformed(t_stride=apply_t_stride, z_reduced=True)

    if sampling is not None:
        sampling = dict(sampling)
        sampling["N"] = int(src.shape[0])
    else:
        eff_dt_for_sampling = (float(dt_s_arg) * float(t_stride)) if (dt_s_arg is not None and float(dt_s_arg) > 0) else None
        sampling = sampling_from_metadata(resolved_meta, int(src.shape[0]), dt_s=eff_dt_for_sampling)

    if resolved_meta is not None:
        resolved_meta.sizes["T"] = int(src.shape[0])
        resolved_meta.sizes["C"] = int(src.shape[1])
        resolved_meta.sizes["Y"] = int(src.shape[2])
        resolved_meta.sizes["X"] = int(src.shape[3])

    if channel_outputs is None:
        freq_tok = "freq_mhz" if sampling is not None else "freq"
        channel_outputs = {c: ["amp", freq_tok, "phase"] for c in range(int(src.shape[1]))}

    # Seam-safe piecewise CWT across `split_at` / `segments`: evaluate each clean pre/post
    # interval independently so wavelet tails never bleed across drug-addition or stimulus seams.
    resolved_segs = _resolve_temporal_segments(src, split_at=split_at, segments=segments)
    if resolved_segs is not None and (len(resolved_segs) > 1 or resolved_segs[0] != (0, int(src.shape[0]))):
        T_full, C_full, H_full, W_full = int(src.shape[0]), int(src.shape[1]), int(src.shape[2]), int(src.shape[3])
        # Preserve identical physical frequency band across segments of differing lengths
        seg_min_fmhz = min_freq_mhz
        seg_max_fmhz = max_freq_mhz
        if seg_min_fmhz is None and seg_max_fmhz is None and sampling is not None:
            wav = cwt_kwargs.get("wavelet", "gmw")
            sc_spec = cwt_kwargs.get("scales", "log-piecewise")
            nv_v = cwt_kwargs.get("nv", 32)
            pad_v = cwt_kwargs.get("padtype", "reflect")
            full_sc = process_scales(sc_spec, N=T_full, wavelet=wav, nv=nv_v)
            full_f_mhz = scale_to_freq(full_sc, wavelet=wav, N=T_full, fs=float(sampling["fs"]), padtype=pad_v) * 1000.0
            i_lo = max(0, min(int(min_scale), len(full_f_mhz) - 1))
            i_hi = max(i_lo, min(int(max_scale) - 1, len(full_f_mhz) - 1))
            f_a, f_b = float(full_f_mhz[i_lo]), float(full_f_mhz[i_hi])
            seg_min_fmhz = min(f_a, f_b)
            seg_max_fmhz = max(f_a, f_b)

        eff_ch_names_top = channel_names
        if isinstance(eff_ch_names_top, str) and eff_ch_names_top.strip().lower() == "auto":
            eff_ch_names_top = (
                list(resolved_meta.channel_names)
                if (resolved_meta is not None and len(resolved_meta.channel_names) == C_full)
                else None
            )

        stitched = {}
        for c_idx, outs in channel_outputs.items():
            ck = eff_ch_names_top[c_idx] if eff_ch_names_top is not None else c_idx
            stitched[ck] = {
                feat_k: torch.full((T_full, num_filter_banks, H_full, W_full), float("nan"), dtype=torch.float32)
                for feat_k in outs
            }
        stitched_ts = (
            torch.full((T_full, C_full, H_full, W_full), float("nan"), dtype=torch.float32)
            if return_timeseries
            else None
        )

        last_attrs = {}
        for i0, i1 in resolved_segs:
            seg_src = src[i0:i1]
            seg_len = int(i1 - i0)
            seg_meta = resolved_meta.transformed(t_slice=slice(i0, i1)) if resolved_meta is not None else None
            seg_sampling = (
                {"fs": float(sampling["fs"]), "N": seg_len}
                if sampling is not None
                else None
            )
            seg_min_s, seg_max_s = min_scale, max_scale
            if seg_min_fmhz is None and seg_max_fmhz is None:
                n_sc_seg = len(
                    process_scales(
                        cwt_kwargs.get("scales", "log-piecewise"),
                        N=seg_len,
                        wavelet=cwt_kwargs.get("wavelet", "gmw"),
                        nv=cwt_kwargs.get("nv", 32),
                    )
                )
                seg_min_s = max(0, min(int(min_scale), max(0, n_sc_seg - 2)))
                seg_max_s = max(seg_min_s + 1, min(int(max_scale), n_sc_seg))

            seg_kw = dict(cwt_kwargs)
            if seg_min_fmhz is not None:
                seg_kw["min_freq_mhz"] = seg_min_fmhz
            if seg_max_fmhz is not None:
                seg_kw["max_freq_mhz"] = seg_max_fmhz
            if explicit_delays is not None:
                seg_kw["channel_delays_s"] = explicit_delays
            seg_kw["compensate_channel_delays"] = compensate_channel_delays
            if precomputed_norm_stats is not None:
                fm_full, fs_full = precomputed_norm_stats
                seg_kw["_precomputed_norm_stats"] = (fm_full[i0:i1], fs_full[i0:i1])
            seg_fg = (
                fg_mask_work[i0:i1]
                if (
                    fg_mask_work is not None
                    and hasattr(fg_mask_work, "shape")
                    and len(fg_mask_work.shape) >= 3
                    and int(fg_mask_work.shape[0]) == T_full
                )
                else fg_mask_work
            )

            seg_res = generate_cwt_image_cellstreams(
                seg_src,
                min_scale=seg_min_s,
                max_scale=seg_max_s,
                num_filter_banks=num_filter_banks,
                normalize_amplitudes=normalize_amplitudes,
                blocks=blocks,
                use_gpu=use_gpu_eff,
                bank_method=bank_method,
                downsample_by=None,
                normalize_histogram=normalize_histogram,
                mean_center=mean_center,
                carrier_channel=carrier_channel,
                channel_names=eff_ch_names_top,
                channel_outputs=channel_outputs,
                sampling=seg_sampling,
                return_timeseries=return_timeseries,
                temporal_stride=1,
                detrend_window=detrend_window,
                detrend=detrend,
                detrend_window_s=detrend_window_s,
                savgol_polyorder=savgol_polyorder,
                fg_mask=seg_fg,
                fg_stride=fg_stride,
                freq_unit=freq_unit,
                split_at=None,
                segments=None,
                metadata=seg_meta,
                device=device,
                **seg_kw,
            )
            for ck, ch_d in stitched.items():
                for fk in ch_d:
                    ch_d[fk][i0:i1] = seg_res[ck][fk]
            if stitched_ts is not None and "timeseries" in seg_res:
                stitched_ts[i0:i1] = seg_res["timeseries"].float()
            last_attrs = dict(seg_res.get("_attrs") or {})

        if stitched_ts is not None:
            stitched["timeseries"] = (
                attach_metadata(stitched_ts, resolved_meta, copy_metadata=False)
                if resolved_meta is not None
                else stitched_ts
            )
        last_attrs["segments"] = [(int(a), int(b)) for a, b in resolved_segs]
        last_attrs["split_at"] = split_at
        if sampling is not None:
            last_attrs["sampling"] = {"fs": float(sampling["fs"]), "N": T_full}
            last_attrs["fs_hz"] = float(sampling["fs"])
            last_attrs["dt_s"] = 1.0 / float(sampling["fs"])
        if resolved_meta is not None:
            last_attrs["acquisition"] = resolved_meta.to_dict()
        stitched["_attrs"] = last_attrs
        return stitched

    lock_in_smooth_px = max(0.0, float(cwt_kwargs.pop("lock_in_smooth_px", 0.0) or 0.0))

    if min_freq_mhz is not None or max_freq_mhz is not None:
        if sampling is None:
            raise ValueError(
                "`min_freq_mhz` / `max_freq_mhz` requires timing metadata (from `load_image` / `open_stream`), "
                "`dt_s`, or `sampling={'fs': ..., 'N': ...}`."
            )
        from ..metadata import freq_mhz_to_cwt_scales

        min_scale, max_scale = freq_mhz_to_cwt_scales(
            min_freq_mhz=min_freq_mhz,
            max_freq_mhz=max_freq_mhz,
            fs_hz=sampling["fs"],
            n_frames=sampling.get("N", int(src.shape[0])),
            wavelet=cwt_kwargs.get("wavelet", "gmw"),
            nv=cwt_kwargs.get("nv", 32),
        )

    eff_channel_delays = explicit_delays
    if eff_channel_delays is None and compensate_channel_delays and resolved_meta is not None and resolved_meta.channel_delays_s:
        if any(abs(float(d)) > 1e-6 for d in resolved_meta.channel_delays_s):
            eff_channel_delays = list(resolved_meta.channel_delays_s)
    if eff_channel_delays is not None:
        cwt_kwargs["channel_delays_s"] = eff_channel_delays

    if isinstance(channel_names, str) and channel_names.strip().lower() == "auto":
        if resolved_meta is not None and len(resolved_meta.channel_names) == int(src.shape[1]):
            channel_names = list(resolved_meta.channel_names)
        else:
            channel_names = None

    detrend_mode = str(detrend).strip().lower() if detrend is not None else "none"
    if detrend_mode not in ("none", "", "false", "mean", "linear", "savgol"):
        raise ValueError(
            f"Unsupported CWT detrend='{detrend}'. Expected None, 'mean', 'linear', or 'savgol'."
        )
    savgol_win_frames: Optional[int] = None
    if detrend_mode == "savgol":
        from ..utils import resolve_savgol_window_frames, savgol_detrend_1d

        dt_eff = (
            1.0 / float(sampling["fs"])
            if (sampling is not None and sampling.get("fs") and float(sampling["fs"]) > 0.0)
            else dt_s_arg
        )
        savgol_win_frames = resolve_savgol_window_frames(
            int(src.shape[0]),
            detrend_window=detrend_window,
            detrend_window_s=detrend_window_s,
            dt_s=dt_eff,
            min_freq_mhz=min_freq_mhz,
            polyorder=savgol_polyorder,
        )

    block_detrend_arg: Optional[str] = None
    if not use_compact_cwt:
        if normalize_histogram is not False:
            if precomputed_norm_stats is not None:
                fm_p, fs_p = precomputed_norm_stats
                src = (src.float() - fm_p.to(src.device)) / (fs_p.to(src.device) + 1e-8)
            else:
                logger.info("Performing histogram normalization on image ...")
                src = norm_hist(src)

        if detrend_mode == "savgol" and savgol_win_frames is not None:
            src = savgol_detrend_1d(src.float(), window_frames=savgol_win_frames, polyorder=savgol_polyorder, dim=0)
        elif detrend_mode == "linear":
            from ..spectral import orthonormal_poly_detrend

            src = orthonormal_poly_detrend(src.float(), degree=1)
        elif detrend_window is not None and int(detrend_window) >= 3:
            T_len, C_len, X_len, Y_len = src.shape
            pad = min(int(detrend_window) // 2, max(0, T_len - 1))
            if pad >= 1:
                k_eff = 2 * pad + 1
                flat = src.float().permute(1, 2, 3, 0).reshape(-1, 1, T_len)
                padded = torch.nn.functional.pad(flat, (pad, pad), mode="reflect")
                trend = torch.nn.functional.avg_pool1d(padded, kernel_size=k_eff, stride=1)
                src = (flat - trend).reshape(C_len, X_len, Y_len, T_len).permute(3, 0, 1, 2).contiguous()

        if (mean_center is not False or detrend_mode == "mean") and detrend_mode not in ("savgol", "linear"):
            logger.info("Mean centering timeseries ...")
            src = src - src.mean(axis=0)

        frame_means_blk, frame_stds_blk = None, None
        preprocessed_timeseries = src
    else:
        if normalize_histogram is not False:
            if precomputed_norm_stats is not None:
                frame_means, frame_stds = precomputed_norm_stats
            else:
                logger.info("Computing compact histogram normalization stats for CWT ...")
                frame_means, frame_stds = compute_frame_norm_stats(src)
            frame_means_blk = frame_means.permute(2, 1, 0)  # (1, C, T)
            frame_stds_blk = frame_stds.permute(2, 1, 0)
        else:
            frame_means_blk, frame_stds_blk = None, None
        preprocessed_timeseries = None
        if detrend_mode in ("savgol", "linear"):
            block_detrend_arg = detrend_mode

    T, C, X, Y = src.shape
    fg_idx_flat: Optional[torch.Tensor] = None
    if fg_mask_work is not None:
        fg_t = fg_mask_work if isinstance(fg_mask_work, torch.Tensor) else torch.as_tensor(np.asarray(fg_mask_work))
        if fg_t.dim() == 4:
            fg_t = fg_t.squeeze(1)
        fg_2d = (fg_t > 0).any(dim=0) if fg_t.dim() == 3 else (fg_t > 0)
        if tuple(fg_2d.shape) != (X, Y):
            raise ValueError(f"`fg_mask` spatial shape {tuple(fg_2d.shape)} does not match image {(X, Y)}.")
        stride_eff = max(1, int(fg_stride))
        if stride_eff > 1:
            subgrid = torch.zeros_like(fg_2d, dtype=torch.bool)
            subgrid[::stride_eff, ::stride_eff] = True
            fg_2d = fg_2d & subgrid
        fg_idx_flat = torch.where(fg_2d.reshape(-1).cpu())[0]

    n_active_px = int(fg_idx_flat.numel()) if fg_idx_flat is not None else (X * Y)

    if blocks == "auto":
        blocks = _infer_blocks(
            src.shape,
            use_gpu=use_gpu,
            channel_outputs=channel_outputs,
            min_scale=min_scale,
            max_scale=max_scale,
            active_pixels=max(1, n_active_px),
            **cwt_kwargs,
        )
        logger.info(f"Automatically determined block size: {blocks}")

    src_flat = src.reshape(T, C, X * Y)  # keep (T, C, XY) compact buffer; permute per small block

    # When spatial lock-in smoothing is requested, temporarily retain Cartesian (lock_in_x, lock_in_y)
    # so unweighted 2D Gaussian smoothing can run after reassembling (T, B, Y, X).
    exec_channel_outputs = {int(c): list(v) for c, v in channel_outputs.items()}
    temp_spatial_keys: dict[int, list[str]] = {}
    if lock_in_smooth_px > 0.0:
        for c_i, feats_i in list(exec_channel_outputs.items()):
            if "lock_in" in feats_i or "lock_in_phase" in feats_i:
                for req_k in ("lock_in_x", "lock_in_y"):
                    if req_k not in feats_i:
                        feats_i.append(req_k)
                        temp_spatial_keys.setdefault(c_i, []).append(req_k)

    # pre-allocate outputs
    logger.info("Pre-allocating output arrays...")
    final = {c: {} for c in exec_channel_outputs}
    for c in exec_channel_outputs:
        for k in exec_channel_outputs[c]:
            final[c][k] = torch.zeros((X * Y, num_filter_banks, T), dtype=torch.float32)

    # setup blocked processing loop parameters
    total_pixels = n_active_px
    eff_blocks = min(int(blocks), max(1, total_pixels)) if total_pixels > 0 else 0
    block_size = (total_pixels // eff_blocks) if eff_blocks > 0 else 0
    remainder = (total_pixels % eff_blocks) if eff_blocks > 0 else 0

    # pre-calculate scale-to-frequency lookup table once
    freqs_lookup = None
    if sampling is not None:
        logger.info("Pre-computing CWT scale-to-frequency lookup table...")
        wavelet = cwt_kwargs.get("wavelet", "gmw")
        scales_spec = cwt_kwargs.get("scales", "log-piecewise")
        nv_val = cwt_kwargs.get("nv", 32)
        padtype_val = cwt_kwargs.get("padtype", "reflect")
        fs = sampling["fs"]
        N = sampling["N"]
        scales = process_scales(scales_spec, N=T, wavelet=wavelet, nv=nv_val)
        freqs_lookup = scale_to_freq(scales, wavelet=wavelet, N=N, fs=fs, padtype=padtype_val).astype("float32")
        if str(freq_unit).lower() == "mhz":
            freqs_lookup = freqs_lookup * 1000.0

    logger.info("Generating CWT cellstreams")
    
    if rich_progress:
        if rich_sub_task is not None:
            task = rich_sub_task
            rich_progress.update(task, description=f"[cyan]Computing CWT for {rich_cell_name}...", total=max(1, eff_blocks), completed=0)
        else:
            task = rich_progress.add_task(f"[cyan]Computing CWT for {rich_cell_name}...", total=max(1, eff_blocks))

    cursor = 0  # position in block to process
    is_src_tensor = isinstance(src_flat, torch.Tensor)
    block_cwt_kw = dict(cwt_kwargs)
    if min_freq_mhz is not None:
        block_cwt_kw.setdefault("min_freq_mhz", float(min_freq_mhz))
    
    for b in tqdm(range(eff_blocks), desc="CWT Blocks", leave=False, dynamic_ncols=True, disable=disable_tqdm):
        this_block_size = block_size + (1 if b < remainder else 0)
        end = cursor + this_block_size
        pix_sel = fg_idx_flat[cursor:end] if fg_idx_flat is not None else slice(cursor, end)
        if is_src_tensor:
            idx_dev = pix_sel.to(src_flat.device) if isinstance(pix_sel, torch.Tensor) else pix_sel
            blk_tct = src_flat[:, :, idx_dev].float()
        else:
            idx_np = pix_sel.numpy() if isinstance(pix_sel, torch.Tensor) else pix_sel
            blk_tct = torch.from_numpy(np.ascontiguousarray(src_flat[:, :, idx_np], dtype=np.float32))
        block = blk_tct.permute(2, 1, 0).contiguous()  # (this_block_size, C, T)
        if use_compact_cwt:
            if frame_means_blk is not None and frame_stds_blk is not None:
                block = (block - frame_means_blk) / (frame_stds_blk + 1e-8)
            if block_detrend_arg is None and detrend_window is not None and int(detrend_window) >= 3:
                pad = min(int(detrend_window) // 2, max(0, T - 1))
                if pad >= 1:
                    k_eff = 2 * pad + 1
                    flat_b = block.reshape(-1, 1, T)
                    padded_b = torch.nn.functional.pad(flat_b, (pad, pad), mode="reflect")
                    trend_b = torch.nn.functional.avg_pool1d(padded_b, kernel_size=k_eff, stride=1)
                    block = (flat_b - trend_b).reshape(this_block_size, C, T)
            if (mean_center is not False or detrend_mode == "mean") and block_detrend_arg is None:
                block = block - block.mean(dim=-1, keepdim=True)

        block_result = query_cwt_block(
            block,
            min_scale=min_scale,
            max_scale=max_scale,
            num_filter_banks=num_filter_banks,
            normalize_amplitudes=normalize_amplitudes,
            carrier_channel=carrier_channel,
            channel_outputs=exec_channel_outputs,
            use_gpu=use_gpu_eff,
            bank_method=bank_method,
            sampling=sampling,
            freqs_lookup=freqs_lookup,
            freq_unit=freq_unit,
            detrend=block_detrend_arg,
            detrend_window=savgol_win_frames if block_detrend_arg == "savgol" else detrend_window,
            detrend_window_s=detrend_window_s,
            savgol_polyorder=savgol_polyorder,
            device=device,
            **block_cwt_kw,
        )
        # Fill in preallocated tensors
        for c in exec_channel_outputs:
            for k in exec_channel_outputs[c]:
                val = block_result[c][k]  # (this_block_size, num_filter_banks, T)
                final[c][k][pix_sel] = val
        cursor = end
        if progress_cb is not None:
            progress_cb(b + 1, eff_blocks)
        if rich_progress:
            rich_progress.advance(task)
            
    if rich_progress:
        if rich_sub_task is None:
            rich_progress.remove_task(task)

    # reshape
    for c in exec_channel_outputs:
        for k in exec_channel_outputs[c]:
            final[c][k] = (
                final[c][k].permute(2, 1, 0).reshape(T, num_filter_banks, X, Y)
            )

    # Apply optional unweighted 2D Gaussian smoothing to Cartesian (X, Y) before projecting
    # pixel-level lock_in and lock_in_phase while keeping raw lock_in_x / lock_in_y unsmoothed for mask pooling.
    if lock_in_smooth_px > 0.0:
        from ..spectral import project_lock_in_phasor, smooth_spatial_lock_in_xy
        from ..utils import smooth_temporal_1d

        li_sm_frames = int(cwt_kwargs.get("lock_in_smooth_frames", 5))
        pm_eff = str(cwt_kwargs.get("phase_mode", "dual_phase"))
        po_deg_eff = float(cwt_kwargs.get("phase_offset_deg", 0.0))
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

    # adjust to match channel names if need be
    if channel_names is not None:
        result = {channel_names[idx]: outdict for idx, outdict in final.items()}
    else:
        result = final

    if return_timeseries:
        result["timeseries"] = (
            attach_metadata(preprocessed_timeseries, resolved_meta, copy_metadata=False)
            if (resolved_meta is not None and isinstance(preprocessed_timeseries, torch.Tensor))
            else preprocessed_timeseries
        )

    attrs = {
        "min_scale": min_scale,
        "max_scale": max_scale,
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
        "temporal_stride": t_stride,
        "freq_unit": freq_unit,
        "channel_delays_compensated": bool(eff_channel_delays is not None and sampling is not None),
    }
    if min_freq_mhz is not None:
        attrs["min_freq_mhz"] = float(min_freq_mhz)
    if max_freq_mhz is not None:
        attrs["max_freq_mhz"] = float(max_freq_mhz)
    if sampling is not None and sampling.get("fs"):
        attrs["fs_hz"] = float(sampling["fs"])
        attrs["dt_s"] = 1.0 / float(sampling["fs"])
    if resolved_meta is not None:
        attrs["acquisition"] = resolved_meta.to_dict()
    attrs["lock_in_smooth_px"] = float(lock_in_smooth_px)
    if detrend_mode not in ("none", "", "false"):
        attrs["detrend"] = detrend_mode
    if savgol_win_frames is not None:
        attrs["savgol_window_frames"] = int(savgol_win_frames)
        attrs["savgol_polyorder"] = int(savgol_polyorder)
    if fg_idx_flat is not None:
        attrs["n_foreground_pixels"] = int(n_active_px)
        attrs["fg_stride"] = int(max(1, int(fg_stride)))
    for k, v in cwt_kwargs.items():
        attrs[k] = v

    result["_attrs"] = attrs
    return result


def extract_cwt_cellstreams(
    features: Union[np.ndarray, torch.Tensor],
    track_masks: Union[np.ndarray, torch.Tensor],
    nan_for_missing: bool = False,
    time_chunk_size: Optional[int] = 64,
    weights: Optional[Union[np.ndarray, torch.Tensor]] = None,
    circular: bool = False,
    circular_wrap: str = "signed",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate per-pixel CWT feature movies `(T, B, Y, X)` into single-cell trajectories
    `(num_masks, B, T)` of spatial mean and standard deviation using 2D static `(Y, X)`
    or 3D tracked `(T, Y, X)` integer label masks (label `0` corresponds to background).

    Parameters
    ----------
    weights : Tensor or ndarray, optional
        Non-negative pixel weights of shape `(T, B, Y, X)` or `(T, 1, Y, X)` (e.g. carrier
        amplitude `|W_carrier|` for parameter-free good-carrier spatial weighting).
    circular : bool, default False
        When True, aggregates radian angles via circular statistics (`atan2(<sin>, <cos>)`
        and circular std `sqrt(-2 ln R)`) so angles near `0` / `2*pi` never wrap-average to `pi`.
    circular_wrap : {"signed", "2pi"}, default "signed"
        Range for circular mean angles (`(-pi, pi]` for `"signed"`, `[0, 2*pi)` for `"2pi"`).
    """
    from ..utils import scatter_circular_mean_std, scatter_mean_std, scatter_weighted_mean_std

    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features)
    if features.dim() == 3:
        logger.info("Single-channel 3D (T, Y, X) tensor detected; adding singleton bank/channel axis...")
        features = features.unsqueeze(1)
    T, C, Y, X = features.shape
    features_flat = features.reshape(T, C, -1)

    weights_flat = None
    if weights is not None:
        w_t = torch.as_tensor(weights, device=features.device, dtype=features.dtype)
        if w_t.dim() == 3:
            w_t = w_t.unsqueeze(1)
        if w_t.shape[1] == 1 and C > 1:
            w_t = w_t.expand(T, C, Y, X)
        weights_flat = w_t.reshape(T, C, -1)

    if not isinstance(track_masks, torch.Tensor):
        track_masks = torch.as_tensor(track_masks)

    if track_masks.dim() == 2:  # static 2D mask -> (1, 1, Y*X), broadcast without int64 copy
        masks_view = track_masks.reshape(1, 1, Y * X)
    elif track_masks.dim() == 3:  # dynamic (T, Y, X) -> (T, 1, Y*X)
        masks_view = track_masks.reshape(T, 1, Y * X)
    elif track_masks.dim() == 4:
        masks_view = track_masks.reshape(T, -1, Y * X)
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D track_masks, got {track_masks.dim()}D.")

    num_masks = int(track_masks.max().item()) + 1
    empty_fill = float("nan") if nan_for_missing else 0.0

    def _agg_slice(
        f_sl: torch.Tensor,
        w_sl: Optional[torch.Tensor],
        m_sl: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if circular:
            return scatter_circular_mean_std(
                f_sl, m_sl, weights=w_sl, dim=-1, dim_size=num_masks, wrap=circular_wrap, empty_fill=empty_fill
            )
        if w_sl is not None:
            return scatter_weighted_mean_std(
                f_sl, w_sl, m_sl, dim=-1, dim_size=num_masks, empty_fill=empty_fill
            )
        return scatter_mean_std(
            f_sl, m_sl, dim=-1, dim_size=num_masks, unbiased=True, empty_fill=empty_fill
        )

    # Process in temporal chunks so 3D dynamic masks do not materialize a full (T, C, XY) int64 copy
    if time_chunk_size is not None and T > time_chunk_size and (masks_view.shape[0] == T or weights_flat is not None):
        mean_chunks = []
        std_chunks = []
        for s in range(0, T, time_chunk_size):
            e = min(s + time_chunk_size, T)
            m_sl = masks_view[s:e] if masks_view.shape[0] == T else masks_view
            w_sl = weights_flat[s:e] if weights_flat is not None else None
            m_c, s_c = _agg_slice(features_flat[s:e], w_sl, m_sl)
            mean_chunks.append(m_c)
            std_chunks.append(s_c)
        cellstreams_mean = torch.cat(mean_chunks, dim=0).permute(2, 1, 0)
        cellstreams_std = torch.cat(std_chunks, dim=0).permute(2, 1, 0)
    else:
        mean_t, std_t = _agg_slice(features_flat, weights_flat, masks_view)
        cellstreams_mean = mean_t.permute(2, 1, 0)
        cellstreams_std = std_t.permute(2, 1, 0)

    return cellstreams_mean, cellstreams_std


def extract_lock_in_cellstreams(
    lock_in_x: Union[np.ndarray, torch.Tensor],
    lock_in_y: Union[np.ndarray, torch.Tensor],
    track_masks: Union[np.ndarray, torch.Tensor],
    carrier_amp: Optional[Union[np.ndarray, torch.Tensor]] = None,
    phase_mode: str = "dual_phase",
    phase_offset_deg: float = 0.0,
    spatial_weight: str = "carrier",
    lock_in_smooth_frames: int = 5,
    nan_for_missing: bool = False,
    time_chunk_size: Optional[int] = 64,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Compute single-cell Carrier-Weighted Spatial Lock-In trajectories `(num_masks, B, T)`
    from pixelwise Cartesian lock-in components `(lock_in_x, lock_in_y)`.

    Order of operations:
      1. Aggregate signed `(X_p, Y_p)` across each cell mask first—weighted by pixelwise
         carrier amplitude `|W_carrier,p|` when `spatial_weight="carrier"` (default) so
         cortical wave crests dominate over non-oscillating nuclear/interior pixels without
         hard threshold cutoffs, while random-phase shot noise cancels by `1/sqrt(N_pix)`.
      2. Smooth cell-level `(X_cell, Y_cell)` along time over `lock_in_smooth_frames`.
      3. Project to `phase_mode`:
           - `"dual_phase"` (default): `R_tau = hypot(X_tau, Y_tau)` (`0-180 deg` phase-lag invariant)
           - `"in_phase"`: `+X_tau` (signed synchronous component)
           - `"anti_phase"`: `-X_tau` (signed inverse/depletion component)
           - `"custom_angle"`: `X_tau * cos(theta) + Y_tau * sin(theta)` at `phase_offset_deg`
         and companion phase lag `theta_tau = atan2(Y_tau, X_tau)` in `(-pi, pi]` radians.

    Returns
    -------
    dict
        `{"lock_in": (amp_mean, amp_std), "lock_in_phase": (phase_mean, phase_std), "lock_in_x": (x_tau, x_std), "lock_in_y": (y_tau, y_std)}`
    """
    from ..spectral import project_lock_in_phasor
    from ..utils import smooth_temporal_1d

    pm = str(phase_mode).strip().lower()
    if pm == "seat_angle":
        pm = "custom_angle"
    if pm not in ("dual_phase", "in_phase", "anti_phase", "custom_angle"):
        raise ValueError(
            f"Unsupported phase_mode '{phase_mode}'. Expected 'dual_phase', 'in_phase', 'anti_phase', or 'custom_angle'."
        )
    sw = str(spatial_weight).strip().lower()
    if sw not in ("carrier", "uniform"):
        raise ValueError(f"Unsupported spatial_weight '{spatial_weight}'. Expected 'carrier' or 'uniform'.")

    w_use = carrier_amp if (sw == "carrier" and carrier_amp is not None) else None
    x_mean, x_std = extract_cwt_cellstreams(
        lock_in_x, track_masks, nan_for_missing=nan_for_missing, time_chunk_size=time_chunk_size, weights=w_use
    )
    y_mean, y_std = extract_cwt_cellstreams(
        lock_in_y, track_masks, nan_for_missing=nan_for_missing, time_chunk_size=time_chunk_size, weights=w_use
    )

    x_tau = smooth_temporal_1d(x_mean, lock_in_smooth_frames)
    y_tau = smooth_temporal_1d(y_mean, lock_in_smooth_frames)

    amp_mean = project_lock_in_phasor(
        x_tau, y_tau, phase_mode=pm, phase_offset_deg=float(phase_offset_deg)
    )
    if pm == "dual_phase":
        amp_std = torch.hypot(x_std, y_std) * (2.0 ** -0.5)
    elif pm in ("in_phase", "anti_phase"):
        amp_std = x_std
    else:
        import math as _m

        th = _m.radians(float(phase_offset_deg))
        amp_std = torch.sqrt((x_std * _m.cos(th)) ** 2 + (y_std * _m.sin(th)) ** 2)

    phase_mean = torch.atan2(y_tau, x_tau)
    # Approximate angular dispersion (radians) around the cell phasor via propagation of spatial (x_std, y_std)
    r_inst = torch.hypot(x_mean, y_mean).clamp(min=1e-6)
    phase_std = (torch.hypot(x_std, y_std) * (2.0 ** -0.5) / r_inst).clamp(max=float(torch.pi))
    if nan_for_missing:
        missing = torch.isnan(x_mean)
        amp_mean = torch.where(missing, x_mean, amp_mean)
        amp_std = torch.where(missing, x_std, amp_std)
        phase_mean = torch.where(missing, x_mean, phase_mean)
        phase_std = torch.where(missing, x_std, phase_std)

    out_li: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "lock_in": (amp_mean, amp_std),
        "lock_in_phase": (phase_mean, phase_std),
        "lock_in_x": (x_tau, x_std),
        "lock_in_y": (y_tau, y_std),
    }
    if carrier_amp is not None:
        # Exact through-the-origin OLS denominator: carrier-weighted self-amplitude sum(A^2)/sum(A)
        # when spatial_weight == "carrier", matching `cellstream.analysis.extract_single_cell_data`.
        car_m, _ = extract_cwt_cellstreams(
            carrier_amp,
            track_masks,
            nan_for_missing=nan_for_missing,
            time_chunk_size=time_chunk_size,
            weights=w_use,
        )
        car_tau = smooth_temporal_1d(car_m, lock_in_smooth_frames).clamp(min=1e-6)
        cp_mean = 100.0 * amp_mean / car_tau
        cp_std = 100.0 * amp_std / car_tau
        if nan_for_missing:
            missing = torch.isnan(x_mean)
            cp_mean = torch.where(missing, x_mean, cp_mean)
            cp_std = torch.where(missing, x_std, cp_std)
        out_li["lock_in_coupling_pct"] = (cp_mean, cp_std)
    return out_li
