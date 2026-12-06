"""
cellstream.filters

Windowed-sinc Finite Impulse Response (FIR) temporal filters (low-pass,
high-pass, and band-pass) for fluorescence microscopy time-series.

Frequency Units Convention
--------------------------
`cutoff_freq`, `low_cutoff`, and `high_cutoff` are specified as **fractions of
the Nyquist frequency** (`f_nyquist = fs_hz / 2 = 1 / (2 * dt_s)`), so valid
cutoffs lie strictly in `(0.0, 1.0)`:

    cutoff_freq = f_hz / (fs_hz / 2) = 2.0 * f_hz * dt_s

Example: if frames are acquired every `dt_s = 5.0 s` (`fs_hz = 0.20 Hz`,
Nyquist = `0.10 Hz = 100 mHz`), then a `20 mHz` (`0.020 Hz`) oscillation has
`cutoff_freq = 20.0 / 100.0 = 0.20`.
"""

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from .utils import normalize_dims

def create_ir_filter(cutoff_freq, high_pass=False, window_size=101):
    """
    Create a Hamming-windowed sinc FIR impulse response filter in PyTorch.

    Args:
        cutoff_freq: Cutoff frequency in normalized Nyquist units `(0.0, 1.0)`,
            equal to `2 * f_hz * dt_s`.
        high_pass: If False (default), returns a low-pass filter; if True, uses
            spectral inversion (`delta - low_pass`) to return a high-pass filter.
        window_size: Odd filter tap length in frames (larger = sharper roll-off).
    """
    if not isinstance(cutoff_freq, torch.Tensor):
        cutoff_freq = torch.as_tensor(cutoff_freq, dtype=torch.float32)
    elif not cutoff_freq.is_floating_point():
        cutoff_freq = cutoff_freq.float()
        
    if window_size % 2 == 0:
        raise ValueError(f"window_size must be odd. Given: {window_size}")

    half = window_size // 2
    device, dtype = cutoff_freq.device, cutoff_freq.dtype
    idx = torch.linspace(-half, half, window_size, device=device, dtype=dtype)

    impulse_response = torch.special.sinc(cutoff_freq.unsqueeze(-1) * idx.unsqueeze(0))
    impulse_response = impulse_response * torch.hamming_window(window_size, device=device, dtype=dtype, periodic=False).unsqueeze(0)
    impulse_response = impulse_response / impulse_response.sum(dim=-1, keepdim=True).abs()
    
    if high_pass:
        delta = torch.zeros_like(impulse_response)
        delta[..., window_size // 2] = 1
        impulse_response = delta - impulse_response
    
    return impulse_response

def create_bandpass_filter(low_cutoff, high_cutoff, window_size=101):
    """
    Create a Hamming-windowed sinc bandpass FIR filter by subtracting two
    DC-normalized low-pass responses (`low_cutoff`, `high_cutoff` in `(0.0, 1.0)`
    normalized Nyquist units `2 * f_hz * dt_s`).
    """
    if not isinstance(low_cutoff, torch.Tensor):
        low_cutoff = torch.as_tensor(low_cutoff, dtype=torch.float32)
    elif not low_cutoff.is_floating_point():
        low_cutoff = low_cutoff.float()
        
    if not isinstance(high_cutoff, torch.Tensor):
        high_cutoff = torch.as_tensor(high_cutoff, dtype=torch.float32)
    elif not high_cutoff.is_floating_point():
        high_cutoff = high_cutoff.float()

    if torch.any(low_cutoff >= high_cutoff):
        raise ValueError("low_cutoff must be strictly less than high_cutoff.")

    if window_size % 2 == 0:
        raise ValueError(f"window_size must be odd. Given: {window_size}")

    device, dtype = low_cutoff.device, low_cutoff.dtype
    high_cutoff = high_cutoff.to(device=device, dtype=dtype)
    
    half = window_size // 2
    idx = torch.linspace(-half, half, window_size, device=device, dtype=dtype)
    
    # 1. Generate the two underlying low-pass sinc responses
    lp_low = torch.special.sinc(low_cutoff.unsqueeze(-1) * idx.unsqueeze(0))
    lp_high = torch.special.sinc(high_cutoff.unsqueeze(-1) * idx.unsqueeze(0))
    
    # 2. Apply the window function to both to reduce spectral leakage
    window = torch.hamming_window(window_size, device=device, dtype=dtype, periodic=False).unsqueeze(0)
    lp_low = lp_low * window
    lp_high = lp_high * window
    
    # 3. Normalize each low-pass component individually so their DC gains equal 1
    lp_low = lp_low / lp_low.sum(dim=-1, keepdim=True).abs()
    lp_high = lp_high / lp_high.sum(dim=-1, keepdim=True).abs()
    
    # 4. Subtract the lower low-pass from the higher low-pass to get the bandpass
    bandpass_ir = lp_high - lp_low
    
    return bandpass_ir

def apply_fir_filter(image, impulse_response, batch_size='auto'):
    """
    Convolve a 1D FIR `impulse_response` along the temporal axis (`dim=0`) of a
    `(T, C, Y, X)` microscopy movie in memory-bounded pixel batches, preserving
    attached `AcquisitionMetadata`.
    """
    from .tensor import attach_metadata, extract_metadata
    from .utils import get_auto_batch_size

    src_meta = extract_metadata(image, copy_obj=False)
    image = normalize_dims(image, 1)
    if not image.is_complex() and image.dtype not in (torch.float32, torch.float64):
        image = image.float()
    T, C, X, Y = image.shape
    N = C * X * Y
    
    if batch_size == 'auto':
        batch_size = get_auto_batch_size(
            (T,), 
            dtype=image.dtype, 
            device=image.device,
            bytes_per_element_multiplier=4
        )

    # Reshape to (N, 1, T) for Conv1d
    input_reshaped = image.permute(1, 2, 3, 0).reshape(N, 1, T)

    # Ensure impulse response is (1, 1, K)
    kernel = torch.as_tensor(impulse_response, dtype=image.dtype, device=image.device)
    if kernel.ndim == 1:
        kernel = kernel.view(1, 1, -1)
    elif kernel.ndim == 2:
        kernel = kernel.view(1, *kernel.shape)

    kernel_size = kernel.shape[-1]
    padding = (kernel_size - 1) // 2

    if batch_size is None:
        output = F.conv1d(input_reshaped, kernel, padding=padding)
    else:
        output_chunks = []
        for batch in tqdm(torch.split(input_reshaped, batch_size, dim=0)):
            output_chunks.append(F.conv1d(batch, kernel, padding=padding))
        output = torch.cat(output_chunks, dim=0)

    # Reshape back to (T, C, X, Y)
    out = output.reshape(C, X, Y, T).permute(3, 0, 1, 2)
    return attach_metadata(out, src_meta, copy_metadata=False) if src_meta is not None else out
