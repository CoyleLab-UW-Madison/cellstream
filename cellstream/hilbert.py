"""
cellstream.hilbert

Hilbert transform for computing analytical signals and instantaneous phase/amplitude.
"""

import torch
from tqdm.auto import tqdm
from .utils import normalize_dims, normalize_histogram as norm_hist

def hilbert_transform(
    image,
    normalize_histogram=True,
    batch_size='auto',
    device=None,
    return_type='amp_phase' # 'amp_phase', 'real_imag', or 'complex'
):
    """
    Compute the temporal Hilbert analytic signal $z(t) = x(t) + i\\,\\mathcal{H}[x](t)$
    across a `(T, C, Y, X)` microscopy time-series.

    Note for Biologists
    -------------------
    Instantaneous Hilbert phase `angle(z)` is well-defined when each pixel trace
    is dominated by a single narrowband oscillation. For noisy or broadband raw
    fluorescence traces, apply `cellstream.filters.create_bandpass_filter` +
    `apply_fir_filter` around your oscillation band first (or use CWT phase).

    Returns depending on `return_type`:
    - `'amp_phase'`: dict with `'amplitude'` and `'phase'` (`[-pi, pi]`) tensors
    - `'real_imag'`: dict with `'real'` and `'imag'` tensors
    - `'complex'`: complex64 analytic tensor `(T, C, Y, X)`
    """
    from .tensor import attach_metadata, extract_metadata
    from .utils import get_auto_batch_size

    src_meta = extract_metadata(image, copy_obj=False)
    image = normalize_dims(image, 1)
    if not image.is_complex() and image.dtype not in (torch.float32, torch.float64):
        image = image.float()
    T, C, X, Y = image.shape
    
    if normalize_histogram:
        image = norm_hist(image)

    mean_image = image.mean(axis=0)
    image = image - mean_image

    if device is None:
        device = image.device

    if batch_size == 'auto':
        batch_size = get_auto_batch_size(
            (T * C,), 
            dtype=image.dtype, 
            device=device,
            bytes_per_element_multiplier=12 # Complex operations need more overhead
        )

    if batch_size is not None:
        image = image.reshape(T, C, X * Y)
        bar = tqdm(total=X * Y)
        ht_image = torch.zeros((T, C, X * Y), dtype=torch.complex64)

        for start in range(0, X * Y, batch_size):
            end = min(start + batch_size, X * Y)
            batch = image[:, :, start:end].to(device)
            ht_chunk = _process_hilbert_batch(batch)
            ht_image[:, :, start:end] = ht_chunk.cpu()
            bar.update(end - start)
        
        bar.close()
        ht_image = ht_image.reshape(T, C, X, Y)
    else:
        ht_image = _process_hilbert_batch(image.to(device)).reshape(T, C, X, Y)

    def _wrap(t):
        return attach_metadata(t, src_meta, copy_metadata=False) if src_meta is not None else t

    if return_type == 'amp_phase':
        return {'amplitude': _wrap(ht_image.abs()), 'phase': _wrap(ht_image.angle())}
    elif return_type == 'real_imag':
        return {'real': _wrap(ht_image.real), 'imag': _wrap(ht_image.imag)}
    else:
        return ht_image

def _process_hilbert_batch(batch):
    """
    Construct the analytic signal along axis 0 (`T`) by shifting positive Fourier
    frequencies by -90 degrees (`-1j`) to obtain the quadrature component.
    """
    T = batch.shape[0]
    freqs = torch.fft.rfft(batch, axis=0)  
    transforms = -1j * freqs
    transforms[0] = 0 # zero DC
    imaginary = torch.fft.irfft(transforms, n=T, axis=0)
    real = batch
    
    return torch.complex(real, imaginary)
