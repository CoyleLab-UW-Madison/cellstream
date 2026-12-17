"""
cellstream.hilbert

Temporal Hilbert transform for computing analytic signals and instantaneous
oscillation envelope amplitude and phase across microscopy movies.
"""

from __future__ import annotations

from typing import Any

import torch
from tqdm.auto import tqdm

from .utils import normalize_dims, normalize_histogram as norm_hist


def hilbert_transform(
    image: Any,
    normalize_histogram: bool = True,
    batch_size: int | str | None = "auto",
    device: str | torch.device | None = None,
    return_type: str = "amp_phase",  # 'amp_phase', 'real_imag', or 'complex'
) -> dict[str, torch.Tensor] | torch.Tensor:
    """
    Compute the temporal Hilbert analytic signal $z(t) = x(t) + i\\,\\mathcal{H}[x](t)$
    along time (`dim=0`) across a `(T, C, Y, X)` microscopy time-series.

    Note for Biologists
    -------------------
    Instantaneous Hilbert phase `angle(z)` (in radians, `[-pi, pi]`) is physically
    meaningful when each pixel trace is dominated by a single narrowband oscillation.
    For noisy or multi-component raw fluorescence traces, bandpass-filter around your
    oscillation frequency first (`cellstream.filters.create_bandpass_filter` +
    `apply_fir_filter`) or use wavelet phase (`cellstream.cwt`).

    Returns
    -------
    dict[str, torch.Tensor] | torch.Tensor
        - `'amp_phase'`: `{'amplitude': (T, C, Y, X), 'phase': (T, C, Y, X)}` (radians `[-pi, pi]`)
        - `'real_imag'`: `{'real': (T, C, Y, X), 'imag': (T, C, Y, X)}`
        - `'complex'`: `torch.complex64` analytic tensor of shape `(T, C, Y, X)`
    """
    from .tensor import attach_metadata, extract_metadata
    from .utils import get_auto_batch_size

    src_meta = extract_metadata(image, copy_obj=False)
    image = normalize_dims(image, 1)
    if not image.is_complex() and image.dtype not in (torch.float32, torch.float64):
        image = image.float()
    T, C, X, Y = image.shape

    # Optionally standardize each frame to zero mean and unit variance to counter global bleaching drift
    if normalize_histogram:
        image = norm_hist(image)

    # Subtract each pixel's temporal mean so phase revolves around the oscillation midpoint rather than baseline offset
    mean_image = image.mean(axis=0)
    image = image - mean_image

    if device is None:
        device = image.device

    if batch_size == "auto":
        batch_size = get_auto_batch_size(
            (T * C,),
            dtype=image.dtype,
            device=device,
            bytes_per_element_multiplier=12,  # Account for complex FFT intermediate buffers
        )

    # Stream flattened pixel columns in memory-safe batches through the Fourier quadrature shift
    if batch_size is not None:
        b_sz = int(batch_size)
        image = image.reshape(T, C, X * Y)
        bar = tqdm(total=X * Y)
        ht_image = torch.zeros((T, C, X * Y), dtype=torch.complex64)

        for start in range(0, X * Y, b_sz):
            end = min(start + b_sz, X * Y)
            batch = image[:, :, start:end].to(device)
            ht_chunk = _process_hilbert_batch(batch)
            ht_image[:, :, start:end] = ht_chunk.cpu()
            bar.update(end - start)

        bar.close()
        ht_image = ht_image.reshape(T, C, X, Y)
    else:
        ht_image = _process_hilbert_batch(image.to(device)).reshape(T, C, X, Y)

    def _wrap(t: torch.Tensor) -> torch.Tensor:
        """Reattach acquisition metadata to real-valued output tensors when present."""
        return attach_metadata(t, src_meta, copy_metadata=False) if src_meta is not None else t

    if return_type == "amp_phase":
        return {"amplitude": _wrap(ht_image.abs()), "phase": _wrap(ht_image.angle())}
    elif return_type == "real_imag":
        return {"real": _wrap(ht_image.real), "imag": _wrap(ht_image.imag)}
    else:
        return ht_image


def _process_hilbert_batch(batch: torch.Tensor) -> torch.Tensor:
    """
    Construct the complex analytic signal along axis 0 (`T`) by shifting positive
    Fourier frequencies by -90 degrees (`-1j`) to obtain the quadrature component.
    """
    T = batch.shape[0]
    freqs = torch.fft.rfft(batch, axis=0)
    # Multiply positive frequencies by -i (-90 deg shift) and zero the 0 Hz DC bin
    transforms = -1j * freqs
    transforms[0] = 0
    imaginary = torch.fft.irfft(transforms, n=T, axis=0)
    real = batch

    return torch.complex(real, imaginary)
