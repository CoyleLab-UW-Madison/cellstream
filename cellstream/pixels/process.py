"""
cellstream.pixels.process

Segmentation-free pixel-level oscillation profiling for mapping how local
protein concentrations and stoichiometry encode wave frequency and amplitude.
"""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd
import torch

from ..fft import generate_fft_features
from ..io import load_image
from ..registration import register_and_transform_image_timeseries

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    from rich.table import Table
    from rich.tree import Tree

    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def profile_image_pixels(
    img: Any,
    channel_names: Sequence[str] | Mapping[int, str] | None = None,
    c_val: float = 35.0,
    min_bin: int = 4,
    max_bin: int = 40,
    filter_method: str | Callable[[torch.Tensor], torch.Tensor] = "product",
    filter_channel: int = 0,
    peak_constraint: str = "exactly_one",
    device: str | None = None,
    max_fft_bin: int = 50,
    fft_batch_size: int | str | None = "auto",
    filename_label: str = "unknown",
) -> pd.DataFrame:
    """
    Profile oscillatory pixels directly from a `(T, C, Y, X)` movie without
    requiring cell segmentation masks.

    Biological & Algorithmic Summary
    --------------------------------
    1. Computes per-pixel temporal FFT spectra (`z_score`, amplitude, phase) up to `max_fft_bin`.
    2. Combines spectral Z-scores across channels via `filter_method`
       (`'product'` multiplies Z-scores across channels to select pixels where
       all channels oscillate coherently; `'min'`, `'max'`, `'channel'`, or a
       custom callable are also supported).
    3. Identifies oscillatory pixels whose composite Z-score exceeds `c_val`
       within `[min_bin, max_bin)` subject to `peak_constraint` (`'exactly_one'`
       rejects multi-harmonic or broadband noisy pixels; `'at_least_one'` keeps
       any supra-threshold pixel).
    4. Returns a tidy `pandas.DataFrame` recording each oscillatory pixel's `(x, y)`
       coordinates, temporal mean expression levels (e.g. `E`, `D`), dominant
       frequency bin `F_bin`, and per-channel spectral amplitudes and Z-scores.

    Returns
    -------
    pandas.DataFrame
        Per-pixel table of oscillatory coordinates, mean expression levels, and FFT metrics.
    """
    # Capture call parameters for DataFrame provenance before creating local intermediates
    run_metadata = locals().copy()
    if hasattr(img, "shape"):
        run_metadata["img"] = f"Tensor/Array(shape={list(img.shape)})"
    else:
        run_metadata["img"] = "Unknown Image Format"

    from ..utils import get_compute_device, normalize_dims

    img = normalize_dims(img, 1)
    if not img.is_floating_point():
        img = img.float()

    if device is None:
        device = str(get_compute_device(use_gpu=True))

    # Compute per-pixel temporal rFFT amplitude, normalized amplitude, and spectral Z-score cubes
    results = generate_fft_features(
        img,
        device=device,
        max_bin=max_fft_bin,
        batch_size=fft_batch_size,
    )

    num_channels = img.shape[1]
    if channel_names is None:
        if num_channels == 2:
            channel_map: Mapping[int, str] = {0: "E", 1: "D"}
        else:
            channel_map = {c: f"C{c}" for c in range(num_channels)}
    elif isinstance(channel_names, list):
        channel_map = {i: name for i, name in enumerate(channel_names)}
    elif isinstance(channel_names, Mapping):
        channel_map = channel_names
    else:
        channel_map = {i: name for i, name in enumerate(channel_names)}

    z_score = results["z_score"]

    # Combine per-channel spectral SNR maps into a composite oscillatory confidence score
    if callable(filter_method):
        compz = filter_method(z_score)
    elif filter_method == "product":
        compz = torch.prod(z_score, dim=1, keepdim=True)
    elif filter_method == "min":
        compz, _ = torch.min(z_score, dim=1, keepdim=True)
    elif filter_method == "max":
        compz, _ = torch.max(z_score, dim=1, keepdim=True)
    elif filter_method == "channel":
        compz = z_score[:, filter_channel : filter_channel + 1, :, :]
    else:
        raise ValueError(f"Unknown filter_method: {filter_method}")

    # Gate pixels by supra-threshold peak count inside the physiological oscillation band [min_bin, max_bin)
    compz_slice = compz[min_bin:max_bin]
    clamps = torch.where(compz_slice > c_val, 1, 0)

    sum_clamps = clamps.sum(dim=0)
    if peak_constraint == "exactly_one":
        testpix = torch.where(sum_clamps == 1, 1, 0)
    elif peak_constraint == "at_least_one":
        testpix = torch.where(sum_clamps >= 1, 1, 0)
    elif peak_constraint == "none":
        testpix = torch.ones_like(sum_clamps)
    else:
        raise ValueError(f"Unknown peak_constraint: {peak_constraint}")

    fft_peak_bin = torch.argmax(compz_slice, dim=0)
    mask_indices = torch.where(testpix == 1)

    if len(mask_indices[0]) == 0:
        schema = ["y", "x", "F_bin", "filename"]
        for name in channel_map.values():
            schema.extend([name, f"{name}_sd", f"{name}_amp", f"{name}_norm_amp", f"{name}_z"])
        return pd.DataFrame(columns=schema)

    y_coords = mask_indices[1].cpu().numpy()
    x_coords = mask_indices[2].cpu().numpy()
    f_bin = fft_peak_bin[mask_indices].cpu().numpy() + min_bin

    data_dict: dict[str, Any] = {
        "y": y_coords,
        "x": x_coords,
        "F_bin": f_bin,
        "filename": filename_label,
    }

    # Extract temporal mean expression levels and peak spectral metrics at each selected pixel
    amp_max, _ = results["full_amplitude"][min_bin:max_bin].max(dim=0, keepdim=True)
    norm_amp_max, _ = results["normalized_amplitude"][min_bin:max_bin].max(dim=0, keepdim=True)
    z_max, _ = results["z_score"][min_bin:max_bin].max(dim=0, keepdim=True)

    for c, name in channel_map.items():
        mean_val = img[:, c, :, :].mean(dim=0, keepdim=True)
        std_val = img[:, c, :, :].std(dim=0, keepdim=True)

        amp_val = amp_max[:, c, :, :]
        norm_amp_val = norm_amp_max[:, c, :, :]
        z_val = z_max[:, c, :, :]

        data_dict[name] = mean_val[mask_indices].cpu().numpy()
        data_dict[f"{name}_sd"] = std_val[mask_indices].cpu().numpy()
        data_dict[f"{name}_amp"] = amp_val[mask_indices].cpu().numpy()
        data_dict[f"{name}_norm_amp"] = norm_amp_val[mask_indices].cpu().numpy()
        data_dict[f"{name}_z"] = z_val[mask_indices].cpu().numpy()

    result = pd.DataFrame(data_dict)
    result.attrs = run_metadata
    return result


def batch_profile_pixels(
    file_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    channel_names: Sequence[str] | Mapping[int, str] | None = None,
    c_val: float = 35.0,
    min_bin: int = 4,
    max_bin: int = 40,
    filter_method: str | Callable[[torch.Tensor], torch.Tensor] = "product",
    filter_channel: int = 0,
    peak_constraint: str = "exactly_one",
    register_images: bool = True,
    registration_kwargs: Mapping[str, Any] | None = None,
    device: str | None = None,
    max_fft_bin: int = 50,
    fft_batch_size: int | str | None = "auto",
    show_progress: bool = True,
    progress_callback: Callable[[], Any] | None = None,
    use_gpu: bool | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Profile oscillatory pixels across a directory or sequence of microscopy movie
    files (with optional stage-drift registration prior to FFT) and concatenate all
    selected pixels into a single `pandas.DataFrame`.
    """
    from ..utils import empty_device_cache, get_compute_device

    if device is None and use_gpu is not None:
        device = str(get_compute_device(use_gpu=bool(use_gpu)))

    run_metadata = locals().copy()
    all_data_frames = []

    if isinstance(file_paths, (str, os.PathLike)):
        logger.info(f"Converting {file_paths} to list of paths...")
        resolved_paths: Sequence[str | os.PathLike[str]] = [
            path for path in Path(file_paths).iterdir() if path.is_file()
        ]
    else:
        resolved_paths = file_paths

    iterator: Any = resolved_paths
    if progress_callback is None and show_progress:
        if RICH_AVAILABLE:
            from rich.progress import track

            iterator = track(resolved_paths, description="[bold green]Processing pixel stats...", console=console)
        else:
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(resolved_paths, desc="Processing pixel stats")
            except ImportError:
                pass

    for i, fp in enumerate(iterator):
        if progress_callback is not None:
            progress_callback()
        fp_path = Path(fp)
        if show_progress and progress_callback is None and not RICH_AVAILABLE and "tqdm" not in str(type(iterator)):
            logger.info(f"[{i + 1}/{len(resolved_paths)}] Processing: {fp_path.name} ...")

        try:
            loaded_img = load_image(str(fp_path))
            # Optionally align stage drift before temporal FFT so pixel coordinates track fixed cellular sites
            if register_images:
                reg_kwargs = dict(registration_kwargs or {})
                loaded_img = register_and_transform_image_timeseries(loaded_img, **reg_kwargs)
            df = profile_image_pixels(
                img=loaded_img,
                channel_names=channel_names,
                c_val=c_val,
                min_bin=min_bin,
                max_bin=max_bin,
                filter_method=filter_method,
                filter_channel=filter_channel,
                peak_constraint=peak_constraint,
                device=device,
                max_fft_bin=max_fft_bin,
                fft_batch_size=fft_batch_size,
                filename_label=fp_path.name,
            )
            if not df.empty:
                all_data_frames.append(df)
        except Exception as e:
            logger.error(f"Error processing {fp_path.name}: {e}")

        gc.collect()
        empty_device_cache(device)

    if all_data_frames:
        if show_progress:
            logger.info("Consolidating all data...")
        result = pd.concat(all_data_frames, ignore_index=True)
    else:
        result = pd.DataFrame()

    result.attrs = run_metadata
    return result
