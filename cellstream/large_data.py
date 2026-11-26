"""
cellstream.large_data

Utilities for handling and processing very large timeseries datasets that exceed system memory.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import zarr
from tqdm.auto import tqdm

from .io import _sanitize_metadata, create_zarr_array, open_stream, resolve_zarr_compressor

logger = logging.getLogger(__name__)


def convert_to_t_chunked_zarr(
    input_filename,
    output_zarr,
    spatial_chunk=(64, 64),
    temp_dir=None,
    compressor="default",
    dtype=np.float32,
    normalize=False,
    downsample_scale=None,
    z_policy="max",
    channels: Optional[Sequence[int]] = None,
    t_slice: Optional[slice] = None,
    t_stride: int = 1,
    prefer_shm: bool = True,
    **z_kwargs,
):
    """
    Convert a large microscopy image (ND2, TIFF, Zarr; 3D/4D/5D Z-stack) into a T-chunked
    Zarr array `(T, C, X, Y)` with chunks `(T, C, chunk_x, chunk_y)` and persisted
    `.attrs['acquisition']` metadata.

    Uses a bounded-memory two-pass pipeline staged automatically in `/dev/shm` when
    space allows (`prefer_shm=True`) and `temp_dir` is not explicitly overridden.
    """
    input_filename = str(input_filename)
    compressor = resolve_zarr_compressor(compressor)

    with open_stream(input_filename) as stream:
        plan = stream.plan(
            downsample_by=downsample_scale,
            t_stride=t_stride,
            t_slice=t_slice,
            channels=channels,
            z_policy=z_policy,
        )
        meta_out = stream.metadata.transformed(
            downsample_by=downsample_scale,
            t_stride=t_stride,
            t_slice=t_slice,
            channels=channels,
            z_reduced=(str(z_policy).lower() != "keep"),
            z_policy=z_policy,
        )

        T = int(meta_out.sizes.get("T", 1))
        C = int(meta_out.sizes.get("C", 1))
        out_X = int(meta_out.sizes.get("Y", 1))
        out_Y = int(meta_out.sizes.get("X", 1))

        stage_root = temp_dir
        if stage_root is None:
            stage_root = plan.staging_dir if prefer_shm else tempfile.gettempdir()

        t_chunk_size = min(
            T,
            max(1, 100_000_000 // max(1, C * out_X * out_Y * np.dtype(dtype).itemsize)),
        )
        temp_zarr_path = tempfile.mkdtemp(dir=stage_root, prefix="cellstream_temp_")

        from .utils import normalize_histogram

        try:
            tmp_z = create_zarr_array(
                temp_zarr_path,
                shape=(T, C, out_X, out_Y),
                dtype=dtype,
                chunks=(t_chunk_size, C, out_X, out_Y),
                compressor=compressor,
                overwrite=True,
            )

            logger.info(
                f"Pass 1/2: Streaming and pre-processing frames (T={T}, staging={stage_root})..."
            )
            t_idx_arr = stream._resolve_t_indices(t_slice, t_stride)
            focus_weights = stream._resolve_focus_weights(t_idx_arr, channels, z_policy, z_kwargs)
            z_kw = dict(z_kwargs)
            z_kw.pop("focus_weights", None)

            step = max(1, min(plan.chunk_frames, t_chunk_size))
            with tqdm(total=T, desc="Reading frames") as pbar:
                for s in range(0, T, step):
                    e = min(s + step, T)
                    chunk = stream.read_frames(
                        t_idx_arr[s:e].tolist(),
                        channels=channels,
                        z_policy=z_policy,
                        downsample_by=downsample_scale,
                        focus_weights=focus_weights,
                        **z_kw,
                    )
                    if normalize:
                        chunk = normalize_histogram(chunk)
                    tmp_z[s:e, :, :, :] = chunk.cpu().numpy().astype(dtype)
                    pbar.update(e - s)

            chunk_t = T
            chunk_c = C
            chunk_x, chunk_y = spatial_chunk

            out_z = create_zarr_array(
                str(output_zarr),
                shape=(T, C, out_X, out_Y),
                dtype=dtype,
                chunks=(chunk_t, chunk_c, min(chunk_x, out_X), min(chunk_y, out_Y)),
                compressor=compressor,
                overwrite=True,
            )

            logger.info(f"Pass 2/2: Rechunking to spatial blocks {spatial_chunk}...")
            x_blocks = (out_X + chunk_x - 1) // chunk_x
            y_blocks = (out_Y + chunk_y - 1) // chunk_y
            total_blocks = x_blocks * y_blocks

            with tqdm(total=total_blocks, desc="Writing spatial blocks") as pbar:
                for x in range(0, out_X, chunk_x):
                    for y in range(0, out_Y, chunk_y):
                        x_end = min(x + chunk_x, out_X)
                        y_end = min(y + chunk_y, out_Y)
                        out_z[:, :, x:x_end, y:y_end] = tmp_z[:, :, x:x_end, y:y_end]
                        pbar.update(1)

            try:
                out_z.attrs["acquisition"] = _sanitize_metadata(meta_out.to_dict())
            except Exception as exc:
                logger.warning(f"Could not attach acquisition metadata to {output_zarr}: {exc}")

            logger.info(f"Rechunking complete. Output saved to {output_zarr}.")
            return out_z

        finally:
            if os.path.exists(temp_zarr_path):
                try:
                    shutil.rmtree(temp_zarr_path)
                except OSError as e:
                    logger.warning(f"Failed to remove temporary directory {temp_zarr_path}: {e}")


def _init_zarr_structure(group, data_template, full_X, full_Y, chunk_x, chunk_y, compressor):
    if "_attrs" in data_template and isinstance(data_template["_attrs"], dict):
        for k, v in data_template["_attrs"].items():
            group.attrs[str(k)] = _sanitize_metadata(v)

    for k, v in data_template.items():
        if k == "_attrs":
            continue
        if isinstance(v, dict):
            subgroup = group.create_group(str(k))
            _init_zarr_structure(subgroup, v, full_X, full_Y, chunk_x, chunk_y, compressor)
        else:
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            elif not isinstance(v, np.ndarray):
                v = np.asarray(v)

            if v.ndim < 2:
                shape = v.shape
                chunks = v.shape
            else:
                shape = list(v.shape)
                shape[-2] = full_X
                shape[-1] = full_Y
                chunks = list(v.shape)
                chunks[-2] = min(chunk_x, full_X)
                chunks[-1] = min(chunk_y, full_Y)

            create_zarr_array(
                group,
                name=str(k),
                shape=tuple(shape),
                dtype=v.dtype,
                chunks=tuple(chunks),
                compressor=compressor,
                overwrite=True,
            )


def _write_block_to_zarr(group, data_block, x_slice, y_slice):
    for k, v in data_block.items():
        if k == "_attrs":
            continue
        if isinstance(v, dict):
            _write_block_to_zarr(group[str(k)], v, x_slice, y_slice)
        else:
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            elif not isinstance(v, np.ndarray):
                v = np.asarray(v)

            if v.ndim < 2:
                group[str(k)][:] = v
            else:
                group[str(k)][..., x_slice, y_slice] = v


def process_t_chunked_zarr(zarr_path, output_zarr_path, process_fn, **kwargs):
    """
    Process a T-chunked Zarr store block by block using a custom processing function (e.g. CWT).
    Supports processing functions that return either a single tensor or a nested dictionary of tensors.
    """
    z_in = zarr.open(str(zarr_path), mode="r")

    T, C, X, Y = z_in.shape
    chunk_t, chunk_c, chunk_x, chunk_y = z_in.chunks

    if chunk_t != T:
        warnings.warn(
            "The input Zarr does not appear to be T-chunked (chunk_t != T). "
            "Processing may be extremely slow and memory intensive."
        )

    first_block_x = min(chunk_x, X)
    first_block_y = min(chunk_y, Y)

    test_array = np.asarray(z_in[:, :, 0:first_block_x, 0:first_block_y])
    if test_array.dtype.byteorder not in ("=", "|"):
        test_array = test_array.astype(test_array.dtype.newbyteorder("="))
    test_block = torch.from_numpy(test_array)
    test_out = process_fn(test_block, **kwargs)

    compressor = resolve_zarr_compressor("default")

    is_dict = isinstance(test_out, dict)

    if is_dict:
        z_out = zarr.open_group(str(output_zarr_path), mode="w")
        _init_zarr_structure(z_out, test_out, X, Y, chunk_x, chunk_y, compressor)
    else:
        if not isinstance(test_out, torch.Tensor):
            test_out = torch.as_tensor(test_out)
        T_out, C_out, _, _ = test_out.shape
        z_out = create_zarr_array(
            str(output_zarr_path),
            shape=(T_out, C_out, X, Y),
            dtype=test_out.numpy().dtype,
            chunks=(T_out, C_out, min(chunk_x, X), min(chunk_y, Y)),
            compressor=compressor,
            overwrite=True,
        )

    if hasattr(z_in, "attrs") and "acquisition" in z_in.attrs:
        try:
            z_out.attrs["acquisition"] = _sanitize_metadata(dict(z_in.attrs["acquisition"]))
        except Exception:
            pass

    x_blocks = (X + chunk_x - 1) // chunk_x
    y_blocks = (Y + chunk_y - 1) // chunk_y
    total_blocks = x_blocks * y_blocks

    with tqdm(total=total_blocks, desc="Processing blocks") as pbar:
        for x in range(0, X, chunk_x):
            for y in range(0, Y, chunk_y):
                x_end = min(x + chunk_x, X)
                y_end = min(y + chunk_y, Y)

                if x == 0 and y == 0:
                    out_block = test_out
                else:
                    block_array = np.asarray(z_in[:, :, x:x_end, y:y_end])
                    if block_array.dtype.byteorder not in ("=", "|"):
                        block_array = block_array.astype(block_array.dtype.newbyteorder("="))
                    block = torch.from_numpy(block_array)
                    out_block = process_fn(block, **kwargs)

                full_x_slice = slice(x, x_end)
                full_y_slice = slice(y, y_end)

                if is_dict:
                    _write_block_to_zarr(z_out, out_block, full_x_slice, full_y_slice)
                else:
                    if isinstance(out_block, torch.Tensor):
                        out_block = out_block.detach().cpu().numpy()
                    z_out[..., full_x_slice, full_y_slice] = out_block
                pbar.update(1)

    return z_out
