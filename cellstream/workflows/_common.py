"""
cellstream.workflows._common

Shared image/mask pairing and vectorized trace extraction helpers for workflows.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from ..io import load_masks
from ..metadata import is_spim_sequence_dir
from ..utils import scatter_mean_std

logger = logging.getLogger(__name__)

VALID_IMG_EXTS = (".nd2", ".tif", ".tiff", ".zarr")


def discover_image_and_mask_pairs(
    images_directory: Union[str, os.PathLike],
    masks_directory: Optional[Union[str, os.PathLike]] = None,
) -> List[Tuple[Path, Optional[Path]]]:
    """
    Resolve `(image_path, optional_mask_path)` pairs from either a file, a `.zarr` store,
    a SPIM sequence folder, or a directory containing multiple datasets.
    """
    img_root = Path(images_directory)
    if not img_root.exists():
        raise FileNotFoundError(f"Images path not found: {img_root}")

    if img_root.is_file() or img_root.suffix.lower() == ".zarr" or (
        img_root.is_dir() and is_spim_sequence_dir(img_root)
    ):
        img_files = [img_root]
    else:
        img_files = sorted(
            p
            for p in img_root.iterdir()
            if not p.name.startswith("._")
            and "_masks" not in p.name.lower()
            and (
                (p.is_file() and p.suffix.lower() in VALID_IMG_EXTS)
                or (p.is_dir() and p.suffix.lower() == ".zarr")
                or (p.is_dir() and is_spim_sequence_dir(p))
            )
        )

    if not img_files:
        raise FileNotFoundError(f"No microscopy files or SPIM/Zarr datasets ({VALID_IMG_EXTS}) found under {img_root}")

    mask_root = Path(masks_directory) if masks_directory else None
    pairs: List[Tuple[Path, Optional[Path]]] = []
    for fp in img_files:
        m_path: Optional[Path] = None
        if mask_root is not None:
            if not mask_root.exists():
                raise FileNotFoundError(f"Masks path not found: {mask_root}")
            if mask_root.is_file():
                m_path = mask_root
            else:
                stem = fp.stem
                base_stem = fp.name.split(".")[0]
                candidates = [
                    mask_root / f"{stem}_masks.tif",
                    mask_root / f"{stem}_masks.tiff",
                    mask_root / f"{stem}_masks.npy",
                    mask_root / f"{base_stem}_masks.tif",
                    mask_root / f"{base_stem}_masks.tiff",
                    mask_root / f"{stem}.tif",
                    mask_root / f"{stem}.tiff",
                    mask_root / f"{base_stem}.tif",
                ]
                for cand in candidates:
                    if cand.exists():
                        m_path = cand
                        break
        pairs.append((fp, m_path))
    return pairs


def load_masks_optional(
    mask_path: Optional[Path],
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
) -> Optional[torch.Tensor]:
    if mask_path is None:
        return None
    if mask_path.suffix.lower() == ".npy":
        arr = np.load(str(mask_path))
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="))
        return torch.from_numpy(np.ascontiguousarray(arr.astype(np.int32, copy=False)))
    return load_masks(str(mask_path), downsample_by=downsample_by, z_policy=z_policy)


def extract_cell_traces_from_stack(
    img_4d: torch.Tensor,
    masks: Union[torch.Tensor, np.ndarray],
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate `(T, C, H, W)` image stack over 2D `(H, W)` or 3D `(T, H, W)` integer
    masks in pure PyTorch using `scatter_mean_std`.

    Returns `(cell_ids, traces_N_C_T, area_px_N, centroids_yx_N_2)`.
    """
    T, C, H, W = img_4d.shape
    m_t = torch.as_tensor(np.asarray(masks) if not isinstance(masks, torch.Tensor) else masks, dtype=torch.int64)
    if m_t.dim() == 4:
        m_t = m_t.squeeze(1)

    pos = m_t[m_t > 0]
    if pos.numel() == 0:
        return [], np.empty((0, C, T), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=img_4d.device)
    lut[uniq.to(img_4d.device)] = torch.arange(N, dtype=torch.int64, device=img_4d.device)

    traces = np.full((N, C, T), np.nan, dtype=np.float32)
    m_dev = m_t.to(img_4d.device)

    if m_dev.dim() == 2:
        idx_flat = lut[m_dev.clamp(min=0, max=max_id).reshape(-1)]  # (H*W,)
        # Route background (`0`) and unmapped pixels (`-1`) into throwaway bin `N`
        # so a single vectorized scatter pass computes all `N` cell means at once.
        idx_safe = torch.where(idx_flat >= 0, idx_flat, N)
        src = img_4d.float().reshape(T * C, H * W)
        mean_tc, _ = scatter_mean_std(src, idx_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
        traces = mean_tc[:, :N].reshape(T, C, N).permute(2, 1, 0).detach().cpu().numpy().astype(np.float32)

        areas = torch.bincount(idx_flat[idx_flat >= 0], minlength=N).cpu().numpy().astype(np.float32)
        ys, xs = torch.where(idx_flat.view(H, W) >= 0)
        lbls = idx_flat.view(H, W)[ys, xs].cpu()
        sum_y = torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
        sum_x = torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
        centroids = np.column_stack([sum_y / np.maximum(areas, 1.0), sum_x / np.maximum(areas, 1.0)]).astype(np.float32)
        return cell_ids, traces, areas, centroids

    if m_dev.dim() == 3:
        if m_dev.shape[0] != T:
            raise ValueError(f"3D mask temporal dim {m_dev.shape[0]} does not match image T={T}")
        areas_t = np.zeros((N, T), dtype=np.float32)
        cy_acc = np.zeros(N, dtype=np.float64)
        cx_acc = np.zeros(N, dtype=np.float64)
        pix_acc = np.zeros(N, dtype=np.float64)
        for t in range(T):
            idx_t = lut[m_dev[t].clamp(min=0, max=max_id).reshape(-1)]
            valid_t = idx_t >= 0
            if not torch.any(valid_t):
                continue
            idx_t_safe = torch.where(valid_t, idx_t, N)
            mean_c, _ = scatter_mean_std(
                img_4d[t].float().reshape(C, H * W),
                idx_t_safe,
                dim=-1,
                dim_size=N + 1,
                unbiased=False,
                empty_fill=float("nan"),
            )
            traces[:, :, t] = mean_c[:, :N].T.detach().cpu().numpy().astype(np.float32)
            cnt_t = torch.bincount(idx_t[valid_t], minlength=N).cpu().numpy().astype(np.float32)
            areas_t[:, t] = cnt_t
            ys, xs = torch.where(idx_t.view(H, W) >= 0)
            lbls = idx_t.view(H, W)[ys, xs].cpu()
            cy_acc += torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
            cx_acc += torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
            pix_acc += cnt_t

        areas = np.nanmedian(np.where(areas_t > 0, areas_t, np.nan), axis=1).astype(np.float32)
        centroids = np.column_stack([cy_acc / np.maximum(pix_acc, 1.0), cx_acc / np.maximum(pix_acc, 1.0)]).astype(np.float32)
        return cell_ids, traces, areas, centroids

    raise ValueError(f"Expected 2D or 3D mask tensor, got {m_dev.dim()}D.")


def extract_cell_traces_from_volume(
    vol_5d: torch.Tensor,
    masks: Union[torch.Tensor, np.ndarray],
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate a 5D `(T, Z, C, H, W)` volume over 3D `(Z, H, W)` or 4D `(T, Z, H, W)` integer
    masks in pure PyTorch using `scatter_mean_std`.

    Returns `(cell_ids, traces_N_C_T, vox_counts_N, centroids_zyx_N_3)`.
    """
    if vol_5d.dim() != 5:
        raise ValueError(f"Expected 5D (T, Z, C, H, W) tensor, got {tuple(vol_5d.shape)}")
    T, Z, C, H, W = vol_5d.shape
    m_t = torch.as_tensor(np.asarray(masks) if not isinstance(masks, torch.Tensor) else masks, dtype=torch.int64)
    if m_t.dim() == 5:
        m_t = m_t.squeeze(2)

    pos = m_t[m_t > 0]
    if pos.numel() == 0:
        return [], np.empty((0, C, T), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    uniq = torch.unique(pos, sorted=True)
    cell_ids = [int(x) for x in uniq.tolist()]
    N = len(cell_ids)
    max_id = int(uniq[-1].item())

    lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=vol_5d.device)
    lut[uniq.to(vol_5d.device)] = torch.arange(N, dtype=torch.int64, device=vol_5d.device)
    m_dev = m_t.to(vol_5d.device)
    n_vox = Z * H * W

    if m_dev.dim() == 3:
        idx_flat = lut[m_dev.clamp(min=0, max=max_id).reshape(-1)]  # (Z*H*W,)
        idx_safe = torch.where(idx_flat >= 0, idx_flat, N)
        # Reorder (T, Z, C, H, W) -> (T, C, Z, H, W)
        src = vol_5d.permute(0, 2, 1, 3, 4).float().reshape(T * C, n_vox)
        mean_tc, _ = scatter_mean_std(src, idx_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
        traces = mean_tc[:, :N].reshape(T, C, N).permute(2, 1, 0).detach().cpu().numpy().astype(np.float32)

        counts = torch.bincount(idx_flat[idx_flat >= 0], minlength=N).cpu().numpy().astype(np.float32)
        zs, ys, xs = torch.where(idx_flat.view(Z, H, W) >= 0)
        lbls = idx_flat.view(Z, H, W)[zs, ys, xs].cpu()
        sz = torch.bincount(lbls, weights=zs.float().cpu(), minlength=N).numpy()
        sy = torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
        sx = torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
        centroids = np.column_stack([sz / np.maximum(counts, 1.0), sy / np.maximum(counts, 1.0), sx / np.maximum(counts, 1.0)]).astype(np.float32)
        return cell_ids, traces, counts, centroids

    if m_dev.dim() == 4:
        if m_dev.shape[0] != T:
            raise ValueError(f"4D mask temporal dim {m_dev.shape[0]} does not match volume T={T}")
        traces = np.full((N, C, T), np.nan, dtype=np.float32)
        vox_t = np.zeros((N, T), dtype=np.float32)
        cz_acc = np.zeros(N, dtype=np.float64)
        cy_acc = np.zeros(N, dtype=np.float64)
        cx_acc = np.zeros(N, dtype=np.float64)
        vox_acc = np.zeros(N, dtype=np.float64)

        for t in range(T):
            idx_t = lut[m_dev[t].clamp(min=0, max=max_id).reshape(-1)]
            valid_t = idx_t >= 0
            if not torch.any(valid_t):
                continue
            idx_t_safe = torch.where(valid_t, idx_t, N)
            src_t = vol_5d[t].permute(1, 0, 2, 3).float().reshape(C, n_vox)
            mean_c, _ = scatter_mean_std(src_t, idx_t_safe, dim=-1, dim_size=N + 1, unbiased=False, empty_fill=float("nan"))
            traces[:, :, t] = mean_c[:, :N].T.detach().cpu().numpy().astype(np.float32)
            cnt_t = torch.bincount(idx_t[valid_t], minlength=N).cpu().numpy().astype(np.float32)
            vox_t[:, t] = cnt_t
            zs, ys, xs = torch.where(idx_t.view(Z, H, W) >= 0)
            lbls = idx_t.view(Z, H, W)[zs, ys, xs].cpu()
            cz_acc += torch.bincount(lbls, weights=zs.float().cpu(), minlength=N).numpy()
            cy_acc += torch.bincount(lbls, weights=ys.float().cpu(), minlength=N).numpy()
            cx_acc += torch.bincount(lbls, weights=xs.float().cpu(), minlength=N).numpy()
            vox_acc += cnt_t

        counts = np.nanmedian(np.where(vox_t > 0, vox_t, np.nan), axis=1).astype(np.float32)
        centroids = np.column_stack(
            [cz_acc / np.maximum(vox_acc, 1.0), cy_acc / np.maximum(vox_acc, 1.0), cx_acc / np.maximum(vox_acc, 1.0)]
        ).astype(np.float32)
        return cell_ids, traces, counts, centroids

    raise ValueError(f"Expected 3D or 4D mask tensor, got {m_dev.dim()}D.")
