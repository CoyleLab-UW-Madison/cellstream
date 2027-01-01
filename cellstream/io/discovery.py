"""
cellstream.io.discovery

Folder image/mask pair discovery (including Cellpose `_cp_masks.*` and `_seg.npy`)
and optional mask loading helpers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch

from .streams import load_masks

VALID_IMAGE_EXTS = (".nd2", ".tif", ".tiff", ".zarr")


def _is_mask_filename(name: str) -> bool:
    """Return True if a filename looks like a segmentation mask rather than a raw movie."""
    low = name.lower()
    return ("_masks" in low) or ("_cp_masks" in low) or low.endswith("_seg.npy")


def _find_mask_for_stem(
    mask_root: Path,
    stem: str,
    base_stem: str,
    *,
    mask_pattern: Optional[str] = None,
    rel_subdir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a matching mask file in `mask_root` (supporting Cellpose `_cp_masks.*`, `_seg.npy`, and `mask_pattern`)."""
    search_dirs: List[Path] = []
    if rel_subdir is not None and str(rel_subdir) not in ("", "."):
        sub_dir = mask_root / rel_subdir
        if sub_dir.exists() and sub_dir.is_dir():
            search_dirs.append(sub_dir)
    search_dirs.append(mask_root)

    rel_candidates: List[str] = []
    if mask_pattern:
        pat = str(mask_pattern).strip()
        for fmt_vars in ({"stem": stem, "base_stem": base_stem}, {"stem": base_stem, "base_stem": base_stem}):
            try:
                formatted = pat.format(**fmt_vars)
            except KeyError as exc:
                raise ValueError(
                    f"Invalid mask_pattern '{mask_pattern}': unknown placeholder {exc}. "
                    "Supported placeholders: {stem}, {base_stem}."
                ) from exc
            if formatted not in rel_candidates:
                rel_candidates.append(formatted)

    stems_ordered = [stem] if stem == base_stem else [stem, base_stem]
    for st in stems_ordered:
        rel_candidates.extend(
            [
                f"{st}_cp_masks.tif",
                f"{st}_cp_masks.tiff",
                f"{st}_cp_masks.png",
                f"{st}_seg.npy",
                f"{st}_masks.tif",
                f"{st}_masks.tiff",
                f"{st}_masks.png",
                f"{st}_masks.npy",
            ]
        )
    for st in stems_ordered:
        rel_candidates.extend([f"{st}.tif", f"{st}.tiff", f"{st}.png"])

    for sdir in search_dirs:
        for rel_name in rel_candidates:
            cand = sdir / rel_name
            if cand.exists() and cand.is_file():
                return cand
    return None


def discover_image_and_mask_pairs(
    images_directory: Union[str, os.PathLike],
    masks_directory: Optional[Union[str, os.PathLike]] = None,
    mask_pattern: Optional[str] = None,
    include_glob: Optional[str] = None,
    exclude_glob: Optional[str] = None,
    recursive: bool = False,
) -> List[Tuple[Path, Optional[Path]]]:
    """
    Resolve `(image_path, optional_mask_path)` pairs from a single file, a `.zarr` store,
    a SPIM sequence folder, or a directory containing multiple microscopy datasets.

    Recognizes standard `{stem}_masks.*` as well as Cellpose `{stem}_cp_masks.{tif,tiff,png}`
    and `{stem}_seg.npy` masks, plus optional `mask_pattern`, `include_glob`, `exclude_glob`,
    and `recursive` traversal.
    """
    import fnmatch
    from ..metadata import is_spim_sequence_dir

    img_root = Path(images_directory)
    if not img_root.exists():
        raise FileNotFoundError(f"Images path not found: {img_root}")

    if img_root.is_file() or img_root.suffix.lower() == ".zarr" or (
        img_root.is_dir() and is_spim_sequence_dir(img_root)
    ):
        img_files = [img_root]
    else:
        collected: List[Path] = []

        def _scan_dir(cur_dir: Path) -> None:
            for p in sorted(cur_dir.iterdir(), key=lambda x: x.name):
                if p.name.startswith(".") or p.name.startswith("._"):
                    continue
                if p.is_dir():
                    if p.suffix.lower() == ".zarr" or is_spim_sequence_dir(p):
                        collected.append(p)
                    elif recursive:
                        _scan_dir(p)
                elif p.is_file():
                    if _is_mask_filename(p.name):
                        continue
                    if p.suffix.lower() in VALID_IMAGE_EXTS:
                        collected.append(p)

        _scan_dir(img_root)

        def _matches_glob(p: Path, pattern: str) -> bool:
            rel_s = p.relative_to(img_root).as_posix()
            return fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel_s, pattern)

        if include_glob:
            inc_pats = [include_glob] if isinstance(include_glob, str) else list(include_glob)
            collected = [p for p in collected if any(_matches_glob(p, pat) for pat in inc_pats)]
        if exclude_glob:
            exc_pats = [exclude_glob] if isinstance(exclude_glob, str) else list(exclude_glob)
            collected = [p for p in collected if not any(_matches_glob(p, pat) for pat in exc_pats)]

        img_files = sorted(collected, key=lambda x: str(x))

    if not img_files:
        raise FileNotFoundError(
            f"No microscopy files or SPIM/Zarr datasets ({VALID_IMAGE_EXTS}) found under {img_root}"
        )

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
                rel_sub = fp.parent.relative_to(img_root) if (img_root.is_dir() and fp != img_root) else None
                m_path = _find_mask_for_stem(
                    mask_root,
                    stem,
                    base_stem,
                    mask_pattern=mask_pattern,
                    rel_subdir=rel_sub,
                )
        pairs.append((fp, m_path))
    return pairs


def load_masks_optional(
    mask_path: Optional[Union[str, os.PathLike]],
    downsample_by: Optional[float] = None,
    z_policy: str = "max",
) -> Optional[torch.Tensor]:
    """
    Load an optional segmentation mask file (`.tif`, `.tiff`, `.png`, `.npy` including Cellpose
    `*_seg.npy`, `.nd2`, or `.zarr`), returning `None` if omitted.
    """
    if mask_path is None:
        return None
    return load_masks(str(mask_path), downsample_by=downsample_by, z_policy=z_policy)
