"""
cellstream.datasets

Lightweight SHA256-verified dataset fetcher and local cache (`~/.cache/cellstream/datasets`)
backed by GitHub Releases / Zenodo assets (with local checkout fallback and
`CELLSTREAM_DATASET_BASE_URL` / `CELLSTREAM_CACHE_DIR` environment overrides).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

DEFAULT_BASE_URL: str = (
    "https://github.com/CoyleLab-UW-Madison/cellstream/releases/download/v0.3.0-data"
)
DEFAULT_CACHE_DIR: Path = Path.home() / ".cache" / "cellstream" / "datasets"


@dataclass(frozen=True)
class DatasetEntry:
    """Manifest entry describing a downloadable CellStream example dataset."""

    name: str
    filename: str
    sha256: str
    description: str
    relative_local_path: str = ""
    url: Optional[str] = None


DATASET_MANIFEST: Dict[str, DatasetEntry] = {
    "example_timeseries_mini_0": DatasetEntry(
        name="example_timeseries_mini_0",
        filename="example_timeseries_mini_0.tif",
        sha256="9ea2003e97d61f18ee3cdbc701a30f7946a29d2d40bc3f482927f3feb8e83a1e",
        description="Tutorial 01/02 2-channel MinE/MinD live-cell oscillation movie (361x2x250x250, dt=1.0 s).",
        relative_local_path="examples/images/example_timeseries_mini_0.tif",
    ),
    "example_timeseries_mini_0_masks": DatasetEntry(
        name="example_timeseries_mini_0_masks",
        filename="example_timeseries_mini_0_masks.tif",
        sha256="e496306af879935ea9ce288f8675f62208bc03e934820c7de4540cf6af7ae64d",
        description="Segmentation masks paired with example_timeseries_mini_0.tif.",
        relative_local_path="examples/masks/example_timeseries_mini_0_masks.tif",
    ),
    "front_seat_pka_2ch": DatasetEntry(
        name="front_seat_pka_2ch",
        filename="front_seat_pka_2ch.ome.tif",
        sha256="e63e0acf9798c8144cd32318df130919816654c3876760fcc759fa6dff23ceff",
        description="Tutorial 03 2-channel Front-Seat (MinD-coupled) PKA biosensor OME-TIFF movie.",
        relative_local_path="TUTORIALS/base_cases/03_dual_phase_unmixing/data/front_seat_pka_2ch.ome.tif",
    ),
    "front_seat_pka_2ch_masks": DatasetEntry(
        name="front_seat_pka_2ch_masks",
        filename="front_seat_pka_2ch_masks.tif",
        sha256="5e0d19cbc3293b8e76ca8b75e798b55445a2a262a790961155ac64b115cecd78",
        description="Cell masks paired with front_seat_pka_2ch.ome.tif.",
        relative_local_path="TUTORIALS/base_cases/03_dual_phase_unmixing/masks/front_seat_pka_2ch_masks.tif",
    ),
    "back_seat_pka_3ch": DatasetEntry(
        name="back_seat_pka_3ch",
        filename="back_seat_pka_3ch.ome.tif",
        sha256="d980fd1d95084acbe6a28c326c9f0e1a7c97d31c2c28cf253c711e63bf7f5b6d",
        description="Tutorial 03 3-channel Back-Seat (MinE-coupled + live Ch2 carrier) PKA biosensor OME-TIFF movie.",
        relative_local_path="TUTORIALS/base_cases/03_dual_phase_unmixing/data/back_seat_pka_3ch.ome.tif",
    ),
    "back_seat_pka_3ch_masks": DatasetEntry(
        name="back_seat_pka_3ch_masks",
        filename="back_seat_pka_3ch_masks.tif",
        sha256="82b7616d356892bace21b911c2bf8a4ccdffc065ff8b6c33a258c50edf6ccc78",
        description="Cell masks paired with back_seat_pka_3ch.ome.tif.",
        relative_local_path="TUTORIALS/base_cases/03_dual_phase_unmixing/masks/back_seat_pka_3ch_masks.tif",
    ),
}


def get_cache_dir(cache_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the local dataset cache directory (`CELLSTREAM_CACHE_DIR` or `~/.cache/cellstream/datasets`)."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("CELLSTREAM_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser() / "datasets"
    return DEFAULT_CACHE_DIR


def compute_sha256(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA256 digest of a file using streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Union[str, Path], expected_sha256: str) -> bool:
    """Return `True` iff `path` exists and matches `expected_sha256` (case-insensitive)."""
    p = Path(path)
    if not p.is_file():
        return False
    return compute_sha256(p).lower() == str(expected_sha256).strip().lower()


def list_datasets() -> List[Dict[str, str]]:
    """Return metadata records for all registered CellStream example datasets."""
    return [
        {
            "name": e.name,
            "filename": e.filename,
            "sha256": e.sha256,
            "description": e.description,
        }
        for e in DATASET_MANIFEST.values()
    ]


def _resolve_local_checkout_path(entry: DatasetEntry) -> Optional[Path]:
    """Return an existing local repository checkout file if it matches `entry`."""
    if not entry.relative_local_path:
        return None
    repo_root = Path(__file__).resolve().parent.parent
    cand = repo_root / entry.relative_local_path
    return cand if cand.is_file() else None


def fetch(
    name: str,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    base_url: Optional[str] = None,
    force_download: bool = False,
    verify_hash: bool = True,
    prefer_local: bool = True,
    timeout_s: float = 60.0,
) -> Path:
    """
    Fetch a registered CellStream tutorial/example dataset with SHA256 verification.

    Checks the local cache (`~/.cache/cellstream/datasets`) first, optionally uses a
    matching file from a local editable repository checkout when `prefer_local=True`,
    and otherwise downloads atomically from GitHub Releases / Zenodo (or
    `CELLSTREAM_DATASET_BASE_URL` / `base_url`) and verifies its SHA256 checksum
    before committing it to the cache.
    """
    if name not in DATASET_MANIFEST:
        avail = ", ".join(sorted(DATASET_MANIFEST.keys()))
        raise KeyError(f"Unknown CellStream dataset '{name}'. Available datasets: {avail}")

    entry = DATASET_MANIFEST[name]
    cdir = get_cache_dir(cache_dir)
    target = cdir / entry.filename

    # 1. Return verified cached file immediately
    if not force_download and target.is_file():
        if (not verify_hash) or verify_sha256(target, entry.sha256):
            return target

    # 2. Reuse verified local checkout asset when developing inside a source checkout
    if prefer_local and not force_download:
        local_p = _resolve_local_checkout_path(entry)
        if local_p is not None and ((not verify_hash) or verify_sha256(local_p, entry.sha256)):
            return local_p

    # 3. Download atomically into a temp file, verify SHA256, then move into cache
    cdir.mkdir(parents=True, exist_ok=True)
    eff_base = (
        base_url
        or os.environ.get("CELLSTREAM_DATASET_BASE_URL")
        or DEFAULT_BASE_URL
    ).rstrip("/")
    url = entry.url or f"{eff_base}/{entry.filename}"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{entry.filename}.", suffix=".part", dir=str(cdir))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        with urllib.request.urlopen(url, timeout=float(timeout_s)) as resp, open(tmp_path, "wb") as out_fh:
            shutil.copyfileobj(resp, out_fh)

        if verify_hash:
            actual = compute_sha256(tmp_path)
            if actual.lower() != entry.sha256.lower():
                raise ValueError(
                    f"SHA256 mismatch for dataset '{name}' downloaded from {url}: "
                    f"expected {entry.sha256}, got {actual}"
                )

        os.replace(str(tmp_path), str(target))
        return target
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


__all__ = [
    "DATASET_MANIFEST",
    "DEFAULT_BASE_URL",
    "DEFAULT_CACHE_DIR",
    "DatasetEntry",
    "compute_sha256",
    "fetch",
    "get_cache_dir",
    "list_datasets",
    "verify_sha256",
]
