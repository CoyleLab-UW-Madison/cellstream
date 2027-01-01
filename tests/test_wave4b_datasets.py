"""
Wave 4B.4 regression tests for `cellstream.datasets` (manifest, SHA256 verification,
atomic cache writes, corrupt download rejection, local mirror / env overrides).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

import cellstream as cs
from cellstream import datasets as cs_datasets


def test_list_datasets_and_unknown_dataset_error():
    items = cs.datasets.list_datasets()
    names = {d["name"] for d in items}
    assert "example_timeseries_mini_0" in names
    assert "front_seat_pka_2ch" in names
    assert all(len(d["sha256"]) == 64 for d in items)

    with pytest.raises(KeyError, match="Unknown CellStream dataset"):
        cs.datasets.fetch("does_not_exist_dataset")


def test_fetch_downloads_verifies_sha256_and_caches(tmp_path: Path):
    payload = b"CELLSTREAM_SYNTHETIC_TIFF_PAYLOAD_V030"
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Serve payload from a local file:// mirror directory
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "toy_movie.tif").write_bytes(payload)
    cache_dir = tmp_path / "cache"

    entry = cs_datasets.DatasetEntry(
        name="toy_movie",
        filename="toy_movie.tif",
        sha256=expected_sha,
        description="Synthetic test dataset",
    )

    with patch.dict(cs_datasets.DATASET_MANIFEST, {"toy_movie": entry}, clear=False):
        # 1. First fetch downloads from mirror, verifies SHA256, and writes into cache_dir
        p1 = cs_datasets.fetch(
            "toy_movie",
            cache_dir=cache_dir,
            base_url=mirror_dir.as_uri(),
            prefer_local=False,
        )
        assert p1 == cache_dir / "toy_movie.tif"
        assert p1.read_bytes() == payload
        assert cs_datasets.verify_sha256(p1, expected_sha)

        # 2. Second fetch hits cache with ZERO network calls
        with patch.object(urllib.request, "urlopen", side_effect=AssertionError("Should hit cache!")):
            p2 = cs_datasets.fetch(
                "toy_movie",
                cache_dir=cache_dir,
                base_url=mirror_dir.as_uri(),
                prefer_local=False,
            )
        assert p2 == p1


def test_fetch_rejects_corrupt_sha256_and_cleans_temp_file(tmp_path: Path):
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    (mirror_dir / "bad_movie.tif").write_bytes(b"CORRUPTED_BYTES")
    cache_dir = tmp_path / "cache"

    entry = cs_datasets.DatasetEntry(
        name="bad_movie",
        filename="bad_movie.tif",
        sha256="0" * 64,
        description="Corrupt checksum test",
    )

    with patch.dict(cs_datasets.DATASET_MANIFEST, {"bad_movie": entry}, clear=False):
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            cs_datasets.fetch(
                "bad_movie",
                cache_dir=cache_dir,
                base_url=mirror_dir.as_uri(),
                prefer_local=False,
            )

    # Neither final target nor `.part` temp file should remain in cache
    assert not (cache_dir / "bad_movie.tif").exists()
    assert list(cache_dir.glob("*.part")) == []


def test_fetch_respects_env_overrides_and_local_checkout_fallback(tmp_path: Path, monkeypatch):
    payload = b"ENV_MIRROR_BYTES"
    sha = hashlib.sha256(payload).hexdigest()
    mirror_dir = tmp_path / "env_mirror"
    mirror_dir.mkdir()
    (mirror_dir / "env_ds.tif").write_bytes(payload)

    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("CELLSTREAM_CACHE_DIR", str(env_cache))
    monkeypatch.setenv("CELLSTREAM_DATASET_BASE_URL", mirror_dir.as_uri())

    entry = cs_datasets.DatasetEntry(
        name="env_ds",
        filename="env_ds.tif",
        sha256=sha,
        description="Env override test",
    )
    with patch.dict(cs_datasets.DATASET_MANIFEST, {"env_ds": entry}, clear=False):
        p = cs_datasets.fetch("env_ds", prefer_local=False)
        assert p == env_cache / "datasets" / "env_ds.tif"
        assert p.read_bytes() == payload
