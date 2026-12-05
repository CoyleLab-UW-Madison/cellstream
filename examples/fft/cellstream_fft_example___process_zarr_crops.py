"""
Zarr Pipeline Step 2: Compute Per-Cell FFT Features on Cropped Zarr Stores

Consumes the per-cell `.zarr` crop stores created by
`examples/spatial/cellstream_spatial_example___extract_zarr_crops.py` and writes
FFT amplitude, phase, and spectral Z-score maps into each cell's Zarr group.
"""

from pathlib import Path
from cellstream.fft.process import process_zarr_store

HERE = Path(__file__).resolve().parent


def main():
    crops_dir = HERE.parent / "zarr_crops"
    zarr_stores = sorted(crops_dir.glob("*.zarr")) if crops_dir.is_dir() else []

    if not zarr_stores:
        print(
            "No `.zarr` crop stores found in `examples/zarr_crops/`.\n"
            "Run `python examples/spatial/cellstream_spatial_example___extract_zarr_crops.py` first."
        )
        return

    for zarr_path in zarr_stores:
        print(f"\n--- Processing {zarr_path.name} ---")
        process_zarr_store(
            zarr_path=str(zarr_path),
            force=False,
            fft_features_to_process=["full_amplitude", "phase", "z_score"],
        )


if __name__ == "__main__":
    main()
