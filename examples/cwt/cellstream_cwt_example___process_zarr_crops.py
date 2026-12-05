"""
Zarr Pipeline Step 3: Compute Per-Cell CWT Features on Cropped Zarr Stores

Consumes the per-cell `.zarr` crop stores produced by
`examples/spatial/cellstream_spatial_example___extract_zarr_crops.py` and writes
CWT amplitude, frequency, phase, and cross-channel phase difference arrays
back into each cell's Zarr group.
"""

from pathlib import Path
from cellstream.cwt.process import process_zarr_store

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
            min_scale=25,
            max_scale=150,
            num_filter_banks=1,
            carrier_channel=1,
            channel_outputs={
                0: ["amp", "phase_difference"],
                1: ["amp", "freq", "phase"],
            },
        )


if __name__ == "__main__":
    main()
