"""
Zarr Pipeline Step 4: Compute Phase Defects, Wave Velocity & FTLE Fields

Scans per-cell `.zarr` crop stores for `phase` movies produced by Step 2 (FFT) or
Step 3 (CWT) and computes:
  - `winding_number`: +1/-1 spiral-wave topological phase defects
  - `velocity`: instantaneous wave propagation vector field (pixels/frame)
  - `ftle_forward` / `ftle_backward`: repelling wave sources and attracting collision sinks
"""

from pathlib import Path
from cellstream.phase.process import process_zarr_store

HERE = Path(__file__).resolve().parent


def main():
    crops_dir = HERE.parent / "zarr_crops"
    zarr_stores = sorted(crops_dir.glob("*.zarr")) if crops_dir.is_dir() else []

    if not zarr_stores:
        print(
            "No `.zarr` crop stores found in `examples/zarr_crops/`.\n"
            "Run `python examples/spatial/cellstream_spatial_example___extract_zarr_crops.py` "
            "followed by the CWT or FFT crop script first."
        )
        return

    for zarr_path in zarr_stores:
        print(f"\n--- Processing {zarr_path.name} ---")
        process_zarr_store(
            zarr_path=str(zarr_path),
            force=True,
            phase_features_to_process=["winding_number", "velocity", "ftle_forward", "ftle_backward"],
            smooth_sigma=1.0,
            defect_window_size=3,
        )


if __name__ == "__main__":
    main()
