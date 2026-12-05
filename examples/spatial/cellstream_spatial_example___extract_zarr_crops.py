"""
Zarr Pipeline Step 1: Extract Per-Cell Spatial Zarr Crops

Decouples raw image cropping from downstream spectral/phase transforms by
slicing every segmented cell in `examples/images/` and `examples/masks/` into
compact per-cell Zarr groups under `examples/zarr_crops/`.
"""

from pathlib import Path
from cellstream.spatial import process_folder_to_crop_zarrs

HERE = Path(__file__).resolve().parent


def main():
    images_dir = HERE.parent / "images"
    masks_dir = HERE.parent / "masks"
    output_dir = HERE.parent / "zarr_crops"

    if not images_dir.is_dir() or not masks_dir.is_dir():
        print(f"Expected input directories `{images_dir}` and `{masks_dir}` were not found.")
        return

    print("Starting Zarr crop extraction...")
    process_folder_to_crop_zarrs(
        images_dir=str(images_dir),
        masks_dir=str(masks_dir),
        output_dir=str(output_dir),
        channel_name="timeseries",
        padding_fraction=0.1,  # 10% context margin around each cell's bounding box
        show_progress=True,
        min_mask_size=350,     # Exclude small debris masks (< 350 px)
    )

    print("\nExtraction complete! You can now run the FFT, CWT, or Phase crop scripts.")


if __name__ == "__main__":
    main()
