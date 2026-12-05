"""
CWT Example 2: Single-Movie Single-Cell Trajectories & Spatial Zarr Crops

Demonstrates `process_cwt_image_cellstreams` on a 3-channel agonist-stimulation
movie (`minD` carrier in Channel 0, `pkc_activity` in Channel 1, and
`pka_activity` in Channel 2) paired with tracked cell segmentation masks.
"""

from pathlib import Path
import cellstream

HERE = Path(__file__).resolve().parent
image_path = HERE / "timeseries_for_cwt.tif"
masks_path = HERE / "timeseries_masks_for_cwt.tif"
crop_out_path = HERE / "cwt_example_crops.zarr"

print("Loading image and masks...")
timeseries_image = cellstream.load_image(str(image_path))
track_masks = cellstream.load_masks(str(masks_path))

print("Processing image with CWT and generating single-cell crops...")
df, crop_root = cellstream.cwt.process_cwt_image_cellstreams(
    timeseries_image,
    track_masks,
    # Wavelet scale range covering the ~10-45 mHz carrier band (dt = 3 s)
    min_scale=25,
    max_scale=150,
    num_filter_banks=1,
    blocks=50,
    use_gpu=True,
    bank_method="sort",
    normalize_amplitudes=False,
    normalize_histogram=True,
    # Lock PKC (Ch 1) and PKA (Ch 2) measurements onto the MinD (Ch 0) carrier ridge
    channel_names=["minD", "pkc_activity", "pka_activity"],
    carrier_channel=0,
    channel_outputs={
        0: ["amp", "freq", "phase"],
        1: ["amp", "phase_difference"],
        2: ["amp", "phase_difference"],
    },
    image_filename=image_path.name,
    masks_filename=masks_path.name,
    # Also write per-cell spatial crops with attached summary statistics
    crop_zarrs=True,
    return_timeseries=True,
    crop_output_path=str(crop_out_path),
    crop_kwargs={"padding_fraction": 0.2, "show_progress": True, "min_mask_size": 100},
)

print("\n--- Processing Complete ---")
print(f"Dataframe shape: {df.shape}")
print("\nFirst few rows of extracted single-cell CWT trajectories:")
print(df.head())

cells_group = crop_root["cells"] if "cells" in crop_root else crop_root
cell_groups = list(cells_group.group_keys())
print(f"\nGenerated Zarr store at: {crop_root.store.path}")
print(f"Number of cells extracted into Zarr store: {len(cell_groups)}")

if cell_groups:
    first_cell = cell_groups[0]
    print(f"\nAttributes attached to {first_cell} (includes extracted summary stats):")
    for key, value in cells_group[first_cell].attrs.items():
        if str(key).startswith("extracted_"):
            print(f"  {key}: {value}")
