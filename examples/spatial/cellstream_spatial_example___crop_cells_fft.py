"""
Spatial Crop Example (FFT): Per-Cell Spectral Feature Cropping to Zarr

Demonstrates `crop_zarr_from_masks` with full-frame FFT feature maps: each
segmented cell receives its own Zarr group containing its cropped timeseries,
FFT amplitude/phase/z-score maps, and binary cell mask with full `(Y, X)` geometry.
"""

from pathlib import Path
import numpy as np
import cellstream
from cellstream.utils import get_compute_device

HERE = Path(__file__).resolve().parent
image_path = HERE.parent / "images" / "example_timeseries_mini_0.tif"
masks_path = HERE.parent / "masks" / "example_timeseries_mini_0_masks.tif"
output_path = HERE / "example_cell_crops.zarr"
device = str(get_compute_device(use_gpu=True))

# 1. Load a timeseries image and its 2D segmentation mask
image = cellstream.load_image(str(image_path))
masks = cellstream.load_masks(str(masks_path))

print(f"Image shape: {image.shape}")   # (T=361, C=2, Y=250, X=250)
print(f"Masks shape: {masks.shape}")   # (Y=250, X=250)
print(f"Unique cell labels: {int(masks.max())}")

# 2. Generate FFT features (keeping the normalized timeseries for cropping)
fft_features = cellstream.fft.generate_fft_features(
    image,
    normalize_histogram=True,
    batch_size="auto",
    device=device,
    max_bin=50,
    fft_features_to_process=["full_amplitude", "normalized_amplitude", "z_score", "phase"],
    return_timeseries=True,
)

print(f"\nFFT feature keys: {[k for k in fft_features if k != '_attrs']}")
for k, v in fft_features.items():
    if k != "_attrs" and hasattr(v, "shape"):
        print(f"  {k}: {tuple(v.shape)}")

# 3. Crop per-cell features into a structured Zarr store
root = cellstream.crop_zarr_from_masks(
    features=fft_features,
    label_image=masks,
    output_path=str(output_path),
    padding_fraction=0.1,
    min_padding_px=2,
)

print("\n--- Crop results ---")
print(f"Output zarr: {output_path.name}")
print(f"Number of cell groups: {root.attrs['num_cells']}")

# 4. Inspect Cell 1's bounding box metadata and stored arrays
cell = root["cell_1"]
cell_attrs = dict(cell.attrs)

print("\n--- Cell 1 metadata ---")
print(f"  Label ID:       {cell_attrs['label_id']}")
print(f"  Bbox (original): {cell_attrs['bbox_original']}  (y_min, y_max, x_min, x_max in full image)")
print(f"  Bbox (padded):   {cell_attrs['bbox_padded']}")
print(f"  Centroid (y,x):  {cell_attrs['centroid_yx']}")
print(f"  Area (pixels):   {cell_attrs['area_pixels']}")
print(f"  Crop shape:      {cell_attrs['crop_shape']}")

print("\n--- Cell 1 arrays ---")
for key in cell.keys():
    arr = cell[key]
    if hasattr(arr, "shape"):
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")

# 5. Verify spatial alignment against the original image coordinates
y0, y1, x0, x1 = cell_attrs["bbox_padded"]
original_crop = image[:, :, y0:y1, x0:x1].numpy()
zarr_crop = np.asarray(cell["timeseries"][:])

print("\n--- Data integrity check ---")
print(f"  Original image crop shape: {original_crop.shape}")
print(f"  Zarr timeseries crop shape: {zarr_crop.shape}")
assert original_crop.shape == zarr_crop.shape, "Shape mismatch!"
print("  [OK] Shapes match -- crop maps directly back to full-frame coordinates")

# 6. Apply the binary cell mask to isolate intracellular pixels (`NaN` outside cell)
cell_mask = np.asarray(cell["mask"][:])
print("\n--- Applying mask ---")
print(f"  Mask shape: {cell_mask.shape}, nonzero pixels: {cell_mask.sum()}")

masked_timeseries = zarr_crop.copy()
masked_timeseries[:, :, cell_mask == 0] = np.nan
print(f"  Masked timeseries shape: {masked_timeseries.shape}")
print(f"  NaN fraction: {np.isnan(masked_timeseries).mean():.1%} (area outside cell)")
print(f"\nDone! Cell crops saved to: {output_path.name}")
