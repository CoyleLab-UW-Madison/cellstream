"""
CWT Example 3: Batch Folder Processing & Cohort Visualization

Processes an entire directory of multi-channel time-series movies (`examples/images/`)
and matching segmentation masks (`examples/masks/`) via `process_folder_cwt_cellstreams`,
consolidating all single-cell CWT trajectories into one tidy DataFrame.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import cellstream

HERE = Path(__file__).resolve().parent
images_dir = HERE.parent / "images"
masks_dir = HERE.parent / "masks"
scatter_path = HERE / "cwt_folder_scatter.png"

print("Processing folder of images with CWT...")
data = cellstream.cwt.process_folder_cwt_cellstreams(
    str(images_dir),
    str(masks_dir),
    # Wavelet scale band and automatic memory-bounded block sizing
    min_scale=25,
    max_scale=150,
    num_filter_banks=1,
    blocks="auto",
    use_gpu=True,
    bank_method="sort",
    normalize_amplitudes=False,
    normalize_histogram=True,
    # Channel assignment: MinD (Ch 1) is the primary carrier; MinE (Ch 0) is queried against it
    channel_names=["minE", "minD"],
    carrier_channel=1,
    channel_outputs={
        0: ["amp", "phase_difference"],
        1: ["amp", "freq", "phase"],
    },
    sampling={"fs": 1.0, "N": 361},
    # Write per-movie single-cell Zarr crops into a local output folder
    crop_zarrs=True,
    crop_output_dir=str(HERE / "folder_crops"),
    return_timeseries=True,
    crop_kwargs={"padding_fraction": 0.2, "show_progress": True, "min_mask_size": 100},
)

print("\n--- Folder Processing Complete ---")
print(f"Dataframe shape: {data.shape}")
print("\nFirst few rows of extracted single-cell CWT trajectories:")
print(data.head())

if not data.empty:
    bank0_data = data[data["filter_bank"] == 0] if "filter_bank" in data.columns else data
    if not bank0_data.empty:
        print("\nPlotting time-averaged minE amplitude vs. minD amplitude per cell...")
        mean_stats = (
            bank0_data.groupby(["image_filename", "cell_id", "channel", "feature"])["mean"]
            .mean()
            .unstack(["channel", "feature"])
        )
        mean_stats.columns = [f"{ch}_{feat}" for ch, feat in mean_stats.columns]
        mean_stats = mean_stats.reset_index()

        if "minD_amp" in mean_stats.columns and "minE_amp" in mean_stats.columns:
            plt.figure(figsize=(8, 6))
            plt.scatter(mean_stats["minD_amp"], mean_stats["minE_amp"], alpha=0.65, edgecolors="w", s=45)
            plt.title("Single-Cell Time-Averaged minE vs. minD CWT Amplitude")
            plt.xlabel("Mean minD CWT Amplitude")
            plt.ylabel("Mean minE CWT Amplitude")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(scatter_path, dpi=150)
            plt.close()
            print(f"Saved example scatter plot to '{scatter_path.name}'")
else:
    print("No data extracted.")
