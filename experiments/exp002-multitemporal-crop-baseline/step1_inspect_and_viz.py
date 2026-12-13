import importlib.metadata
import json
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

import albumentations
import gdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from pyproj import Transformer
import terratorch
from terratorch.datamodules import MultiTemporalCropClassificationDataModule

WORK = Path("/content/exp2")
WORK.mkdir(parents=True, exist_ok=True)
DATASET_DIR = Path("/content/multi-temporal-crop-classification-subset")
TAR_PATH = Path("/content/multi-temporal-crop-classification-subset.tar.gz")

# 1. Download official dataset subset (~1 GB)
if not DATASET_DIR.is_dir():
    if not TAR_PATH.is_file():
        gdown.download("https://drive.google.com/uc?id=1SycflNslu47yfMg2i_z8FqYkhZQv7JQM", str(TAR_PATH), quiet=False)
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        tf.extractall("/content")

# 2. Setup official MultiTemporalCropClassificationDataModule
datamodule = MultiTemporalCropClassificationDataModule(
    batch_size=8,
    num_workers=2,
    data_root=str(DATASET_DIR),
    train_transform=[
        terratorch.datasets.transforms.FlattenTemporalIntoChannels(),
        albumentations.D4(),
        albumentations.pytorch.transforms.ToTensorV2(),
        terratorch.datasets.transforms.UnflattenTemporalFromChannels(n_timesteps=3),
    ],
    val_transform=None,
    test_transform=None,
    expand_temporal_dimension=True,
    use_metadata=False,
    reduce_zero_label=True,
)
datamodule.setup("fit")
datamodule.setup("test")

train_ds = datamodule.train_dataset
val_ds = datamodule.val_dataset
test_ds = datamodule.test_dataset

class_names = list(train_ds.class_names)
all_bands = list(train_ds.all_band_names)

def extract_chip_files(ds):
    for attr in ("image_files", "files", "data_files"):
        if hasattr(ds, attr):
            val = getattr(ds, attr)
            if isinstance(val, (list, tuple)) and len(val) > 0:
                return [str(p) for p in val]
    return []

train_files = extract_chip_files(train_ds)
val_files = extract_chip_files(val_ds)
test_files = extract_chip_files(test_ds)

# Inspect GeoTIFF metadata for all splits (CRS, resolution, geographic bounds, tile/year tokens)
def inspect_split_geo(file_list):
    crs_counts = Counter()
    resolutions = set()
    shapes = set()
    band_counts = set()
    dtypes = set()
    years = Counter()
    tiles = Counter()
    lon_min, lon_max = float("inf"), float("-inf")
    lat_min, lat_max = float("inf"), float("-inf")
    bboxes_wgs84 = []
    transformers = {}

    for fp in file_list:
        name = Path(fp).name
        m_tile = re.search(r"chip_(\d+_\d+)|T\d{2}[A-Z]{3}", name)
        if m_tile:
            tiles[m_tile.group(0)] += 1
        m_yr = re.search(r"(20\d{2})", name)
        if m_yr:
            years[m_yr.group(1)] += 1

        with rasterio.open(fp) as src:
            crs_str = str(src.crs)
            crs_counts[crs_str] += 1
            resolutions.add((round(abs(src.res[0]), 2), round(abs(src.res[1]), 2)))
            shapes.add((src.height, src.width))
            band_counts.add(src.count)
            dtypes.add(str(src.dtypes[0]))
            b = src.bounds
            if src.crs is not None:
                if crs_str not in transformers:
                    transformers[crs_str] = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
                tr = transformers[crs_str]
                x0, y0 = tr.transform(b.left, b.bottom)
                x1, y1 = tr.transform(b.right, b.top)
                lo_x, hi_x = min(x0, x1), max(x0, x1)
                lo_y, hi_y = min(y0, y1), max(y0, y1)
                lon_min = min(lon_min, lo_x)
                lon_max = max(lon_max, hi_x)
                lat_min = min(lat_min, lo_y)
                lat_max = max(lat_max, hi_y)
                bboxes_wgs84.append((name, lo_x, lo_y, hi_x, hi_y))

    return {
        "count": len(file_list),
        "crs_distribution": dict(crs_counts.most_common(10)),
        "pixel_resolutions_m": [list(r) for r in sorted(resolutions)],
        "spatial_shapes_hw": [list(s) for s in sorted(shapes)],
        "band_counts": sorted(band_counts),
        "dtypes": sorted(dtypes),
        "years_in_filenames": dict(years),
        "unique_tile_tokens": len(tiles),
        "wgs84_bbox": {
            "lon_min": round(lon_min, 4) if lon_min < float("inf") else None,
            "lon_max": round(lon_max, 4) if lon_max > float("-inf") else None,
            "lat_min": round(lat_min, 4) if lat_min < float("inf") else None,
            "lat_max": round(lat_max, 4) if lat_max > float("-inf") else None,
        },
        "_bboxes": bboxes_wgs84,
        "_tiles": set(tiles.keys()),
    }

train_geo = inspect_split_geo(train_files)
val_geo = inspect_split_geo(val_files)
test_geo = inspect_split_geo(test_files)

# 3. Spatial & Temporal Data Leakage Audit
train_names = set(Path(p).name for p in train_files)
val_names = set(Path(p).name for p in val_files)
test_names = set(Path(p).name for p in test_files)

def count_spatial_overlaps(bboxes_a, bboxes_b):
    overlaps = 0
    min_dist_deg = float("inf")
    # Vectorized bbox overlap & centroid distance check
    if not bboxes_a or not bboxes_b:
        return 0, None
    a = np.array([[x[1], x[2], x[3], x[4]] for x in bboxes_a], dtype=np.float64)
    b = np.array([[x[1], x[2], x[3], x[4]] for x in bboxes_b], dtype=np.float64)
    ca = np.column_stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2])
    cb = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])

    for i in range(len(a)):
        ox = (a[i, 0] < b[:, 2]) & (a[i, 2] > b[:, 0])
        oy = (a[i, 1] < b[:, 3]) & (a[i, 3] > b[:, 1])
        ov = ox & oy
        overlaps += int(ov.sum())
        d = np.hypot(ca[i, 0] - cb[:, 0], ca[i, 1] - cb[:, 1]).min()
        if d < min_dist_deg:
            min_dist_deg = float(d)
    # Approximate km at ~38 deg N (1 deg lat ~ 111 km, 1 deg lon ~ 88 km -> ~100 km/deg)
    return overlaps, round(min_dist_deg * 100.0, 3)

tv_spatial_overlaps, tv_min_dist_km = count_spatial_overlaps(train_geo["_bboxes"], val_geo["_bboxes"])
tt_spatial_overlaps, tt_min_dist_km = count_spatial_overlaps(train_geo["_bboxes"], test_geo["_bboxes"])

# Class pixel distribution across train and val
def class_pixel_dist(ds):
    counts = np.zeros(len(class_names) + 1, dtype=np.int64)  # last bucket = ignore (-1)
    for i in range(len(ds)):
        mask = ds[i]["mask"]
        if hasattr(mask, "numpy"):
            mask = mask.numpy()
        vals, cnts = np.unique(mask, return_counts=True)
        for v, c in zip(vals, cnts):
            if 0 <= int(v) < len(class_names):
                counts[int(v)] += int(c)
            else:
                counts[-1] += int(c)
    total_valid = int(counts[:-1].sum())
    return {
        "total_valid_pixels": total_valid,
        "ignored_pixels": int(counts[-1]),
        "class_pct": {
            class_names[i]: round(100.0 * int(counts[i]) / max(1, total_valid), 2)
            for i in range(len(class_names))
        },
    }

# Use val_ds (unaugmented) and a quick unaugmented scan of masks for train
train_mask_dist = class_pixel_dist(train_ds)
val_mask_dist = class_pixel_dist(val_ds)

# Sample tensor shape check
sample0 = val_ds[0]
sample_img_shape = list(sample0["image"].shape)
sample_mask_shape = list(sample0["mask"].shape)

# 4. Generate 3-timestep satellite imagery + crop label visualization (4 diverse val chips)
# Pick 4 val chips with the highest number of distinct crop classes
chip_diversity = []
for i in range(min(len(val_ds), 120)):
    m = val_ds[i]["mask"].numpy()
    u = [int(v) for v in np.unique(m) if 0 <= int(v) < len(class_names)]
    chip_diversity.append((len(u), i))
chip_diversity.sort(reverse=True)
selected_idxs = [idx for _, idx in chip_diversity[:4]]

cmap = plt.get_cmap("tab20", len(class_names))
colors = [cmap(i) for i in range(len(class_names))]

def stretch_rgb(img_chw):
    # HLS bands order in MultiTemporalCrop: [BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2]
    # RGB = indices [2, 1, 0]
    rgb = np.stack([img_chw[2], img_chw[1], img_chw[0]], axis=-1).astype(np.float32)
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / max(1e-6, p98 - p2), 0.0, 1.0)

fig, axes = plt.subplots(4, 4, figsize=(16, 16))
for row, idx in enumerate(selected_idxs):
    item = val_ds[idx]
    img = item["image"].numpy()  # shape [C, T, H, W] or [T, C, H, W]
    mask = item["mask"].numpy()
    # Handle [C, T, H, W] vs [T, C, H, W]
    if img.ndim == 4 and img.shape[0] == 6 and img.shape[1] == 3:
        # [C, T, H, W] -> transpose to [T, C, H, W]
        img = np.transpose(img, (1, 0, 2, 3))
    for t in range(3):
        axes[row, t].imshow(stretch_rgb(img[t]))
        axes[row, t].set_title(f"Val Chip #{idx} — T{t+1} RGB" if row == 0 else f"Chip #{idx} — T{t+1}")
        axes[row, t].axis("off")

    rgb_mask = np.zeros((*mask.shape, 3), dtype=np.float32)
    for c_idx in range(len(class_names)):
        rgb_mask[mask == c_idx] = colors[c_idx][:3]
    rgb_mask[mask < 0] = [0.15, 0.15, 0.15]
    axes[row, 3].imshow(rgb_mask)
    axes[row, 3].set_title(f"Crop Label Mask (13 classes)" if row == 0 else f"Chip #{idx} — Labels")
    axes[row, 3].axis("off")

legend_patches = [mpatches.Patch(color=colors[i][:3], label=f"{i}: {class_names[i]}") for i in range(len(class_names))]
legend_patches.append(mpatches.Patch(color=(0.15, 0.15, 0.15), label="Ignore / No-data (-1)"))
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Multi-Temporal Crop Classification Subset: 3 Timesteps (HLS RGB) & Crop Labels", fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0.05, 1, 0.98])
plt.savefig(WORK / "dataset_temporal_samples.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Strip internal lists before JSON serialization
for d in (train_geo, val_geo, test_geo):
    d.pop("_bboxes", None)
    d.pop("_tiles", None)

audit = {
    "dataset_dir": str(DATASET_DIR),
    "tar_size_mb": round(TAR_PATH.stat().st_size / (1024 * 1024), 2) if TAR_PATH.exists() else None,
    "splits": {
        "train_chips": len(train_ds),
        "val_chips": len(val_ds),
        "test_chips": len(test_ds),
        "val_and_test_identical_files": (val_files == test_files),
    },
    "sample_tensor_shapes": {
        "image_shape": sample_img_shape,
        "mask_shape": sample_mask_shape,
        "all_band_names": all_bands,
        "n_timesteps": 3,
        "n_classes": len(class_names),
        "class_names": class_names,
    },
    "geo_metadata": {
        "train": train_geo,
        "val": val_geo,
        "test": test_geo,
    },
    "leakage_audit": {
        "train_val_filename_overlap": len(train_names & val_names),
        "train_test_filename_overlap": len(train_names & test_names),
        "val_test_filename_overlap": len(val_names & test_names),
        "train_val_spatial_bbox_overlaps": tv_spatial_overlaps,
        "train_val_min_centroid_dist_approx_km": tv_min_dist_km,
        "train_test_spatial_bbox_overlaps": tt_spatial_overlaps,
        "train_test_min_centroid_dist_approx_km": tt_min_dist_km,
        "train_years": train_geo["years_in_filenames"],
        "val_years": val_geo["years_in_filenames"],
        "test_years": test_geo["years_in_filenames"],
    },
    "class_pixel_distribution": {
        "train": train_mask_dist,
        "val": val_mask_dist,
    },
    "sample_filenames": {
        "train_first_3": [Path(p).name for p in train_files[:3]],
        "val_first_3": [Path(p).name for p in val_files[:3]],
    },
}

with open(WORK / "dataset_audit.json", "w") as f:
    json.dump(audit, f, indent=2)

print(json.dumps(audit, indent=2))
