# Colab Session: terramind-crop

## Session Created: 2026-12-13 05:05:35
- Endpoint: `gpu-t4-s-ft-usc1b1-2njfmwnxoi8bf`

*File Operation*: `ls` on `/content/exp2`

### Execution (2026-12-13 05:08:39)
```python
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

```

**Output**:
```
{
  "dataset_dir": "/content/multi-temporal-crop-classification-subset",
  "tar_size_mb": 1040.62,
  "splits": {
    "train_chips": 462,
    "val_chips": 250,
    "test_chips": 250,
    "val_and_test_identical_files": true
  },
  "sample_tensor_shapes": {
    "image_shape": [
      6,
      3,
      224,
      224
    ],
    "mask_shape": [
      224,
      224
    ],
    "all_band_names": [
      "BLUE",
      "GREEN",
      "RED",
      "NIR_NARROW",
      "SWIR_1",
      "SWIR_2"
    ],
    "n_timesteps": 3,
    "n_classes": 13,
    "class_names": [
      "Natural Vegetation",
      "Forest",
      "Corn",
      "Soybeans",
      "Wetlands",
      "Developed / Barren",
      "Open Water",
      "Winter Wheat",
      "Alfalfa",
      "Fallow / Idle Cropland",
      "Cotton",
      "Sorghum",
      "Other"
    ]
  },
  "geo_metadata": {
    "train": {
      "count": 462,
      "crs_distribution": {
        "EPSG:5070": 462
      },
      "pixel_resolutions_m": [
        [
          30.0,
          30.0
        ]
      ],
      "spatial_shapes_hw": [
        [
          224,
          224
        ]
      ],
      "band_counts": [
        18
      ],
      "dtypes": [
        "int16"
      ],
      "years_in_filenames": {},
      "unique_tile_tokens": 462,
      "wgs84_bbox": {
        "lon_min": -123.5034,
        "lon_max": -74.3261,
        "lat_min": 26.0091,
        "lat_max": 48.9908
      }
    },
    "val": {
      "count": 250,
      "crs_distribution": {
        "EPSG:5070": 250
      },
      "pixel_resolutions_m": [
        [
          30.0,
          30.0
        ]
      ],
      "spatial_shapes_hw": [
        [
          224,
          224
        ]
      ],
      "band_counts": [
        18
      ],
      "dtypes": [
        "int16"
      ],
      "years_in_filenames": {},
      "unique_tile_tokens": 250,
      "wgs84_bbox": {
        "lon_min": -122.8794,
        "lon_max": -77.3211,
        "lat_min": 26.1305,
        "lat_max": 48.8788
      }
    },
    "test": {
      "count": 250,
      "crs_distribution": {
        "EPSG:5070": 250
      },
      "pixel_resolutions_m": [
        [
          30.0,
          30.0
        ]
      ],
      "spatial_shapes_hw": [
        [
          224,
          224
        ]
      ],
      "band_counts": [
        18
      ],
      "dtypes": [
        "int16"
      ],
      "years_in_filenames": {},
      "unique_tile_tokens": 250,
      "wgs84_bbox": {
        "lon_min": -122.8794,
        "lon_max": -77.3211,
        "lat_min": 26.1305,
        "lat_max": 48.8788
      }
    }
  },
  "leakage_audit": {
    "train_val_filename_overlap": 0,
    "train_test_filename_overlap": 0,
    "val_test_filename_overlap": 250,
    "train_val_spatial_bbox_overlaps": 31,
    "train_val_min_centroid_dist_approx_km": 5.997,
    "train_test_spatial_bbox_overlaps": 31,
    "train_test_min_centroid_dist_approx_km": 5.997,
    "train_years": {},
    "val_years": {},
    "test_years": {}
  },
  "class_pixel_distribution": {
    "train": {
      "total_valid_pixels": 23181312,
      "ignored_pixels": 0,
      "class_pct": {
        "Natural Vegetation": 17.56,
        "Forest": 11.72,
        "Corn": 14.45,
        "Soybeans": 11.85,
        "Wetlands": 11.13,
        "Developed / Barren": 9.41,
        "Open Water": 2.09,
        "Winter Wheat": 4.22,
        "Alfalfa": 3.55,
        "Fallow / Idle Cropland": 2.67,
        "Cotton": 3.05,
        "Sorghum": 1.92,
        "Other": 6.36
      }
    },
    "val": {
      "total_valid_pixels": 12544000,
      "ignored_pixels": 0,
      "class_pct": {
        "Natural Vegetation": 21.17,
        "Forest": 11.76,
        "Corn": 11.8,
        "Soybeans": 8.38,
        "Wetlands": 8.82,
        "Developed / Barren": 7.65,
        "Open Water": 1.71,
        "Winter Wheat": 5.97,
        "Alfalfa": 2.74,
        "Fallow / Idle Cropland": 3.21,
        "Cotton": 4.83,
        "Sorghum": 3.68,
        "Other": 8.29
      }
    }
  },
  "sample_filenames": {
    "train_first_3": [
      "chip_003_062_merged.tif",
      "chip_003_063_merged.tif",
      "chip_010_063_merged.tif"
    ],
    "val_first_3": [
      "chip_024_087_merged.tif",
      "chip_033_196_merged.tif",
      "chip_034_112_merged.tif"
    ]
  }
}
```

### Execution (2026-12-13 05:11:29)
```python
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import albumentations
import lightning.pytorch as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import terratorch
from terratorch.datamodules import MultiTemporalCropClassificationDataModule

WORK = Path("/content/exp2")
WORK.mkdir(parents=True, exist_ok=True)
DATASET_DIR = Path("/content/multi-temporal-crop-classification-subset")
CKPT_DIR = WORK / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0
pl.seed_everything(SEED, workers=True)

CLASS_NAMES = [
    "Natural Vegetation",
    "Forest",
    "Corn",
    "Soybeans",
    "Wetlands",
    "Developed / Barren",
    "Open Water",
    "Winter Wheat",
    "Alfalfa",
    "Fallow / Idle Cropland",
    "Cotton",
    "Sorghum",
    "Other",
]
NUM_CLASSES = len(CLASS_NAMES)

# 1. Exact official DataModule configuration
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

# 2. Exact official TerraMind Small frozen-backbone model configuration
model_args = {
    "backbone": "terramind_v1_small",
    "backbone_pretrained": True,
    "backbone_modalities": ["S2L2A"],
    "backbone_bands": {"S2L2A": ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]},
    "backbone_use_temporal": True,
    "backbone_temporal_pooling": "concat",
    "backbone_temporal_n_timestamps": 3,
    "necks": [
        {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
        {"name": "ReshapeTokensToImage", "remove_cls_token": False},
        {"name": "LearnedInterpolateToPyramidal"},
    ],
    "decoder": "UNetDecoder",
    "decoder_channels": [512, 256, 128, 64],
    "head_dropout": 0.1,
    "num_classes": NUM_CLASSES,
}

t_model0 = time.perf_counter()
model = terratorch.tasks.SemanticSegmentationTask(
    model_factory="EncoderDecoderFactory",
    model_args=model_args,
    loss="ce",
    lr=1e-4,
    optimizer="AdamW",
    ignore_index=-1,
    freeze_backbone=True,
    freeze_decoder=False,
    plot_on_val=False,
    class_names=CLASS_NAMES,
)
model_init_sec = time.perf_counter() - t_model0

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = total_params - trainable_params

# Epoch metric recorder callback
epoch_history = []
class EpochMetricsCallback(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        metrics = {}
        for k, v in trainer.callback_metrics.items():
            if hasattr(v, "item"):
                metrics[k] = round(float(v.item()), 5)
        entry = {
            "epoch": int(trainer.current_epoch),
            "elapsed_sec": round(time.perf_counter() - getattr(self, "_t0", time.perf_counter()), 2),
            "metrics": metrics,
        }
        epoch_history.append(entry)
        print(
            f"[Epoch {entry['epoch']}] time={entry['elapsed_sec']}s "
            f"train/loss={metrics.get('train/loss')} val/loss={metrics.get('val/loss')} "
            f"val/mIoU={metrics.get('val/Multiclass_Jaccard_Index')}",
            flush=True,
        )

checkpoint_callback = pl.callbacks.ModelCheckpoint(
    dirpath=str(CKPT_DIR),
    mode="min",
    monitor="val/loss",
    filename="best-loss",
    save_weights_only=True,
)

trainer = pl.Trainer(
    accelerator="auto",
    strategy="auto",
    devices=1,
    precision="16-mixed",
    num_nodes=1,
    logger=True,
    max_epochs=3,
    log_every_n_steps=10,
    callbacks=[checkpoint_callback, EpochMetricsCallback()],
    default_root_dir=str(WORK / "lightning_logs"),
    enable_progress_bar=False,
)

proc = psutil.Process(os.getpid())
torch.cuda.reset_peak_memory_stats()
t_fit0 = time.perf_counter()
trainer.fit(model, datamodule=datamodule)
torch.cuda.synchronize()
fit_time_sec = time.perf_counter() - t_fit0

gpu_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
gpu_peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
ram_rss_mb = proc.memory_info().rss / (1024 * 1024)
sys_ram_used_mb = psutil.virtual_memory().used / (1024 * 1024)
sys_ram_total_mb = psutil.virtual_memory().total / (1024 * 1024)
nvidia_smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()

best_ckpt_path = checkpoint_callback.best_model_path
print(f"Best checkpoint: {best_ckpt_path}", flush=True)

# 3. Official trainer.test on best checkpoint
t_test0 = time.perf_counter()
test_out = trainer.test(model, datamodule=datamodule, ckpt_path=best_ckpt_path)
test_time_sec = time.perf_counter() - t_test0
test_metrics = {k: round(float(v), 5) for k, v in test_out[0].items()} if test_out else {}

# 4. Full pixel-level confusion matrix & per-class IoU over all 250 val/test chips
best_model = terratorch.tasks.SemanticSegmentationTask.load_from_checkpoint(
    best_ckpt_path,
    model_factory=model.hparams.model_factory,
    model_args=model.hparams.model_args,
)
best_model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model.to(device)

datamodule.setup("test")
test_loader = datamodule.test_dataloader()

conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
vis_samples = []

with torch.no_grad():
    for batch_idx, batch in enumerate(test_loader):
        images = batch["image"].to(device)
        masks = batch["mask"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = best_model(images)
        preds = torch.argmax(outputs.output, dim=1).cpu().numpy()

        valid = (masks >= 0) & (masks < NUM_CLASSES)
        y_true = masks[valid].astype(np.int64)
        y_pred = preds[valid].astype(np.int64)
        flat = y_true * NUM_CLASSES + y_pred
        conf_mat += np.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

        # Save a few diverse samples for visual comparison
        if len(vis_samples) < 4:
            imgs_cpu = batch["image"].cpu().numpy()
            for j in range(len(masks)):
                u = [int(v) for v in np.unique(masks[j]) if 0 <= int(v) < NUM_CLASSES]
                if len(u) >= 6 and len(vis_samples) < 4:
                    vis_samples.append((batch_idx * 8 + j, imgs_cpu[j], masks[j], preds[j]))

# Compute per-class IoU, precision, recall, overall accuracy
tp = np.diag(conf_mat).astype(np.float64)
fp = conf_mat.sum(axis=0) - tp
fn = conf_mat.sum(axis=1) - tp
denom = tp + fp + fn
per_class_iou = {}
valid_ious = []
for i, cname in enumerate(CLASS_NAMES):
    iou = float(tp[i] / denom[i]) if denom[i] > 0 else float("nan")
    per_class_iou[cname] = round(iou, 4) if not np.isnan(iou) else None
    if not np.isnan(iou):
        valid_ious.append(iou)

macro_miou = round(float(np.mean(valid_ious)), 4)
overall_acc = round(float(tp.sum() / max(1, conf_mat.sum())), 4)

# 5. Plot normalized confusion matrix heatmap
row_sums = conf_mat.sum(axis=1, keepdims=True)
conf_norm = np.divide(conf_mat.astype(np.float64), np.maximum(row_sums, 1))

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(conf_norm, cmap="Blues", vmin=0.0, vmax=1.0)
ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(CLASS_NAMES, fontsize=9)
ax.set_xlabel("Predicted Class", fontsize=11)
ax.set_ylabel("Reference Class", fontsize=11)
ax.set_title(f"TerraMind-1.0-small (Frozen Backbone, 3 Epochs) — Normalized Confusion Matrix\nMacro mIoU: {macro_miou:.4f} | Overall Pixel Acc: {overall_acc:.4f}", fontsize=12)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        val = conf_norm[i, j]
        if val >= 0.01:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
plt.tight_layout()
plt.savefig(WORK / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 6. Plot visual comparison: T1 RGB | T2 RGB | T3 RGB | Reference Mask | Predicted Mask
cmap = plt.get_cmap("tab20", NUM_CLASSES)
colors = [cmap(i) for i in range(NUM_CLASSES)]

def stretch_rgb(img_chw):
    rgb = np.stack([img_chw[2], img_chw[1], img_chw[0]], axis=-1).astype(np.float32)
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / max(1e-6, p98 - p2), 0.0, 1.0)

def colorize_mask(m):
    out = np.zeros((*m.shape, 3), dtype=np.float32)
    for c_idx in range(NUM_CLASSES):
        out[m == c_idx] = colors[c_idx][:3]
    out[m < 0] = [0.15, 0.15, 0.15]
    return out

n_vis = len(vis_samples)
fig, axes = plt.subplots(n_vis, 5, figsize=(20, 4 * n_vis))
if n_vis == 1:
    axes = np.expand_dims(axes, axis=0)

for row, (chip_idx, img, gt_m, pred_m) in enumerate(vis_samples):
    if img.ndim == 4 and img.shape[0] == 6 and img.shape[1] == 3:
        img = np.transpose(img, (1, 0, 2, 3))
    for t in range(3):
        axes[row, t].imshow(stretch_rgb(img[t]))
        axes[row, t].set_title(f"T{t+1} HLS RGB" if row == 0 else f"Chip #{chip_idx} T{t+1}")
        axes[row, t].axis("off")
    chip_acc = float((gt_m == pred_m).mean()) * 100.0
    axes[row, 3].imshow(colorize_mask(gt_m))
    axes[row, 3].set_title("Reference Crop Labels" if row == 0 else f"Chip #{chip_idx} Reference")
    axes[row, 3].axis("off")
    axes[row, 4].imshow(colorize_mask(pred_m))
    axes[row, 4].set_title(f"Predicted Labels ({chip_acc:.1f}% acc)" if row == 0 else f"Predicted ({chip_acc:.1f}% acc)")
    axes[row, 4].axis("off")

legend_patches = [mpatches.Patch(color=colors[i][:3], label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)]
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("TerraMind-1.0-small (Frozen Backbone, 3 Epochs): 3-Timestep Input vs Reference vs Predicted Crop Map", fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0.05, 1, 0.98])
plt.savefig(WORK / "predictions_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 7. Save comprehensive reproducibility & results JSON
pkgs = ["terratorch", "torch", "lightning", "albumentations", "timm", "transformers", "diffusers", "rasterio", "numpy", "scikit-learn"]
dep_versions = {}
for pkg in pkgs:
    try:
        dep_versions[pkg] = importlib.metadata.version(pkg)
    except Exception:
        dep_versions[pkg] = None

results = {
    "reproducibility": {
        "upstream_repo": "https://github.com/IBM/terramind",
        "upstream_commit_sha": "53d61da09213c2c3629931b6322f94cce617886a",
        "notebook": "notebooks/terramind_v1_small_multitemporal_crop.ipynb",
        "seed": SEED,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cuda_version": torch.version.cuda,
        "nvidia_smi": nvidia_smi,
        "dependencies": dep_versions,
    },
    "model_config": {
        "model_args": model_args,
        "loss": "ce",
        "lr": 1e-4,
        "optimizer": "AdamW",
        "freeze_backbone": True,
        "freeze_decoder": False,
        "precision": "16-mixed",
        "batch_size": 8,
        "max_epochs": 3,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
    },
    "performance_and_memory": {
        "model_init_sec": round(model_init_sec, 2),
        "fit_3_epochs_sec": round(fit_time_sec, 2),
        "test_eval_sec": round(test_time_sec, 2),
        "gpu_peak_allocated_mb": round(gpu_peak_alloc_mb, 2),
        "gpu_peak_reserved_mb": round(gpu_peak_reserved_mb, 2),
        "process_ram_rss_mb": round(ram_rss_mb, 2),
        "system_ram_used_mb": round(sys_ram_used_mb, 2),
        "system_ram_total_mb": round(sys_ram_total_mb, 2),
    },
    "epoch_history": epoch_history,
    "best_checkpoint": best_ckpt_path,
    "lightning_test_metrics": test_metrics,
    "evaluation_summary": {
        "overall_pixel_accuracy": overall_acc,
        "macro_miou": macro_miou,
        "per_class_iou": per_class_iou,
        "confusion_matrix_counts": conf_mat.tolist(),
    },
}

with open(WORK / "training_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("=== FINAL SUMMARY ===", flush=True)
print(json.dumps({
    "performance_and_memory": results["performance_and_memory"],
    "epoch_history": results["epoch_history"],
    "evaluation_summary": {
        "overall_pixel_accuracy": overall_acc,
        "macro_miou": macro_miou,
        "per_class_iou": per_class_iou,
    },
}, indent=2), flush=True)

```

**Output**:
```
INFO: Seed set to 0
```

**Output**:
```
INFO:lightning.fabric.utilities.seed:Seed set to 0
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
INFO: Using 16bit Automatic Mixed Precision (AMP)
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:Using 16bit Automatic Mixed Precision (AMP)
```

**Output**:
```
INFO: GPU available: True (cuda), used: True
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:GPU available: True (cuda), used: True
```

**Output**:
```
INFO: TPU available: False, using: 0 TPU cores
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:TPU available: False, using: 0 TPU cores
```

**Output**:
```
INFO: 💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.
```

**Output**:
```
INFO: LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

**Output**:
```
INFO:lightning.pytorch.accelerators.cuda:LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

**Output**:
```
[Epoch 0] time=26.55s train/loss=2.1458 val/loss=2.13889 val/mIoU=None
```

**Output**:
```
[Epoch 1] time=26.53s train/loss=1.87753 val/loss=1.98378 val/mIoU=None
```

**Output**:
```
[Epoch 2] time=26.44s train/loss=1.86943 val/loss=1.88131 val/mIoU=None
```

**Output**:
```
INFO: `Trainer.fit` stopped: `max_epochs=3` reached.
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:`Trainer.fit` stopped: `max_epochs=3` reached.
```

**Output**:
```
Best checkpoint: /content/exp2/checkpoints/best-loss.ckpt
```

**Output**:
```
INFO: Restoring states from the checkpoint path at /content/exp2/checkpoints/best-loss.ckpt
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:Restoring states from the checkpoint path at /content/exp2/checkpoints/best-loss.ckpt
```

**Output**:
```
INFO: LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

**Output**:
```
INFO:lightning.pytorch.accelerators.cuda:LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

**Output**:
```
INFO: Loaded model weights from the checkpoint at /content/exp2/checkpoints/best-loss.ckpt
```

**Output**:
```
INFO:lightning.pytorch.utilities.rank_zero:Loaded model weights from the checkpoint at /content/exp2/checkpoints/best-loss.ckpt
```

**Output**:
```
=== FINAL SUMMARY ===
```

**Output**:
```
{
  "performance_and_memory": {
    "model_init_sec": 15.8,
    "fit_3_epochs_sec": 92.59,
    "test_eval_sec": 7.79,
    "gpu_peak_allocated_mb": 858.13,
    "gpu_peak_reserved_mb": 1180.0,
    "process_ram_rss_mb": 3780.67,
    "system_ram_used_mb": 3451.63,
    "system_ram_total_mb": 12975.51
  },
  "epoch_history": [
    {
      "epoch": 0,
      "elapsed_sec": 26.55,
      "metrics": {
        "train/loss": 2.1458,
        "val/loss": 2.13889
      }
    },
    {
      "epoch": 1,
      "elapsed_sec": 26.53,
      "metrics": {
        "train/loss": 1.87753,
        "val/loss": 1.98378,
        "val/Accuracy": 0.26606,
        "val/Boundary_mIoU": 0.09964,
        "val/Class_Accuracy_Natural Vegetation": 0.72138,
        "val/Class_Accuracy_Forest": 0.15685,
        "val/Class_Accuracy_Corn": 0.27802,
        "val/Class_Accuracy_Soybeans": 0.33788,
        "val/Class_Accuracy_Wetlands": 0.5796,
        "val/Class_Accuracy_Developed / Barren": 0.29383,
        "val/Class_Accuracy_Open Water": 0.61345,
        "val/Class_Accuracy_Winter Wheat": 0.16792,
        "val/Class_Accuracy_Alfalfa": 0.0175,
        "val/Class_Accuracy_Fallow / Idle Cropland": 0.09528,
        "val/Class_Accuracy_Cotton": 0.00391,
        "val/Class_Accuracy_Sorghum": 0.11507,
        "val/Class_Accuracy_Other": 0.07814,
        "val/F1_Score": 0.25119,
        "val/IoU_Natural Vegetation": 0.31761,
        "val/IoU_Forest": 0.12403,
        "val/IoU_Corn": 0.18604,
        "val/IoU_Soybeans": 0.18711,
        "val/IoU_Wetlands": 0.27256,
        "val/IoU_Developed / Barren": 0.17408,
        "val/IoU_Open Water": 0.37225,
        "val/IoU_Winter Wheat": 0.14108,
        "val/IoU_Alfalfa": 0.01589,
        "val/IoU_Fallow / Idle Cropland": 0.07518,
        "val/IoU_Cotton": 0.00384,
        "val/IoU_Sorghum": 0.05969,
        "val/IoU_Other": 0.06812,
        "val/Pixel_Accuracy": 0.34084,
        "val/mIoU": 0.15365,
        "val/mIoU_Micro": 0.20543,
        "train/Accuracy": 0.23038,
        "train/Boundary_mIoU": 0.12048,
        "train/Class_Accuracy_Natural Vegetation": 0.45758,
        "train/Class_Accuracy_Forest": 0.2527,
        "train/Class_Accuracy_Corn": 0.15992,
        "train/Class_Accuracy_Soybeans": 0.39744,
        "train/Class_Accuracy_Wetlands": 0.3397,
        "train/Class_Accuracy_Developed / Barren": 0.12411,
        "train/Class_Accuracy_Open Water": 0.68093,
        "train/Class_Accuracy_Winter Wheat": 0.16612,
        "train/Class_Accuracy_Alfalfa": 0.01231,
        "train/Class_Accuracy_Fallow / Idle Cropland": 0.06903,
        "train/Class_Accuracy_Cotton": 0.01572,
        "train/Class_Accuracy_Sorghum": 0.30294,
        "train/Class_Accuracy_Other": 0.01642,
        "train/F1_Score": 0.18571,
        "train/IoU_Natural Vegetation": 0.22344,
        "train/IoU_Forest": 0.17226,
        "train/IoU_Corn": 0.11898,
        "train/IoU_Soybeans": 0.20512,
        "train/IoU_Wetlands": 0.20269,
        "train/IoU_Developed / Barren": 0.09497,
        "train/IoU_Open Water": 0.14513,
        "train/IoU_Winter Wheat": 0.0989,
        "train/IoU_Alfalfa": 0.01109,
        "train/IoU_Fallow / Idle Cropland": 0.04772,
        "train/IoU_Cotton": 0.01289,
        "train/IoU_Sorghum": 0.04672,
        "train/IoU_Other": 0.01532,
        "train/Pixel_Accuracy": 0.25996,
        "train/mIoU": 0.10733,
        "train/mIoU_Micro": 0.1494
      }
    },
    {
      "epoch": 2,
      "elapsed_sec": 26.44,
      "metrics": {
        "train/loss": 1.86943,
        "val/loss": 1.88131,
        "val/Accuracy": 0.29567,
        "val/Boundary_mIoU": 0.09504,
        "val/Class_Accuracy_Natural Vegetation": 0.7612,
        "val/Class_Accuracy_Forest": 0.29195,
        "val/Class_Accuracy_Corn": 0.34849,
        "val/Class_Accuracy_Soybeans": 0.35325,
        "val/Class_Accuracy_Wetlands": 0.50471,
        "val/Class_Accuracy_Developed / Barren": 0.30766,
        "val/Class_Accuracy_Open Water": 0.61449,
        "val/Class_Accuracy_Winter Wheat": 0.39506,
        "val/Class_Accuracy_Alfalfa": 0.00721,
        "val/Class_Accuracy_Fallow / Idle Cropland": 0.12787,
        "val/Class_Accuracy_Cotton": 0.00219,
        "val/Class_Accuracy_Sorghum": 0.08187,
        "val/Class_Accuracy_Other": 0.04768,
        "val/F1_Score": 0.28746,
        "val/IoU_Natural Vegetation": 0.33121,
        "val/IoU_Forest": 0.2159,
        "val/IoU_Corn": 0.24643,
        "val/IoU_Soybeans": 0.1889,
        "val/IoU_Wetlands": 0.28204,
        "val/IoU_Developed / Barren": 0.21019,
        "val/IoU_Open Water": 0.42764,
        "val/IoU_Winter Wheat": 0.24848,
        "val/IoU_Alfalfa": 0.00708,
        "val/IoU_Fallow / Idle Cropland": 0.09574,
        "val/IoU_Cotton": 0.00218,
        "val/IoU_Sorghum": 0.05817,
        "val/IoU_Other": 0.04357,
        "val/Pixel_Accuracy": 0.37972,
        "val/mIoU": 0.18135,
        "val/mIoU_Micro": 0.23436,
        "train/Accuracy": 0.29876,
        "train/Boundary_mIoU": 0.12922,
        "train/Class_Accuracy_Natural Vegetation": 0.55687,
        "train/Class_Accuracy_Forest": 0.40946,
        "train/Class_Accuracy_Corn": 0.39912,
        "train/Class_Accuracy_Soybeans": 0.47585,
        "train/Class_Accuracy_Wetlands": 0.40838,
        "train/Class_Accuracy_Developed / Barren": 0.33486,
        "train/Class_Accuracy_Open Water": 0.65231,
        "train/Class_Accuracy_Winter Wheat": 0.35189,
        "train/Class_Accuracy_Alfalfa": 0.00638,
        "train/Class_Accuracy_Fallow / Idle Cropland": 0.08019,
        "train/Class_Accuracy_Cotton": 0.00301,
        "train/Class_Accuracy_Sorghum": 0.12824,
        "train/Class_Accuracy_Other": 0.07739,
        "train/F1_Score": 0.28771,
        "train/IoU_Natural Vegetation": 0.29538,
        "train/IoU_Forest": 0.24856,
        "train/IoU_Corn": 0.24298,
        "train/IoU_Soybeans": 0.25489,
        "train/IoU_Wetlands": 0.24893,
        "train/IoU_Developed / Barren": 0.22588,
        "train/IoU_Open Water": 0.43304,
        "train/IoU_Winter Wheat": 0.20081,
        "train/IoU_Alfalfa": 0.00623,
        "train/IoU_Fallow / Idle Cropland": 0.06221,
        "train/IoU_Cotton": 0.00291,
        "train/IoU_Sorghum": 0.06779,
        "train/IoU_Other": 0.06411,
        "train/Pixel_Accuracy": 0.37474,
        "train/mIoU": 0.18106,
        "train/mIoU_Micro": 0.23057
      }
    }
  ],
  "evaluation_summary": {
    "overall_pixel_accuracy": 0.1442,
    "macro_miou": 0.0295,
    "per_class_iou": {
      "Natural Vegetation": 0.1697,
      "Forest": 0.0,
      "Corn": 0.0,
      "Soybeans": 0.0,
      "Wetlands": 0.0,
      "Developed / Barren": 0.0,
      "Open Water": 0.1236,
      "Winter Wheat": 0.0154,
      "Alfalfa": 0.0,
      "Fallow / Idle Cropland": 0.0007,
      "Cotton": 0.0,
      "Sorghum": 0.0,
      "Other": 0.0736
    }
  }
}
```

### Execution (2026-12-13 05:11:55)
```python
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from pathlib import Path

WORK = Path("/content/exp2")
conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
vis_samples = []

best_model.eval()
with torch.no_grad():
    for batch_idx, batch in enumerate(test_loader):
        raw_imgs_cpu = batch["image"].numpy()
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        batch = datamodule.on_after_batch_transfer(batch, 0)
        images = batch["image"]
        masks = batch["mask"].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = best_model(images)
        preds = torch.argmax(outputs.output, dim=1).cpu().numpy()

        valid = (masks >= 0) & (masks < NUM_CLASSES)
        y_true = masks[valid].astype(np.int64)
        y_pred = preds[valid].astype(np.int64)
        flat = y_true * NUM_CLASSES + y_pred
        conf_mat += np.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

        if len(vis_samples) < 4:
            for j in range(len(masks)):
                u = [int(v) for v in np.unique(masks[j]) if 0 <= int(v) < NUM_CLASSES]
                if len(u) >= 6 and len(vis_samples) < 4:
                    vis_samples.append((batch_idx * 8 + j, raw_imgs_cpu[j], masks[j], preds[j]))

tp = np.diag(conf_mat).astype(np.float64)
fp = conf_mat.sum(axis=0) - tp
fn = conf_mat.sum(axis=1) - tp
denom = tp + fp + fn
per_class_iou = {}
valid_ious = []
for i, cname in enumerate(CLASS_NAMES):
    iou = float(tp[i] / denom[i]) if denom[i] > 0 else float("nan")
    per_class_iou[cname] = round(iou, 4) if not np.isnan(iou) else None
    if not np.isnan(iou):
        valid_ious.append(iou)

macro_miou = round(float(np.mean(valid_ious)), 4)
overall_acc = round(float(tp.sum() / max(1, conf_mat.sum())), 4)

# Replot confusion matrix
row_sums = conf_mat.sum(axis=1, keepdims=True)
conf_norm = np.divide(conf_mat.astype(np.float64), np.maximum(row_sums, 1))
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(conf_norm, cmap="Blues", vmin=0.0, vmax=1.0)
ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(CLASS_NAMES, fontsize=9)
ax.set_xlabel("Predicted Class", fontsize=11)
ax.set_ylabel("Reference Class", fontsize=11)
ax.set_title(f"TerraMind-1.0-small (Frozen Backbone, 3 Epochs) — Normalized Confusion Matrix\nMacro mIoU: {macro_miou:.4f} | Overall Pixel Acc: {overall_acc:.4f}", fontsize=12)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        val = conf_norm[i, j]
        if val >= 0.01:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
plt.tight_layout()
plt.savefig(WORK / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Replot predictions comparison
n_vis = len(vis_samples)
fig, axes = plt.subplots(n_vis, 5, figsize=(20, 4 * n_vis))
for row, (chip_idx, img, gt_m, pred_m) in enumerate(vis_samples):
    if img.ndim == 4 and img.shape[0] == 6 and img.shape[1] == 3:
        img = np.transpose(img, (1, 0, 2, 3))
    for t in range(3):
        axes[row, t].imshow(stretch_rgb(img[t]))
        axes[row, t].set_title(f"T{t+1} HLS RGB" if row == 0 else f"Chip #{chip_idx} T{t+1}")
        axes[row, t].axis("off")
    chip_acc = float((gt_m == pred_m).mean()) * 100.0
    axes[row, 3].imshow(colorize_mask(gt_m))
    axes[row, 3].set_title("Reference Crop Labels" if row == 0 else f"Chip #{chip_idx} Reference")
    axes[row, 3].axis("off")
    axes[row, 4].imshow(colorize_mask(pred_m))
    axes[row, 4].set_title(f"Predicted Labels ({chip_acc:.1f}% acc)" if row == 0 else f"Predicted ({chip_acc:.1f}% acc)")
    axes[row, 4].axis("off")
legend_patches = [mpatches.Patch(color=colors[i][:3], label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)]
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("TerraMind-1.0-small (Frozen Backbone, 3 Epochs): 3-Timestep Input vs Reference vs Predicted Crop Map", fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0.05, 1, 0.98])
plt.savefig(WORK / "predictions_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Update training_results.json
with open(WORK / "training_results.json") as f:
    res = json.load(f)
res["evaluation_summary"] = {
    "overall_pixel_accuracy": overall_acc,
    "macro_miou": macro_miou,
    "per_class_iou": per_class_iou,
    "confusion_matrix_counts": conf_mat.tolist(),
}
with open(WORK / "training_results.json", "w") as f:
    json.dump(res, f, indent=2)

print(json.dumps({
    "overall_pixel_accuracy": overall_acc,
    "macro_miou": macro_miou,
    "per_class_iou": per_class_iou,
}, indent=2))

```

### Execution (2026-12-13 05:12:24)
```python
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from pathlib import Path

WORK = Path("/content/exp2")
conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
vis_samples = []
test_aug = getattr(datamodule, "test_aug", None) or datamodule.aug

best_model.eval()
with torch.no_grad():
    for batch_idx, batch in enumerate(test_loader):
        raw_imgs_cpu = batch["image"].numpy()
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        batch = test_aug(batch)
        images = batch["image"]
        masks = batch["mask"].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = best_model(images)
        preds = torch.argmax(outputs.output, dim=1).cpu().numpy()

        valid = (masks >= 0) & (masks < NUM_CLASSES)
        y_true = masks[valid].astype(np.int64)
        y_pred = preds[valid].astype(np.int64)
        flat = y_true * NUM_CLASSES + y_pred
        conf_mat += np.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

        if len(vis_samples) < 4:
            for j in range(len(masks)):
                u = [int(v) for v in np.unique(masks[j]) if 0 <= int(v) < NUM_CLASSES]
                if len(u) >= 6 and len(vis_samples) < 4:
                    vis_samples.append((batch_idx * 8 + j, raw_imgs_cpu[j], masks[j], preds[j]))

tp = np.diag(conf_mat).astype(np.float64)
fp = conf_mat.sum(axis=0) - tp
fn = conf_mat.sum(axis=1) - tp
denom = tp + fp + fn
per_class_iou = {}
valid_ious = []
for i, cname in enumerate(CLASS_NAMES):
    iou = float(tp[i] / denom[i]) if denom[i] > 0 else float("nan")
    per_class_iou[cname] = round(iou, 4) if not np.isnan(iou) else None
    if not np.isnan(iou):
        valid_ious.append(iou)

macro_miou = round(float(np.mean(valid_ious)), 4)
overall_acc = round(float(tp.sum() / max(1, conf_mat.sum())), 4)

row_sums = conf_mat.sum(axis=1, keepdims=True)
conf_norm = np.divide(conf_mat.astype(np.float64), np.maximum(row_sums, 1))
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(conf_norm, cmap="Blues", vmin=0.0, vmax=1.0)
ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(CLASS_NAMES, fontsize=9)
ax.set_xlabel("Predicted Class", fontsize=11)
ax.set_ylabel("Reference Class", fontsize=11)
ax.set_title(f"TerraMind-1.0-small (Frozen Backbone, 3 Epochs) — Normalized Confusion Matrix\nMacro mIoU: {macro_miou:.4f} | Overall Pixel Acc: {overall_acc:.4f}", fontsize=12)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        val = conf_norm[i, j]
        if val >= 0.01:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
plt.tight_layout()
plt.savefig(WORK / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

n_vis = len(vis_samples)
fig, axes = plt.subplots(n_vis, 5, figsize=(20, 4 * n_vis))
for row, (chip_idx, img, gt_m, pred_m) in enumerate(vis_samples):
    if img.ndim == 4 and img.shape[0] == 6 and img.shape[1] == 3:
        img = np.transpose(img, (1, 0, 2, 3))
    for t in range(3):
        axes[row, t].imshow(stretch_rgb(img[t]))
        axes[row, t].set_title(f"T{t+1} HLS RGB" if row == 0 else f"Chip #{chip_idx} T{t+1}")
        axes[row, t].axis("off")
    chip_acc = float((gt_m == pred_m).mean()) * 100.0
    axes[row, 3].imshow(colorize_mask(gt_m))
    axes[row, 3].set_title("Reference Crop Labels" if row == 0 else f"Chip #{chip_idx} Reference")
    axes[row, 3].axis("off")
    axes[row, 4].imshow(colorize_mask(pred_m))
    axes[row, 4].set_title(f"Predicted Labels ({chip_acc:.1f}% acc)" if row == 0 else f"Predicted ({chip_acc:.1f}% acc)")
    axes[row, 4].axis("off")
legend_patches = [mpatches.Patch(color=colors[i][:3], label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)]
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("TerraMind-1.0-small (Frozen Backbone, 3 Epochs): 3-Timestep Input vs Reference vs Predicted Crop Map", fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0.05, 1, 0.98])
plt.savefig(WORK / "predictions_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

with open(WORK / "training_results.json") as f:
    res = json.load(f)
res["evaluation_summary"] = {
    "overall_pixel_accuracy": overall_acc,
    "macro_miou": macro_miou,
    "per_class_iou": per_class_iou,
    "confusion_matrix_counts": conf_mat.tolist(),
}
with open(WORK / "training_results.json", "w") as f:
    json.dump(res, f, indent=2)

print(json.dumps({
    "overall_pixel_accuracy": overall_acc,
    "macro_miou": macro_miou,
    "per_class_iou": per_class_iou,
}, indent=2))

```

**Output**:
```
{
  "overall_pixel_accuracy": 0.4132,
  "macro_miou": 0.2011,
  "per_class_iou": {
    "Natural Vegetation": 0.3614,
    "Forest": 0.3319,
    "Corn": 0.2862,
    "Soybeans": 0.2244,
    "Wetlands": 0.2402,
    "Developed / Barren": 0.2118,
    "Open Water": 0.4672,
    "Winter Wheat": 0.2714,
    "Alfalfa": 0.0074,
    "Fallow / Idle Cropland": 0.075,
    "Cotton": 0.0024,
    "Sorghum": 0.0242,
    "Other": 0.1105
  }
}
```

*File Operation*: `download` on `/content/exp2/dataset_audit.json`

*File Operation*: `download` on `/content/exp2/training_results.json`

*File Operation*: `download` on `/content/exp2/dataset_temporal_samples.png`

*File Operation*: `download` on `/content/exp2/confusion_matrix.png`

*File Operation*: `download` on `/content/exp2/predictions_comparison.png`

