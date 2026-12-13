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
        raw_imgs_cpu = batch["image"].numpy()
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        test_aug = getattr(datamodule, "test_aug", None) or datamodule.aug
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

        # Save a few diverse samples for visual comparison
        if len(vis_samples) < 4:
            for j in range(len(masks)):
                u = [int(v) for v in np.unique(masks[j]) if 0 <= int(v) < NUM_CLASSES]
                if len(u) >= 6 and len(vis_samples) < 4:
                    vis_samples.append((batch_idx * 8 + j, raw_imgs_cpu[j], masks[j], preds[j]))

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
