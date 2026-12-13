"""Controlled M2 Attempt 2 TerraMind fine-tuning & comparative scientific evaluation on PASTIS.

Executes on remote GPU (Kaggle T4x2 or Colab T4) against the exact 100-patch quality-screened
PASTIS dataset from exp004 (per_fold_tile=5, seed=42, T=6, dataset_fp=ddd61c983805):
  - Strictly excludes Void class 19 from loss, class weights, normalization, and all metrics.
  - Fits normalization and class weights exclusively on the relevant training partition
    (including every LORO fold).
  - Selects models strictly on Official Validation Fold 4; evaluates Official Test Fold 5 ONCE.
  - Tests frozen Tiny, frozen Small, DOY-conditioned temporal attention, selective backbone
    fine-tuning, and class-weighted CE vs WCE+Dice loss.
  - Verifies off-VM SHA-256 checkpoint bundle export, restoration, and mid-training resume.
  - Evaluates crop boundary accuracy (BF1/BIoU @ 10m and 20m), per-class IoU/P/R, 4-fold LORO,
    per-patch bootstrap 95% CIs, and side-by-side LightGBM vs TerraMind vs Reference maps.
"""

from __future__ import annotations

import copy
import gc
import importlib.metadata
import json
import os
import platform
import random
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")

# Allow importing agri_terramind from uploaded repo src/ on Colab
for _src_candidate in (Path("/content/repo/src"), Path("/tmp/agri_terramind_bundle")):
    if _src_candidate.exists() and str(_src_candidate) not in sys.path:
        sys.path.insert(0, str(_src_candidate))

from agri_terramind.data import (  # noqa: E402
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_TILE_UTM_CRS,
    PASTIS_VOID_CLASS,
    compute_sha256,
)
from agri_terramind.eval import (  # noqa: E402
    aggregate_boundary_metrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.experiments import select_validation_winner  # noqa: E402
from agri_terramind.features import (  # noqa: E402
    ChannelNormalizationStats,
    fit_channel_normalization,
)
from agri_terramind.models import (  # noqa: E402
    compute_class_weights,
    export_checkpoint_bundle,
    prepare_terramind_s2_tensor,
    verify_and_restore_checkpoint_bundle,
)

SEED = 42
NUM_CLASSES = 19
IGNORE_INDEX = PASTIS_VOID_CLASS
IMG_SIZE = 224  # Preserves 100% of pretrained TerraMind pos_emb ([1, 196, D])
NATIVE_SIZE = 128
N_TIMESTEPS = 6

PASTIS_COLORS = [
    "#2b2b2b", "#7fc97f", "#e6ab02", "#ffff33", "#d95f02",
    "#f781bf", "#a6d854", "#ff7f00", "#984ea3", "#a65628",
    "#b3de69", "#fdb462", "#e41a1c", "#bc80bd", "#66c2a5",
    "#377eb8", "#1b9e77", "#ccebc5", "#fb8072", "#d9d9d9",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PastisTemporalDataset(Dataset):
    """In-memory 100-patch PASTIS temporal dataset with D4 dihedral training augmentations."""

    def __init__(
        self,
        s2_arrays: np.ndarray,
        masks: np.ndarray,
        doy_features: np.ndarray,
        patch_ids: np.ndarray,
        tiles: np.ndarray,
        norm_stats: ChannelNormalizationStats,
        augment: bool = False,
    ) -> None:
        self.tensors = [
            prepare_terramind_s2_tensor(s2_arrays[i], norm_stats, layout="CTHW")
            for i in range(len(s2_arrays))
        ]
        self.masks = masks.astype(np.int64, copy=False)
        self.doy = doy_features.astype(np.float32, copy=False)
        self.patch_ids = patch_ids
        self.tiles = tiles
        self.augment = augment

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        x = torch.from_numpy(self.tensors[idx].copy())  # (10, T, 128, 128)
        y = torch.from_numpy(self.masks[idx].copy())    # (128, 128)
        doy = torch.from_numpy(self.doy[idx].copy())    # (T, 3)

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[-1])
                y = torch.flip(y, dims=[-1])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[-2])
                y = torch.flip(y, dims=[-2])
            k = random.randint(0, 3)
            if k > 0:
                x = torch.rot90(x, k=k, dims=[-2, -1])
                y = torch.rot90(y, k=k, dims=[-2, -1])

        return {
            "x": x,
            "y": y,
            "doy": doy,
            "patch_id": int(self.patch_ids[idx]),
            "tile": str(self.tiles[idx]),
        }


class DOYTemporalAttentionFusion(nn.Module):
    """Acquisition-date conditioned temporal attention pooling over per-timestep ViT tokens."""

    def __init__(self, embed_dim: int, n_scales: int = 4) -> None:
        super().__init__()
        self.doy_proj = nn.Sequential(
            nn.Linear(3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.scale_scorers = nn.ModuleList(
            [nn.Linear(embed_dim, 1) for _ in range(n_scales)]
        )

    def forward(
        self,
        scale_tokens_per_t: list[list[torch.Tensor]],
        doy: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Fuse ``T`` lists of ``n_scales`` token tensors ``(B, N, D)`` using ``doy (B, T, 3)``."""
        doy_emb = self.doy_proj(doy)  # (B, T, D)
        fused_scales: list[torch.Tensor] = []
        n_scales = len(self.scale_scorers)
        for s_idx in range(n_scales):
            # Stack across time -> (B, T, N, D)
            stacked = torch.stack([t_feats[s_idx] for t_feats in scale_tokens_per_t], dim=1)
            # Add date embedding broadcast over spatial tokens N
            conditioned = stacked + doy_emb.unsqueeze(2)
            # Softmax temporal attention weights per spatial token: (B, T, N, 1)
            scores = self.scale_scorers[s_idx](conditioned)
            weights = torch.softmax(scores, dim=1)
            fused = (conditioned * weights).sum(dim=1)  # (B, N, D)
            fused_scales.append(fused)
        return fused_scales


class TerraMindPastisSegmenter(nn.Module):
    """Controlled TerraMind 10-band S2L2A segmentation model supporting mean & DOY-attn fusion."""

    def __init__(
        self,
        backbone_name: str,
        temporal_mode: str = "mean",
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
        num_classes: int = NUM_CLASSES,
        img_size: int = IMG_SIZE,
        n_timesteps: int = N_TIMESTEPS,
    ) -> None:
        super().__init__()
        from terratorch.models import EncoderDecoderFactory

        self.backbone_name = backbone_name
        self.temporal_mode = temporal_mode
        self.img_size = img_size

        factory = EncoderDecoderFactory()
        if temporal_mode == "mean":
            self.net = factory.build_model(
                task="segmentation",
                backbone=backbone_name,
                backbone_pretrained=True,
                backbone_modalities=["S2L2A"],
                backbone_bands={"S2L2A": list(PASTIS_BAND_NAMES_TERRAMIND)},
                backbone_use_temporal=True,
                backbone_temporal_pooling="mean",
                backbone_temporal_n_timestamps=n_timesteps,
                backbone_img_size=img_size,
                necks=[
                    {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
                    {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                    {"name": "LearnedInterpolateToPyramidal"},
                ],
                decoder="UNetDecoder",
                decoder_channels=[256, 128, 64, 32],
                head_dropout=0.1,
                num_classes=num_classes,
            )
            self.doy_fusion = None
        elif temporal_mode == "doy_attn":
            # Build single-timestep encoder + standard TerraTorch neck/decoder
            self.net = factory.build_model(
                task="segmentation",
                backbone=backbone_name,
                backbone_pretrained=True,
                backbone_modalities=["S2L2A"],
                backbone_bands={"S2L2A": list(PASTIS_BAND_NAMES_TERRAMIND)},
                backbone_use_temporal=False,
                backbone_img_size=img_size,
                necks=[
                    {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
                    {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                    {"name": "LearnedInterpolateToPyramidal"},
                ],
                decoder="UNetDecoder",
                decoder_channels=[256, 128, 64, 32],
                head_dropout=0.1,
                num_classes=num_classes,
            )
            embed_dim = 192 if "tiny" in backbone_name else 384
            self.doy_fusion = DOYTemporalAttentionFusion(embed_dim=embed_dim, n_scales=4)
        else:
            raise ValueError(f"Unsupported temporal_mode: {temporal_mode}")

        # Apply backbone freezing / selective unfreezing
        if freeze_backbone:
            for p in self.net.encoder.parameters():
                p.requires_grad = False

        if unfreeze_last_n_blocks > 0:
            for name, mod in self.net.encoder.named_modules():
                if name.endswith("encoder") and isinstance(mod, nn.ModuleList):
                    for blk in list(mod)[-unfreeze_last_n_blocks:]:
                        for p in blk.parameters():
                            p.requires_grad = True
            for name, p in self.net.encoder.named_parameters():
                if "encoder_norm" in name:
                    p.requires_grad = True

    def forward(self, x: torch.Tensor, doy: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass: ``x`` is ``(B, 10, T, 128, 128)`` -> logits ``(B, 19, 128, 128)``."""
        b, c, t, h, w = x.shape
        # Upsample spatially to 224x224 so pretrained pos_emb is preserved 100%
        x_flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x_up = F.interpolate(
            x_flat, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
        )
        if self.temporal_mode == "mean":
            x_cthw = x_up.reshape(b, t, c, self.img_size, self.img_size).permute(0, 2, 1, 3, 4)
            out = self.net({"S2L2A": x_cthw})
            logits_224 = out.output if hasattr(out, "output") else out
        else:
            assert self.doy_fusion is not None and doy is not None
            # Run single-timestep encoder on all B*T frames in one batched forward pass
            enc_feats_all = self.net.encoder({"S2L2A": x_up})
            # SelectIndices is neck[0]; apply it to get the 4 ViT layers
            selected = self.net.neck[0](enc_feats_all)  # list of 4 tensors (B*T, N, D)
            t_lists: list[list[torch.Tensor]] = []
            for ti in range(t):
                t_lists.append([s.reshape(b, t, s.shape[1], s.shape[2])[:, ti] for s in selected])
            fused = self.doy_fusion(t_lists, doy)  # list of 4 tensors (B, N, D)
            # Apply remaining necks (ReshapeTokensToImage, LearnedInterpolateToPyramidal)
            feats = fused
            for neck_layer in self.net.neck[1:]:
                feats = neck_layer(feats)
            dec_out = self.net.decoder(feats)
            logits_224 = self.net.head(dec_out)

        # Interpolate back to native 128x128 (10m PASTIS resolution)
        return F.interpolate(
            logits_224, size=(h, w), mode="bilinear", align_corners=False
        )


class MulticlassSoftDiceLoss(nn.Module):
    """Macro soft Dice loss strictly excluding ignore_index=19 and absent batch classes."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not valid.any():
            return logits.sum() * 0.0
        probs = torch.softmax(logits, dim=1)  # (B, C, H, W)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0
        if not present.any():
            return logits.sum() * 0.0
        dice = (2.0 * inter[present] + 1e-5) / (denom[present] + 1e-5)
        return 1.0 - dice.mean()


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    return_preds: bool = False,
) -> dict[str, Any]:
    model.eval()
    cm_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    bf1_tol1_list = []
    bf1_tol2_list = []
    patch_mious = []
    patch_accs = []
    patch_bf1s = []
    per_patch = []
    preds_all = []
    patch_ids_all = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            doy = batch["doy"].to(device, non_blocking=True)
            y_np = batch["y"].numpy()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x, doy)
            pred_np = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for i in range(len(pred_np)):
                yt = y_np[i]
                yp = pred_np[i]
                cm_p = compute_confusion_matrix(yt, yp, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
                cm_total += cm_p
                ps = summarize_confusion_matrix(cm_p, PASTIS_SUPERVISED_CLASS_NAMES)
                bm1 = compute_boundary_metrics(yt, yp, ignore_index=IGNORE_INDEX, tolerance_px=1)
                bm2 = compute_boundary_metrics(yt, yp, ignore_index=IGNORE_INDEX, tolerance_px=2)
                bf1_tol1_list.append(bm1)
                bf1_tol2_list.append(bm2)
                patch_mious.append(ps.macro_miou)
                patch_accs.append(ps.overall_pixel_accuracy)
                patch_bf1s.append(bm1.boundary_f1)
                pid = int(batch["patch_id"][i])
                tile = str(batch["tile"][i])
                per_patch.append(
                    {
                        "patch_id": pid,
                        "tile": tile,
                        "macro_miou": ps.macro_miou,
                        "pixel_acc": ps.overall_pixel_accuracy,
                        "bf1_tol1": bm1.boundary_f1,
                        "biou_tol1": bm1.boundary_iou,
                    }
                )
                if return_preds:
                    preds_all.append(yp)
                    patch_ids_all.append(pid)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0

    summary = summarize_confusion_matrix(cm_total, PASTIS_SUPERVISED_CLASS_NAMES)
    agg_bm1 = aggregate_boundary_metrics(bf1_tol1_list)
    agg_bm2 = aggregate_boundary_metrics(bf1_tol2_list)

    out: dict[str, Any] = {
        "macro_miou": summary.macro_miou,
        "macro_f1": summary.macro_f1,
        "overall_pixel_accuracy": summary.overall_pixel_accuracy,
        "total_valid_pixels": summary.total_valid_pixels,
        "per_class_iou": summary.per_class_iou,
        "per_class_f1": summary.per_class_f1,
        "per_class_precision": summary.per_class_precision,
        "per_class_recall": summary.per_class_recall,
        "absent_gt_classes": list(summary.absent_gt_classes),
        "absent_total_classes": list(summary.absent_total_classes),
        "confusion_matrix": cm_total.tolist(),
        "boundary_tol1_10m": agg_bm1.__dict__,
        "boundary_tol2_20m": agg_bm2.__dict__,
        "patch_miou_ci": bootstrap_patch_metric_ci(patch_mious).__dict__,
        "patch_acc_ci": bootstrap_patch_metric_ci(patch_accs).__dict__,
        "patch_bf1_tol1_ci": bootstrap_patch_metric_ci(patch_bf1s).__dict__,
        "per_patch_metrics": per_patch,
        "infer_sec": round(infer_sec, 3),
        "infer_ms_per_patch": round(1000.0 * infer_sec / max(1, len(per_patch)), 2),
    }
    if return_preds:
        out["preds_array"] = np.stack(preds_all, axis=0)
        out["pred_patch_ids"] = np.asarray(patch_ids_all, dtype=np.int64)
    return out


def save_atomic_torch(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_experiment(
    exp_name: str,
    backbone_name: str,
    temporal_mode: str,
    freeze_backbone: bool,
    unfreeze_last_n: int,
    class_weight_mode: str,
    use_dice: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_masks: list[np.ndarray],
    work_dir: Path,
    bundle_root: Path,
    max_epochs: int = 30,
    patience: int = 8,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    test_interruption_at_epoch: int | None = None,
) -> tuple[dict[str, Any], Path]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    run_dir = work_dir / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = bundle_root / exp_name

    model = TerraMindPastisSegmenter(
        backbone_name=backbone_name,
        temporal_mode=temporal_mode,
        freeze_backbone=freeze_backbone,
        unfreeze_last_n_blocks=unfreeze_last_n,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Parameter groups with differential LR when backbone blocks are unfrozen
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and "net.encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "net.encoder" not in n]
    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    if enc_params:
        param_groups.append({"params": enc_params, "lr": backbone_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    cls_weights = compute_class_weights(
        train_masks, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, mode=class_weight_mode
    )
    ce_loss = nn.CrossEntropyLoss(
        weight=torch.from_numpy(cls_weights).to(device), ignore_index=IGNORE_INDEX
    )
    dice_loss = MulticlassSoftDiceLoss() if use_dice else None

    history: list[dict[str, Any]] = []
    best_val_miou = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    recovery_proof: dict[str, Any] | None = None

    best_ckpt_path = run_dir / "best_checkpoint.pt"
    latest_ckpt_path = run_dir / "latest_checkpoint.pt"

    t_train_start = time.perf_counter()
    start_epoch = 1

    epoch = start_epoch
    while epoch <= max_epochs:
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            doy = batch["doy"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x, doy)
                loss = ce_loss(logits, y)
                if dice_loss is not None:
                    loss = 0.5 * loss + 0.5 * dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu().item()))

        scheduler.step()
        val_eval = evaluate_model(model, val_loader, device, return_preds=False)
        tr_loss_mean = round(float(np.mean(train_losses)), 4)
        val_miou = val_eval["macro_miou"]
        val_f1 = val_eval["macro_f1"]
        val_acc = val_eval["overall_pixel_accuracy"]
        val_bf1 = val_eval["boundary_tol1_10m"]["boundary_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss_mean,
                "val_miou": val_miou,
                "val_f1": val_f1,
                "val_acc": val_acc,
                "val_bf1_tol1": val_bf1,
                "lr_head": round(optimizer.param_groups[0]["lr"], 6),
            }
        )

        # Save latest full training state atomically
        ckpt_state = {
            "epoch": epoch,
            "exp_name": exp_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_miou": best_val_miou,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
            "history": history,
        }

        improved = (val_miou > best_val_miou) or (
            val_miou == best_val_miou and val_f1 > best_val_f1
        )
        if improved:
            best_val_miou = val_miou
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            ckpt_state["best_val_miou"] = best_val_miou
            ckpt_state["best_val_f1"] = best_val_f1
            ckpt_state["best_epoch"] = best_epoch
            save_atomic_torch(ckpt_state, best_ckpt_path)
        else:
            epochs_no_improve += 1

        save_atomic_torch(ckpt_state, latest_ckpt_path)

        # Save lightweight execution state JSON + sync off-VM bundle at intervals & interruption test
        state_json = run_dir / "training_state.json"
        state_json.write_text(
            json.dumps(
                {
                    "exp_name": exp_name,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_val_miou": best_val_miou,
                    "best_val_f1": best_val_f1,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Explicit interruption & cross-directory SHA-256 checkpoint recovery verification
        if test_interruption_at_epoch is not None and epoch == test_interruption_at_epoch:
            t_sync = time.perf_counter()
            sync_manifest = export_checkpoint_bundle(
                source_dir=run_dir,
                bundle_dir=bundle_dir,
                run_id=exp_name,
                metadata={"interrupted_at_epoch": epoch, "best_val_miou": best_val_miou},
                required_files=["latest_checkpoint.pt", "best_checkpoint.pt", "training_state.json"],
            )
            # Simulate ephemeral VM wipe & clean restore into fresh directory
            restored_dir = work_dir / f"{exp_name}_restored_vm"
            if restored_dir.exists():
                shutil.rmtree(restored_dir)
            restored_manifest = verify_and_restore_checkpoint_bundle(bundle_dir, restored_dir)
            reloaded = torch.load(restored_dir / "latest_checkpoint.pt", map_location=device, weights_only=False)
            model.load_state_dict(reloaded["model_state_dict"])
            optimizer.load_state_dict(reloaded["optimizer_state_dict"])
            scheduler.load_state_dict(reloaded["scheduler_state_dict"])
            scaler.load_state_dict(reloaded["scaler_state_dict"])
            re_eval = evaluate_model(model, val_loader, device, return_preds=False)
            recovery_proof = {
                "interrupted_at_epoch": epoch,
                "resumed_next_epoch": int(reloaded["epoch"]) + 1,
                "bundle_files_verified": len(restored_manifest["files"]),
                "latest_ckpt_sha256": sync_manifest["files"][0]["sha256"],
                "val_miou_before_interrupt": val_miou,
                "val_miou_after_restore": re_eval["macro_miou"],
                "exact_metric_parity": bool(val_miou == re_eval["macro_miou"]),
                "sync_and_restore_sec": round(time.perf_counter() - t_sync, 3),
            }
            print(f"[{exp_name}] Verified interruption recovery:", json.dumps(recovery_proof), flush=True)
            shutil.rmtree(restored_dir, ignore_errors=True)

        if epoch % 5 == 0 or epoch == 1 or improved:
            print(
                f"[{exp_name}] ep={epoch:02d}/{max_epochs} loss={tr_loss_mean:.4f} "
                f"val_mIoU={val_miou:.4f} val_F1={val_f1:.4f} val_Acc={val_acc:.4f} "
                f"val_BF1={val_bf1:.4f} (best={best_val_miou:.4f}@{best_epoch})",
                flush=True,
            )

        if epochs_no_improve >= patience:
            print(f"[{exp_name}] Early stopping at epoch {epoch} (best={best_val_miou:.4f}@{best_epoch})", flush=True)
            break
        epoch += 1

    train_sec = time.perf_counter() - t_train_start
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Reload best checkpoint and evaluate final validation metrics
    best_state = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    final_val = evaluate_model(model, val_loader, device, return_preds=False)

    # Export final verified off-VM checkpoint bundle (best weights + state JSON)
    final_bundle = export_checkpoint_bundle(
        source_dir=run_dir,
        bundle_dir=bundle_dir,
        run_id=exp_name,
        metadata={
            "backbone_name": backbone_name,
            "temporal_mode": temporal_mode,
            "best_epoch": best_epoch,
            "best_val_miou": final_val["macro_miou"],
        },
        required_files=["best_checkpoint.pt", "training_state.json"],
    )
    ckpt_size_mb = round(best_ckpt_path.stat().st_size / (1024**2), 2)

    result = {
        "exp_name": exp_name,
        "config": {
            "backbone_name": backbone_name,
            "temporal_mode": temporal_mode,
            "freeze_backbone": freeze_backbone,
            "unfreeze_last_n": unfreeze_last_n,
            "class_weight_mode": class_weight_mode,
            "use_dice": use_dice,
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "max_epochs": max_epochs,
            "patience": patience,
            "img_size": IMG_SIZE,
        },
        "total_params": total_params,
        "trainable_params": trainable_params,
        "ckpt_size_mb": ckpt_size_mb,
        "train_sec": round(train_sec, 2),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "peak_vram_mib": peak_vram_mib,
        "val_metrics": final_val,
        "history": history,
        "checkpoint_bundle": {
            "bundle_dir": str(bundle_dir),
            "files": final_bundle["files"],
        },
    }
    if recovery_proof is not None:
        result["recovery_proof"] = recovery_proof

    # Clean up latest_checkpoint.pt to keep disk usage compact; keep best_checkpoint.pt
    latest_ckpt_path.unlink(missing_ok=True)
    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, best_ckpt_path


def make_rgb(s2_t6: np.ndarray, t_idx: int = 3) -> np.ndarray:
    """Create percentile-stretched RGB from (6, 10, 128, 128) S2 DN array."""
    r = s2_t6[t_idx, 2].astype(np.float32) / 10000.0
    g = s2_t6[t_idx, 1].astype(np.float32) / 10000.0
    b = s2_t6[t_idx, 0].astype(np.float32) / 10000.0
    rgb = np.stack([r, g, b], axis=-1)
    p2, p98 = np.percentile(rgb, [2, 98])
    return np.clip((rgb - p2) / max(1e-5, p98 - p2), 0.0, 1.0)


def generate_figures(
    results: dict[str, Any],
    s2_all: np.ndarray,
    masks_all: np.ndarray,
    test_idx: list[int],
    patch_ids: np.ndarray,
    tiles: np.ndarray,
    lgbm_preds: np.ndarray,
    tm_preds: np.ndarray,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Validation Fold 4 Progression & Training Curves
    cands = results["validation_candidates"]
    names = list(cands.keys())
    val_mious = [cands[n]["val_metrics"]["macro_miou"] for n in names]
    val_bf1s = [cands[n]["val_metrics"]["boundary_tol1_10m"]["boundary_f1"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(names))
    w = 0.36
    axes[0].bar(x - w / 2, val_mious, width=w, label="Macro mIoU", color="#2b8cbe")
    axes[0].bar(x + w / 2, val_bf1s, width=w, label="Boundary F1 @10m", color="#74c476")
    axes[0].axhline(0.3478, color="#e34a33", linestyle="--", linewidth=1.8, label="LightGBM Val mIoU (0.3478)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, max(0.65, max(val_mious + val_bf1s) + 0.08))
    axes[0].set_title("Validation Fold 4 Model Selection (Void=19 Excluded)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    for n in names:
        hist = cands[n]["history"]
        eps = [h["epoch"] for h in hist]
        ms = [h["val_miou"] for h in hist]
        axes[1].plot(eps, ms, marker="o", markersize=3, label=n)
    axes[1].axhline(0.3478, color="#e34a33", linestyle="--", linewidth=1.5, label="LightGBM (0.3478)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Fold 4 Macro mIoU")
    axes[1].set_title("Validation mIoU Learning Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p1 = fig_dir / "val_progression_and_ablation.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Head-to-Head Test Fold 5 & 4-Fold LORO Comparison
    lgbm_test = results["lgbm_baseline_reference"]["test_fold5"]
    lgbm_official = results["lgbm_baseline_reference"].get(
        "exp004_official_test_fold5",
        {"macro_miou": 0.3712, "macro_f1": 0.4902, "overall_pixel_accuracy": 0.7333},
    )
    tm_test = results["official_test_fold5"]
    lgbm_loro = results["lgbm_baseline_reference"]["loro_per_region"]
    tm_loro = results["loro_4fold"]["per_region"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    metric_labels = ["Macro\nmIoU", "Macro\nF1", "Pixel\nAcc", "B-Prec\n@10m*", "B-F1\n@10m*"]
    lgbm_vals = [
        lgbm_official["macro_miou"],
        lgbm_official["macro_f1"],
        lgbm_official["overall_pixel_accuracy"],
        lgbm_test["boundary_tol1_10m"]["boundary_precision"],
        lgbm_test["boundary_tol1_10m"]["boundary_f1"],
    ]
    tm_vals = [
        tm_test["macro_miou"],
        tm_test["macro_f1"],
        tm_test["overall_pixel_accuracy"],
        tm_test["boundary_tol1_10m"]["boundary_precision"],
        tm_test["boundary_tol1_10m"]["boundary_f1"],
    ]
    xm = np.arange(len(metric_labels))
    axes[0].bar(xm - 0.18, lgbm_vals, width=0.36, label="LightGBM Balanced (exp004 official; *refit BF1)", color="#fc8d62")
    axes[0].bar(xm + 0.18, tm_vals, width=0.36, label=f"TerraMind ({results['selected_winner']})", color="#386cb0")
    for i, (lv, tv) in enumerate(zip(lgbm_vals, tm_vals, strict=True)):
        axes[0].text(i - 0.18, lv + 0.012, f"{lv:.3f}", ha="center", fontsize=8)
        axes[0].text(i + 0.18, tv + 0.012, f"{tv:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(metric_labels, fontsize=9)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Official Held-Out Test Fold 5 (20 Patches)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    regions = sorted(PASTIS_TILE_UTM_CRS.keys()) + ["Aggregate"]
    lgbm_r = [lgbm_loro[r] for r in sorted(PASTIS_TILE_UTM_CRS.keys())] + [
        results["lgbm_baseline_reference"]["loro_aggregate_miou"]
    ]
    tm_r = [tm_loro[r]["macro_miou"] for r in sorted(PASTIS_TILE_UTM_CRS.keys())] + [
        results["loro_4fold"]["aggregate"]["macro_miou"]
    ]
    xr = np.arange(len(regions))
    axes[1].bar(xr - 0.18, lgbm_r, width=0.36, label="LightGBM Balanced", color="#fc8d62")
    axes[1].bar(xr + 0.18, tm_r, width=0.36, label=f"TerraMind ({results['selected_winner']})", color="#386cb0")
    for i, (lv, tv) in enumerate(zip(lgbm_r, tm_r, strict=True)):
        axes[1].text(i - 0.18, lv + 0.01, f"{lv:.3f}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, tv + 0.01, f"{tv:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(regions, fontsize=9)
    axes[1].set_ylim(0, max(0.55, max(lgbm_r + tm_r) + 0.08))
    axes[1].set_ylabel("Macro mIoU")
    axes[1].set_title("4-Fold Leave-One-Region-Out (LORO, Unseen Regions >124 km)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = fig_dir / "test_vs_loro_comparison.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Per-Class IoU Comparison on Test Fold 5
    cls_names = list(PASTIS_SUPERVISED_CLASS_NAMES)
    lgbm_cls = [lgbm_test["per_class_iou"].get(c) or 0.0 for c in cls_names]
    tm_cls = [tm_test["per_class_iou"].get(c) or 0.0 for c in cls_names]
    y_pos = np.arange(len(cls_names))
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    ax.barh(y_pos - 0.18, lgbm_cls, height=0.36, label="LightGBM Balanced", color="#fc8d62")
    ax.barh(y_pos + 0.18, tm_cls, height=0.36, label=f"TerraMind ({results['selected_winner']})", color="#386cb0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cls_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test Fold 5 IoU (Potatoes absent in Test Fold 5 GT)")
    ax.set_title("Per-Class Crop Segmentation IoU: LightGBM vs TerraMind (Test Fold 5)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    p3 = fig_dir / "per_class_iou_comparison.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Side-by-Side Crop Maps (4 Test Fold 5 patches, 1 per region)
    cmap = mcolors.ListedColormap(PASTIS_COLORS)
    norm = mcolors.BoundaryNorm(np.arange(21) - 0.5, 20)
    chosen_local: list[int] = []
    seen_tiles: set[str] = set()
    for local_i, global_i in enumerate(test_idx):
        t_name = str(tiles[global_i])
        if t_name not in seen_tiles:
            chosen_local.append(local_i)
            seen_tiles.add(t_name)
        if len(chosen_local) == 4:
            break

    fig, axes = plt.subplots(len(chosen_local), 4, figsize=(14, 3.4 * len(chosen_local)))
    col_titles = [
        "Sentinel-2 RGB (Mid-Season)",
        "Reference Ground Truth",
        "LightGBM Balanced (exp004)",
        f"TerraMind ({results['selected_winner']})",
    ]
    for row_i, local_i in enumerate(chosen_local):
        global_i = test_idx[local_i]
        pid = int(patch_ids[global_i])
        t_name = str(tiles[global_i])
        gt = masks_all[global_i]
        lp = lgbm_preds[local_i]
        tp = tm_preds[local_i]
        # Mask Void=19 visually as gray in predictions for clean comparison
        lp_vis = np.where(gt == 19, 19, lp)
        tp_vis = np.where(gt == 19, 19, tp)

        axes[row_i, 0].imshow(make_rgb(s2_all[global_i], t_idx=3))
        axes[row_i, 1].imshow(gt, cmap=cmap, norm=norm, interpolation="nearest")
        axes[row_i, 2].imshow(lp_vis, cmap=cmap, norm=norm, interpolation="nearest")
        axes[row_i, 3].imshow(tp_vis, cmap=cmap, norm=norm, interpolation="nearest")

        axes[row_i, 0].set_ylabel(f"{t_name}\nPatch {pid}", fontsize=9, fontweight="bold")
        for c_i in range(4):
            axes[row_i, c_i].set_xticks([])
            axes[row_i, c_i].set_yticks([])
            if row_i == 0:
                axes[row_i, c_i].set_title(col_titles[c_i], fontsize=10)
    plt.tight_layout()
    p4 = fig_dir / "side_by_side_crop_maps_test.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Per-Patch Paired Comparison & Uncertainty
    lgbm_pm = [p["macro_miou"] for p in lgbm_test["per_patch_metrics"]]
    tm_pm = [p["macro_miou"] for p in tm_test["per_patch_metrics"]]
    lgbm_pb = [p["bf1_tol1"] for p in lgbm_test["per_patch_metrics"]]
    tm_pb = [p["bf1_tol1"] for p in tm_test["per_patch_metrics"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    axes[0].scatter(lgbm_pm, tm_pm, color="#386cb0", alpha=0.85, s=55)
    axes[0].plot([0, 0.85], [0, 0.85], "k--", alpha=0.5, label="Parity (y=x)")
    axes[0].set_xlabel("LightGBM Patch Macro mIoU")
    axes[0].set_ylabel("TerraMind Patch Macro mIoU")
    axes[0].set_title("Per-Patch Test Fold 5 Macro mIoU (n=20)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(lgbm_pb, tm_pb, color="#2ca25f", alpha=0.85, s=55)
    axes[1].plot([0, 0.85], [0, 0.85], "k--", alpha=0.5, label="Parity (y=x)")
    axes[1].set_xlabel("LightGBM Patch Boundary F1 @10m")
    axes[1].set_ylabel("TerraMind Patch Boundary F1 @10m")
    axes[1].set_title("Per-Patch Test Fold 5 Crop Boundary F1 @10m (n=20)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p5 = fig_dir / "per_patch_uncertainty_comparison.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    saved.append(p5.name)

    return saved


def main() -> None:
    t_all = time.perf_counter()
    seed_everything(SEED)

    # Locate mounted cache directory (Colab, Kaggle input, or env override)
    cache_candidates = [
        Path(os.environ.get("PASTIS_CACHE_DIR", "")) if os.environ.get("PASTIS_CACHE_DIR") else None,
        Path("/content/pastis_cache"),
        Path("/kaggle/input/agri-terramind-pastis-100-cache"),
        Path("/kaggle/input/notebooks/sathwikitis2808/agri-terramind-pastis-100-cache"),
    ]
    cache_dir = next(
        (p for p in cache_candidates if p is not None and p.exists() and (p / "pastis_100_t6_screened.npz").exists()),
        None,
    )
    if cache_dir is None and Path("/kaggle/input").exists():
        for hit in Path("/kaggle/input").rglob("pastis_100_t6_screened.npz"):
            cache_dir = hit.parent
            break
    assert cache_dir is not None, "Could not locate pastis_100_t6_screened.npz"
    print(f"Using cached PASTIS-100 dataset from: {cache_dir}", flush=True)

    cache_manifest = json.loads((cache_dir / "pastis_100_cache_manifest.json").read_text(encoding="utf-8"))
    npz_path = cache_dir / "pastis_100_t6_screened.npz"
    assert compute_sha256(npz_path) == cache_manifest["artifacts"]["pastis_100_t6_screened.npz"]["sha256"], (
        "SHA-256 mismatch on cached pastis_100_t6_screened.npz!"
    )

    data = np.load(npz_path, allow_pickle=False)
    s2_all = data["s2_selected"]     # (100, 6, 10, 128, 128)
    masks_all = data["masks"]        # (100, 128, 128)
    doy_all = data["doy_features"]   # (100, 6, 3)
    patch_ids = data["patch_ids"]    # (100,)
    folds = data["folds"]            # (100,)
    tiles = data["tiles"]            # (100,)
    splits = data["splits"]          # (100,)

    lgbm_npz = np.load(cache_dir / "lgbm_test_fold5_preds.npz", allow_pickle=False)
    lgbm_test_preds = lgbm_npz["preds"]

    train_idx = [i for i, sp in enumerate(splits) if str(sp) == "train"]
    val_idx = [i for i, sp in enumerate(splits) if str(sp) == "val"]
    test_idx = [i for i, sp in enumerate(splits) if str(sp) == "test"]
    assert len(train_idx) == 60 and len(val_idx) == 20 and len(test_idx) == 20

    # Fit normalization strictly on Official Train (Folds 1-3)
    official_norm = fit_channel_normalization([s2_all[i] for i in train_idx])

    train_ds = PastisTemporalDataset(
        s2_all[train_idx], masks_all[train_idx], doy_all[train_idx],
        patch_ids[train_idx], tiles[train_idx], official_norm, augment=True,
    )
    val_ds = PastisTemporalDataset(
        s2_all[val_idx], masks_all[val_idx], doy_all[val_idx],
        patch_ids[val_idx], tiles[val_idx], official_norm, augment=False,
    )
    test_ds = PastisTemporalDataset(
        s2_all[test_idx], masks_all[test_idx], doy_all[test_idx],
        patch_ids[test_idx], tiles[test_idx], official_norm, augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    default_out = "/content/m2_terramind_out" if Path("/content").exists() else "/kaggle/working"
    out_dir = Path(os.environ.get("M2_OUTPUT_DIR", default_out))
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/tm_runs")
    bundle_root = out_dir / "checkpoint_bundles"
    fig_dir = out_dir / "figures"

    train_masks_list = [masks_all[i] for i in train_idx]

    # === Progressive Validation Experiments on Official Fold 4 ===
    val_candidates: dict[str, Any] = {}
    ckpt_paths: dict[str, Path] = {}

    # 1. Tiny Frozen + Unweighted CE (also tests live interruption recovery at epoch 5!)
    res1, ck1 = train_experiment(
        exp_name="tm_tiny_frozen_ce",
        backbone_name="terramind_v1_tiny",
        temporal_mode="mean",
        freeze_backbone=True,
        unfreeze_last_n=0,
        class_weight_mode="none",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=25,
        patience=7,
        test_interruption_at_epoch=5,
    )
    val_candidates["tm_tiny_frozen_ce"] = res1
    ckpt_paths["tm_tiny_frozen_ce"] = ck1

    # 2. Tiny Frozen + Class-Weighted CE (sqrt_inv)
    res2, ck2 = train_experiment(
        exp_name="tm_tiny_frozen_wce",
        backbone_name="terramind_v1_tiny",
        temporal_mode="mean",
        freeze_backbone=True,
        unfreeze_last_n=0,
        class_weight_mode="sqrt_inv",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=25,
        patience=7,
    )
    val_candidates["tm_tiny_frozen_wce"] = res2
    ckpt_paths["tm_tiny_frozen_wce"] = ck2

    # 3. Small Frozen + Class-Weighted CE (mean pooling)
    res3, ck3 = train_experiment(
        exp_name="tm_small_frozen_wce",
        backbone_name="terramind_v1_small",
        temporal_mode="mean",
        freeze_backbone=True,
        unfreeze_last_n=0,
        class_weight_mode="sqrt_inv",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=25,
        patience=7,
    )
    val_candidates["tm_small_frozen_wce"] = res3
    ckpt_paths["tm_small_frozen_wce"] = ck3

    # 4. Small Frozen + DOY-Conditioned Temporal Attention + Class-Weighted CE
    res4, ck4 = train_experiment(
        exp_name="tm_small_frozen_doy_wce",
        backbone_name="terramind_v1_small",
        temporal_mode="doy_attn",
        freeze_backbone=True,
        unfreeze_last_n=0,
        class_weight_mode="sqrt_inv",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=25,
        patience=7,
    )
    val_candidates["tm_small_frozen_doy_wce"] = res4
    ckpt_paths["tm_small_frozen_doy_wce"] = ck4

    # Use validation evidence to pick best temporal mode for selective fine-tuning
    best_temporal_mode = (
        "doy_attn"
        if res4["val_metrics"]["macro_miou"] > res3["val_metrics"]["macro_miou"]
        else "mean"
    )
    print(f"Selected temporal mode for selective fine-tuning from Val Fold 4: {best_temporal_mode}", flush=True)

    # 5. Small Selective Fine-Tuning (unfreeze last 4 blocks, differential LR) + WCE
    ft_name = f"tm_small_ft4_{best_temporal_mode}_wce"
    res5, ck5 = train_experiment(
        exp_name=ft_name,
        backbone_name="terramind_v1_small",
        temporal_mode=best_temporal_mode,
        freeze_backbone=True,
        unfreeze_last_n=4,
        class_weight_mode="sqrt_inv",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=35,
        patience=9,
        head_lr=1e-3,
        backbone_lr=1e-4,
    )
    val_candidates[ft_name] = res5
    ckpt_paths[ft_name] = ck5

    # 6. Small Selective Fine-Tuning + WCE + Soft Dice Loss
    ft_dice_name = f"tm_small_ft4_{best_temporal_mode}_wce_dice"
    res6, ck6 = train_experiment(
        exp_name=ft_dice_name,
        backbone_name="terramind_v1_small",
        temporal_mode=best_temporal_mode,
        freeze_backbone=True,
        unfreeze_last_n=4,
        class_weight_mode="sqrt_inv",
        use_dice=True,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=train_masks_list,
        work_dir=work_dir,
        bundle_root=bundle_root,
        max_epochs=35,
        patience=9,
        head_lr=1e-3,
        backbone_lr=1e-4,
    )
    val_candidates[ft_dice_name] = res6
    ckpt_paths[ft_dice_name] = ck6

    # Strict validation-only model selection
    winner_name = select_validation_winner(val_candidates)
    winner_cfg = val_candidates[winner_name]["config"]
    print(
        f"\n=== VALIDATION FOLD 4 WINNER: {winner_name} "
        f"(Val mIoU={val_candidates[winner_name]['val_metrics']['macro_miou']:.4f}) ===",
        flush=True,
    )

    # === Evaluate Winner ONCE on Official Held-Out Test Fold 5 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    winner_model = TerraMindPastisSegmenter(
        backbone_name=winner_cfg["backbone_name"],
        temporal_mode=winner_cfg["temporal_mode"],
        freeze_backbone=winner_cfg["freeze_backbone"],
        unfreeze_last_n_blocks=winner_cfg["unfreeze_last_n"],
    ).to(device)
    w_state = torch.load(ckpt_paths[winner_name], map_location=device, weights_only=False)
    winner_model.load_state_dict(w_state["model_state_dict"])
    test_eval = evaluate_model(winner_model, test_loader, device, return_preds=True)
    tm_test_preds = test_eval.pop("preds_array")
    tm_test_pids = test_eval.pop("pred_patch_ids")

    np.savez_compressed(
        out_dir / "tm_test_fold5_preds.npz",
        test_patch_ids=tm_test_pids,
        preds=tm_test_preds,
    )

    # Paired bootstrap difference CI (TerraMind - LightGBM) across the 20 Test Fold 5 patches
    lgbm_ref_test = cache_manifest["lgbm_test_fold5_parity"]
    lgbm_pm_map = {p["patch_id"]: p for p in lgbm_ref_test["per_patch_metrics"]}
    paired_miou_diff = [
        p["macro_miou"] - lgbm_pm_map[p["patch_id"]]["macro_miou"]
        for p in test_eval["per_patch_metrics"]
    ]
    paired_bf1_diff = [
        p["bf1_tol1"] - lgbm_pm_map[p["patch_id"]]["bf1_tol1"]
        for p in test_eval["per_patch_metrics"]
    ]
    paired_diff_ci = {
        "miou_diff_tm_minus_lgbm": bootstrap_patch_metric_ci(paired_miou_diff).__dict__,
        "bf1_tol1_diff_tm_minus_lgbm": bootstrap_patch_metric_ci(paired_bf1_diff).__dict__,
    }

    print(
        f"OFFICIAL TEST FOLD 5 ({winner_name}): mIoU={test_eval['macro_miou']:.4f}, "
        f"F1={test_eval['macro_f1']:.4f}, Acc={test_eval['overall_pixel_accuracy']:.4f}, "
        f"BF1@10m={test_eval['boundary_tol1_10m']['boundary_f1']:.4f}, "
        f"BIoU@10m={test_eval['boundary_tol1_10m']['boundary_iou']:.4f}",
        flush=True,
    )

    del winner_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # === 4-Fold Leave-One-Region-Out (LORO) Evaluation with Winner Architecture ===
    loro_per_region: dict[str, Any] = {}
    loro_cm_agg = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    loro_bm1_all = []
    loro_bm2_all = []

    for held_out_tile in sorted(PASTIS_TILE_UTM_CRS.keys()):
        print(f"\n=== LORO Fold: held-out region = {held_out_tile} ===", flush=True)
        # Train = Folds 1..4 of other 3 tiles (60 patches), internal Val = Fold 5 of other 3 tiles (15 patches)
        loro_tr_idx = [
            i for i in range(len(tiles))
            if str(tiles[i]) != held_out_tile and int(folds[i]) in (1, 2, 3, 4)
        ]
        loro_va_idx = [
            i for i in range(len(tiles))
            if str(tiles[i]) != held_out_tile and int(folds[i]) == 5
        ]
        loro_te_idx = [
            i for i in range(len(tiles)) if str(tiles[i]) == held_out_tile
        ]
        assert len(loro_tr_idx) == 60 and len(loro_va_idx) == 15 and len(loro_te_idx) == 25

        # Fit normalization strictly on LORO train partition
        loro_norm = fit_channel_normalization([s2_all[i] for i in loro_tr_idx])
        ltr_ds = PastisTemporalDataset(
            s2_all[loro_tr_idx], masks_all[loro_tr_idx], doy_all[loro_tr_idx],
            patch_ids[loro_tr_idx], tiles[loro_tr_idx], loro_norm, augment=True,
        )
        lva_ds = PastisTemporalDataset(
            s2_all[loro_va_idx], masks_all[loro_va_idx], doy_all[loro_va_idx],
            patch_ids[loro_va_idx], tiles[loro_va_idx], loro_norm, augment=False,
        )
        lte_ds = PastisTemporalDataset(
            s2_all[loro_te_idx], masks_all[loro_te_idx], doy_all[loro_te_idx],
            patch_ids[loro_te_idx], tiles[loro_te_idx], loro_norm, augment=False,
        )
        ltr_loader = DataLoader(ltr_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
        lva_loader = DataLoader(lva_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
        lte_loader = DataLoader(lte_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

        loro_res, loro_ck = train_experiment(
            exp_name=f"loro_{held_out_tile}",
            backbone_name=winner_cfg["backbone_name"],
            temporal_mode=winner_cfg["temporal_mode"],
            freeze_backbone=winner_cfg["freeze_backbone"],
            unfreeze_last_n=winner_cfg["unfreeze_last_n"],
            class_weight_mode=winner_cfg["class_weight_mode"],
            use_dice=winner_cfg["use_dice"],
            train_loader=ltr_loader,
            val_loader=lva_loader,
            train_masks=[masks_all[i] for i in loro_tr_idx],
            work_dir=work_dir,
            bundle_root=bundle_root,
            max_epochs=winner_cfg["max_epochs"],
            patience=winner_cfg["patience"],
            head_lr=winner_cfg["head_lr"],
            backbone_lr=winner_cfg["backbone_lr"],
        )

        # Evaluate on unseen held-out region
        loro_model = TerraMindPastisSegmenter(
            backbone_name=winner_cfg["backbone_name"],
            temporal_mode=winner_cfg["temporal_mode"],
            freeze_backbone=winner_cfg["freeze_backbone"],
            unfreeze_last_n_blocks=winner_cfg["unfreeze_last_n"],
        ).to(device)
        l_state = torch.load(loro_ck, map_location=device, weights_only=False)
        loro_model.load_state_dict(l_state["model_state_dict"])
        l_eval = evaluate_model(loro_model, lte_loader, device, return_preds=False)

        loro_cm_agg += np.asarray(l_eval["confusion_matrix"], dtype=np.int64)
        loro_bm1_all.append(l_eval["boundary_tol1_10m"])
        loro_bm2_all.append(l_eval["boundary_tol2_20m"])

        loro_per_region[held_out_tile] = {
            **l_eval,
            "train_sec": loro_res["train_sec"],
            "best_epoch": loro_res["best_epoch"],
            "norm_stats_fitted_train_only": loro_norm.to_dict(),
        }
        print(
            f"LORO {held_out_tile}: mIoU={l_eval['macro_miou']:.4f}, "
            f"F1={l_eval['macro_f1']:.4f}, Acc={l_eval['overall_pixel_accuracy']:.4f}, "
            f"BF1@10m={l_eval['boundary_tol1_10m']['boundary_f1']:.4f}",
            flush=True,
        )
        del loro_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    loro_agg_summary = summarize_confusion_matrix(loro_cm_agg, PASTIS_SUPERVISED_CLASS_NAMES)
    region_mious = [loro_per_region[t]["macro_miou"] for t in sorted(PASTIS_TILE_UTM_CRS.keys())]
    loro_agg_bf1 = float(np.mean([b["boundary_f1"] for b in loro_bm1_all]))

    final_results: dict[str, Any] = {
        "experiment_id": "exp005-m2-terramind-finetuning",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "terratorch": importlib.metadata.version("terratorch"),
            "cuda_device_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
        "dataset": {
            "name": "PASTIS",
            "dataset_fingerprint_sha256": cache_manifest["computed_dataset_fp"],
            "n_patches": 100,
            "seed": SEED,
            "n_timesteps": N_TIMESTEPS,
            "temporal_displacement": cache_manifest["temporal_displacement"],
            "official_train_norm_stats": official_norm.to_dict(),
        },
        "selected_winner": winner_name,
        "validation_candidates": val_candidates,
        "official_test_fold5": test_eval,
        "paired_bootstrap_diff_ci": paired_diff_ci,
        "loro_4fold": {
            "per_region": loro_per_region,
            "aggregate": {
                "macro_miou": loro_agg_summary.macro_miou,
                "macro_f1": loro_agg_summary.macro_f1,
                "overall_pixel_accuracy": loro_agg_summary.overall_pixel_accuracy,
                "per_class_iou": loro_agg_summary.per_class_iou,
                "region_mean_miou": round(float(np.mean(region_mious)), 4),
                "region_std_miou": round(float(np.std(region_mious)), 4),
                "region_mean_bf1_tol1": round(loro_agg_bf1, 4),
            },
        },
        "lgbm_baseline_reference": {
            "test_fold5": lgbm_ref_test,
            "loro_aggregate_miou": 0.2167,
            "loro_aggregate_f1": 0.2935,
            "loro_aggregate_acc": 0.6652,
            "loro_per_region": {
                "t30uxv": 0.2040,
                "t31tfj": 0.1066,
                "t31tfm": 0.2524,
                "t32ulu": 0.1902,
            },
        },
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }

    figures = generate_figures(
        results=final_results,
        s2_all=s2_all,
        masks_all=masks_all,
        test_idx=test_idx,
        patch_ids=patch_ids,
        tiles=tiles,
        lgbm_preds=lgbm_test_preds,
        tm_preds=tm_test_preds,
        fig_dir=fig_dir,
    )
    final_results["figures"] = figures

    # Keep only the winning checkpoint bundle on /kaggle/working to keep outputs compact & clean
    for p in bundle_root.iterdir():
        if p.is_dir() and p.name not in (winner_name, "tm_tiny_frozen_ce"):
            shutil.rmtree(p, ignore_errors=True)

    out_json = out_dir / "m2_terramind_results.json"
    out_json.write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {final_results['total_elapsed_sec']}s! Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
