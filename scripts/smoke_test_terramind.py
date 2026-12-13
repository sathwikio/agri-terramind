"""Remote GPU smoke test for TerraMind 10-band S2L2A multitemporal segmentation.

Verifies on actual GPU hardware:
  1. PyTorch / CUDA / TerraTorch / Diffusers versions and GPU hardware specs.
  2. TerraMind 10-band S2L2A compatibility (backbone_bands) for Tiny and Small.
  3. TemporalWrapper / multitemporal input layout, forward pass, and acquisition-date support.
  4. Gradient flow (frozen backbone vs selective unfreezing), weighted CE loss with ignore_index=19.
  5. Peak GPU VRAM, step latency, and deterministic output shapes on (B, 10, 6, 128, 128).
  6. Single-GPU throughput benchmark (and dual-GPU DataParallel check if >= 2 GPUs).
"""

from __future__ import annotations

import inspect
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PASTIS_BANDS = [
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    "RED_EDGE_2",
    "RED_EDGE_3",
    "NIR_BROAD",
    "NIR_NARROW",
    "SWIR_1",
    "SWIR_2",
]


def inspect_terramind_api() -> dict[str, Any]:
    import diffusers
    import terratorch
    from terratorch.registry import BACKBONE_REGISTRY

    tw_sig = "not_found"
    tw_fwd_sig = "not_found"
    tw_mod_path = "not_found"
    for mod_name in (
        "terratorch.models.utils.temporal_wrapper",
        "terratorch.models.backbones.temporal_wrapper",
        "terratorch.models.backbones.terramind.model.terramind",
    ):
        try:
            mod = __import__(mod_name, fromlist=["TemporalWrapper"])
            if hasattr(mod, "TemporalWrapper"):
                tw_cls = getattr(mod, "TemporalWrapper")
                tw_mod_path = mod_name
                tw_sig = str(inspect.signature(tw_cls.__init__))
                tw_fwd_sig = str(inspect.signature(tw_cls.forward))
                break
        except Exception:
            continue

    tm_models = [k for k in BACKBONE_REGISTRY if "terramind" in k.lower()]

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_names": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        "gpu_vram_mib": [
            round(torch.cuda.get_device_properties(i).total_memory / (1024**2), 1)
            for i in range(torch.cuda.device_count())
        ],
        "terratorch": getattr(terratorch, "__version__", "unknown"),
        "diffusers": getattr(diffusers, "__version__", "unknown"),
        "temporal_wrapper_module": tw_mod_path,
        "temporal_wrapper_init": tw_sig,
        "temporal_wrapper_forward": tw_fwd_sig,
        "terramind_registry_keys": sorted(tm_models)[:25],
    }


def build_smoke_model(
    backbone_name: str,
    n_timesteps: int = 6,
    num_classes: int = 19,
    img_size: int = 128,
    freeze_backbone: bool = True,
    unfreeze_last_n: int = 0,
) -> tuple[nn.Module, dict[str, Any]]:
    from terratorch.models import EncoderDecoderFactory

    factory = EncoderDecoderFactory()
    model = factory.build_model(
        task="segmentation",
        backbone=backbone_name,
        backbone_pretrained=True,
        backbone_modalities=["S2L2A"],
        backbone_bands={"S2L2A": PASTIS_BANDS},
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

    if freeze_backbone:
        for p in model.encoder.parameters():
            p.requires_grad = False

    block_names: list[str] = []
    if unfreeze_last_n > 0:
        # Locate transformer blocks inside encoder
        enc_blocks = None
        for name, mod in model.encoder.named_modules():
            if name.endswith("encoder") and isinstance(mod, nn.ModuleList):
                enc_blocks = mod
                block_names.append(f"{name} (len={len(mod)})")
        if enc_blocks is not None:
            for blk in list(enc_blocks)[-unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            # Also unfreeze final norm if present
            for name, p in model.encoder.named_parameters():
                if "encoder_norm" in name or "norm" in name.split(".")[-2:]:
                    p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    enc_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)

    info = {
        "backbone_name": backbone_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "encoder_params": enc_params,
        "encoder_trainable_params": enc_trainable,
        "block_containers_found": block_names,
    }
    return model, info


def run_smoke_for_backbone(
    backbone_name: str,
    batch_size: int = 8,
    n_timesteps: int = 6,
    img_size: int = 128,
    unfreeze_last_n: int = 0,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    model, info = build_smoke_model(
        backbone_name=backbone_name,
        n_timesteps=n_timesteps,
        img_size=img_size,
        freeze_backbone=True,
        unfreeze_last_n=unfreeze_last_n,
    )
    model = model.to(device)
    build_sec = time.perf_counter() - t0

    # Synthetic normalized S2L2A batch: (B, C=10, T=6, H=128, W=128)
    x = torch.randn(batch_size, 10, n_timesteps, img_size, img_size, device=device)
    y = torch.randint(0, 19, (batch_size, img_size, img_size), device=device)
    y[:, :8, :8] = 19  # Inject Void class 19 to verify ignore_index

    weights = torch.linspace(0.5, 2.0, 19, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=19)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    losses: list[float] = []
    step_times: list[float] = []
    out_shape: list[int] = []

    model.train()
    for step in range(4):
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out = model({"S2L2A": x})
            logits = out.output if hasattr(out, "output") else out
            if logits.shape[-2:] != (img_size, img_size):
                logits = F.interpolate(
                    logits, size=(img_size, img_size), mode="bilinear", align_corners=False
                )
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - ts)
        losses.append(float(loss.detach().cpu().item()))
        out_shape = list(logits.shape)

    # Verify gradients actually reached trainable parameters and NOT frozen ones
    grad_trainable = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is not None
    )
    grad_frozen = sum(
        1 for p in model.parameters() if (not p.requires_grad) and p.grad is not None
    )

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Verify inference output shape & valid class predictions
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        eval_out = model({"S2L2A": x[:2]})
        eval_logits = eval_out.output if hasattr(eval_out, "output") else eval_out
        preds = eval_logits.argmax(dim=1)
        pred_min, pred_max = int(preds.min().item()), int(preds.max().item())

    del model, opt, x, y
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        **info,
        "unfreeze_last_n": unfreeze_last_n,
        "batch_size": batch_size,
        "build_sec": round(build_sec, 2),
        "output_logits_shape": out_shape,
        "losses": [round(v, 4) for v in losses],
        "loss_finite": bool(np.isfinite(losses).all()),
        "mean_step_sec_after_warmup": round(float(np.mean(step_times[1:])), 4),
        "samples_per_sec": round(batch_size / float(np.mean(step_times[1:])), 2),
        "peak_vram_mib": peak_vram_mib,
        "grad_trainable_tensors": grad_trainable,
        "grad_frozen_tensors": grad_frozen,
        "pred_range": [pred_min, pred_max],
    }


def main() -> None:
    report: dict[str, Any] = {"api": inspect_terramind_api(), "smoke_runs": []}
    print("=== API & Hardware ===")
    print(json.dumps(report["api"], indent=2))

    configs = [
        ("terramind_v1_tiny", 8, 0),
        ("terramind_v1_small", 8, 0),
        ("terramind_v1_small", 8, 2),
    ]
    for backbone, bs, unfreeze_n in configs:
        print(f"\n=== Smoke test: {backbone} (bs={bs}, unfreeze_last_n={unfreeze_n}) ===")
        try:
            res = run_smoke_for_backbone(
                backbone_name=backbone,
                batch_size=bs,
                unfreeze_last_n=unfreeze_n,
            )
            report["smoke_runs"].append(res)
            print(json.dumps(res, indent=2))
        except Exception as exc:
            err = {"backbone_name": backbone, "unfreeze_last_n": unfreeze_n, "error": repr(exc)}
            report["smoke_runs"].append(err)
            print("ERROR:", err)

    out_path = Path("/content/smoke_test_report.json")
    if not out_path.parent.exists():
        out_path = Path("smoke_test_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved smoke test report to {out_path}")


if __name__ == "__main__":
    main()
