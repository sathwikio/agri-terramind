"""Prepare a private Kaggle T4x2 kernel to benchmark single-GPU vs dual-GPU utilization."""

from __future__ import annotations

import json
from pathlib import Path

BENCH_SCRIPT = '''"""Benchmark single-GPU vs dual-GPU (DataParallel) on Kaggle Tesla T4x2 for TerraMind."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "terratorch>=1.2.5,<2.0", "diffusers>=0.32.0"]
)

import importlib.metadata
import torch
import torch.nn as nn
from terratorch.models import EncoderDecoderFactory

PASTIS_BANDS = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]


class DictWrapper(nn.Module):
    """Wrap TerraTorch model so DataParallel can scatter plain tensors (B, C, T, H, W)."""
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner({"S2L2A": x})
        return out.output if hasattr(out, "output") else out


def build_model(unfreeze_last_n: int = 2) -> nn.Module:
    factory = EncoderDecoderFactory()
    model = factory.build_model(
        task="segmentation",
        backbone="terramind_v1_small",
        backbone_pretrained=True,
        backbone_modalities=["S2L2A"],
        backbone_bands={"S2L2A": PASTIS_BANDS},
        backbone_use_temporal=True,
        backbone_temporal_pooling="mean",
        backbone_temporal_n_timestamps=6,
        backbone_img_size=224,
        necks=[
            {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
            {"name": "ReshapeTokensToImage", "remove_cls_token": False},
            {"name": "LearnedInterpolateToPyramidal"},
        ],
        decoder="UNetDecoder",
        decoder_channels=[256, 128, 64, 32],
        num_classes=19,
    )
    for p in model.encoder.parameters():
        p.requires_grad = False
    if unfreeze_last_n > 0:
        for name, mod in model.encoder.named_modules():
            if name.endswith("encoder") and isinstance(mod, nn.ModuleList):
                for blk in list(mod)[-unfreeze_last_n:]:
                    for p in blk.parameters():
                        p.requires_grad = True
    return DictWrapper(model)


def run_bench(mode: str, batch_size: int, n_steps: int = 8) -> dict:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    torch.cuda.empty_cache()

    model = build_model(unfreeze_last_n=2).cuda()
    if mode == "dual_gpu_dp" and torch.cuda.device_count() >= 2:
        model = nn.DataParallel(model)

    x = torch.randn(batch_size, 10, 6, 224, 224, device="cuda:0")
    y = torch.randint(0, 19, (batch_size, 224, 224), device="cuda:0")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(ignore_index=19)

    step_times = []
    for step in range(n_steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = model(x)
            loss = crit(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)

    peak_vram = [
        round(torch.cuda.max_memory_allocated(i) / (1024**2), 1)
        for i in range(torch.cuda.device_count())
    ]
    mean_step = sum(step_times[2:]) / len(step_times[2:])
    # Capture nvidia-smi snapshot
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    del model, opt, x, y
    torch.cuda.empty_cache()
    return {
        "mode": mode,
        "batch_size": batch_size,
        "mean_step_sec": round(mean_step, 4),
        "samples_per_sec": round(batch_size / mean_step, 2),
        "peak_vram_mib_per_gpu": peak_vram,
        "nvidia_smi_snapshot": smi,
    }


def main() -> None:
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "terratorch": importlib.metadata.version("terratorch"),
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "benchmarks": [],
    }
    for mode, bs in [
        ("single_gpu", 4),
        ("single_gpu", 8),
        ("dual_gpu_dp", 8),
        ("dual_gpu_dp", 16),
    ]:
        if mode == "dual_gpu_dp" and torch.cuda.device_count() < 2:
            continue
        res = run_bench(mode, bs)
        report["benchmarks"].append(res)
        print(json.dumps(res, indent=2), flush=True)

    out_path = Path("/kaggle/working/gpu_benchmark_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", out_path, flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Build private Kaggle T4x2 benchmark kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/kaggle_gpu_bench"))
    parser.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", "kaggle-user"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gpu_bench.py").write_text(BENCH_SCRIPT, encoding="utf-8")
    meta = {
        "id": f"{args.owner}/agri-terramind-gpu-bench",
        "title": "agri-terramind-gpu-bench",
        "code_file": "gpu_bench.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote private Kaggle GPU benchmark kernel to {out_dir}")


if __name__ == "__main__":
    main()
