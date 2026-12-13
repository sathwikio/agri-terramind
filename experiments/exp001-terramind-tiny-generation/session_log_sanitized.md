# Colab Session: terramind-exp

## Session Created: 2026-12-13 04:55:47
- Endpoint: `gpu-t4-s-ft-usw4a3-1werhluulcp5i`

### Execution (2026-12-13 04:56:38)
```python
import terratorch
from terratorch.registry import BACKBONE_REGISTRY, FULL_MODEL_REGISTRY

print("terratorch version:", terratorch.__version__)
backbones = sorted([k for k in BACKBONE_REGISTRY.keys() if "terramind" in k.lower()])
full_models = sorted([k for k in FULL_MODEL_REGISTRY.keys() if "terramind" in k.lower()])
print("BACKBONE_REGISTRY terramind models:", backbones)
print("FULL_MODEL_REGISTRY terramind models:", full_models)

```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/pandas/core/arrays/masked.py:63: UserWarning: Pandas requires version '1.5.0' or newer of 'bottleneck' (version '1.4.2' currently installed).
  from pandas.core import (
```

### Execution (2026-12-13 04:56:49)
```python
import importlib.metadata
from terratorch.registry import BACKBONE_REGISTRY, FULL_MODEL_REGISTRY

print("terratorch version:", importlib.metadata.version("terratorch"))
backbones = sorted([k for k in BACKBONE_REGISTRY if "terramind" in k.lower()])
full_models = sorted([k for k in FULL_MODEL_REGISTRY if "terramind" in k.lower()])
print("BACKBONE_REGISTRY:", backbones)
print("FULL_MODEL_REGISTRY:", full_models)

```

**Output**:
```
terratorch version: 1.2.16
BACKBONE_REGISTRY: ['terratorch_terramind_v01_base', 'terratorch_terramind_v01_base_tim', 'terratorch_terramind_v1_base', 'terratorch_terramind_v1_base_tim', 'terratorch_terramind_v1_large', 'terratorch_terramind_v1_large_tim', 'terratorch_terramind_v1_small', 'terratorch_terramind_v1_small_tim', 'terratorch_terramind_v1_tiny', 'terratorch_terramind_v1_tiny_tim', 'terratorch_terramind_v1_tokenizer_dem', 'terratorch_terramind_v1_tokenizer_lulc', 'terratorch_terramind_v1_tokenizer_ndvi', 'terratorch_terramind_v1_tokenizer_s1grd', 'terratorch_terramind_v1_tokenizer_s1rtc', 'terratorch_terramind_v1_tokenizer_s2l2a']
FULL_MODEL_REGISTRY: ['terratorch_terramind_v01_base_generate', 'terratorch_terramind_v01_tokenizer_dem', 'terratorch_terramind_v01_tokenizer_lulc', 'terratorch_terramind_v01_tokenizer_s1grd', 'terratorch_terramind_v01_tokenizer_s2l2a', 'terratorch_terramind_v1_base_encdec', 'terratorch_terramind_v1_base_generate', 'terratorch_terramind_v1_large_encdec', 'terratorch_terramind_v1_large_generate', 'terratorch_terramind_v1_small_encdec', 'terratorch_terramind_v1_small_generate', 'terratorch_terramind_v1_tiny_encdec', 'terratorch_terramind_v1_tiny_generate', 'terratorch_terramind_v1_tokenizer_dem', 'terratorch_terramind_v1_tokenizer_lulc', 'terratorch_terramind_v1_tokenizer_ndvi', 'terratorch_terramind_v1_tokenizer_s1grd', 'terratorch_terramind_v1_tokenizer_s1rtc', 'terratorch_terramind_v1_tokenizer_s2l2a']
```

### Execution (2026-12-13 04:57:29)
```python
import json
import os
import platform
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import rioxarray as rxr
import torch

from terratorch.registry import FULL_MODEL_REGISTRY

BASE_RAW = "https://raw.githubusercontent.com/IBM/terramind/main"
TILE = "282D_485L_3_3.tif"
WORK = Path("/content/terramind_exp")
WORK.mkdir(parents=True, exist_ok=True)

def download_file(url: str, dest: Path):
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest

# 1. Download official plotting_utils.py and official sample tile across modalities
download_file(f"{BASE_RAW}/notebooks/plotting_utils.py", WORK / "plotting_utils.py")
sample_paths = {}
for mod in ["S2L2A", "LULC", "DEM", "NDVI"]:
    sample_paths[mod] = download_file(f"{BASE_RAW}/examples/{mod}/{TILE}", WORK / f"{mod}_{TILE}")

import sys
sys.path.insert(0, str(WORK))
from plotting_utils import plot_s2, plot_modality

def get_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total

def list_hf_files(cache_dir: Path):
    items = []
    if not cache_dir.exists():
        return items
    for root, _, files in os.walk(cache_dir):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file() and not fp.is_symlink():
                size_mb = round(fp.stat().st_size / (1024 * 1024), 2)
                if size_mb >= 0.5:
                    items.append({"name": str(fp.relative_to(cache_dir)), "size_mb": size_mb})
    items.sort(key=lambda x: x["size_mb"], reverse=True)
    return items

def nvidia_smi_mem_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    return out

proc = psutil.Process(os.getpid())
hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
hf_size_before = get_dir_size_bytes(hf_cache)
ram_rss_before_mb = proc.memory_info().rss / (1024 * 1024)
sys_ram_before_mb = psutil.virtual_memory().used / (1024 * 1024)
sys_ram_total_mb = psutil.virtual_memory().total / (1024 * 1024)

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "Expected CUDA GPU!"
torch.cuda.reset_peak_memory_stats()

# 2. Load smallest supported pretrained TerraMind generative model
t_load0 = time.perf_counter()
model = FULL_MODEL_REGISTRY.build(
    "terramind_v1_tiny_generate",
    modalities=["S2L2A"],
    output_modalities=["LULC", "DEM", "NDVI"],
    pretrained=True,
    standardize=True,
)
model = model.to(device)
model.eval()
torch.cuda.synchronize()
load_time_sec = time.perf_counter() - t_load0

hf_size_after = get_dir_size_bytes(hf_cache)
download_size_mb = (hf_size_after - hf_size_before) / (1024 * 1024)
ram_rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)
gpu_alloc_after_load_mb = torch.cuda.memory_allocated() / (1024 * 1024)
gpu_reserved_after_load_mb = torch.cuda.memory_reserved() / (1024 * 1024)

total_params = sum(p.numel() for p in model.parameters())
core_params = sum(p.numel() for p in model.model.parameters()) if hasattr(model, "model") else None
tokenizer_params = total_params - core_params if core_params is not None else None

# 3. Load official S2L2A sample tile
s2_da = rxr.open_rasterio(sample_paths["S2L2A"])
s2_tensor = torch.tensor(s2_da.values, dtype=torch.float32).unsqueeze(0).to(device)

# 4. Run genuine inference (official notebook uses timesteps=10)
torch.manual_seed(42)
torch.cuda.reset_peak_memory_stats()
t_inf0 = time.perf_counter()
with torch.no_grad():
    generated = model(s2_tensor, verbose=False, timesteps=10)
torch.cuda.synchronize()
inference_time_sec = time.perf_counter() - t_inf0

gpu_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
gpu_peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
ram_rss_after_inf_mb = proc.memory_info().rss / (1024 * 1024)
sys_ram_after_inf_mb = psutil.virtual_memory().used / (1024 * 1024)

# 5. Inspect outputs and compare against official reference ground truth
LULC_CLASSES = {
    0: "No data",
    1: "Water",
    2: "Trees",
    3: "Flooded vegetation",
    4: "Crops",
    5: "Built area",
    6: "Bare ground",
    7: "Snow/ice",
    8: "Clouds",
    9: "Rangeland",
}

output_summary = {}
gt_tensors = {}
for mod in ["LULC", "DEM", "NDVI"]:
    gt_np = rxr.open_rasterio(sample_paths[mod]).values
    gt_tensors[mod] = torch.tensor(gt_np, dtype=torch.float32).unsqueeze(0)

    gen_t = generated[mod].detach().cpu()
    gen_np = gen_t.numpy()

    info = {
        "shape": list(gen_t.shape),
        "dtype": str(gen_t.dtype),
        "min": round(float(gen_np.min()), 4),
        "max": round(float(gen_np.max()), 4),
        "mean": round(float(gen_np.mean()), 4),
        "std": round(float(gen_np.std()), 4),
    }

    if mod == "LULC":
        # LULC output is [B, 10, H, W] class probabilities/logits or [B, H, W]
        if gen_t.ndim == 4 and gen_t.shape[1] > 1:
            pred_cls = gen_t.argmax(dim=1).squeeze(0).numpy()
        else:
            pred_cls = gen_t.squeeze().numpy().astype(int)
        gt_cls = gt_np.squeeze().astype(int)
        vals, counts = np.unique(pred_cls, return_counts=True)
        gt_vals, gt_counts = np.unique(gt_cls, return_counts=True)
        total_px = pred_cls.size
        info["predicted_class_distribution_pct"] = {
            LULC_CLASSES.get(int(v), f"class_{int(v)}"): round(100.0 * int(c) / total_px, 2)
            for v, c in zip(vals, counts)
        }
        info["ground_truth_class_distribution_pct"] = {
            LULC_CLASSES.get(int(v), f"class_{int(v)}"): round(100.0 * int(c) / total_px, 2)
            for v, c in zip(gt_vals, gt_counts)
        }
        info["pixel_agreement_with_gt_pct"] = round(100.0 * float((pred_cls == gt_cls).mean()), 2)
    else:
        pred_2d = gen_np.squeeze().astype(np.float64)
        gt_2d = gt_np.squeeze().astype(np.float64)
        mae = float(np.mean(np.abs(pred_2d - gt_2d)))
        rmse = float(np.sqrt(np.mean((pred_2d - gt_2d) ** 2)))
        corr = float(np.corrcoef(pred_2d.ravel(), gt_2d.ravel())[0, 1]) if pred_2d.std() > 0 and gt_2d.std() > 0 else None
        info["gt_min"] = round(float(gt_2d.min()), 4)
        info["gt_max"] = round(float(gt_2d.max()), 4)
        info["gt_mean"] = round(float(gt_2d.mean()), 4)
        info["mae_vs_gt"] = round(mae, 4)
        info["rmse_vs_gt"] = round(rmse, 4)
        info["pearson_corr_vs_gt"] = round(corr, 4) if corr is not None else None

    output_summary[mod] = info

# 6. Generate side-by-side comparison visualization
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
plot_s2(s2_tensor.cpu(), ax=axes[0, 0])
axes[0, 0].set_title(f"Input S2L2A RGB\n({TILE})")
plot_s2(s2_tensor.cpu(), ax=axes[1, 0])
axes[1, 0].set_title("Input S2L2A RGB\n(Reference Row)")

for idx, mod in enumerate(["LULC", "DEM", "NDVI"], start=1):
    plot_modality(mod, generated[mod].detach().cpu(), ax=axes[0, idx])
    axes[0, idx].set_title(f"Generated {mod}\n(TerraMind-1.0-tiny, 10 steps)")

    if mod == "LULC":
        # Convert integer ground-truth LULC map to one-hot for plot_modality if needed
        gt_lulc = gt_tensors["LULC"].long()
        if gt_lulc.ndim == 4 and gt_lulc.shape[1] == 1:
            gt_lulc_oh = torch.nn.functional.one_hot(gt_lulc.squeeze(1).clamp(0, 9), num_classes=10).permute(0, 3, 1, 2).float()
        else:
            gt_lulc_oh = gt_tensors["LULC"]
        plot_modality(mod, gt_lulc_oh, ax=axes[1, idx])
    else:
        plot_modality(mod, gt_tensors[mod], ax=axes[1, idx])
    axes[1, idx].set_title(f"Official Ground Truth {mod}\n({TILE})")

fig.suptitle("IBM TerraMind-1.0-tiny Any-to-Any Inference (S2L2A -> LULC, DEM, NDVI) on Colab T4", fontsize=14, y=0.98)
plt.tight_layout()
viz_path = WORK / "terramind_tiny_inference.png"
plt.savefig(viz_path, dpi=150, bbox_inches="tight")
plt.close(fig)

results = {
    "environment": {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi": nvidia_smi_mem_mib(),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    },
    "model": {
        "registry_name": "terramind_v1_tiny_generate",
        "input_modalities": ["S2L2A"],
        "output_modalities": ["LULC", "DEM", "NDVI"],
        "sample_tile": TILE,
        "input_shape": list(s2_tensor.shape),
        "diffusion_timesteps": 10,
        "total_parameters": total_params,
        "core_terramind_parameters": core_params,
        "tokenizer_parameters": tokenizer_params,
        "model_fp32_size_mb_approx": round(total_params * 4 / (1024 * 1024), 2),
        "hf_download_size_mb": round(download_size_mb, 2),
        "hf_cache_total_mb": round(hf_size_after / (1024 * 1024), 2),
        "largest_cached_files": list_hf_files(hf_cache)[:10],
    },
    "performance_and_memory": {
        "model_load_and_download_sec": round(load_time_sec, 2),
        "inference_time_sec": round(inference_time_sec, 3),
        "gpu_allocated_after_load_mb": round(gpu_alloc_after_load_mb, 2),
        "gpu_reserved_after_load_mb": round(gpu_reserved_after_load_mb, 2),
        "gpu_peak_allocated_inference_mb": round(gpu_peak_alloc_mb, 2),
        "gpu_peak_reserved_inference_mb": round(gpu_peak_reserved_mb, 2),
        "process_ram_rss_before_mb": round(ram_rss_before_mb, 2),
        "process_ram_rss_after_load_mb": round(ram_rss_after_load_mb, 2),
        "process_ram_rss_after_inference_mb": round(ram_rss_after_inf_mb, 2),
        "system_ram_used_after_inference_mb": round(sys_ram_after_inf_mb, 2),
        "system_ram_total_mb": round(sys_ram_total_mb, 2),
    },
    "outputs": output_summary,
}

res_path = WORK / "terramind_tiny_results.json"
with open(res_path, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))

```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/terratorch/models/backbones/terramind/tokenizer/tokenizer_register.py:127: UserWarning: Cannot import VQVAE/DiVAE from terramind. 
Make sure to install `pip install diffusers==0.30.0`.
  warnings.warn(
```

### Execution (2026-12-13 04:58:02)
```python
import importlib.metadata
print("transformers:", importlib.metadata.version("transformers"))
print("diffusers:", importlib.metadata.version("diffusers"))
from diffusers import DiffusionPipeline
from diffusers.schedulers.scheduling_utils import SchedulerMixin
print("diffusers import OK!")

```

**Output**:
```
transformers: 5.24.1
diffusers: 0.43.0
```

**Output**:
```
Disabling torchao because diffusers requires `torchao>=0.15.0` but found version 0.10.0. Upgrade it with `pip install -U 'torchao>=0.15.0'`.
```

**Output**:
```
diffusers import OK!
```

### Execution (2026-12-13 04:59:38)
```python
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import rioxarray as rxr
import torch

from terratorch.registry import FULL_MODEL_REGISTRY

BASE_RAW = "https://raw.githubusercontent.com/IBM/terramind/main"
TILE = "282D_485L_3_3.tif"
WORK = Path("/content/terramind_exp")
WORK.mkdir(parents=True, exist_ok=True)

def download_file(url: str, dest: Path):
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest

# 1. Download official plotting_utils.py and official sample tile across modalities
download_file(f"{BASE_RAW}/notebooks/plotting_utils.py", WORK / "plotting_utils.py")
sample_paths = {}
for mod in ["S2L2A", "LULC", "DEM", "NDVI"]:
    sample_paths[mod] = download_file(f"{BASE_RAW}/examples/{mod}/{TILE}", WORK / f"{mod}_{TILE}")

sys.path.insert(0, str(WORK))
from plotting_utils import plot_s2, plot_modality

def get_dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total

def list_hf_files(cache_dir: Path):
    items = []
    if not cache_dir.exists():
        return items
    for root, _, files in os.walk(cache_dir):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file() and not fp.is_symlink():
                size_mb = round(fp.stat().st_size / (1024 * 1024), 2)
                if size_mb >= 0.5:
                    items.append({"name": str(fp.relative_to(cache_dir)), "size_mb": size_mb})
    items.sort(key=lambda x: x["size_mb"], reverse=True)
    return items

def nvidia_smi_mem_mib():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True
    ).stdout.strip()

proc = psutil.Process(os.getpid())
hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
hf_size_before = get_dir_size_bytes(hf_cache)
ram_rss_before_mb = proc.memory_info().rss / (1024 * 1024)
sys_ram_total_mb = psutil.virtual_memory().total / (1024 * 1024)

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "Expected CUDA GPU!"
torch.cuda.reset_peak_memory_stats()

# 2. Load smallest supported pretrained TerraMind generative model
t_load0 = time.perf_counter()
model = FULL_MODEL_REGISTRY.build(
    "terramind_v1_tiny_generate",
    modalities=["S2L2A"],
    output_modalities=["LULC", "DEM", "NDVI"],
    pretrained=True,
    standardize=True,
)
model = model.to(device)
model.eval()
torch.cuda.synchronize()
load_time_sec = time.perf_counter() - t_load0

hf_size_after = get_dir_size_bytes(hf_cache)
download_size_mb = (hf_size_after - hf_size_before) / (1024 * 1024)
ram_rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)
gpu_alloc_after_load_mb = torch.cuda.memory_allocated() / (1024 * 1024)
gpu_reserved_after_load_mb = torch.cuda.memory_reserved() / (1024 * 1024)

total_params = sum(p.numel() for p in model.parameters())
core_params = sum(p.numel() for p in model.model.parameters()) if hasattr(model, "model") else None
tokenizer_params = total_params - core_params if core_params is not None else None

# 3. Load official S2L2A sample tile
s2_da = rxr.open_rasterio(sample_paths["S2L2A"])
s2_tensor = torch.tensor(s2_da.values, dtype=torch.float32).unsqueeze(0).to(device)

# 4. Run genuine inference (official notebook uses timesteps=10)
torch.manual_seed(42)
torch.cuda.reset_peak_memory_stats()
t_inf0 = time.perf_counter()
with torch.no_grad():
    generated = model(s2_tensor, verbose=False, timesteps=10)
torch.cuda.synchronize()
inference_time_sec = time.perf_counter() - t_inf0

gpu_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
gpu_peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
ram_rss_after_inf_mb = proc.memory_info().rss / (1024 * 1024)
sys_ram_after_inf_mb = psutil.virtual_memory().used / (1024 * 1024)

# 5. Inspect outputs and compare against official reference ground truth
LULC_CLASSES = {
    0: "No data",
    1: "Water",
    2: "Trees",
    3: "Flooded vegetation",
    4: "Crops",
    5: "Built area",
    6: "Bare ground",
    7: "Snow/ice",
    8: "Clouds",
    9: "Rangeland",
}

output_summary = {}
gt_tensors = {}
for mod in ["LULC", "DEM", "NDVI"]:
    gt_np = rxr.open_rasterio(sample_paths[mod]).values
    gt_tensors[mod] = torch.tensor(gt_np, dtype=torch.float32).unsqueeze(0)

    gen_t = generated[mod].detach().cpu()
    gen_np = gen_t.numpy()

    info = {
        "shape": list(gen_t.shape),
        "dtype": str(gen_t.dtype),
        "min": round(float(gen_np.min()), 4),
        "max": round(float(gen_np.max()), 4),
        "mean": round(float(gen_np.mean()), 4),
        "std": round(float(gen_np.std()), 4),
    }

    if mod == "LULC":
        if gen_t.ndim == 4 and gen_t.shape[1] > 1:
            pred_cls = gen_t.argmax(dim=1).squeeze(0).numpy()
        else:
            pred_cls = gen_t.squeeze().numpy().astype(int)
        gt_cls = gt_np.squeeze().astype(int)
        vals, counts = np.unique(pred_cls, return_counts=True)
        gt_vals, gt_counts = np.unique(gt_cls, return_counts=True)
        total_px = pred_cls.size
        info["predicted_class_distribution_pct"] = {
            LULC_CLASSES.get(int(v), f"class_{int(v)}"): round(100.0 * int(c) / total_px, 2)
            for v, c in zip(vals, counts)
        }
        info["ground_truth_class_distribution_pct"] = {
            LULC_CLASSES.get(int(v), f"class_{int(v)}"): round(100.0 * int(c) / total_px, 2)
            for v, c in zip(gt_vals, gt_counts)
        }
        info["pixel_agreement_with_gt_pct"] = round(100.0 * float((pred_cls == gt_cls).mean()), 2)
    else:
        pred_2d = gen_np.squeeze().astype(np.float64)
        gt_2d = gt_np.squeeze().astype(np.float64)
        mae = float(np.mean(np.abs(pred_2d - gt_2d)))
        rmse = float(np.sqrt(np.mean((pred_2d - gt_2d) ** 2)))
        corr = float(np.corrcoef(pred_2d.ravel(), gt_2d.ravel())[0, 1]) if pred_2d.std() > 0 and gt_2d.std() > 0 else None
        info["gt_min"] = round(float(gt_2d.min()), 4)
        info["gt_max"] = round(float(gt_2d.max()), 4)
        info["gt_mean"] = round(float(gt_2d.mean()), 4)
        info["mae_vs_gt"] = round(mae, 4)
        info["rmse_vs_gt"] = round(rmse, 4)
        info["pearson_corr_vs_gt"] = round(corr, 4) if corr is not None else None

    output_summary[mod] = info

# 6. Generate side-by-side comparison visualization
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
plot_s2(s2_tensor.cpu(), ax=axes[0, 0])
axes[0, 0].set_title(f"Input S2L2A RGB\n({TILE})")
plot_s2(s2_tensor.cpu(), ax=axes[1, 0])
axes[1, 0].set_title("Input S2L2A RGB\n(Reference Row)")

for idx, mod in enumerate(["LULC", "DEM", "NDVI"], start=1):
    plot_modality(mod, generated[mod].detach().cpu(), ax=axes[0, idx])
    axes[0, idx].set_title(f"Generated {mod}\n(TerraMind-1.0-tiny, 10 steps)")

    if mod == "LULC":
        gt_lulc = gt_tensors["LULC"].long()
        if gt_lulc.ndim == 4 and gt_lulc.shape[1] == 1:
            gt_lulc_oh = torch.nn.functional.one_hot(gt_lulc.squeeze(1).clamp(0, 9), num_classes=10).permute(0, 3, 1, 2).float()
        else:
            gt_lulc_oh = gt_tensors["LULC"]
        plot_modality(mod, gt_lulc_oh, ax=axes[1, idx])
    else:
        plot_modality(mod, gt_tensors[mod], ax=axes[1, idx])
    axes[1, idx].set_title(f"Official Ground Truth {mod}\n({TILE})")

fig.suptitle("IBM TerraMind-1.0-tiny Any-to-Any Inference (S2L2A -> LULC, DEM, NDVI) on Colab T4", fontsize=14, y=0.98)
plt.tight_layout()
viz_path = WORK / "terramind_tiny_inference.png"
plt.savefig(viz_path, dpi=150, bbox_inches="tight")
plt.close(fig)

results = {
    "environment": {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi": nvidia_smi_mem_mib(),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    },
    "model": {
        "registry_name": "terramind_v1_tiny_generate",
        "input_modalities": ["S2L2A"],
        "output_modalities": ["LULC", "DEM", "NDVI"],
        "sample_tile": TILE,
        "input_shape": list(s2_tensor.shape),
        "diffusion_timesteps": 10,
        "total_parameters": total_params,
        "core_terramind_parameters": core_params,
        "tokenizer_parameters": tokenizer_params,
        "model_fp32_size_mb_approx": round(total_params * 4 / (1024 * 1024), 2),
        "hf_download_size_mb": round(download_size_mb, 2),
        "hf_cache_total_mb": round(hf_size_after / (1024 * 1024), 2),
        "largest_cached_files": list_hf_files(hf_cache)[:10],
    },
    "performance_and_memory": {
        "model_load_and_download_sec": round(load_time_sec, 2),
        "inference_time_sec": round(inference_time_sec, 3),
        "gpu_allocated_after_load_mb": round(gpu_alloc_after_load_mb, 2),
        "gpu_reserved_after_load_mb": round(gpu_reserved_after_load_mb, 2),
        "gpu_peak_allocated_inference_mb": round(gpu_peak_alloc_mb, 2),
        "gpu_peak_reserved_inference_mb": round(gpu_peak_reserved_mb, 2),
        "process_ram_rss_before_mb": round(ram_rss_before_mb, 2),
        "process_ram_rss_after_load_mb": round(ram_rss_after_load_mb, 2),
        "process_ram_rss_after_inference_mb": round(ram_rss_after_inf_mb, 2),
        "system_ram_used_after_inference_mb": round(sys_ram_after_inf_mb, 2),
        "system_ram_total_mb": round(sys_ram_total_mb, 2),
    },
    "outputs": output_summary,
}

res_path = WORK / "terramind_tiny_results.json"
with open(res_path, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))

```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/pandas/core/arrays/masked.py:63: UserWarning: Pandas requires version '1.5.0' or newer of 'bottleneck' (version '1.4.2' currently installed).
  from pandas.core import (
```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
  warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")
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
{
  "environment": {
    "hostname": "2c0eff70e6d1",
    "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
    "cpu_count": 2,
    "nvidia_smi": "Tesla T4, 3513 MiB, 15360 MiB, 580.82.07",
    "cuda_version": "13.0",
    "torch_version": "2.14.1+cu130"
  },
  "model": {
    "registry_name": "terramind_v1_tiny_generate",
    "input_modalities": [
      "S2L2A"
    ],
    "output_modalities": [
      "LULC",
      "DEM",
      "NDVI"
    ],
    "sample_tile": "282D_485L_3_3.tif",
    "input_shape": [
      1,
      12,
      224,
      224
    ],
    "diffusion_timesteps": 10,
    "total_parameters": 775389359,
    "core_terramind_parameters": null,
    "tokenizer_parameters": null,
    "model_fp32_size_mb_approx": 2957.88,
    "hf_download_size_mb": 3088.71,
    "hf_cache_total_mb": 3088.71,
    "largest_cached_files": [
      {
        "name": "hub/blobs/b9/b96d09aa45571ca8b78802fe8ede6b21933002584dccfd6294ea44abbacdaafc",
        "size_mb": 1092.45
      },
      {
        "name": "hub/blobs/58/58f24ca65d86702a64cd9cf9ef6282d3e6b2931ea2bffa4e8dcc87e8d487d728",
        "size_mb": 1092.44
      },
      {
        "name": "hub/blobs/0e/0e9f229316fecf3fa1df02ae773336977fe786d9752bf5653b97227e82689f48",
        "size_mb": 701.61
      },
      {
        "name": "hub/blobs/65/658c090502e5f7aadc91e76443be816e4e9a1927afe84f85084a5f63ee8b5ee1",
        "size_mb": 202.06
      }
    ]
  },
  "performance_and_memory": {
    "model_load_and_download_sec": 61.12,
    "inference_time_sec": 3.106,
    "gpu_allocated_after_load_mb": 2964.08,
    "gpu_reserved_after_load_mb": 3080.0,
    "gpu_peak_allocated_inference_mb": 3155.86,
    "gpu_peak_reserved_inference_mb": 3378.0,
    "process_ram_rss_before_mb": 1264.94,
    "process_ram_rss_after_load_mb": 5320.8,
    "process_ram_rss_after_inference_mb": 5624.85,
    "system_ram_used_after_inference_mb": 5814.68,
    "system_ram_total_mb": 12975.52
  },
  "outputs": {
    "LULC": {
      "shape": [
        1,
        10,
        224,
        224
      ],
      "dtype": "torch.float32",
      "min": -16.9766,
      "max": 25.1101,
      "mean": -0.8267,
      "std": 6.2809,
      "predicted_class_distribution_pct": {
        "Water": 49.54,
        "Trees": 35.45,
        "Bare ground": 9.18,
        "Rangeland": 5.83
      },
      "ground_truth_class_distribution_pct": {
        "Water": 51.8,
        "Trees": 37.25,
        "Bare ground": 6.61,
        "Rangeland": 4.34
      },
      "pixel_agreement_with_gt_pct": 88.95
    },
    "DEM": {
      "shape": [
        1,
        1,
        224,
        224
      ],
      "dtype": "torch.float32",
      "min": 0.0321,
      "max": 25.8862,
      "mean": 5.8022,
      "std": 6.0386,
      "gt_min": 0.0,
      "gt_max": 16.0,
      "gt_mean": 2.5961,
      "mae_vs_gt": 3.2433,
      "rmse_vs_gt": 4.2498,
      "pearson_corr_vs_gt": 0.9205
    },
    "NDVI": {
      "shape": [
        1,
        1,
        224,
        224
      ],
      "dtype": "torch.float32",
      "min": 0.0166,
      "max": 0.6341,
      "mean": 0.3663,
      "std": 0.1778,
      "gt_min": -0.9771,
      "gt_max": 0.9341,
      "gt_mean": 0.2059,
      "mae_vs_gt": 0.3627,
      "rmse_vs_gt": 0.4441,
      "pearson_corr_vs_gt": 0.9275
    }
  }
}
```

### Execution (2026-12-13 05:00:04)
```python
core_p = sum(p.numel() for p in model.sampler.model.parameters())
print(f"Core TerraMind-1.0-tiny params: {core_p:,} ({core_p*4/1024**2:.2f} MiB FP32)")
for k, tok in model.tokenizer.items():
    tp = sum(p.numel() for p in tok.parameters())
    print(f"Tokenizer[{k}] params: {tp:,} ({tp*4/1024**2:.2f} MiB FP32)")

```

**Output**:
```
Core TerraMind-1.0-tiny params: 18,861,696 (71.95 MiB FP32)
Tokenizer[tok_lulc@224] params: 183,894,021 (701.50 MiB FP32)
Tokenizer[tok_dem@224] params: 286,316,821 (1092.21 MiB FP32)
Tokenizer[tok_ndvi@224] params: 286,316,821 (1092.21 MiB FP32)
```

*File Operation*: `download` on `/content/terramind_exp/terramind_tiny_results.json`

*File Operation*: `download` on `/content/terramind_exp/terramind_tiny_inference.png`

