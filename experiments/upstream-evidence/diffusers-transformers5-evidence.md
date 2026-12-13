# Upstream Dependency Issue Evidence: `IBM/terramind` (`diffusers==0.30.0` vs `transformers>=5.x`)

**Observed during:** TerraMind-1.0-tiny inference validation (`~/cloud-compute/terramind-exp1/`, 2026-12-12/13)  
**Upstream Repository:** `https://github.com/IBM/terramind`  
**Affected Documentation / Code:**
- `IBM/terramind/README.md` (`Setup` section):
  ```shell
  pip install diffusers==0.30.0  # required for TerraMind generations
  ```
- `terratorch/models/backbones/terramind/tokenizer/tokenizer_register.py:127`:
  ```python
  "Cannot import VQVAE/DiVAE from terramind. \nMake sure to install `pip install diffusers==0.30.0`."
  ```

## Environment Where Failure Occurred
- **Runtime:** Google Colab free-tier T4 (`Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18`)
- **Installed packages:**
  - `terratorch==1.2.16`
  - `transformers==5.24.1` (preinstalled in Colab)
  - `diffusers==0.30.0` (as instructed by `IBM/terramind` README)

## Reproduction
```python
from terratorch.registry import FULL_MODEL_REGISTRY
model = FULL_MODEL_REGISTRY.build(
    "terramind_v1_tiny_generate",
    modalities=["S2L2A"],
    output_modalities=["LULC", "DEM", "NDVI"],
    pretrained=True,
    standardize=True,
)
```

## Exact Error Traceback (Excerpt)
```text
/usr/local/lib/python3.13/dist-packages/diffusers/pipelines/pipeline_loading_utils.py in <module>
     47     from transformers import PreTrainedModel
---> 48     from transformers.utils import FLAX_WEIGHTS_NAME as TRANSFORMERS_FLAX_WEIGHTS_NAME
     49     from transformers.utils import SAFE_WEIGHTS_NAME as TRANSFORMERS_SAFE_WEIGHTS_NAME
ImportError: cannot import name 'FLAX_WEIGHTS_NAME' from 'transformers.utils'

RuntimeError: Failed to import diffusers.pipelines.pipeline_utils because of the following error:
cannot import name 'FLAX_WEIGHTS_NAME' from 'transformers.utils'
```

## Root Cause
`transformers` v5 removed `FLAX_WEIGHTS_NAME` from `transformers.utils`. The pinned `diffusers==0.30.0` unconditionally imports `FLAX_WEIGHTS_NAME` in `diffusers/pipelines/pipeline_loading_utils.py`, breaking `from diffusers import DiffusionPipeline` inside `terratorch/models/backbones/terramind/tokenizer/scheduling/diffusion_pipeline.py`.

## Verified Workaround (No Upstream Code Changes)
Upgrading `diffusers>=0.32.0` (verified with `diffusers==0.43.0` alongside `transformers==5.24.1` and `terratorch==1.2.16`) resolves the import error cleanly and allows `terramind_v1_tiny_generate` to run end-to-end.

## Reference Artifacts
- Full session log: `<LOCAL_ARCHIVE>/terramind-exp1/session_log.md`
- Verified inference metrics after workaround: `<LOCAL_ARCHIVE>/terramind-exp1/terramind_tiny_results.json`
