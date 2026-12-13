"""Bundle src/agri_terramind + scripts/run_m2_terramind.py into a private Kaggle T4x2 kernel."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "agri_terramind"
RUNNER_PATH = REPO_ROOT / "scripts" / "run_m2_terramind.py"


def encode_bundle() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path in sorted(SRC_DIR.rglob("*.py")):
            arcname = str(path.relative_to(REPO_ROOT / "src"))
            tf.add(path, arcname=arcname)
        tf.add(RUNNER_PATH, arcname="run_m2_terramind.py")
    return base64.b64encode(buf.getvalue()).decode("ascii")


WRAPPER_TEMPLATE = '''"""Private Kaggle T4x2 kernel: M2 Attempt 2 Controlled TerraMind Fine-Tuning & Evaluation."""
from __future__ import annotations

import base64
import io
import subprocess
import sys
import tarfile
from pathlib import Path

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "terratorch>=1.2.5,<2.0", "diffusers>=0.32.0"]
)

BUNDLE_B64 = """__BUNDLE_B64__"""
EXTRACT_DIR = Path("/tmp/agri_terramind_bundle")
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz") as tf:
    tf.extractall(EXTRACT_DIR)
sys.path.insert(0, str(EXTRACT_DIR))

import run_m2_terramind  # noqa: E402

if __name__ == "__main__":
    run_m2_terramind.main()
'''


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Build private Kaggle M2 TerraMind kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/kaggle_terramind_m2"))
    parser.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", "kaggle-user"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    b64 = encode_bundle()
    (out_dir / "kaggle_m2_runner.py").write_text(
        WRAPPER_TEMPLATE.replace("__BUNDLE_B64__", b64), encoding="utf-8"
    )
    meta = {
        "id": f"{args.owner}/agri-terramind-m2-finetune",
        "title": "agri-terramind-m2-finetune",
        "code_file": "kaggle_m2_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"{args.owner}/agri-terramind-pastis-100-cache"],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote private Kaggle M2 TerraMind kernel to {out_dir}")


if __name__ == "__main__":
    main()
