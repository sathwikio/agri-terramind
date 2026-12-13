"""CLI wrapper to export the deterministic SHA-256-verified M5 static digital twin bundle."""

from __future__ import annotations

from pathlib import Path

from agri_terramind.twin import export_m5_twin_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = export_m5_twin_bundle(
        db_path=REPO_ROOT
        / "checkpoints"
        / "v0.6.0-m4"
        / "m4.1_wofost_memory"
        / "agri_memory_m4_1.duckdb",
        footprints_path=REPO_ROOT
        / "checkpoints"
        / "v0.5.0-m3"
        / "m3.4_test_fold5_inference"
        / "test_fold5_official_footprints.json",
        dataset_npz_path=REPO_ROOT
        / "checkpoints"
        / "v0.4.0-m2"
        / "dataset"
        / "pastis_100_t6_screened.npz",
        lgbm_probs_path=REPO_ROOT
        / "checkpoints"
        / "v0.5.0-m3"
        / "m3.4_test_fold5_inference"
        / "lgbm_test_fold5_probs.npz",
        tm_probs_path=REPO_ROOT
        / "checkpoints"
        / "v0.5.0-m3"
        / "m3.4_test_fold5_inference"
        / "tm_test_fold5_probs.npz",
        trajectories_dir=REPO_ROOT
        / "checkpoints"
        / "v0.6.0-m4"
        / "m4.1_wofost_memory"
        / "trajectories",
        output_dir=REPO_ROOT / "web" / "public" / "data",
    )
    print(
        f"Exported M5 static twin bundle: {manifest['n_units']} units, "
        f"{manifest['n_files']} files, {manifest['total_bytes'] / (1024 * 1024):.2f} MiB, "
        f"ground_truth_excluded={manifest['ground_truth_excluded']}"
    )


if __name__ == "__main__":
    main()
