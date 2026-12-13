"""Reproducible Bronze-Silver-Gold geospatial data pipeline for PASTIS (Europe / France).

Designed to run on a remote compute backend (e.g., Google Colab CPU or Kaggle)
while keeping raw archives and large rasters outside Git.
"""

from __future__ import annotations

import ast
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import psutil
import pystac
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from remotezip import RemoteZip
from rio_cogeo.cogeo import cog_translate, cog_validate
from rio_cogeo.profiles import cog_profiles
from shapely.geometry import mapping
from shapely.strtree import STRtree

# Ensure local package src/ is importable when run directly on Colab/Kaggle
REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if REPO_SRC.is_dir() and str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from agri_terramind.data.pastis import (  # noqa: E402
    PASTIS_ARCHIVE_MD5,
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    PASTIS_DOI,
    PASTIS_LICENSE,
    PASTIS_NATIVE_CRS,
    PASTIS_TILE_UTM_CRS,
    PASTIS_ZENODO_URL,
    assign_official_split,
    compute_sha256,
    select_phenological_timesteps,
    select_stratified_subset,
)
from agri_terramind.eval.leakage import ProjectedBBox, audit_split_leakage  # noqa: E402


def parse_dates_field(raw_val: Any) -> dict[str, int]:
    """Parse PASTIS dates-S2 column whether deserialized as dict or string."""
    if isinstance(raw_val, dict):
        return {str(k): int(v) for k, v in raw_val.items()}
    if isinstance(raw_val, str):
        parsed = ast.literal_eval(raw_val)
        return {str(k): int(v) for k, v in parsed.items()}
    raise TypeError(f"Unsupported dates-S2 type: {type(raw_val)}")


def write_cog(
    array: np.ndarray,
    bounds: tuple[float, float, float, float],
    crs: str,
    out_path: Path,
    band_descriptions: tuple[str, ...] | None = None,
    nodata: int | float | None = None,
) -> bool:
    """Write a 3D (C, H, W) array as a validated Cloud Optimized GeoTIFF (COG)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tif")
    count, height, width = array.shape
    transform = from_bounds(*bounds, width=width, height=height)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(array.dtype),
        "crs": crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata

    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(array)
        if band_descriptions:
            for idx, desc in enumerate(band_descriptions, start=1):
                dst.set_band_description(idx, desc)

    cog_profile = cog_profiles.get("deflate")
    cog_translate(
        str(tmp_path),
        str(out_path),
        cog_profile,
        in_memory=True,
        quiet=True,
        overview_level=2,
    )
    tmp_path.unlink(missing_ok=True)
    is_valid, _errors, _warnings = cog_validate(str(out_path), quiet=True)
    return bool(is_valid)


def run_pipeline(
    lake_root: Path,
    per_fold_tile: int = 1,
    n_timesteps: int = 3,
) -> dict[str, Any]:
    """Execute the full Bronze -> Silver -> Gold PASTIS pipeline idempotently."""
    t_total0 = time.perf_counter()
    proc = psutil.Process(os.getpid())

    bronze_dir = lake_root / "bronze"
    silver_dir = lake_root / "silver"
    gold_dir = lake_root / "gold"
    for d in (bronze_dir, silver_dir, gold_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. BRONZE LAYER — HTTP Range extraction with provenance & SHA-256
    # ------------------------------------------------------------------
    t_b0 = time.perf_counter()
    meta_path = bronze_dir / "metadata.geojson"
    downloaded_now = 0
    reused_cached = 0

    def _needed_bronze_pairs(ids: list[int]) -> list[tuple[str, Path]]:
        pairs: list[tuple[str, Path]] = []
        for pid in ids:
            pairs.append((f"PASTIS/DATA_S2/S2_{pid}.npy", bronze_dir / "DATA_S2" / f"S2_{pid}.npy"))
            pairs.append(
                (
                    f"PASTIS/ANNOTATIONS/TARGET_{pid}.npy",
                    bronze_dir / "ANNOTATIONS" / f"TARGET_{pid}.npy",
                )
            )
        return pairs

    # Offline-first idempotency: only open RemoteZip if metadata or any subset file is missing
    if meta_path.exists():
        reused_cached += 1
        gdf_raw = gpd.read_file(meta_path)
    else:
        with RemoteZip(PASTIS_ZENODO_URL) as rz:
            meta_path.write_bytes(rz.read("PASTIS/metadata.geojson"))
            downloaded_now += 1
        gdf_raw = gpd.read_file(meta_path)

    records = [
        {
            "Fold": int(row["Fold"]),
            "TILE": str(row["TILE"]),
            "ID_PATCH": int(row["ID_PATCH"]),
            "Parcel_Cover": float(row["Parcel_Cover"]),
        }
        for _, row in gdf_raw.iterrows()
    ]
    selected_ids = select_stratified_subset(records, per_fold_tile=per_fold_tile)
    bronze_pairs = _needed_bronze_pairs(selected_ids)
    missing_pairs = [(z, p) for z, p in bronze_pairs if not p.exists()]

    if missing_pairs:
        with RemoteZip(PASTIS_ZENODO_URL) as rz:
            for sub_zip, local_sub in missing_pairs:
                local_sub.parent.mkdir(parents=True, exist_ok=True)
                local_sub.write_bytes(rz.read(sub_zip))
                downloaded_now += 1
    reused_cached += len(bronze_pairs) - len(missing_pairs)

    bronze_files: list[dict[str, Any]] = [
        {
            "logical_name": "metadata.geojson",
            "relative_path": "bronze/metadata.geojson",
            "size_bytes": meta_path.stat().st_size,
            "sha256": compute_sha256(meta_path),
        }
    ]
    for sub_zip, local_sub in bronze_pairs:
        bronze_files.append(
            {
                "logical_name": sub_zip,
                "relative_path": str(local_sub.relative_to(lake_root)),
                "size_bytes": local_sub.stat().st_size,
                "sha256": compute_sha256(local_sub),
            }
        )

    bronze_sec = round(time.perf_counter() - t_b0, 2)
    bronze_bytes = sum(f["size_bytes"] for f in bronze_files)
    bronze_manifest = {
        "layer": "bronze",
        "dataset": "PASTIS",
        "doi": PASTIS_DOI,
        "license": PASTIS_LICENSE,
        "source_url": PASTIS_ZENODO_URL,
        "source_archive_md5": PASTIS_ARCHIVE_MD5,
        "ingested_utc": datetime.now(timezone.utc).isoformat(),
        "selected_patch_ids": selected_ids,
        "files_downloaded": downloaded_now,
        "files_reused_idempotent": reused_cached,
        "total_bronze_mb": round(bronze_bytes / (1024 * 1024), 2),
        "elapsed_sec": bronze_sec,
        "files": bronze_files,
    }
    (bronze_dir / "manifest.json").write_text(json.dumps(bronze_manifest, indent=2))

    # ------------------------------------------------------------------
    # 2. SILVER LAYER — CRS, geometry, temporal validation & leakage audit
    # ------------------------------------------------------------------
    t_s0 = time.perf_counter()
    gdf = gdf_raw.copy()
    assert str(gdf.crs) == PASTIS_NATIVE_CRS, f"Unexpected CRS: {gdf.crs}"

    invalid_geoms = int((~gdf.geometry.is_valid).sum())
    gdf["ID_PATCH"] = gdf["ID_PATCH"].astype(int)
    gdf["Fold"] = gdf["Fold"].astype(int)
    gdf["split"] = gdf["Fold"].map(assign_official_split)
    gdf["in_subset"] = gdf["ID_PATCH"].isin(set(selected_ids))
    gdf["utm_crs"] = gdf["TILE"].map(PASTIS_TILE_UTM_CRS)

    n_dates_list: list[int] = []
    date_min_list: list[str] = []
    date_max_list: list[str] = []
    dates_parsed_map: dict[int, dict[str, int]] = {}

    for _, row in gdf.iterrows():
        pid = int(row["ID_PATCH"])
        dmap = parse_dates_field(row["dates-S2"])
        dates_parsed_map[pid] = dmap
        vals = sorted(dmap.values())
        n_dates_list.append(len(vals))
        s0, s1 = f"{vals[0]:08d}", f"{vals[-1]:08d}"
        date_min_list.append(f"{s0[:4]}-{s0[4:6]}-{s0[6:8]}")
        date_max_list.append(f"{s1[:4]}-{s1[4:6]}-{s1[6:8]}")

    gdf["n_dates_s2"] = n_dates_list
    gdf["date_min"] = date_min_list
    gdf["date_max"] = date_max_list

    # Native-CRS (EPSG:2154) bounding-box AND exact Shapely polygon overlap audit across ALL 2,433 patches
    split_boxes: dict[str, list[ProjectedBBox]] = {"train": [], "val": [], "test": []}
    split_geoms: dict[str, list[Any]] = {"train": [], "val": [], "test": []}
    for _, row in gdf.iterrows():
        sp = str(row["split"])
        b = row.geometry.bounds
        split_boxes[sp].append(
            ProjectedBBox(str(row["ID_PATCH"]), PASTIS_NATIVE_CRS, b[0], b[1], b[2], b[3])
        )
        split_geoms[sp].append(row.geometry)

    def exact_polygon_overlaps(geoms_a: list[Any], geoms_b: list[Any]) -> tuple[int, int]:
        tree = STRtree(geoms_b)
        strict_area = 0
        touching_or_area = 0
        for ga in geoms_a:
            for idx in tree.query(ga, predicate="intersects"):
                gb = geoms_b[int(idx)]
                touching_or_area += 1
                if ga.intersection(gb).area > 1e-3:
                    strict_area += 1
        return strict_area, touching_or_area

    leakage_pairs: dict[str, dict[str, Any]] = {}
    for pair_name, (sa, sb) in (
        ("train_vs_val", ("train", "val")),
        ("train_vs_test", ("train", "test")),
        ("val_vs_test", ("val", "test")),
    ):
        bbox_rep = audit_split_leakage(split_boxes[sa], split_boxes[sb])
        poly_strict, poly_touch = exact_polygon_overlaps(split_geoms[sa], split_geoms[sb])
        leakage_pairs[pair_name] = {
            "duplicate_patch_ids": bbox_rep.duplicate_chip_ids,
            "native_crs_bbox_strict_overlaps": bbox_rep.strict_bbox_overlaps,
            "native_crs_polygon_strict_overlaps": poly_strict,
            "native_crs_polygon_touching_or_overlapping": poly_touch,
            "min_centroid_distance_m": bbox_rep.min_centroid_distance_m,
        }

    # Validate downloaded subset arrays in Silver
    array_checks: list[dict[str, Any]] = []
    class_pixel_counts = np.zeros(len(PASTIS_CLASS_NAMES), dtype=np.int64)
    for pid in selected_ids:
        s2_arr = np.load(bronze_dir / "DATA_S2" / f"S2_{pid}.npy")
        tgt_arr = np.load(bronze_dir / "ANNOTATIONS" / f"TARGET_{pid}.npy")
        sem_mask = tgt_arr[0] if tgt_arr.ndim == 3 else tgt_arr
        expected_t = len(dates_parsed_map[pid])
        assert s2_arr.ndim == 4 and s2_arr.shape[1:] == (10, 128, 128), f"Bad S2 shape: {s2_arr.shape}"
        assert s2_arr.shape[0] == expected_t, f"Date count mismatch for {pid}: {s2_arr.shape[0]} vs {expected_t}"
        assert sem_mask.shape == (128, 128), f"Bad mask shape: {sem_mask.shape}"
        assert np.isfinite(s2_arr).all(), f"Non-finite S2 values in patch {pid}"

        vals, cnts = np.unique(sem_mask, return_counts=True)
        for v, c in zip(vals, cnts):
            if 0 <= int(v) < len(PASTIS_CLASS_NAMES):
                class_pixel_counts[int(v)] += int(c)

        array_checks.append(
            {
                "patch_id": pid,
                "s2_shape": list(s2_arr.shape),
                "s2_dtype": str(s2_arr.dtype),
                "target_shape": list(tgt_arr.shape),
                "target_dtype": str(tgt_arr.dtype),
                "s2_min": int(s2_arr.min()),
                "s2_max": int(s2_arr.max()),
                "unique_classes": [int(v) for v in vals],
            }
        )

    # Write Silver GeoParquet (drop raw dict column dates-S2 -> keep JSON string for Parquet compatibility)
    gdf_silver = gdf.copy()
    gdf_silver["dates_s2_json"] = [json.dumps(dates_parsed_map[int(p)]) for p in gdf_silver["ID_PATCH"]]
    gdf_silver = gdf_silver.drop(columns=["dates-S2"])
    silver_parquet = silver_dir / "pastis_metadata.parquet"
    gdf_silver.to_parquet(silver_parquet, index=False)
    silver_sec = round(time.perf_counter() - t_s0, 2)

    # ------------------------------------------------------------------
    # 3. GOLD LAYER — Validated COGs, OGC STAC Catalog, TerraMind index
    # ------------------------------------------------------------------
    t_g0 = time.perf_counter()
    cogs_dir = gold_dir / "cogs"
    stac_dir = gold_dir / "stac"
    stac_dir.mkdir(parents=True, exist_ok=True)

    transformer_wgs84 = Transformer.from_crs(PASTIS_NATIVE_CRS, "EPSG:4326", always_xy=True)
    subset_gdf = gdf_silver[gdf_silver["in_subset"]].copy().sort_values(["Fold", "TILE", "ID_PATCH"])

    catalog = pystac.Catalog(
        id="agri-terramind-pastis-m1",
        description="Bounded stratified PASTIS European agricultural STAC catalog (Gold layer, M1).",
    )
    all_wgs84_bounds = []
    for geom in subset_gdf.geometry:
        x0, y0, x1, y1 = geom.bounds
        lo_x, lo_y = transformer_wgs84.transform(x0, y0)
        hi_x, hi_y = transformer_wgs84.transform(x1, y1)
        all_wgs84_bounds.append((min(lo_x, hi_x), min(lo_y, hi_y), max(lo_x, hi_x), max(lo_y, hi_y)))

    spatial_extent = pystac.SpatialExtent(
        bboxes=[
            [
                min(b[0] for b in all_wgs84_bounds),
                min(b[1] for b in all_wgs84_bounds),
                max(b[2] for b in all_wgs84_bounds),
                max(b[3] for b in all_wgs84_bounds),
            ]
        ]
    )
    temporal_extent = pystac.TemporalExtent(
        intervals=[
            [
                datetime.fromisoformat(f"{subset_gdf['date_min'].min()}T00:00:00+00:00"),
                datetime.fromisoformat(f"{subset_gdf['date_max'].max()}T23:59:59+00:00"),
            ]
        ]
    )
    collection = pystac.Collection(
        id="pastis-france-s2l2a-subset",
        description="PASTIS Sentinel-2 L2A 3-timestep phenological COGs and 19-class crop masks across 4 French regions.",
        extent=pystac.Extent(spatial=spatial_extent, temporal=temporal_extent),
        license=PASTIS_LICENSE,
    )
    catalog.add_child(collection)

    cog_valid_count = 0
    cog_total_count = 0
    cog_resolutions_m: list[tuple[float, float]] = []
    gold_index_rows: list[dict[str, Any]] = []
    viz_examples: dict[str, dict[str, Any]] = {}

    for _, row in subset_gdf.iterrows():
        pid = int(row["ID_PATCH"])
        split = str(row["split"])
        tile = str(row["TILE"])
        fold = int(row["Fold"])
        utm_crs = PASTIS_TILE_UTM_CRS[tile]
        geom_utm = gpd.GeoSeries([row.geometry], crs=PASTIS_NATIVE_CRS).to_crs(utm_crs).iloc[0]
        bounds_utm = tuple(float(v) for v in geom_utm.bounds)
        dmap = dates_parsed_map[pid]
        t_idxs, t_isos = select_phenological_timesteps(dmap, n_timesteps=n_timesteps)

        s2_arr = np.load(bronze_dir / "DATA_S2" / f"S2_{pid}.npy")
        tgt_arr = np.load(bronze_dir / "ANNOTATIONS" / f"TARGET_{pid}.npy")
        sem_mask = (tgt_arr[0] if tgt_arr.ndim == 3 else tgt_arr).astype(np.uint8)

        # Build WGS84 footprint for STAC
        geom_wgs84 = gpd.GeoSeries([row.geometry], crs=PASTIS_NATIVE_CRS).to_crs("EPSG:4326").iloc[0]
        wgs84_bbox = [float(v) for v in geom_wgs84.bounds]
        wgs84_geom = mapping(geom_wgs84)

        res_x = round((bounds_utm[2] - bounds_utm[0]) / 128.0, 4)
        res_y = round((bounds_utm[3] - bounds_utm[1]) / 128.0, 4)
        cog_resolutions_m.append((res_x, res_y))

        item = pystac.Item(
            id=f"pastis_{pid}",
            geometry=wgs84_geom,
            bbox=wgs84_bbox,
            datetime=datetime.fromisoformat(f"{t_isos[len(t_isos)//2]}T00:00:00+00:00"),
            properties={
                "pastis:patch_id": pid,
                "pastis:fold": fold,
                "pastis:split": split,
                "pastis:tile": tile,
                "pastis:metadata_crs": PASTIS_NATIVE_CRS,
                "pastis:cog_crs": utm_crs,
                "pastis:pixel_resolution_m": [res_x, res_y],
                "pastis:selected_dates": t_isos,
                "pastis:n_parcel": int(row["N_Parcel"]),
                "pastis:parcel_cover": round(float(row["Parcel_Cover"]), 4),
            },
        )

        s2_cog_rel_paths: list[str] = []
        s2_selected_arrays: list[np.ndarray] = []
        for t_order, (t_idx, t_iso) in enumerate(zip(t_idxs, t_isos)):
            s2_frame = s2_arr[t_idx].astype(np.int16)
            s2_selected_arrays.append(s2_frame)
            out_cog = cogs_dir / split / f"pastis_{pid}_t{t_order}_{t_iso}_s2l2a.tif"
            ok = write_cog(
                s2_frame,
                bounds_utm,
                utm_crs,
                out_cog,
                band_descriptions=PASTIS_BAND_NAMES_TERRAMIND,
            )
            cog_total_count += 1
            cog_valid_count += int(ok)
            rel_href = os.path.relpath(out_cog, stac_dir / "pastis-france-s2l2a-subset" / f"pastis_{pid}")
            s2_cog_rel_paths.append(str(out_cog.relative_to(lake_root)))
            item.add_asset(
                f"s2l2a_t{t_order}",
                pystac.Asset(
                    href=rel_href,
                    media_type=pystac.MediaType.COG,
                    roles=["data"],
                    title=f"Sentinel-2 L2A ({t_iso})",
                ),
            )

        out_mask = cogs_dir / split / f"pastis_{pid}_target.tif"
        ok_m = write_cog(
            sem_mask[np.newaxis, :, :],
            bounds_utm,
            utm_crs,
            out_mask,
            band_descriptions=("semantic_crop_label",),
            nodata=19,
        )
        cog_total_count += 1
        cog_valid_count += int(ok_m)
        item.add_asset(
            "crop_mask",
            pystac.Asset(
                href=os.path.relpath(out_mask, stac_dir / "pastis-france-s2l2a-subset" / f"pastis_{pid}"),
                media_type=pystac.MediaType.COG,
                roles=["labels"],
                title="PASTIS 19-class semantic crop mask",
            ),
        )
        collection.add_item(item)

        gold_index_rows.append(
            {
                "patch_id": pid,
                "fold": fold,
                "split": split,
                "tile": tile,
                "metadata_crs": PASTIS_NATIVE_CRS,
                "cog_crs": utm_crs,
                "pixel_res_x_m": res_x,
                "pixel_res_y_m": res_y,
                "selected_dates": json.dumps(t_isos),
                "s2_cogs": json.dumps(s2_cog_rel_paths),
                "mask_cog": str(out_mask.relative_to(lake_root)),
                "n_parcel": int(row["N_Parcel"]),
                "parcel_cover": round(float(row["Parcel_Cover"]), 4),
            }
        )

        # Keep 1 representative patch per French region for multi-temporal visualization
        if tile not in viz_examples:
            viz_examples[tile] = {
                "patch_id": pid,
                "fold": fold,
                "split": split,
                "tile": tile,
                "dates": t_isos,
                "s2_frames": s2_selected_arrays,
                "mask": sem_mask,
            }

    catalog.normalize_hrefs(str(stac_dir))
    catalog.save(catalog_type=pystac.CatalogType.SELF_CONTAINED)
    stac_validated_items = int(catalog.validate_all())

    # Save Gold TerraMind split index as Parquet
    import pandas as pd

    pd.DataFrame(gold_index_rows).to_parquet(gold_dir / "terramind_splits.parquet", index=False)
    gold_sec = round(time.perf_counter() - t_g0, 2)

    # ------------------------------------------------------------------
    # 4. SCIENTIFIC VISUALIZATIONS (European Spatial Map + 3-Timestep Parcels)
    # ------------------------------------------------------------------
    # Viz 1: Geographic map of all 2,433 PASTIS patches in France + crop distribution
    # Compute centroids in projected EPSG:2154 first, then project centroid points to WGS84
    centroids = gpd.GeoSeries(gdf_silver.geometry.centroid, crs=PASTIS_NATIVE_CRS).to_crs(
        "EPSG:4326"
    )
    gdf_plot = gdf_silver.assign(lon=centroids.x, lat=centroids.y)

    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.2, 1.0]})
    split_colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    for sp, col in split_colors.items():
        sub = gdf_plot["split"] == sp
        ax_map.scatter(
            gdf_plot.loc[sub, "lon"],
            gdf_plot.loc[sub, "lat"],
            s=8,
            alpha=0.55,
            c=col,
            label=f"{sp.upper()} ({int(sub.sum())} patches)",
        )
    sub_sel = gdf_plot["in_subset"]
    ax_map.scatter(
        gdf_plot.loc[sub_sel, "lon"],
        gdf_plot.loc[sub_sel, "lat"],
        s=70,
        facecolors="none",
        edgecolors="black",
        linewidths=1.4,
        label=f"M1 Stratified Subset ({int(sub_sel.sum())} patches)",
    )
    for tile_name, grp in gdf_plot.groupby("TILE"):
        ax_map.annotate(
            f"{tile_name}\n({len(grp)} patches)",
            xy=(float(grp["lon"].mean()), float(grp["lat"].mean())),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "alpha": 0.85},
        )
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°N)")
    ax_map.set_title("PASTIS (France): All 2,433 Patches & Official 5-Fold Spatial Splits\n(EPSG:2154 Native → WGS84 Display)")
    ax_map.grid(True, linestyle="--", alpha=0.35)
    ax_map.legend(loc="lower left", fontsize=8.5)

    # Bar chart of crop class pixel prevalence across the 20-patch subset
    total_px = int(class_pixel_counts.sum())
    pct = 100.0 * class_pixel_counts / max(1, total_px)
    order = np.argsort(pct)[::-1]
    top_idx = [i for i in order if pct[i] > 0.05][:12]
    ax_bar.barh(
        [PASTIS_CLASS_NAMES[i] for i in top_idx][::-1],
        [pct[i] for i in top_idx][::-1],
        color="#2b6cb0",
    )
    ax_bar.set_xlabel("Pixel Share (%) across 20 Stratified Subset Patches")
    ax_bar.set_title("Observed Crop Class Distribution (PASTIS M1 Subset)")
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(gold_dir / "pastis_france_spatial_folds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Viz 2: 3-timestep Sentinel-2 L2A RGB + 19-class crop mask across all 4 French regions
    cmap = plt.get_cmap("tab20", len(PASTIS_CLASS_NAMES))
    colors = [cmap(i) for i in range(len(PASTIS_CLASS_NAMES))]

    def stretch_s2_rgb(s2_chw: np.ndarray) -> np.ndarray:
        # PASTIS bands 0=B02(Blue), 1=B03(Green), 2=B04(Red)
        rgb = np.stack([s2_chw[2], s2_chw[1], s2_chw[0]], axis=-1).astype(np.float32)
        p2, p98 = np.percentile(rgb, (2, 98))
        return np.clip((rgb - p2) / max(1e-6, p98 - p2), 0.0, 1.0)

    def colorize_pastis(mask: np.ndarray) -> np.ndarray:
        out = np.zeros((*mask.shape, 3), dtype=np.float32)
        for c_idx in range(len(PASTIS_CLASS_NAMES)):
            out[mask == c_idx] = colors[c_idx][:3]
        return out

    tiles_sorted = sorted(viz_examples.keys())
    fig, axes = plt.subplots(len(tiles_sorted), 4, figsize=(16, 4 * len(tiles_sorted)))
    present_classes: set[int] = set()
    for r_idx, tile_name in enumerate(tiles_sorted):
        ex = viz_examples[tile_name]
        for t_i in range(3):
            axes[r_idx, t_i].imshow(stretch_s2_rgb(ex["s2_frames"][t_i]))
            axes[r_idx, t_i].set_title(f"{tile_name} #{ex['patch_id']} ({ex['split']})\n{ex['dates'][t_i]}")
            axes[r_idx, t_i].axis("off")
        axes[r_idx, 3].imshow(colorize_pastis(ex["mask"]))
        axes[r_idx, 3].set_title(f"PASTIS Crop Mask\n(Fold {ex['fold']}, 10m)")
        axes[r_idx, 3].axis("off")
        present_classes.update(int(v) for v in np.unique(ex["mask"]))

    legend_handles = [
        mpatches.Patch(color=colors[c][:3], label=f"{c}: {PASTIS_CLASS_NAMES[c]}")
        for c in sorted(present_classes)
        if 0 <= c < len(PASTIS_CLASS_NAMES)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("PASTIS (France): Multi-Temporal Sentinel-2 L2A (10m) & Agricultural Parcel Labels Across 4 Regions", fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    plt.savefig(gold_dir / "pastis_multitemporal_parcels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    total_sec = round(time.perf_counter() - t_total0, 2)
    report = {
        "pipeline": "pastis-bronze-silver-gold-m1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "process_ram_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
            "system_ram_used_mb": round(psutil.virtual_memory().used / (1024 * 1024), 2),
            "system_ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 2),
        },
        "dataset_provenance": {
            "name": "PASTIS",
            "doi": PASTIS_DOI,
            "license": PASTIS_LICENSE,
            "archive_md5": PASTIS_ARCHIVE_MD5,
            "native_crs": PASTIS_NATIVE_CRS,
            "total_patches_in_catalog": len(gdf_silver),
            "subset_patches_ingested": len(selected_ids),
            "temporal_coverage_all_patches": [str(gdf_silver["date_min"].min()), str(gdf_silver["date_max"].max())],
            "temporal_holdout_supported": False,
            "temporal_holdout_reason": "PASTIS covers a single agricultural year (Sept 2018 - Nov 2019); cross-year temporal holdout is not supported.",
        },
        "splits_all_2433_patches": gdf_silver["split"].value_counts().to_dict(),
        "splits_subset": subset_gdf["split"].value_counts().to_dict(),
        "tiles_all_2433_patches": gdf_silver["TILE"].value_counts().to_dict(),
        "data_quality": {
            "invalid_geometries": invalid_geoms,
            "native_crs_verified": PASTIS_NATIVE_CRS,
            "subset_array_checks_passed": len(array_checks),
            "cogs_written": cog_total_count,
            "cogs_validated_ok": cog_valid_count,
            "cog_pixel_resolution_range_m": [
                round(min(r[0] for r in cog_resolutions_m), 4),
                round(max(r[0] for r in cog_resolutions_m), 4),
            ],
            "stac_validated_objects": stac_validated_items,
            "geoparquet_rows": len(gdf_silver),
        },
        "native_crs_spatial_leakage_audit_all_2433": leakage_pairs,
        "subset_class_distribution_pct": {
            PASTIS_CLASS_NAMES[i]: round(100.0 * int(class_pixel_counts[i]) / max(1, total_px), 2)
            for i in range(len(PASTIS_CLASS_NAMES))
            if class_pixel_counts[i] > 0
        },
        "timings_and_storage": {
            "bronze_sec": bronze_sec,
            "silver_sec": silver_sec,
            "gold_sec": gold_sec,
            "total_sec": total_sec,
            "bronze_total_mb": bronze_manifest["total_bronze_mb"],
            "files_downloaded": downloaded_now,
            "files_reused_idempotent": reused_cached,
        },
    }
    (gold_dir / "dataset_quality_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    lake = Path(os.environ.get("PASTIS_LAKE_ROOT", "/content/pastis_lake"))
    res = run_pipeline(lake, per_fold_tile=1, n_timesteps=3)
    print(json.dumps(res, indent=2))
