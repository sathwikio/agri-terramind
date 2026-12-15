"""GeoParquet export (with CRS & provenance metadata) and checksummed DuckDB snapshots."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from terradune.data.pastis import compute_sha256
from terradune.memory.contracts import MemoryProvenanceLayer
from terradune.memory.store import SpatiotemporalMemoryStore
from terradune.perception.router import ABSTAINED_CLASS_ID

LAYER_TO_TABLE: dict[MemoryProvenanceLayer, str] = {
    "observed": "observed_measurements",
    "observed_derived": "derived_spectral_features",
    "ai_estimated": "ai_estimated_predictions",
    "simulated": "simulated_outputs",
}


def export_layer_geoparquet(
    store: SpatiotemporalMemoryStore,
    layer: MemoryProvenanceLayer,
    output_path: Path,
    *,
    as_of_date: str | None = None,
    include_synthetic_geometry: bool = False,
) -> dict[str, Any]:
    """Export a single provenance layer joined with spatial_units to GeoParquet 1.1.0."""
    if layer not in LAYER_TO_TABLE:
        raise ValueError(f"Unsupported provenance layer for export: {layer}")
    table_name = LAYER_TO_TABLE[layer]

    clauses = ["1=1"]
    params: list[Any] = []
    if not include_synthetic_geometry:
        clauses.append("s.boundary_source != 'synthetic_test_geometry'")
    if as_of_date is not None:
        if layer in ("observed", "observed_derived"):
            clauses.append(
                "t.acquisition_date <= ? AND t.observation_cutoff_date <= ? "
                "AND substr(t.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date, as_of_date])
        elif layer == "ai_estimated":
            clauses.append(
                "t.observation_cutoff_date <= ? AND substr(t.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date])
        else:
            clauses.append(
                "t.forcing_observation_cutoff_date <= ? AND substr(t.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date])

    order_col = {
        "observed": "t.observation_id",
        "observed_derived": "t.derived_id",
        "ai_estimated": "t.prediction_id",
        "simulated": "t.simulation_id",
    }[layer]

    sql = (
        f"SELECT t.*, s.unit_type, s.patch_id, s.parcel_id, s.tile, s.fold, "
        f"s.native_crs, s.utm_epsg, s.resolution_m, s.minx, s.miny, s.maxx, s.maxy, "
        f"s.geometry_wkt, s.boundary_source "
        f"FROM {table_name} t "
        f"JOIN spatial_units s ON t.unit_id = s.unit_id "
        f"WHERE {' AND '.join(clauses)} "
        f"ORDER BY {order_col} ASC"
    )
    cur = store.conn.cursor()
    try:
        arrow_tbl = cur.sql(sql, params=params).to_arrow_table()
    finally:
        cur.close()

    # Compute CRS and bbox summary for GeoParquet 1.1.0 metadata
    native_crs_vals = sorted(set(arrow_tbl["native_crs"].to_pylist())) if arrow_tbl.num_rows else []
    boundary_sources = (
        sorted(set(arrow_tbl["boundary_source"].to_pylist())) if arrow_tbl.num_rows else []
    )
    if len(native_crs_vals) > 1:
        raise ValueError(
            f"Cannot export multi-CRS GeoParquet without filtering to a single CRS; "
            f"found {native_crs_vals}"
        )
    primary_crs: str | None = native_crs_vals[0] if len(native_crs_vals) == 1 else None

    bbox: list[float] | None = None
    if arrow_tbl.num_rows > 0:
        minx_vals = [v for v in arrow_tbl["minx"].to_pylist() if v is not None]
        miny_vals = [v for v in arrow_tbl["miny"].to_pylist() if v is not None]
        maxx_vals = [v for v in arrow_tbl["maxx"].to_pylist() if v is not None]
        maxy_vals = [v for v in arrow_tbl["maxy"].to_pylist() if v is not None]
        if minx_vals and miny_vals and maxx_vals and maxy_vals:
            bbox = [min(minx_vals), min(miny_vals), max(maxx_vals), max(maxy_vals)]

    col_meta: dict[str, Any] = {
        "encoding": "WKT",
        "geometry_types": ["Polygon"],
    }
    if primary_crs is not None:
        col_meta["crs"] = primary_crs
    if bbox is not None:
        col_meta["bbox"] = bbox

    geo_meta: dict[str, Any] = {
        "version": "1.1.0",
        "primary_column": "geometry_wkt",
        "columns": {"geometry_wkt": col_meta},
    }
    prov_meta: dict[str, Any] = {
        "provenance_layer": layer,
        "source_table": table_name,
        "schema_version": store.schema_version,
        "as_of_date": as_of_date,
        "native_crs_values": native_crs_vals,
        "boundary_sources": boundary_sources,
        "abstained_sentinel_id": ABSTAINED_CLASS_ID if layer == "ai_estimated" else None,
        "row_count": int(arrow_tbl.num_rows),
        "exported_utc": datetime.now(UTC).isoformat(),
    }

    existing_meta = dict(arrow_tbl.schema.metadata or {})
    existing_meta[b"geo"] = json.dumps(geo_meta, sort_keys=True).encode("utf-8")
    existing_meta[b"agri_terramind_provenance"] = json.dumps(
        prov_meta, sort_keys=True
    ).encode("utf-8")
    arrow_tbl = arrow_tbl.replace_schema_metadata(existing_meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    pq.write_table(arrow_tbl, tmp_path, compression="zstd")
    os.replace(tmp_path, output_path)

    return {
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "sha256": compute_sha256(output_path),
        "row_count": int(arrow_tbl.num_rows),
        "geo_metadata": geo_meta,
        "provenance_metadata": prov_meta,
    }


def read_geoparquet_with_metadata(
    parquet_path: Path,
) -> tuple[pa.Table, dict[str, Any], dict[str, Any]]:
    """Read a GeoParquet file and return (Arrow table, geo metadata, provenance metadata)."""
    tbl = pq.read_table(parquet_path)
    raw_meta = tbl.schema.metadata or {}
    if b"geo" not in raw_meta:
        raise ValueError(f"Missing GeoParquet 'geo' metadata in {parquet_path}")
    if b"agri_terramind_provenance" not in raw_meta:
        raise ValueError(f"Missing 'agri_terramind_provenance' metadata in {parquet_path}")
    geo_meta = json.loads(raw_meta[b"geo"].decode("utf-8"))
    prov_meta = json.loads(raw_meta[b"agri_terramind_provenance"].decode("utf-8"))
    return tbl, geo_meta, prov_meta


def create_memory_snapshot(
    store: SpatiotemporalMemoryStore,
    snapshot_dir: Path,
    *,
    snapshot_id: str,
) -> dict[str, Any]:
    """Create a checksummed, atomic DuckDB snapshot with per-table content digests."""
    if str(store.db_path) == ":memory:":
        raise ValueError("Cannot snapshot an in-memory DuckDB database; use a file-backed path.")
    store.conn.execute("CHECKPOINT")

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    db_filename = f"{snapshot_id}.duckdb"
    dst_db = snapshot_dir / db_filename
    tmp_db = snapshot_dir / f"{db_filename}.tmp"
    shutil.copy2(store.db_path, tmp_db)
    os.replace(tmp_db, dst_db)

    ext_rows = store.conn.execute(
        "SELECT artifact_id, provenance_layer, relative_path, sha256, size_bytes "
        "FROM artifact_registry ORDER BY artifact_id ASC"
    ).fetchall()
    external_deps = [
        {
            "artifact_id": str(r[0]),
            "provenance_layer": str(r[1]),
            "relative_path": str(r[2]),
            "sha256": str(r[3]),
            "size_bytes": int(r[4]),
        }
        for r in ext_rows
    ]

    manifest = {
        "schema_version": store.schema_version,
        "snapshot_id": snapshot_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "self_contained": len(external_deps) == 0,
        "recovery_scope_note": (
            "Database-only snapshot; full recovery requires the external SHA-256-indexed "
            "raster/bundle artifacts listed in external_artifact_dependencies."
            if external_deps
            else "No external artifact dependencies registered."
        ),
        "db_file": db_filename,
        "size_bytes": dst_db.stat().st_size,
        "sha256": compute_sha256(dst_db),
        "row_counts": store.layer_row_counts(),
        "table_digests": store.compute_table_digests(),
        "external_artifact_dependencies": external_deps,
    }
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    tmp_manifest = snapshot_dir / "snapshot_manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def verify_and_restore_memory_snapshot(
    snapshot_dir: Path,
    restore_db_path: Path,
    *,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    """Verify snapshot SHA-256, restore atomically, and validate external artifact dependencies."""
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing snapshot_manifest.json in {snapshot_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    src_db = snapshot_dir / str(manifest["db_file"])
    if not src_db.exists():
        raise FileNotFoundError(f"Missing snapshot DB file: {src_db}")
    actual_size = src_db.stat().st_size
    if actual_size != int(manifest["size_bytes"]):
        raise ValueError(
            f"Snapshot size mismatch: expected {manifest['size_bytes']}, got {actual_size}"
        )
    actual_sha = compute_sha256(src_db)
    if actual_sha != str(manifest["sha256"]):
        raise ValueError(
            f"Snapshot SHA-256 mismatch: expected {manifest['sha256']}, got {actual_sha}"
        )

    if artifact_root is not None:
        for dep in manifest.get("external_artifact_dependencies", []):
            dep_path = artifact_root / str(dep["relative_path"])
            if not dep_path.exists():
                raise FileNotFoundError(
                    f"Missing external artifact dependency '{dep['artifact_id']}': {dep_path}"
                )
            dep_sha = compute_sha256(dep_path)
            if dep_sha != str(dep["sha256"]):
                raise ValueError(
                    f"External artifact SHA-256 mismatch for '{dep['artifact_id']}': "
                    f"expected {dep['sha256']}, got {dep_sha}"
                )

    restore_db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_restore = restore_db_path.with_suffix(restore_db_path.suffix + ".tmp")
    shutil.copy2(src_db, tmp_restore)
    os.replace(tmp_restore, restore_db_path)

    with SpatiotemporalMemoryStore(restore_db_path) as restored:
        if restored.schema_version != int(manifest["schema_version"]):
            raise ValueError("Restored schema_version mismatch")
        if restored.layer_row_counts() != manifest["row_counts"]:
            raise ValueError("Restored row_counts mismatch")
        if restored.compute_table_digests() != manifest["table_digests"]:
            raise ValueError("Restored table_digests mismatch")

    return manifest
