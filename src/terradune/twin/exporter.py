"""Deterministic static bundle exporter for the M5 Interactive 3D Digital Twin.

Exposes verified M1-M4 artifacts (EPSG:2154 footprints, quality-screened Sentinel-2 RGB/NDVI,
LightGBM/TerraMind/routed crop maps with ABSTAINED_CLASS_ID=255, uncertainty/JSD rasters,
DuckDB spatiotemporal evidence, 4 daily WOFOST 7.2 trajectories, and System 2 dossiers)
as a SHA-256-verified static bundle with ZERO ground-truth label leakage.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from terradune.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, compute_sha256
from terradune.memory import SpatiotemporalMemoryStore
from terradune.perception import (
    ABSTAINED_CLASS_ID,
    RoutingConfig,
)
from terradune.reasoning import (
    DeterministicAgriculturalReasoner,
    MemoryEvidenceRetriever,
    UncertaintyThresholds,
)
from terradune.reasoning.contracts import UnsupportedDiagnosticDomain
from terradune.simulation.weather import project_to_wgs84

# Distinct cartographic palette for the 19 supervised PASTIS classes (index 0..18)
PASTIS_CLASS_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (216, 220, 224),  # 0: Background
    (168, 213, 130),  # 1: Meadow
    (230, 184, 76),   # 2: Soft winter wheat
    (242, 142, 43),   # 3: Corn
    (217, 155, 67),   # 4: Winter barley
    (245, 222, 66),   # 5: Winter rapeseed
    (199, 178, 112),  # 6: Spring barley
    (255, 204, 0),    # 7: Sunflower
    (138, 63, 152),   # 8: Grapevine
    (184, 115, 51),   # 9: Beet
    (166, 97, 26),    # 10: Winter triticale
    (214, 168, 124),  # 11: Winter durum wheat
    (204, 102, 119),  # 12: Fruits, vegetables, flowers
    (140, 86, 75),    # 13: Potatoes
    (90, 174, 97),    # 14: Leguminous fodder
    (116, 173, 209),  # 15: Soybeans
    (178, 24, 43),    # 16: Orchard
    (153, 153, 153),  # 17: Mixed cereal
    (223, 194, 125),  # 18: Sorghum
)

PASTIS_CLASS_COLORS_HEX: tuple[str, ...] = tuple(
    f"#{r:02x}{g:02x}{b:02x}" for r, g, b in PASTIS_CLASS_COLORS_RGB
)

TILE_REGION_NAMES: dict[str, str] = {
    "t30uxv": "Brittany / Normandy (NW France)",
    "t31tfj": "Provence / Rhone Valley (S France)",
    "t31tfm": "Burgundy / Saone Basin (E-Central France)",
    "t32ulu": "Alsace / Upper Rhine Plain (NE France)",
}

STANDARD_UNSUPPORTED_HYPOTHESES: tuple[tuple[UnsupportedDiagnosticDomain, str], ...] = (
    ("disease", "Claim: Spectral NDVI dip proves crop fungal disease infection."),
    ("nutrient_deficiency", "Claim: Optical bands diagnose acute nitrogen deficiency."),
    ("drought_stress", "Claim: Sentinel-2 NDVI alone diagnoses severe agronomic drought stress."),
    (
        "crop_yield",
        "Claim: Simulated WOFOST TWSO or NDVI certifies measured field harvest yield.",
    ),
    (
        "field_boundary_inference",
        "Claim: Official patch footprint certifies individual farmer parcel boundaries.",
    ),
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_png_rgba(path: Path, rgba: np.ndarray) -> None:
    """Write a lossless 8-bit RGBA PNG using Python stdlib zlib/struct (zero extra deps)."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 4) uint8 array, got {rgba.shape} {rgba.dtype}")
    h, w, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def extract_wgs84_quad(
    geometry_wkt: str,
    *,
    native_crs: str = "EPSG:2154",
) -> list[list[float]]:
    """Convert 4-corner polygon WKT in ``native_crs`` to MapLibre [TL, TR, BR, BL] [lon, lat]."""
    from terradune.simulation.weather import project_to_wgs84

    matches = re.findall(r"[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?", geometry_wkt)
    if len(matches) < 4:
        raise ValueError(f"Expected at least 4 polygon vertices in WKT, got {len(matches)}")
    pts = [tuple(map(float, m.split())) for m in matches[:4]]
    wgs_lonlat = [[lon, lat] for lat, lon in (project_to_wgs84(native_crs, x, y) for x, y in pts)]

    # Verify clockwise NW -> NE -> SE -> SW orientation for MapLibre image source
    tl, tr, br, bl = wgs_lonlat
    if not (tl[1] > bl[1] and tr[1] > br[1] and tr[0] > tl[0] and br[0] > bl[0]):
        # Re-sort deterministically by latitude (top two vs bottom two), then longitude
        by_lat = sorted(wgs_lonlat, key=lambda p: p[1], reverse=True)
        top = sorted(by_lat[:2], key=lambda p: p[0])
        bottom = sorted(by_lat[2:], key=lambda p: p[0], reverse=True)
        wgs_lonlat = [top[0], top[1], bottom[0], bottom[1]]
    return [[round(lon, 6), round(lat, 6)] for lon, lat in wgs_lonlat]


def render_s2_rgb_rgba(s2_chw: np.ndarray) -> np.ndarray:
    """Render Sentinel-2 10-band (10, H, W) int16 to true-color RGBA uint8 (B04/B03/B02)."""
    if s2_chw.ndim != 3 or s2_chw.shape[0] < 3:
        raise ValueError(f"Expected (10, H, W) S2 array, got {s2_chw.shape}")
    _, h, w = s2_chw.shape
    r = s2_chw[2].astype(np.float32)  # B04
    g = s2_chw[1].astype(np.float32)  # B03
    b = s2_chw[0].astype(np.float32)  # B02
    valid = (r > -9000.0) & (g > -9000.0) & (b > -9000.0)

    rgb = np.stack([r, g, b], axis=-1)
    # Fixed physical reflectance stretch [0, 2800] DN -> [0, 1] with gentle gamma 1/1.25
    scaled = np.clip(rgb / 2800.0, 0.0, 1.0) ** (1.0 / 1.25)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.round(scaled * 255.0).astype(np.uint8)
    out[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
    return out


def render_ndvi_rgba(s2_chw: np.ndarray) -> np.ndarray:
    """Render Observed-Derived NDVI = (B08 - B04) / (B08 + B04) to scientific RGBA uint8."""
    if s2_chw.ndim != 3 or s2_chw.shape[0] < 7:
        raise ValueError(f"Expected (10, H, W) S2 array, got {s2_chw.shape}")
    _, h, w = s2_chw.shape
    red = s2_chw[2].astype(np.float32)  # B04
    nir = s2_chw[6].astype(np.float32)  # B08
    valid = (red > -9000.0) & (nir > -9000.0) & ((nir + red) > 1e-3)
    ndvi = np.where(valid, (nir - red) / np.maximum(nir + red, 1e-3), 0.0)
    t = np.clip((ndvi + 0.1) / 1.0, 0.0, 1.0)  # [-0.1, 0.9] -> [0, 1]

    # 4-stop perceptual brown -> beige -> light green -> deep forest green ramp
    stops_t = np.array([0.0, 0.30, 0.62, 1.0], dtype=np.float32)
    stops_r = np.array([140, 224, 127, 16], dtype=np.float32)
    stops_g = np.array([81, 212, 188, 96], dtype=np.float32)
    stops_b = np.array([10, 160, 65, 48], dtype=np.float32)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 0] = np.round(np.interp(t, stops_t, stops_r)).astype(np.uint8)
    out[..., 1] = np.round(np.interp(t, stops_t, stops_g)).astype(np.uint8)
    out[..., 2] = np.round(np.interp(t, stops_t, stops_b)).astype(np.uint8)
    out[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
    return out


def render_categorical_crop_rgba(
    class_hw: np.ndarray,
    *,
    class_colors_rgb: Sequence[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Render categorical crop map + diagonal-hatched ABSTAINED_CLASS_ID=255."""
    if class_hw.ndim != 2:
        raise ValueError(f"Expected 2D class array, got {class_hw.shape}")
    palette = PASTIS_CLASS_COLORS_RGB if class_colors_rgb is None else tuple(class_colors_rgb)
    h, w = class_hw.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    lut = np.array(palette, dtype=np.uint8)

    valid_cls = (class_hw >= 0) & (class_hw < len(palette))
    safe_idx = np.where(valid_cls, class_hw, 0)
    out[..., :3] = lut[safe_idx]
    out[..., 3] = np.where(valid_cls, 235, 0).astype(np.uint8)

    # Unmistakable diagonal hatch for ABSTAINED_CLASS_ID = 255
    abstained = class_hw == ABSTAINED_CLASS_ID
    if np.any(abstained):
        yy, xx = np.indices((h, w))
        stripe = ((yy + xx) % 4) < 2
        out[abstained & stripe] = np.array([92, 98, 108, 245], dtype=np.uint8)
        out[abstained & ~stripe] = np.array([218, 222, 228, 245], dtype=np.uint8)
    return out


def render_continuous_metric_rgba(
    metric_hw: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    palette: Literal["entropy", "jsd"],
) -> np.ndarray:
    """Render continuous predictive uncertainty (entropy) or disagreement (JSD) heatmap."""
    if metric_hw.ndim != 2:
        raise ValueError(f"Expected 2D metric array, got {metric_hw.shape}")
    h, w = metric_hw.shape
    t = np.clip((metric_hw.astype(np.float32) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)

    if palette == "entropy":
        stops_t = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float32)
        stops_r = np.array([247, 253, 241, 153], dtype=np.float32)
        stops_g = np.array([251, 204, 105, 0], dtype=np.float32)
        stops_b = np.array([255, 138, 19, 13], dtype=np.float32)
    else:
        stops_t = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float32)
        stops_r = np.array([242, 188, 136, 77], dtype=np.float32)
        stops_g = np.array([240, 189, 86, 0], dtype=np.float32)
        stops_b = np.array([247, 220, 167, 75], dtype=np.float32)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 0] = np.round(np.interp(t, stops_t, stops_r)).astype(np.uint8)
    out[..., 1] = np.round(np.interp(t, stops_t, stops_g)).astype(np.uint8)
    out[..., 2] = np.round(np.interp(t, stops_t, stops_b)).astype(np.uint8)
    out[..., 3] = 235
    return out


def _default_palette_for_n(n: int) -> tuple[tuple[int, int, int], ...]:
    if n <= len(PASTIS_CLASS_COLORS_RGB):
        return PASTIS_CLASS_COLORS_RGB[:n]
    return tuple(PASTIS_CLASS_COLORS_RGB[i % len(PASTIS_CLASS_COLORS_RGB)] for i in range(n))


def export_twin_bundle(
    *,
    db_path: Path,
    footprints_path: Path,
    dataset_npz_path: Path,
    lgbm_probs_path: Path,
    tm_probs_path: Path,
    trajectories_dir: Path,
    output_dir: Path,
    routing_config: RoutingConfig | None = None,
    class_names: Sequence[str] | None = None,
    class_colors_rgb: Sequence[tuple[int, int, int]] | None = None,
    region_names: Mapping[str, str] | None = None,
    default_unit_id: str | None = None,
    cutoff_date: str | None = None,
    disclaimers: Mapping[str, str] | None = None,
    uncertainty_thresholds: UncertaintyThresholds | None = None,
    include_synthetic_geometry: bool = False,
) -> dict[str, Any]:
    """Export a region-independent SHA-256-verified static digital twin bundle.

    Synthetic geometry is excluded by default. Enable it for labelled test and
    demonstration bundles. Ground-truth labels are always excluded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rasters_dir = output_dir / "rasters"
    dossiers_dir = output_dir / "dossiers"
    traj_out_dir = output_dir / "trajectories"
    for d in (rasters_dir, dossiers_dir, traj_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    fp_data = json.loads(footprints_path.read_text(encoding="utf-8"))
    ds = np.load(dataset_npz_path)
    ds_patch_ids = ds["patch_ids"].astype(int).tolist()
    ds_idx_by_pid = {pid: idx for idx, pid in enumerate(ds_patch_ids)}
    s2_selected = ds["s2_selected"]  # (N, T, C, H, W) — GT masks intentionally NOT read!

    lgbm_z = np.load(lgbm_probs_path)
    tm_z = np.load(tm_probs_path)
    lgbm_idx = {int(pid): i for i, pid in enumerate(lgbm_z["patch_ids"])}
    tm_idx = {int(pid): i for i, pid in enumerate(tm_z["patch_ids"])}

    active_class_names = (
        tuple(class_names) if class_names is not None else PASTIS_SUPERVISED_CLASS_NAMES
    )
    active_palette_rgb = (
        tuple(class_colors_rgb)
        if class_colors_rgb is not None
        else _default_palette_for_n(len(active_class_names))
    )
    if len(active_palette_rgb) < len(active_class_names):
        raise ValueError(
            f"class_colors_rgb ({len(active_palette_rgb)}) has fewer colors than "
            f"class_names ({len(active_class_names)})"
        )
    active_palette_hex = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in active_palette_rgb)
    active_region_names = dict(region_names) if region_names is not None else {}

    cfg = routing_config or RoutingConfig()
    reasoner = DeterministicAgriculturalReasoner(thresholds=uncertainty_thresholds)

    units_index: list[dict[str, Any]] = []
    exported_files: list[Path] = []
    trajectories_manifest: dict[str, str] = {}

    with SpatiotemporalMemoryStore(db_path) as store:
        retriever = MemoryEvidenceRetriever(store)
        spatial_units = store.query_spatial_units(
            include_synthetic_geometry=include_synthetic_geometry
        )

        for su in spatial_units:
            unit_id = str(su["unit_id"])
            pid = int(su["patch_id"])
            tile = str(su["tile"])
            native_crs = str(su["native_crs"])
            fp_rec = fp_data["footprints"][str(pid)]
            quad_wgs84 = extract_wgs84_quad(str(fp_rec["geometry_wkt"]), native_crs=native_crs)
            minx, miny, maxx, maxy = [float(v) for v in fp_rec["extent"]]
            cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
            c_lat, c_lon = project_to_wgs84(native_crs, cx, cy)

            # 1. Observed S2 RGB & Derived NDVI per exact acquisition date (zero interpolation)
            obs_rows = store.query_observed(unit_id=unit_id)
            drv_rows = store.query_derived_spectral(unit_id=unit_id)
            drv_by_date = {
                str(r["acquisition_date"]): json.loads(str(r["index_summary_stats_json"]))
                for r in drv_rows
            }
            ds_i = ds_idx_by_pid[pid]
            obs_frames: list[dict[str, Any]] = []
            for t_idx, obs_row in enumerate(obs_rows):
                acq_date = str(obs_row["acquisition_date"])
                rgb_rel = f"rasters/{unit_id}_rgb_{acq_date}.png"
                ndvi_rel = f"rasters/{unit_id}_ndvi_{acq_date}.png"
                if t_idx < s2_selected.shape[1]:
                    s2_frame = s2_selected[ds_i, t_idx]
                    write_png_rgba(output_dir / rgb_rel, render_s2_rgb_rgba(s2_frame))
                    write_png_rgba(output_dir / ndvi_rel, render_ndvi_rgba(s2_frame))
                    exported_files.extend([output_dir / rgb_rel, output_dir / ndvi_rel])
                ndvi_stats = drv_by_date.get(acq_date, {}).get("NDVI", {})
                obs_frames.append(
                    {
                        "observation_id": str(obs_row["observation_id"]),
                        "acquisition_date": acq_date,
                        "displacement_days": int(obs_row["displacement_days"]),
                        "invalid_pixel_fraction": float(obs_row["invalid_pixel_fraction"]),
                        "ndvi_mean": ndvi_stats.get("mean"),
                        "rgb_path": rgb_rel,
                        "ndvi_path": ndvi_rel,
                    }
                )

            # 2. AI-Estimated Crop Maps (Routed, LightGBM, TerraMind) + Uncertainty (Entropy, JSD)
            p_lgbm = lgbm_z["probs_fp16"][lgbm_idx[pid]].astype(np.float32)
            p_tm = tm_z["probs_fp16"][tm_idx[pid]].astype(np.float32)
            # Re-normalize fp16 probabilities to sum to 1.0 cleanly
            p_lgbm = np.clip(p_lgbm, 0.0, 1.0)
            p_lgbm /= np.maximum(p_lgbm.sum(axis=0, keepdims=True), 1e-6)
            p_tm = np.clip(p_tm, 0.0, 1.0)
            p_tm /= np.maximum(p_tm.sum(axis=0, keepdims=True), 1e-6)

            lgbm_cls = np.argmax(p_lgbm, axis=0).astype(np.uint8)
            tm_cls = np.argmax(p_tm, axis=0).astype(np.uint8)

            # Compute exact JSD, uncertainty-gated fusion, normalized entropy, and abstention
            m_prob = 0.5 * (p_lgbm + p_tm)
            eps = 1e-7
            log_k = float(np.log(p_lgbm.shape[0]))
            kl_l = np.sum(p_lgbm * np.log((p_lgbm + eps) / (m_prob + eps)), axis=0)
            kl_t = np.sum(p_tm * np.log((p_tm + eps) / (m_prob + eps)), axis=0)
            jsd_hw = np.clip(0.5 * (kl_l + kl_t), 0.0, 0.69315)

            ent_l = -np.sum(p_lgbm * np.log(p_lgbm + eps), axis=0) / log_k
            ent_t = -np.sum(p_tm * np.log(p_tm + eps), axis=0) / log_k
            w_l = np.clip(1.0 - cfg.entropy_penalty_alpha * ent_l, 0.05, 1.0)
            w_t = np.clip(1.0 - cfg.entropy_penalty_alpha * ent_t, 0.05, 1.0)
            fused = (w_l[None, ...] * p_lgbm + w_t[None, ...] * p_tm) / (
                w_l[None, ...] + w_t[None, ...]
            )
            fused /= np.maximum(fused.sum(axis=0, keepdims=True), 1e-6)
            norm_entropy_hw = -np.sum(fused * np.log(fused + eps), axis=0) / log_k
            entropy_hw = norm_entropy_hw * log_k
            max_prob_hw = np.max(fused, axis=0)
            routed_cls = np.argmax(fused, axis=0).astype(np.uint8)
            abstain_mask = (
                (max_prob_hw < cfg.abstention_min_prob_threshold)
                | (norm_entropy_hw > cfg.abstention_entropy_threshold)
                | (cfg.abstain_on_high_disagreement & (jsd_hw > cfg.disagreement_jsd_threshold))
            )
            routed_cls = np.where(abstain_mask, ABSTAINED_CLASS_ID, routed_cls).astype(np.uint8)

            routed_rel = f"rasters/{unit_id}_ai_routed.png"
            lgbm_rel = f"rasters/{unit_id}_ai_lightgbm.png"
            tm_rel = f"rasters/{unit_id}_ai_terramind.png"
            ent_rel = f"rasters/{unit_id}_ai_entropy.png"
            jsd_rel = f"rasters/{unit_id}_ai_jsd.png"

            write_png_rgba(
                output_dir / routed_rel,
                render_categorical_crop_rgba(routed_cls, class_colors_rgb=active_palette_rgb),
            )
            write_png_rgba(
                output_dir / lgbm_rel,
                render_categorical_crop_rgba(lgbm_cls, class_colors_rgb=active_palette_rgb),
            )
            write_png_rgba(
                output_dir / tm_rel,
                render_categorical_crop_rgba(tm_cls, class_colors_rgb=active_palette_rgb),
            )
            write_png_rgba(
                output_dir / ent_rel,
                render_continuous_metric_rgba(entropy_hw, vmin=0.0, vmax=1.8, palette="entropy"),
            )
            write_png_rgba(
                output_dir / jsd_rel,
                render_continuous_metric_rgba(jsd_hw, vmin=0.0, vmax=0.693, palette="jsd"),
            )
            exported_files.extend(
                [
                    output_dir / routed_rel,
                    output_dir / lgbm_rel,
                    output_dir / tm_rel,
                    output_dir / ent_rel,
                    output_dir / jsd_rel,
                ]
            )

            # 3. System 2 Dossiers (Full + optional causal cutoff)
            ev_full = retriever.retrieve_unit_evidence(
                unit_id, include_synthetic_geometry=include_synthetic_geometry
            )
            dos_full = reasoner.reason(
                ev_full, hypotheses_to_evaluate=STANDARD_UNSUPPORTED_HYPOTHESES
            )
            dos_full_rel = f"dossiers/{unit_id}_full.json"
            (output_dir / dos_full_rel).write_text(
                json.dumps(dos_full.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            exported_files.append(output_dir / dos_full_rel)

            dossiers_entry: dict[str, str] = {"full_path": dos_full_rel}
            if cutoff_date is not None:
                ev_mid = retriever.retrieve_unit_evidence(
                    unit_id, as_of_date=cutoff_date,
                    include_synthetic_geometry=include_synthetic_geometry,
                )
                dos_mid = reasoner.reason(
                    ev_mid, hypotheses_to_evaluate=STANDARD_UNSUPPORTED_HYPOTHESES
                )
                slug = cutoff_date.replace("-", "_")
                dos_mid_rel = f"dossiers/{unit_id}_cutoff_{slug}.json"
                (output_dir / dos_mid_rel).write_text(
                    json.dumps(dos_mid.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                exported_files.append(output_dir / dos_mid_rel)
                dossiers_entry[f"cutoff_{slug}_path"] = dos_mid_rel

            # 4. Simulated WOFOST trajectories (only where simulated_outputs exist)
            sim_rows = store.query_simulated(unit_id=unit_id)
            sim_scenarios: list[dict[str, Any]] = []
            for srow in sim_rows:
                meta = json.loads(str(srow.get("artifact_metadata_json") or "{}"))
                sc_id = str(meta.get("scenario_id") or srow["simulator_name"])
                src_traj = trajectories_dir / f"{unit_id}_{sc_id}_trajectory.json"
                traj_rel = f"trajectories/{unit_id}_{sc_id}_trajectory.json"
                if src_traj.exists():
                    (output_dir / traj_rel).write_text(
                        src_traj.read_text(encoding="utf-8"), encoding="utf-8"
                    )
                    exported_files.append(output_dir / traj_rel)
                    trajectories_manifest[sc_id] = traj_rel
                sim_scenarios.append(
                    {
                        "simulation_id": str(srow["simulation_id"]),
                        "scenario_id": sc_id,
                        "mode": str(meta.get("mode") or "water_limited"),
                        "simulator_name": str(srow["simulator_name"]),
                        "simulator_version": str(srow["simulator_version"]),
                        "forcing_observation_cutoff_date": str(
                            srow["forcing_observation_cutoff_date"]
                        ),
                        "available_at": str(srow["available_at"]),
                        "summary_variables": json.loads(str(srow["output_variables_json"])),
                        "trajectory_path": traj_rel if src_traj.exists() else None,
                    }
                )

            ai_rows = store.query_ai_estimated(
                unit_id=unit_id, include_synthetic_geometry=include_synthetic_geometry
            )
            if not ai_rows:
                raise ValueError(f"Twin export requires an AI estimate in memory for {unit_id!r}")
            ai_row = ai_rows[-1]
            unit_entry: dict[str, Any] = {
                "unit_id": unit_id,
                "patch_id": pid,
                "tile": tile,
                "region_name": active_region_names.get(tile, tile),
                "fold": int(su["fold"]),
                "native_crs": native_crs,
                "boundary_source": str(su["boundary_source"]),
                "native_centroid": [round(cx, 2), round(cy, 2)],
                "wgs84_centroid": [round(c_lon, 6), round(c_lat, 6)],
                "wgs84_quad": quad_wgs84,
                "has_simulation": len(sim_scenarios) > 0,
                "observed_frames": obs_frames,
                "ai_layers": {
                    "prediction_id": str(ai_row["prediction_id"]),
                    "observation_cutoff_date": str(ai_row["observation_cutoff_date"]),
                    "available_at": str(ai_row["available_at"]),
                    "routing_strategy": str(ai_row["routing_strategy"]),
                    "agreement_rate": float(ai_row["agreement_rate"]),
                    "abstention_rate": float(ai_row["abstention_rate"]),
                    "mean_js_divergence": float(ai_row["mean_js_divergence"]),
                    "mean_predictive_entropy": float(ai_row["mean_predictive_entropy"]),
                    "routed_path": routed_rel,
                    "lightgbm_path": lgbm_rel,
                    "terramind_path": tm_rel,
                    "entropy_path": ent_rel,
                    "jsd_path": jsd_rel,
                },
                "dossiers": dossiers_entry,
                "simulations": sim_scenarios,
            }
            if native_crs.strip().upper() == "EPSG:2154":
                unit_entry["epsg2154_centroid"] = [round(cx, 2), round(cy, 2)]
            units_index.append(unit_entry)

    resolved_default_unit = (
        default_unit_id
        if default_unit_id is not None
        else (units_index[0]["unit_id"] if units_index else "")
    )
    units_index.sort(
        key=lambda u: (0 if u["unit_id"] == resolved_default_unit else 1, u["tile"], u["patch_id"])
    )

    active_disclaimers = (
        dict(disclaimers)
        if disclaimers is not None
        else {
            "ground_truth_policy": (
                "Ground-truth crop masks are strictly excluded from this browser bundle."
            ),
            "epistemic_separation": (
                "Observed satellite data, AI-estimated crop maps, and physical simulations "
                "are strictly separated data layers."
            ),
        }
    )

    twin_index = {
        "schema_version": 1,
        "release_backend": "v1.0.0-agri-terramind",
        "generated_utc": datetime.now(UTC).isoformat(),
        "default_unit_id": resolved_default_unit,
        "ground_truth_excluded": True,
        "class_legend": [
            {
                "id": cid,
                "name": active_class_names[cid],
                "color": active_palette_hex[cid],
            }
            for cid in range(len(active_class_names))
        ]
        + [
            {
                "id": ABSTAINED_CLASS_ID,
                "name": "Abstained (High Uncertainty / Disagreement)",
                "color": "#9ca3af",
                "hatched": True,
            }
        ],
        "terrain_source": {
            "name": "AWS Open Data / Mapzen Terrarium DEM (SRTM / EU-DEM / ALOS)",
            "tile_url": "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
            "encoding": "terrarium",
            "license": "Public Domain / CC0 (open elevation tiles)",
            "fallback": "flat_2d_map",
        },
        "scientific_disclaimers": active_disclaimers,
        "units": units_index,
    }

    index_path = output_dir / "twin_index.json"
    index_path.write_text(json.dumps(twin_index, indent=2) + "\n", encoding="utf-8")
    exported_files.append(index_path)

    # Complete SHA-256 manifest of all exported static assets
    unique_files = sorted({p.resolve() for p in exported_files})
    manifest_entries: list[dict[str, Any]] = [
        {
            "relative_path": str(p.relative_to(output_dir.resolve())),
            "size_bytes": p.stat().st_size,
            "sha256": compute_sha256(p),
        }
        for p in unique_files
    ]
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "ground_truth_excluded": True,
        "n_units": len(units_index),
        "n_files": len(manifest_entries),
        "total_bytes": sum(int(e["size_bytes"]) for e in manifest_entries),
        "files": manifest_entries,
    }
    (output_dir / "twin_bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def export_m5_twin_bundle(
    *,
    db_path: Path,
    footprints_path: Path,
    dataset_npz_path: Path,
    lgbm_probs_path: Path,
    tm_probs_path: Path,
    trajectories_dir: Path,
    output_dir: Path,
    routing_config: RoutingConfig | None = None,
) -> dict[str, Any]:
    """Export the French PASTIS M5 static digital twin bundle (backward-compatible wrapper)."""
    from terradune.data.pastis import build_pastis_provenance

    m5_disclaimers = {
        "historical_reconstruction": (
            "WOFOST 7.2 outputs are uncalibrated historical 2019 reconstructions under "
            "assumed reference parameters — NOT measured harvest yields or forecasts."
        ),
        "sensitivity_not_ci": (
            "The 4-scenario TWSO span (8,571.4–11,504.5 kg/ha) is a deterministic "
            "parameter-sensitivity range, NOT a probabilistic confidence interval."
        ),
        "simulation_scope": (
            "Physical WOFOST 7.2 simulations exist ONLY for Alsace patch_40393 (grain maize, "
            "2019). The other 19 patches contain Observed, Derived, AI-Estimated, and System 2 "
            "evidence only."
        ),
        "loro_status": (
            "M3 LORO regional generalization is UNEVALUATED (preserved v0.4.0 checkpoints "
            "trained on all 4 French regions)."
        ),
        "ground_truth_policy": (
            "PASTIS ground-truth crop masks are strictly excluded from this browser bundle."
        ),
    }
    return export_twin_bundle(
        db_path=db_path,
        footprints_path=footprints_path,
        dataset_npz_path=dataset_npz_path,
        lgbm_probs_path=lgbm_probs_path,
        tm_probs_path=tm_probs_path,
        trajectories_dir=trajectories_dir,
        output_dir=output_dir,
        routing_config=routing_config,
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        class_colors_rgb=PASTIS_CLASS_COLORS_RGB,
        region_names=TILE_REGION_NAMES,
        default_unit_id="patch_40393",
        cutoff_date="2019-06-30",
        disclaimers=m5_disclaimers,
        uncertainty_thresholds=UncertaintyThresholds(
            dataset_provenance=build_pastis_provenance()
        ),
    )
