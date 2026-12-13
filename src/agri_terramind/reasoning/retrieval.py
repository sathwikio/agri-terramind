"""Evidence retrieval layer querying DuckDB spatiotemporal memory with strict cutoffs."""

from __future__ import annotations

from typing import Any

from agri_terramind.memory.store import SpatiotemporalMemoryStore
from agri_terramind.reasoning.contracts import EvidenceBundle, EvidenceItem


class MemoryEvidenceRetriever:
    """Retrieves multi-layer spatiotemporal evidence by unit or region with as-of isolation."""

    def __init__(self, store: SpatiotemporalMemoryStore) -> None:
        self._store = store

    def retrieve_unit_evidence(
        self,
        unit_id: str,
        *,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> EvidenceBundle:
        """Retrieve Observed, Derived, AI-Estimated, and Simulated evidence for one unit."""
        units = self._store.query_spatial_units(
            include_synthetic_geometry=include_synthetic_geometry
        )
        matched = [u for u in units if str(u["unit_id"]) == unit_id]
        if not matched:
            raise KeyError(
                f"Spatial unit '{unit_id}' not found (include_synthetic_geometry="
                f"{include_synthetic_geometry})."
            )
        unit = matched[0]
        obs = tuple(
            self._store.query_observed(
                unit_id=unit_id,
                as_of_date=as_of_date,
                include_synthetic_geometry=include_synthetic_geometry,
            )
        )
        drv = tuple(
            self._store.query_derived_spectral(
                unit_id=unit_id,
                as_of_date=as_of_date,
                include_synthetic_geometry=include_synthetic_geometry,
            )
        )
        ai = tuple(
            self._store.query_ai_estimated(
                unit_id=unit_id,
                as_of_date=as_of_date,
                include_synthetic_geometry=include_synthetic_geometry,
            )
        )
        sim = tuple(
            self._store.query_simulated(
                unit_id=unit_id,
                as_of_date=as_of_date,
                include_synthetic_geometry=include_synthetic_geometry,
            )
        )

        items: dict[str, EvidenceItem] = {
            unit_id: EvidenceItem(
                evidence_id=unit_id,
                provenance_layer="spatial_unit",
                source_table="spatial_units",
                timestamp=as_of_date or "static",
                summary=(
                    f"{unit['unit_type']} {unit_id} (tile={unit['tile']}, "
                    f"crs={unit['native_crs']}, boundary_source={unit['boundary_source']})"
                ),
                payload=unit,
            )
        }
        for row in obs:
            oid = str(row["observation_id"])
            items[oid] = EvidenceItem(
                evidence_id=oid,
                provenance_layer="observed",
                source_table="observed_measurements",
                timestamp=str(row["acquisition_date"]),
                summary=(
                    f"Observed S2 frame {row['acquisition_date']} "
                    f"(invalid={row['invalid_pixel_fraction']:.3f}, "
                    f"disp={row['displacement_days']}d)"
                ),
                payload=row,
            )
        for row in drv:
            did = str(row["derived_id"])
            items[did] = EvidenceItem(
                evidence_id=did,
                provenance_layer="observed_derived",
                source_table="derived_spectral_features",
                timestamp=str(row["acquisition_date"]),
                summary=(
                    f"Derived {row['transform_name']}@{row['transform_version']} "
                    f"on {row['acquisition_date']}"
                ),
                payload=row,
            )
        for row in ai:
            pid = str(row["prediction_id"])
            items[pid] = EvidenceItem(
                evidence_id=pid,
                provenance_layer="ai_estimated",
                source_table="ai_estimated_predictions",
                timestamp=str(row["observation_cutoff_date"]),
                summary=(
                    f"AI-Estimated {row['routing_strategy']} "
                    f"(cutoff={row['observation_cutoff_date']}, "
                    f"abstention={row['abstention_rate']:.3f}, "
                    f"agree={row['agreement_rate']:.3f})"
                ),
                payload=row,
            )
        for row in sim:
            sid = str(row["simulation_id"])
            meta_raw = row.get("artifact_metadata_json")
            scenario_label = ""
            if meta_raw:
                import json

                meta = json.loads(str(meta_raw))
                if meta.get("scenario_id"):
                    scenario_label = f" scenario={meta['scenario_id']}"
            items[sid] = EvidenceItem(
                evidence_id=sid,
                provenance_layer="simulated",
                source_table="simulated_outputs",
                timestamp=str(row["forcing_observation_cutoff_date"]),
                summary=(
                    f"Simulated {row['simulator_name']}@{row['simulator_version']}"
                    f"{scenario_label} (cutoff={row['forcing_observation_cutoff_date']})"
                ),
                payload=row,
            )

        return EvidenceBundle(
            unit=unit,
            as_of_date=as_of_date,
            observed=obs,
            derived_spectral=drv,
            ai_estimated=ai,
            simulated=sim,
            evidence_items=items,
        )

    def retrieve_region_evidence(
        self,
        tile: str,
        *,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[EvidenceBundle]:
        """Retrieve evidence bundles for all spatial units in a region (tile)."""
        units: list[dict[str, Any]] = self._store.query_spatial_units(
            tile=tile, include_synthetic_geometry=include_synthetic_geometry
        )
        return [
            self.retrieve_unit_evidence(
                str(u["unit_id"]),
                as_of_date=as_of_date,
                include_synthetic_geometry=include_synthetic_geometry,
            )
            for u in units
        ]
