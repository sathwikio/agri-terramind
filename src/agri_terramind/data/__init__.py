"""European agricultural geospatial data engineering modules."""

from agri_terramind.data.pastis import (
    PASTIS_ARCHIVE_MD5,
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    PASTIS_DOI,
    PASTIS_LICENSE,
    PASTIS_ZENODO_URL,
    assign_official_split,
    compute_sha256,
    select_phenological_timesteps,
    select_stratified_subset,
)

__all__ = [
    "PASTIS_ARCHIVE_MD5",
    "PASTIS_BAND_NAMES_TERRAMIND",
    "PASTIS_CLASS_NAMES",
    "PASTIS_DOI",
    "PASTIS_LICENSE",
    "PASTIS_ZENODO_URL",
    "assign_official_split",
    "compute_sha256",
    "select_phenological_timesteps",
    "select_stratified_subset",
]
