from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


BIOLOGICAL_METADATA_SCHEMA_VERSION = "1.1"
INSTRUMENT_METADATA_SCHEMA_VERSION = "1.0"

REQUIRED_TOP_LEVEL_SECTIONS: tuple[str, ...] = (
    "sample", "experiment", "preparation", "binding"
)
REQUIRED_BIOLOGICAL_FIELDS: tuple[str, ...] = (
    "sample.sample_id", "sample.organism", "sample.organism_part"
)

CONTROLLED_VOCABULARY: dict[str, dict[str, str]] = {
    "polarity": {
        "positive": "positive",
        "pos": "positive",
        "+": "positive",
        "negative": "negative",
        "neg": "negative",
        "-": "negative",
        "unknown": "unknown",
    },
    "sample_type": {
        "tissue": "tissue",
        "ffpe": "ffpe",
        "fresh_frozen": "fresh_frozen",
        "fresh-frozen": "fresh_frozen",
        "fresh frozen": "fresh_frozen",
        "serum": "serum",
        "plasma": "plasma",
        "cell_line": "cell_line",
        "cell line": "cell_line",
    },
}

BIOLOGICAL_METADATA_DEFAULTS: dict[str, Any] = {
    "tissue_region": "unknown",
    "sample_type": "tissue",
    "condition": "unknown",
    "group_label": "unknown",
    "prep_method": "unknown",
}

INSTRUMENT_FILE_FIELDS: tuple[str, ...] = (
    "spectrum_mode",
    "storage_mode",
    "instrument",
    "acquisition_mode",
    "pixel_size_x_um",
    "pixel_size_y_um",
)

INSTRUMENT_USER_FIELDS: tuple[str, ...] = (
    "polarity",
    "ionisation_source",
    "analyzer",
    "solvent",
    "sample_stabilization",
)

INSTRUMENT_USER_DEFAULTS: dict[str, Any] = {
    "polarity": "unknown",
    "ionisation_source": "unknown",
    "analyzer": "unknown",
    "solvent": "unknown",
    "sample_stabilization": "unknown",
}

NUMERIC_FIELDS: frozenset[str] = frozenset({"pixel_size_x_um", "pixel_size_y_um"})

KNOWN_SECTION_FIELDS: dict[str, frozenset[str]] = {
    "sample": frozenset(
        {"sample_id", "organism", "organism_part", "tissue_region", "sample_type", "condition", "group_label"}
    ),
    "experiment": frozenset(
        {"polarity", "ionisation_source", "analyzer", "instrument", "spectrum_mode", "storage_mode", "acquisition_mode"}
    ),
    "acquisition": frozenset({"pixel_size_x_um", "pixel_size_y_um"}),
    "preparation": frozenset({"sample_stabilization", "solvent", "prep_method", "prepMethod"}),
    "notes": frozenset({"submitter_notes"}),
    "binding": frozenset({"imzml_file_name", "imzml_basename"}),
}


class BiologicalMetadataValidationError(ValueError):
    """Raised when biological metadata fails validation."""


@dataclass(slots=True)
class BiologicalFileBinding:
    """Binding information that ties metadata to one imzML dataset."""

    imzml_file_name: str
    matched_by: str = "file_name"


@dataclass(slots=True)
class BiologicalMetadata:
    """Human-supplied biological context that the imzML file cannot provide."""

    sample_id: str
    organism: str
    organism_part: str
    tissue_region: str
    sample_type: str
    condition: str
    group_label: str
    prep_method: str
    submitter_notes: str | None = None
    schema_version: str = BIOLOGICAL_METADATA_SCHEMA_VERSION
    binding: BiologicalFileBinding | None = None
    additional_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InstrumentMetadata:
    """Acquisition/technical metadata."""

    spectrum_mode: str | None = None
    storage_mode: str | None = None
    instrument: str | None = None
    acquisition_mode: str | None = None
    pixel_size_x_um: float | None = None
    pixel_size_y_um: float | None = None
    polarity: str | None = None
    ionisation_source: str | None = None
    analyzer: str | None = None
    solvent: str | None = None
    sample_stabilization: str | None = None
    schema_version: str = INSTRUMENT_METADATA_SCHEMA_VERSION
    field_provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DatasetMetadata:
    """Resolved metadata for one imzML dataset."""

    biological: BiologicalMetadata | None = None
    instrument: InstrumentMetadata | None = None
