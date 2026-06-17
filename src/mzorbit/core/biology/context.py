from __future__ import annotations

from dataclasses import asdict
from typing import Any

from mzorbit.models.metadata import BiologicalMetadata, InstrumentMetadata


def build_biological_context(
    metadata: BiologicalMetadata | None,
    *,
    source: str | None = None,
) -> dict[str, Any]:
    """Build an agent-friendly context object from canonical biological metadata."""
    if metadata is None:
        return {
            "provided": False,
            "source": source,
            "schema_version": None,
            "sample": None,
            "preparation": None,
            "notes": None,
            "binding": None,
            "additional_fields": {},
        }

    return {
        "provided": True,
        "source": source,
        "schema_version": metadata.schema_version,
        "sample": {
            "sample_id": metadata.sample_id,
            "organism": metadata.organism,
            "organism_part": metadata.organism_part,
            "tissue_region": metadata.tissue_region,
            "sample_type": metadata.sample_type,
            "condition": metadata.condition,
            "group_label": metadata.group_label,
        },
        "preparation": {
            "prep_method": metadata.prep_method,
        },
        "notes": {
            "submitter_notes": metadata.submitter_notes,
        },
        "binding": None if metadata.binding is None else asdict(metadata.binding),
        "additional_fields": metadata.additional_fields,
    }


def build_instrument_context(metadata: InstrumentMetadata | None) -> dict[str, Any]:
    """Build an agent-friendly context object from instrument metadata."""
    if metadata is None:
        return {
            "provided": False,
            "schema_version": None,
            "experiment": None,
            "acquisition": None,
            "preparation": None,
            "provenance": {},
        }

    return {
        "provided": True,
        "schema_version": metadata.schema_version,
        "experiment": {
            "polarity": metadata.polarity,
            "ionisation_source": metadata.ionisation_source,
            "analyzer": metadata.analyzer,
            "instrument": metadata.instrument,
            "acquisition_mode": metadata.acquisition_mode,
            "spectrum_mode": metadata.spectrum_mode,
            "storage_mode": metadata.storage_mode,
        },
        "acquisition": {
            "pixel_size_x_um": metadata.pixel_size_x_um,
            "pixel_size_y_um": metadata.pixel_size_y_um,
        },
        "preparation": {
            "solvent": metadata.solvent,
            "sample_stabilization": metadata.sample_stabilization,
        },
        "provenance": dict(metadata.field_provenance),
    }
