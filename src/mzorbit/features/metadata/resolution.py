from __future__ import annotations

import json
from typing import Any, Mapping

from mzorbit.features.metadata.biological import build_biological_metadata_from_mapping, build_biological_metadata_template
from mzorbit.features.metadata.instrument import build_instrument_metadata, build_instrument_user_template, normalize_instrument_user_payload
from mzorbit.features.metadata.models import BiologicalMetadata
from mzorbit.features.metadata.models import DatasetMetadata

_BIOLOGICAL_REQUIRED_SPECS: tuple[tuple[str, str], ...] = (
    ("biological.sample.sample_id", "Sample ID"),
    ("biological.sample.organism", "Organism (species)"),
    ("biological.sample.organism_part", "Organism part / organ"),
)
_BIOLOGICAL_RECOMMENDED_SPECS: tuple[tuple[str, str], ...] = (
    ("biological.sample.tissue_region", "Tissue region"),
    ("biological.sample.condition", "Condition / group"),
    ("biological.sample.group_label", "Group label"),
    ("biological.sample.sample_type", "Sample type"),
    ("biological.preparation.prep_method", "Preparation method"),
)
_INSTRUMENT_USER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("polarity", "instrument.polarity", "Ion mode / polarity"),
    ("ionisation_source", "instrument.ionisation_source", "Ionisation source"),
    ("analyzer", "instrument.analyzer", "Mass analyzer"),
    ("solvent", "instrument.solvent", "Solvent / matrix"),
    ("sample_stabilization", "instrument.sample_stabilization", "Sample stabilization"),
)


def resolve_dataset_metadata(
    *,
    file_fields: dict[str, tuple[Any, str]] | None = None,
    metadata: Mapping[str, Any] | str | None = None,
    sidecar_payload: Mapping[str, Any] | None = None,
    imzml_path: str | None = None,
    warnings: list[str] | None = None,
) -> DatasetMetadata:
    """Resolve biological + instrument metadata for one dataset — pure logic, no IO.

    All data is injected by the caller:
    - ``file_fields`` — instrument facts extracted from the imzML file (caller
      uses ``mzorbit.data.imzml.extract_instrument_from_imzml``).
    - ``metadata`` — inline payload from the agent (mapping or JSON string).
    - ``sidecar_payload`` — pre-loaded sidecar content (caller uses
      ``mzorbit.features.metadata.data.load_dataset_metadata_sidecar``).

    When neither ``metadata`` nor ``sidecar_payload`` is given the function
    returns a DatasetMetadata without biological context.
    """
    warnings = warnings if warnings is not None else []
    payload, source = _resolve_payload(metadata, sidecar_payload, warnings)

    biological: BiologicalMetadata | None = None
    user_instrument_fields: dict[str, Any] = {}
    if payload is not None:
        bio_section = payload.get("biological")
        if isinstance(bio_section, Mapping):
            biological = build_biological_metadata_from_mapping(bio_section, imzml_path=imzml_path)

        instrument_section = payload.get("instrument")
        if isinstance(instrument_section, Mapping):
            user_instrument_fields, rejected = normalize_instrument_user_payload(instrument_section)
            for field_path in rejected:
                warnings.append(
                    f"Ignored file-owned instrument field '{field_path}'; it is read from the imzML."
                )

    instrument = build_instrument_metadata(
        file_fields=file_fields or {},
        user_fields=user_instrument_fields,
    )
    return DatasetMetadata(biological=biological, instrument=instrument, source=source)


def compute_missing_fields(dataset_metadata: DatasetMetadata) -> list[dict[str, Any]]:
    """List user-providable fields that are still missing."""
    missing: list[dict[str, Any]] = []
    biological = dataset_metadata.biological
    instrument = dataset_metadata.instrument

    for path, label in _BIOLOGICAL_REQUIRED_SPECS:
        if _biological_field_missing(biological, path):
            missing.append({"group": "biological", "path": path, "label": label, "required": True})
    for path, label in _BIOLOGICAL_RECOMMENDED_SPECS:
        if _biological_field_missing(biological, path):
            missing.append({"group": "biological", "path": path, "label": label, "required": False})
    for attribute, path, label in _INSTRUMENT_USER_SPECS:
        value = getattr(instrument, attribute, None) if instrument is not None else None
        if _is_missing_value(value):
            missing.append({"group": "instrument", "path": path, "label": label, "required": False})

    return missing


def _resolve_payload(
    metadata: Mapping[str, Any] | str | None,
    sidecar_payload: Mapping[str, Any] | None,
    warnings: list[str],
) -> tuple[Mapping[str, Any] | None, str | None]:
    if metadata is not None and metadata != "":
        if isinstance(metadata, str):
            return _parse_json(metadata), "inline"
        if isinstance(metadata, Mapping):
            return metadata, "inline"
        raise ValueError("metadata must be a mapping or a JSON string.")

    if sidecar_payload is not None:
        return sidecar_payload, "sidecar"

    return None, None


def _parse_json(raw_json: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"metadata must be valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("metadata must decode to a JSON object.")
    return payload


def _biological_field_missing(biological: BiologicalMetadata | None, dotted_path: str) -> bool:
    if biological is None:
        return True
    field_name = dotted_path.rsplit(".", 1)[-1]
    return _is_missing_value(getattr(biological, field_name, None))


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().casefold() in {"", "unknown"}


def build_metadata_template() -> dict[str, Any]:
    """Return a JSON-serializable metadata template for upload clients.

    Mirrors the on-disk/inline schema: 'biological' and 'instrument' are
    independent sub-objects, so the two domains never share fields.
    """
    return {
        "biological": build_biological_metadata_template(),
        "instrument": build_instrument_user_template(),
    }
