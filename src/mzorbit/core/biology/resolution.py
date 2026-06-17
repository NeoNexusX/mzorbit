from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from mzorbit.models.metadata import (
    BIOLOGICAL_METADATA_DEFAULTS,
    BIOLOGICAL_METADATA_SCHEMA_VERSION,
    CONTROLLED_VOCABULARY,
    INSTRUMENT_FILE_FIELDS,
    INSTRUMENT_USER_DEFAULTS,
    INSTRUMENT_USER_FIELDS,
    KNOWN_SECTION_FIELDS,
    REQUIRED_BIOLOGICAL_FIELDS,
    REQUIRED_TOP_LEVEL_SECTIONS,
    BiologicalFileBinding,
    BiologicalMetadata,
    BiologicalMetadataValidationError,
    DatasetMetadata,
    InstrumentMetadata,
)

_FORBIDDEN_EXPERIMENT_FIELDS: tuple[str, ...] = (
    "spectrum_mode", "storage_mode", "instrument", "acquisition_mode"
)
_FORBIDDEN_ACQUISITION_FIELDS: tuple[str, ...] = ("pixel_size_x_um", "pixel_size_y_um")

_BIOLOGICAL_REQUIRED_SPECS: tuple[tuple[str, str], ...] = (
    ("sample.sample_id", "Sample ID"),
    ("sample.organism", "Organism (species)"),
    ("sample.organism_part", "Organism part / organ"),
)
_BIOLOGICAL_RECOMMENDED_SPECS: tuple[tuple[str, str], ...] = (
    ("sample.tissue_region", "Tissue region"),
    ("sample.condition", "Condition / group"),
    ("sample.group_label", "Group label"),
    ("sample.sample_type", "Sample type"),
    ("preparation.prep_method", "Preparation method"),
)
_INSTRUMENT_USER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("polarity", "experiment.polarity", "Ion mode / polarity"),
    ("ionisation_source", "experiment.ionisation_source", "Ionisation source"),
    ("analyzer", "experiment.analyzer", "Mass analyzer"),
    ("solvent", "preparation.solvent", "Solvent / matrix"),
    ("sample_stabilization", "preparation.sample_stabilization", "Sample stabilization"),
)


def build_biological_metadata_from_mapping(
    payload: Mapping[str, Any],
    *,
    imzml_path: str | None = None,
) -> BiologicalMetadata:
    """Parse, validate, and construct BiologicalMetadata from a raw mapping."""
    canonical = normalize_biological_metadata_payload(payload)
    binding = build_biological_file_binding(payload, imzml_path=imzml_path)
    additional_fields = _extract_additional_fields(payload)
    return BiologicalMetadata(
        sample_id=canonical["sample_id"],
        organism=canonical["organism"],
        organism_part=canonical["organism_part"],
        tissue_region=canonical["tissue_region"],
        sample_type=canonical["sample_type"],
        condition=canonical["condition"],
        group_label=canonical["group_label"],
        prep_method=canonical["prep_method"],
        submitter_notes=canonical.get("submitter_notes"),
        binding=binding,
        additional_fields=additional_fields,
    )


def normalize_biological_metadata_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize aliases and controlled vocabulary, then validate required fields."""
    if not isinstance(payload, Mapping):
        raise BiologicalMetadataValidationError("Biological metadata payload must be a mapping.")

    missing_sections = [
        section_name
        for section_name in REQUIRED_TOP_LEVEL_SECTIONS
        if not isinstance(payload.get(section_name), Mapping)
    ]
    if missing_sections:
        raise BiologicalMetadataValidationError(
            f"Biological metadata must use the grouped JSON schema. Missing required sections: {', '.join(missing_sections)}."
        )

    sample = _require_mapping_section(payload, "sample")
    preparation = _require_mapping_section(payload, "preparation")
    notes = _optional_mapping_section(payload, "notes")

    canonical: dict[str, Any] = {
        "sample_id": _normalize_scalar_value(sample.get("sample_id")),
        "organism": _normalize_scalar_value(sample.get("organism")),
        "organism_part": _normalize_scalar_value(sample.get("organism_part")),
        "tissue_region": _normalize_scalar_value(sample.get("tissue_region")),
        "sample_type": _normalize_controlled_value(
            "sample_type", _normalize_scalar_value(sample.get("sample_type")) or "tissue"
        ),
        "condition": _normalize_scalar_value(sample.get("condition")),
        "group_label": _normalize_scalar_value(sample.get("group_label")),
        "prep_method": _normalize_scalar_value(
            preparation.get("prep_method") or preparation.get("prepMethod")
        ),
        "submitter_notes": _normalize_scalar_value(notes.get("submitter_notes")) if notes else None,
    }

    _apply_defaults(canonical, BIOLOGICAL_METADATA_DEFAULTS)
    missing_fields = [f for f in REQUIRED_BIOLOGICAL_FIELDS if not _lookup_required_value(canonical, f)]
    if missing_fields:
        raise BiologicalMetadataValidationError(
            f"Missing required biological metadata fields: {', '.join(missing_fields)}."
        )
    return canonical


def normalize_instrument_user_payload(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Extract user-settable instrument fields from a grouped payload."""
    if not isinstance(payload, Mapping):
        raise BiologicalMetadataValidationError("Instrument metadata payload must be a mapping.")

    experiment = _optional_mapping_section(payload, "experiment") or {}
    preparation = _optional_mapping_section(payload, "preparation") or {}
    acquisition = _optional_mapping_section(payload, "acquisition") or {}

    polarity = _normalize_scalar_value(experiment.get("polarity"))
    user_fields: dict[str, Any] = {
        "polarity": _normalize_controlled_value("polarity", polarity) if polarity else None,
        "ionisation_source": _normalize_scalar_value(experiment.get("ionisation_source")),
        "analyzer": _normalize_scalar_value(experiment.get("analyzer")),
        "solvent": _normalize_scalar_value(preparation.get("solvent")),
        "sample_stabilization": _normalize_scalar_value(preparation.get("sample_stabilization")),
    }

    rejected: list[str] = []
    for field_name in _FORBIDDEN_EXPERIMENT_FIELDS:
        if _normalize_scalar_value(experiment.get(field_name)) is not None:
            rejected.append(f"experiment.{field_name}")
    for field_name in _FORBIDDEN_ACQUISITION_FIELDS:
        if acquisition.get(field_name) not in (None, ""):
            rejected.append(f"acquisition.{field_name}")
    return user_fields, rejected


def build_biological_file_binding(
    payload: Mapping[str, Any],
    *,
    imzml_path: str | None = None,
) -> BiologicalFileBinding | None:
    """Validate or infer the file binding between metadata and the target imzML."""
    binding_payload = payload.get("binding")
    declared_file_name: str | None = None
    if isinstance(binding_payload, Mapping):
        declared_file_name = _normalize_scalar_value(
            binding_payload.get("imzml_file_name") or binding_payload.get("imzml_basename")
        )
    if declared_file_name is None:
        declared_file_name = _normalize_scalar_value(
            payload.get("imzml_file_name") or payload.get("imzml_basename")
        )

    inferred_file_name = Path(imzml_path).name if imzml_path else None
    if declared_file_name and inferred_file_name and declared_file_name != inferred_file_name:
        raise BiologicalMetadataValidationError(
            "Biological metadata binding does not match the target imzML file name: "
            f"{declared_file_name} != {inferred_file_name}."
        )

    bound_file_name = declared_file_name or inferred_file_name
    return BiologicalFileBinding(imzml_file_name=bound_file_name) if bound_file_name else None


def build_biological_metadata_template() -> dict[str, Any]:
    """Return a JSON-serializable metadata template for upload clients."""
    return {
        "schema_version": BIOLOGICAL_METADATA_SCHEMA_VERSION,
        "sample": {
            "sample_id": "",
            "organism": "",
            "organism_part": "",
            "tissue_region": "unknown",
            "sample_type": "tissue",
            "condition": "unknown",
            "group_label": "unknown",
        },
        "experiment": {
            "polarity": "unknown",
            "ionisation_source": "unknown",
            "analyzer": "unknown",
        },
        "preparation": {
            "sample_stabilization": "unknown",
            "solvent": "unknown",
            "prep_method": "unknown",
        },
        "notes": {
            "submitter_notes": "",
        },
        "binding": {
            "imzml_file_name": "",
        },
    }


def build_instrument_metadata(
    *,
    file_fields: Mapping[str, tuple[Any, str]],
    user_fields: Mapping[str, Any] | None,
) -> InstrumentMetadata:
    """Combine authoritative file fields with user-supplied fields + provenance."""
    user_fields = user_fields or {}
    provenance: dict[str, str] = {}
    kwargs: dict[str, Any] = {}

    for name in INSTRUMENT_FILE_FIELDS:
        entry = file_fields.get(name)
        if entry is not None and entry[0] is not None:
            kwargs[name] = entry[0]
            provenance[name] = entry[1]
        else:
            provenance[name] = "default"

    for name in INSTRUMENT_USER_FIELDS:
        value = user_fields.get(name)
        if value is not None:
            kwargs[name] = value
            provenance[name] = "user"
        else:
            kwargs[name] = INSTRUMENT_USER_DEFAULTS.get(name)
            provenance[name] = "default"

    return InstrumentMetadata(field_provenance=provenance, **kwargs)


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


def normalize_numeric_value(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise BiologicalMetadataValidationError(
            f"Biological metadata numeric field could not be parsed: {value!r}."
        ) from exc


def biological_from_sidecar(data: Any) -> BiologicalMetadata | None:
    if not isinstance(data, Mapping):
        return None
    required = (
        "sample_id", "organism", "organism_part", "tissue_region",
        "sample_type", "condition", "group_label", "prep_method",
    )
    if not all(data.get(name) for name in required):
        return None

    binding = None
    binding_data = data.get("binding")
    if isinstance(binding_data, Mapping) and binding_data.get("imzml_file_name"):
        binding = BiologicalFileBinding(
            imzml_file_name=binding_data["imzml_file_name"],
            matched_by=binding_data.get("matched_by", "file_name"),
        )

    additional = data.get("additional_fields")
    return BiologicalMetadata(
        sample_id=data["sample_id"],
        organism=data["organism"],
        organism_part=data["organism_part"],
        tissue_region=data["tissue_region"],
        sample_type=data["sample_type"],
        condition=data["condition"],
        group_label=data["group_label"],
        prep_method=data["prep_method"],
        submitter_notes=data.get("submitter_notes"),
        schema_version=data.get("schema_version", BIOLOGICAL_METADATA_SCHEMA_VERSION),
        binding=binding,
        additional_fields=dict(additional) if isinstance(additional, Mapping) else {},
    )


def resolve_instrument_user_fields(
    overrides: InstrumentMetadata | Mapping[str, Any] | None,
    payload_mapping: Mapping[str, Any] | None,
    warnings: list[str],
) -> dict[str, Any]:
    if isinstance(overrides, InstrumentMetadata):
        return {name: getattr(overrides, name) for name in INSTRUMENT_USER_FIELDS}

    source = overrides if isinstance(overrides, Mapping) else payload_mapping
    if source is None:
        return {}

    user_fields, rejected = normalize_instrument_user_payload(source)
    for field_path in rejected:
        warnings.append(
            f"Ignored file-owned instrument field '{field_path}'; it is read from the imzML."
        )
    return user_fields


def _normalize_scalar_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_controlled_value(field_name: str, value: str) -> str:
    vocabulary = CONTROLLED_VOCABULARY.get(field_name)
    if not vocabulary:
        return value
    return vocabulary.get(value.casefold(), value)


def _extract_additional_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    additional_fields: dict[str, Any] = {}
    for section_name, known_fields in KNOWN_SECTION_FIELDS.items():
        section_value = payload.get(section_name)
        if isinstance(section_value, Mapping):
            extra_items = {
                str(key): value
                for key, value in section_value.items()
                if str(key) not in known_fields
            }
            if extra_items:
                additional_fields[section_name] = extra_items

    for key, value in payload.items():
        if str(key) in KNOWN_SECTION_FIELDS or str(key) == "schema_version":
            continue
        additional_fields[str(key)] = value
    return additional_fields


def _apply_defaults(canonical: dict[str, Any], defaults: Mapping[str, Any]) -> None:
    for field_name, default_value in defaults.items():
        if canonical.get(field_name) is None:
            canonical[field_name] = default_value


def _require_mapping_section(payload: Mapping[str, Any], section_name: str) -> Mapping[str, Any]:
    section_value = payload.get(section_name)
    if not isinstance(section_value, Mapping):
        raise BiologicalMetadataValidationError(
            f"Biological metadata section '{section_name}' must be a JSON object."
        )
    return section_value


def _optional_mapping_section(payload: Mapping[str, Any], section_name: str) -> Mapping[str, Any] | None:
    section_value = payload.get(section_name)
    if section_value is None:
        return None
    if not isinstance(section_value, Mapping):
        raise BiologicalMetadataValidationError(
            f"Biological metadata section '{section_name}' must be a JSON object when provided."
        )
    return section_value


def _lookup_required_value(canonical: Mapping[str, Any], dotted_name: str) -> Any:
    _, field_name = dotted_name.split(".", 1)
    return canonical.get(field_name)


def _biological_field_missing(biological: BiologicalMetadata | None, dotted_path: str) -> bool:
    if biological is None:
        return True
    _, field_name = dotted_path.split(".", 1)
    return _is_missing_value(getattr(biological, field_name, None))


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().casefold() in {"", "unknown"}
