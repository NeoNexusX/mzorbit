from __future__ import annotations

from dataclasses import asdict
from typing import Any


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

# -- biological resolution (merged from core/biological/resolution.py) --

from pathlib import Path
from typing import Any, Mapping

from mzorbit.features.metadata.models import (
    BIOLOGICAL_METADATA_DEFAULTS,
    CONTROLLED_VOCABULARY,
    KNOWN_SECTION_FIELDS,
    REQUIRED_BIOLOGICAL_FIELDS,
    REQUIRED_TOP_LEVEL_SECTIONS,
    BiologicalFileBinding,
    BiologicalMetadata,
    BiologicalMetadataValidationError,
)


def build_biological_metadata_from_mapping(
    payload: Mapping[str, Any],
    *,
    imzml_path: str | None = None,
) -> BiologicalMetadata:
    """Parse, validate, and construct BiologicalMetadata from a raw 'biological' mapping."""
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

    inferred_file_name = Path(imzml_path).name if imzml_path else None
    if declared_file_name and inferred_file_name and declared_file_name != inferred_file_name:
        raise BiologicalMetadataValidationError(
            "Biological metadata binding does not match the target imzML file name: "
            f"{declared_file_name} != {inferred_file_name}."
        )

    bound_file_name = declared_file_name or inferred_file_name
    return BiologicalFileBinding(imzml_file_name=bound_file_name) if bound_file_name else None


def build_biological_metadata_template() -> dict[str, Any]:
    """Return a JSON-serializable biological metadata template for upload clients."""
    return {
        "sample": {
            "sample_id": "",
            "organism": "",
            "organism_part": "",
            "tissue_region": "unknown",
            "sample_type": "tissue",
            "condition": "unknown",
            "group_label": "unknown",
        },
        "preparation": {
            "prep_method": "unknown",
        },
        "notes": {
            "submitter_notes": "",
        },
        "binding": {
            "imzml_file_name": "",
        },
    }


def biological_metadata_to_payload(metadata: BiologicalMetadata) -> dict[str, Any]:
    """Serialize BiologicalMetadata back into the grouped wire schema (for sidecar writes)."""
    payload: dict[str, Any] = {
        "sample": {
            "sample_id": metadata.sample_id,
            "organism": metadata.organism,
            "organism_part": metadata.organism_part,
            "tissue_region": metadata.tissue_region,
            "sample_type": metadata.sample_type,
            "condition": metadata.condition,
            "group_label": metadata.group_label,
        },
        "preparation": {"prep_method": metadata.prep_method},
        "binding": {"imzml_file_name": metadata.binding.imzml_file_name} if metadata.binding else {},
    }
    if metadata.submitter_notes:
        payload["notes"] = {"submitter_notes": metadata.submitter_notes}

    for section_name, extra_fields in metadata.additional_fields.items():
        if section_name in payload and isinstance(extra_fields, Mapping):
            payload[section_name].update(extra_fields)
        else:
            payload[section_name] = extra_fields
    return payload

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
