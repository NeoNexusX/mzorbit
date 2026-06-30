from __future__ import annotations

from typing import Any


def build_instrument_context(metadata: InstrumentMetadata | None) -> dict[str, Any]:
    """Build an agent-friendly context object from instrument metadata."""
    if metadata is None:
        return {
            "provided": False,
            "schema_version": None,
            "file": None,
            "user": None,
            "provenance": {},
        }

    return {
        "provided": True,
        "schema_version": metadata.schema_version,
        "file": {
            "instrument": metadata.instrument,
            "acquisition_mode": metadata.acquisition_mode,
            "spectrum_mode": metadata.spectrum_mode,
            "storage_mode": metadata.storage_mode,
            "pixel_size_x_um": metadata.pixel_size_x_um,
            "pixel_size_y_um": metadata.pixel_size_y_um,
        },
        "user": {
            "polarity": metadata.polarity,
            "ionisation_source": metadata.ionisation_source,
            "analyzer": metadata.analyzer,
            "solvent": metadata.solvent,
            "sample_stabilization": metadata.sample_stabilization,
        },
        "provenance": dict(metadata.field_provenance),
    }

# -- instrument resolution (merged from core/instrument/resolution.py) --

from typing import Any, Mapping

from mzorbit.features.metadata.models import (
    CONTROLLED_VOCABULARY_INST,
    INSTRUMENT_FILE_FIELDS,
    INSTRUMENT_USER_DEFAULTS,
    INSTRUMENT_USER_FIELDS,
    InstrumentMetadata,
    InstrumentMetadataValidationError,
)


def normalize_instrument_user_payload(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Extract user-settable instrument fields from the flat 'instrument' mapping."""
    if not isinstance(payload, Mapping):
        raise InstrumentMetadataValidationError("Instrument metadata payload must be a mapping.")

    polarity = _normalize_scalar_value(payload.get("polarity"))
    user_fields: dict[str, Any] = {
        "polarity": _normalize_controlled_value("polarity", polarity) if polarity else None,
        "ionisation_source": _normalize_scalar_value(payload.get("ionisation_source")),
        "analyzer": _normalize_scalar_value(payload.get("analyzer")),
        "solvent": _normalize_scalar_value(payload.get("solvent")),
        "sample_stabilization": _normalize_scalar_value(payload.get("sample_stabilization")),
    }

    rejected = [
        f"instrument.{field_name}"
        for field_name in INSTRUMENT_FILE_FIELDS
        if payload.get(field_name) not in (None, "")
    ]
    return user_fields, rejected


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


def build_instrument_user_template() -> dict[str, Any]:
    """Return a JSON-serializable instrument (user-settable fields only) template."""
    return dict(INSTRUMENT_USER_DEFAULTS)


def _normalize_scalar_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_controlled_value(field_name: str, value: str) -> str:
    vocabulary = CONTROLLED_VOCABULARY_INST.get(field_name)
    if not vocabulary:
        return value
    return vocabulary.get(value.casefold(), value)
