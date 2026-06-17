from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import json

from mzorbit.core.biology.resolution import (
    biological_from_sidecar,
    build_biological_metadata_from_mapping,
    build_instrument_metadata,
    resolve_instrument_user_fields,
)
from mzorbit.data.imzml import extract_instrument_from_imzml
from mzorbit.models.metadata import (
    BIOLOGICAL_METADATA_SCHEMA_VERSION,
    INSTRUMENT_METADATA_SCHEMA_VERSION,
    INSTRUMENT_USER_FIELDS,
    BiologicalMetadata,
    DatasetMetadata,
    InstrumentMetadata,
)

BIO_SIDECAR_SUFFIX = "_bio_meta.json"
INSTRUMENT_SIDECAR_SUFFIX = "_instr_meta.json"


def resolve_dataset_metadata(
    *,
    data_manager: Any | None = None,
    allow_inference: bool = False,
    biological_metadata: Mapping[str, Any] | BiologicalMetadata | None = None,
    biological_metadata_json: str | None = None,
    biological_metadata_path: str | None = None,
    instrument_user_overrides: InstrumentMetadata | Mapping[str, Any] | None = None,
    imzml_path: str | None = None,
    use_sidecar: bool = True,
    warnings: list[str] | None = None,
) -> DatasetMetadata:
    """Resolve biological + instrument metadata for one dataset."""
    warnings = warnings if warnings is not None else []

    has_explicit_bio = any(
        value not in (None, "")
        for value in (biological_metadata, biological_metadata_json, biological_metadata_path)
    )
    biological, payload_mapping = _resolve_biological(
        biological_metadata,
        biological_metadata_json,
        biological_metadata_path,
        imzml_path,
    )
    if biological is None and not has_explicit_bio and use_sidecar and imzml_path:
        biological = load_biological_sidecar(imzml_path, warnings)

    has_explicit_instrument = instrument_user_overrides is not None or payload_mapping is not None
    user_fields = resolve_instrument_user_fields(instrument_user_overrides, payload_mapping, warnings)
    if not has_explicit_instrument and use_sidecar and imzml_path:
        sidecar_user = load_instrument_sidecar(imzml_path, warnings)
        if sidecar_user is not None:
            user_fields = sidecar_user

    file_fields: dict[str, tuple[Any, str]] = {}
    if data_manager is not None:
        file_fields = extract_instrument_from_imzml(
            data_manager, allow_inference=allow_inference, warnings=warnings
        )

    instrument = build_instrument_metadata(file_fields=file_fields, user_fields=user_fields)
    return DatasetMetadata(biological=biological, instrument=instrument)


def bio_sidecar_path(imzml_path: str) -> Path:
    path = Path(imzml_path)
    return path.with_name(f"{path.stem}{BIO_SIDECAR_SUFFIX}")


def instrument_sidecar_path(imzml_path: str) -> Path:
    path = Path(imzml_path)
    return path.with_name(f"{path.stem}{INSTRUMENT_SIDECAR_SUFFIX}")


def write_dataset_sidecars(
    imzml_path: str,
    *,
    biological: BiologicalMetadata | None = None,
    instrument_user_fields: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Persist biological metadata and user instrument fields next to the dataset."""
    written: dict[str, str] = {}

    if biological is not None:
        bio_path = bio_sidecar_path(imzml_path)
        bio_path.write_text(
            json.dumps(biological.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written["biological"] = str(bio_path)

    if instrument_user_fields:
        payload = {
            name: instrument_user_fields.get(name)
            for name in INSTRUMENT_USER_FIELDS
            if instrument_user_fields.get(name) is not None
        }
        if payload:
            payload["schema_version"] = INSTRUMENT_METADATA_SCHEMA_VERSION
            instr_path = instrument_sidecar_path(imzml_path)
            instr_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            written["instrument"] = str(instr_path)

    return written


def load_biological_sidecar(imzml_path: str, warnings: list[str]) -> BiologicalMetadata | None:
    path = bio_sidecar_path(imzml_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"Could not read biological metadata sidecar {path.name}: {exc}")
        return None
    biological = biological_from_sidecar(data)
    if biological is None:
        warnings.append(f"Biological metadata sidecar {path.name} is incomplete; ignoring.")
    return biological


def load_instrument_sidecar(imzml_path: str, warnings: list[str]) -> dict[str, Any] | None:
    path = instrument_sidecar_path(imzml_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"Could not read instrument metadata sidecar {path.name}: {exc}")
        return None
    if not isinstance(data, Mapping):
        return None
    return {name: data.get(name) for name in INSTRUMENT_USER_FIELDS}


def _resolve_biological(
    biological_metadata: Mapping[str, Any] | BiologicalMetadata | None,
    biological_metadata_json: str | None,
    biological_metadata_path: str | None,
    imzml_path: str | None,
) -> tuple[BiologicalMetadata | None, Mapping[str, Any] | None]:
    provided_count = sum(
        value is not None and value != ""
        for value in (biological_metadata, biological_metadata_json, biological_metadata_path)
    )
    if provided_count > 1:
        raise ValueError(
            "Provide biological metadata through exactly one source: "
            "biological_metadata, biological_metadata_json, or biological_metadata_path."
        )

    if isinstance(biological_metadata, BiologicalMetadata):
        return biological_metadata, None
    if biological_metadata is not None:
        return (
            build_biological_metadata_from_mapping(biological_metadata, imzml_path=imzml_path),
            biological_metadata,
        )
    if biological_metadata_json:
        mapping = _parse_json(biological_metadata_json, source_name="biological_metadata_json")
        return build_biological_metadata_from_mapping(mapping, imzml_path=imzml_path), mapping
    if biological_metadata_path:
        mapping = _parse_file(biological_metadata_path)
        return build_biological_metadata_from_mapping(mapping, imzml_path=imzml_path), mapping
    return None, None


def _parse_json(raw_json: str, *, source_name: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source_name} must be valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source_name} must decode to a JSON object.")
    return payload


def _parse_file(file_path: str) -> Mapping[str, Any]:
    path = Path(file_path)
    return _parse_json(
        path.read_text(encoding="utf-8-sig"),
        source_name=f"biological metadata file {path}",
    )
