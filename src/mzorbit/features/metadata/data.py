from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from mzorbit.features.metadata.models import BiologicalMetadata

DATASET_METADATA_SCHEMA_VERSION = "1.0"
META_SIDECAR_SUFFIX = "_meta.json"


def dataset_metadata_sidecar_path(imzml_path: str) -> Path:
    path = Path(imzml_path)
    return path.with_name(f"{path.stem}{META_SIDECAR_SUFFIX}")


def write_dataset_metadata_sidecar(
    imzml_path: str,
    *,
    biological: BiologicalMetadata | None = None,
    instrument_user_fields: Mapping[str, Any] | None = None,
) -> str | None:
    from mzorbit.features.metadata.biological import biological_metadata_to_payload
    payload: dict[str, Any] = {}
    if biological is not None:
        payload["biological"] = biological_metadata_to_payload(biological)
    if instrument_user_fields:
        instrument_payload = {name: value for name, value in instrument_user_fields.items() if value is not None}
        if instrument_payload:
            payload["instrument"] = instrument_payload
    if not payload:
        return None
    payload["schema_version"] = DATASET_METADATA_SCHEMA_VERSION
    path = dataset_metadata_sidecar_path(imzml_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_dataset_metadata_sidecar(
    imzml_path: str,
    warnings: list[str],
) -> Mapping[str, Any] | None:
    path = dataset_metadata_sidecar_path(imzml_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"Could not read metadata sidecar {path.name}: {exc}")
        return None
    if not isinstance(data, Mapping):
        warnings.append(f"Metadata sidecar {path.name} must contain a JSON object; ignoring.")
        return None
    return data
