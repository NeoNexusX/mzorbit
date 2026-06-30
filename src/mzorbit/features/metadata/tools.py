from __future__ import annotations

import logging
from typing import Any, Mapping

from mzorbit.features.metadata.biological import build_biological_context, build_biological_metadata_from_mapping
from mzorbit.features.metadata.instrument import (
    build_instrument_context,
    build_instrument_metadata,
    normalize_instrument_user_payload,
)
from mzorbit.features.metadata.resolution import (
    build_metadata_template,
    compute_missing_fields,
    resolve_dataset_metadata,
)
from mzorbit.features.metadata.data import (
    dataset_metadata_sidecar_path,
    load_dataset_metadata_sidecar,
    write_dataset_metadata_sidecar,
)
from mzorbit.data.artifacts import write_result_json
from mzorbit.data.imzml import extract_instrument_from_imzml, open_imzml_dataset
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def ensure_dataset_metadata(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Check what metadata exists for one dataset and what the user must supply."""
    tool_name = "ensure_dataset_metadata"
    warnings: list[str] = []

    try:
        with open_imzml_dataset(imzml_path, max_threads=max_threads) as data_manager:
            file_fields = extract_instrument_from_imzml(
                data_manager, allow_inference=False, warnings=warnings
            )
            sidecar_payload = load_dataset_metadata_sidecar(imzml_path, warnings)
            dataset_metadata = resolve_dataset_metadata(
                file_fields=file_fields,
                sidecar_payload=sidecar_payload,
                imzml_path=imzml_path,
                warnings=warnings,
            )
    except Exception as exc:
        logger.exception("ensure_dataset_metadata failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to inspect dataset metadata.",
            imzml_path,
            errors=[str(exc)],
        )

    missing = compute_missing_fields(dataset_metadata)
    status = "needs_input" if any(item["required"] for item in missing) else "resolved"
    details = {
        "status": status,
        "biological_context": build_biological_context(
            dataset_metadata.biological,
            source=dataset_metadata.source,
        ),
        "instrument_context": build_instrument_context(dataset_metadata.instrument),
        "missing": missing,
        "sidecar_path": str(dataset_metadata_sidecar_path(imzml_path)),
        "template": build_metadata_template(),
    }
    metrics = {
        "status": status,
        "missing_required_count": sum(1 for item in missing if item["required"]),
        "missing_total_count": len(missing),
        "biological_metadata_provided": dataset_metadata.biological is not None,
    }
    result = ToolResult.success(
        tool_name,
        "Inspected dataset metadata and reported missing user-supplied fields.",
        imzml_path,
        metrics=metrics,
        details=details,
        warnings=warnings,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


def save_dataset_metadata(
    imzml_path: str,
    *,
    metadata: Mapping[str, Any],
    output_dir: str | None = None,
) -> ToolResult:
    """Validate user-supplied metadata and persist it as one sidecar file next to the dataset."""
    tool_name = "save_dataset_metadata"
    warnings: list[str] = []

    try:
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be a JSON object.")
        bio_section = metadata.get("biological")
        if not isinstance(bio_section, Mapping):
            raise ValueError("metadata.biological must be a JSON object.")
        biological = build_biological_metadata_from_mapping(bio_section, imzml_path=imzml_path)

        instrument_section = metadata.get("instrument") or {}
        user_fields, rejected = normalize_instrument_user_payload(instrument_section)
        for field_path in rejected:
            warnings.append(
                f"Ignored file-owned instrument field '{field_path}'; it is read from the imzML."
            )
        sidecar_path = write_dataset_metadata_sidecar(
            imzml_path,
            biological=biological,
            instrument_user_fields=user_fields,
        )
    except Exception as exc:
        logger.exception("save_dataset_metadata failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to save dataset metadata.",
            imzml_path,
            errors=[str(exc)],
        )

    instrument = build_instrument_metadata(file_fields={}, user_fields=user_fields)
    details = {
        "biological_context": build_biological_context(biological, source="saved"),
        "instrument_context": build_instrument_context(instrument),
        "sidecar_path": sidecar_path,
    }
    metrics = {
        "metadata_sidecar_written": sidecar_path is not None,
    }
    result = ToolResult.success(
        tool_name,
        "Saved dataset metadata sidecar.",
        imzml_path,
        metrics=metrics,
        details=details,
        warnings=warnings,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
