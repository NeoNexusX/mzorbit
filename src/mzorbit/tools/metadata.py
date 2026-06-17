from __future__ import annotations

import logging
from typing import Any, Mapping

from mzorbit.core.biology import (
    build_biological_context,
    build_biological_metadata_from_mapping,
    build_biological_metadata_template,
    build_instrument_context,
    build_instrument_metadata,
    normalize_instrument_user_payload,
)
from mzorbit.core.biology.resolution import compute_missing_fields
from mzorbit.data.metadata import (
    bio_sidecar_path,
    instrument_sidecar_path,
    resolve_dataset_metadata,
    write_dataset_sidecars,
)
from mzorbit.data.artifacts import write_result_json
from mzorbit.data.imzml import open_imzml_data_manager
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def ensure_dataset_metadata(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Check what metadata exists for one dataset and what the user must supply.

    Reads instrument facts from the imzML and biological/instrument-user fields
    from sidecars next to the dataset. Reports ``status="needs_input"`` together
    with the missing user-providable fields so the agent can ask the user, then
    persist answers with :func:`save_dataset_metadata`.
    """
    tool_name = "ensure_dataset_metadata"
    warnings: list[str] = []

    try:
        with open_imzml_data_manager(imzml_path, max_threads=max_threads) as data_manager:
            data_manager.load_head_data()
            dataset_metadata = resolve_dataset_metadata(
                data_manager=data_manager,
                allow_inference=False,
                imzml_path=imzml_path,
                use_sidecar=True,
                warnings=warnings,
            )
    except Exception as exc:  # pylint: disable=broad-except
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
            source="sidecar" if dataset_metadata.biological is not None else None,
        ),
        "instrument_context": build_instrument_context(dataset_metadata.instrument),
        "missing": missing,
        "sidecar_paths": {
            "biological": str(bio_sidecar_path(imzml_path)),
            "instrument": str(instrument_sidecar_path(imzml_path)),
        },
        "template": build_biological_metadata_template(),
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
    """Validate user-supplied metadata and persist it as sidecars next to the dataset.

    Accepts the grouped metadata schema (see ``build_biological_metadata_template``).
    File-owned instrument fields supplied by mistake are ignored with a warning;
    only biological context and user instrument fields are written.
    """
    tool_name = "save_dataset_metadata"
    warnings: list[str] = []

    try:
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be a JSON object.")
        payload = metadata
        biological = build_biological_metadata_from_mapping(payload, imzml_path=imzml_path)
        user_fields, rejected = normalize_instrument_user_payload(payload)
        for field_path in rejected:
            warnings.append(
                f"Ignored file-owned instrument field '{field_path}'; it is read from the imzML."
            )
        written = write_dataset_sidecars(
            imzml_path,
            biological=biological,
            instrument_user_fields=user_fields,
        )
    except Exception as exc:  # pylint: disable=broad-except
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
        "sidecar_paths": written,
    }
    metrics = {
        "biological_sidecar_written": "biological" in written,
        "instrument_sidecar_written": "instrument" in written,
    }
    result = ToolResult.success(
        tool_name,
        "Saved dataset metadata sidecars.",
        imzml_path,
        metrics=metrics,
        details=details,
        warnings=warnings,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
