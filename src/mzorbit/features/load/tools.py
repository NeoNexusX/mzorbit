from __future__ import annotations

import logging
from typing import Any, Mapping

from mzorbit.features.metadata.biological import build_biological_context
from mzorbit.features.metadata.instrument import build_instrument_context
from mzorbit.features.metadata.resolution import resolve_dataset_metadata
from mzorbit.data.artifacts import write_result_json

from mzorbit.data.imzml import build_dataset_summary, extract_instrument_from_imzml, open_imzml_dataset
from mzorbit.features.metadata.data import load_dataset_metadata_sidecar
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def load_imzml(
    imzml_path: str,
    *,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    metadata: Mapping[str, Any] | str | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Load only the imzML header/data index and return a compact dataset summary."""
    tool_name = "load_imzml"
    warnings: list[str] = []

    try:
        with open_imzml_dataset(
            imzml_path,
            max_threads=max_threads,
            target_locs=target_locs,
        ) as data_manager:
            file_fields = extract_instrument_from_imzml(
                data_manager, allow_inference=False, warnings=warnings
            )
            sidecar_payload = _maybe_load_sidecar(metadata, imzml_path, warnings)
            dataset_metadata = resolve_dataset_metadata(
                file_fields=file_fields,
                metadata=metadata,
                sidecar_payload=sidecar_payload,
                imzml_path=imzml_path,
                warnings=warnings,
            )
            dataset_summary = build_dataset_summary(data_manager, warnings)
            dataset_summary["biological_context"] = build_biological_context(
                dataset_metadata.biological,
                source=dataset_metadata.source,
            )
            dataset_summary["instrument_context"] = build_instrument_context(
                dataset_metadata.instrument
            )
            metrics = {
                "spectra_count": dataset_summary["coordinates"]["spectra_count"],
                "shared_mz_length": dataset_summary["shared_mz_length"],
                "occupancy_ratio": dataset_summary["occupancy"]["occupancy_ratio"],
                "biological_metadata_provided": dataset_metadata.biological is not None,
            }
            result = ToolResult.success(
                tool_name,
                "Loaded imzML header and dataset index.",
                imzml_path,
                metrics=metrics,
                details=dataset_summary,
                warnings=warnings,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("load_imzml failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to load imzML header.",
            imzml_path,
            errors=[str(exc)],
        )

    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


def _maybe_load_sidecar(
    metadata: Mapping[str, Any] | str | None,
    imzml_path: str,
    warnings: list[str],
) -> Mapping[str, Any] | None:
    if metadata is not None and metadata != "":
        return None  # inline payload takes precedence
    return load_dataset_metadata_sidecar(imzml_path, warnings)
