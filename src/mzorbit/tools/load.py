from __future__ import annotations

import logging
from typing import Any

from mzorbit.core.biology.context import build_biological_context, build_instrument_context
from mzorbit.data.artifacts import write_result_json
from mzorbit.data.imzml import build_dataset_summary, open_imzml_data_manager
from mzorbit.data.metadata import resolve_dataset_metadata
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def load_imzml(
    imzml_path: str,
    *,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    biological_metadata: dict[str, Any] | None = None,
    biological_metadata_json: str | None = None,
    biological_metadata_path: str | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Load only the imzML header/data index and return a compact dataset summary."""
    tool_name = "load_imzml"
    warnings: list[str] = []

    try:
        with open_imzml_data_manager(
            imzml_path,
            target_locs=target_locs,
            max_threads=max_threads,
        ) as data_manager:
            data_manager.load_head_data()
            dataset_metadata = resolve_dataset_metadata(
                data_manager=data_manager,
                allow_inference=False,
                biological_metadata=biological_metadata,
                biological_metadata_json=biological_metadata_json,
                biological_metadata_path=biological_metadata_path,
                imzml_path=imzml_path,
                warnings=warnings,
            )
            dataset_summary = build_dataset_summary(data_manager, warnings)
            dataset_summary["biological_context"] = build_biological_context(
                dataset_metadata.biological,
                source=_biological_metadata_source(
                    biological_metadata=biological_metadata,
                    biological_metadata_json=biological_metadata_json,
                    biological_metadata_path=biological_metadata_path,
                ),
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


def _biological_metadata_source(
    *,
    biological_metadata: dict[str, Any] | None,
    biological_metadata_json: str | None,
    biological_metadata_path: str | None,
) -> str | None:
    if biological_metadata is not None:
        return "object"
    if biological_metadata_json:
        return "json"
    if biological_metadata_path:
        return "file"
    return None
