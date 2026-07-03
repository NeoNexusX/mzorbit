from __future__ import annotations

import logging

from mzorbit.data.artifacts import write_result_json
from mzorbit.data.imzml import open_imzml_dataset
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def load_imzml(
    imzml_path: str,
    *,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Load the imzML dataset and confirm it loaded successfully."""
    tool_name = "load_imzml"
    warnings: list[str] = []

    try:
        with open_imzml_dataset(
            imzml_path,
            max_threads=max_threads,
            target_locs=target_locs,
        ):
            result = ToolResult.success(
                tool_name,
                "Loaded imzML dataset.",
                imzml_path,
                warnings=warnings,
            )

    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("load_imzml failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to load imzML dataset.",
            imzml_path,
            errors=[str(exc)],
        )

    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
