"""Dataset profiling tools — spatial layout and mass-axis characteristics.

Thin agent-facing adapters: open the dataset, delegate the numeric work to
``mzorbit.analysis``, and wrap the resulting dataclass in a
``ToolResult``. No statistics are cached; every call recomputes.
"""
from __future__ import annotations

import logging
from dataclasses import asdict

from mzorbit.analysis import (
    compute_mass_axis_profile,
    compute_spatial_profile,
)

from mzorbit.core.dataset import open_dataset
from mzorbit.core.result import ToolResult, write_result_json

logger = logging.getLogger(__name__)


def profile_spatial(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Profile the spatial layout: image shape, occupancy, extent, bounding box."""
    tool_name = "profile_spatial"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            profile = compute_spatial_profile(dm)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to compute spatial profile.",
            imzml_path,
            errors=[str(exc)],
        )

    result = ToolResult.success(
        tool_name,
        "Computed the spatial layout profile.",
        imzml_path,
        details=asdict(profile),
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


def profile_mass_axis(
    imzml_path: str,
    *,
    sample_size: int = 100,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Profile the m/z axis: range, spacing, uniformity and sampling density."""
    tool_name = "profile_mass_axis"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            profile = compute_mass_axis_profile(dm, sample_size=sample_size)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to compute mass-axis profile.",
            imzml_path,
            errors=[str(exc)],
        )

    result = ToolResult.success(
        tool_name,
        "Computed the mass-axis profile.",
        imzml_path,
        details=asdict(profile),
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
