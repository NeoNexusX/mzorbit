from __future__ import annotations

import logging

from mzorbit.data.artifacts import ensure_directory, write_result_json
from mzorbit.features.spatial.data import (
    collect_spatial_preview_rows,
    rasterize_coordinate_values,
    summarize_raster,
    write_spatial_preview_artifacts,
)
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def build_spatial_preview(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
    colormap: str = "magma",
) -> ToolResult:
    """Generate basic spatial preview images from one imzML dataset."""

    tool_name = "build_spatial_preview"
    output_root = ensure_directory(output_dir, temp_prefix="massflow_spatial")
    warnings: list[str] = []

    try:
        tic_rows, base_peak_rows = collect_spatial_preview_rows(
            imzml_path,
            max_threads=max_threads,
        )
        tic_image, image_meta = rasterize_coordinate_values(tic_rows)
        base_peak_image, _ = rasterize_coordinate_values(base_peak_rows)
        preview_artifacts = write_spatial_preview_artifacts(
            output_root,
            tic_image=tic_image,
            base_peak_image=base_peak_image,
            colormap=colormap,
        )

        result = ToolResult.success(
            tool_name,
            "Generated basic spatial preview images.",
            imzml_path,
            artifacts=preview_artifacts,
            metrics={
                "pixel_count": image_meta["pixel_count"],
                "image_width": image_meta["width"],
                "image_height": image_meta["height"],
                "tic_max": image_meta["max_value"],
                "tic_nonzero_pixels": image_meta["nonzero_pixels"],
            },
            details={
                "image_meta": image_meta,
                "base_peak_summary": summarize_raster(base_peak_image),
                "tic_summary": summarize_raster(tic_image),
                "recommended_next_action": (
                    "Use tic_preview.png or base_peak_preview.png to manually remove matrix/background "
                    "and then upload a PNG mask for region-restricted analysis."
                ),
            },
            warnings=warnings,
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("build_spatial_preview failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to generate spatial preview images.",
            imzml_path,
            errors=[str(exc)],
        )

    artifact_path = write_result_json(result, str(output_root), f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
