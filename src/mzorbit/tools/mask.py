from __future__ import annotations

import logging

from mzorbit.core.mask import (
    binarize_mask_image,
    normalize_mask_image,
    select_coordinates_from_mask,
    summarize_selected_coordinates,
    validate_mask_shape,
)
from mzorbit.data.artifacts import ensure_directory, write_result_json
from mzorbit.data.mask import load_mask_png, write_mask_artifacts
from mzorbit.data.spatial import collect_coordinate_rows, rasterize_coordinate_values
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def apply_spatial_png_mask(
    imzml_path: str,
    mask_png_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
    threshold: float = 0.5,
    keep_mode: str = "white_foreground",
) -> ToolResult:
    """Map a PNG mask onto imzML coordinates and return the retained pixels."""

    tool_name = "apply_spatial_png_mask"
    output_root = ensure_directory(output_dir, temp_prefix="massflow_mask")

    try:
        coordinate_rows = collect_coordinate_rows(imzml_path, max_threads=max_threads)
        _, image_meta = rasterize_coordinate_values(coordinate_rows)
        mask_image = load_mask_png(mask_png_path)
        binary_mask = binarize_mask_image(mask_image, threshold=threshold, keep_mode=keep_mode)
        validate_mask_shape(binary_mask, image_meta)

        selected_coordinates = select_coordinates_from_mask(coordinate_rows, binary_mask, image_meta)
        selection_summary = summarize_selected_coordinates(selected_coordinates)
        selected_ratio = (
            float(len(selected_coordinates) / len(coordinate_rows)) if coordinate_rows else 0.0
        )

        artifacts = write_mask_artifacts(
            output_root,
            binary_mask=binary_mask,
            selected_coordinates=selected_coordinates,
            selection_summary=selection_summary,
        )

        result = ToolResult.success(
            tool_name,
            "Applied PNG mask to dataset coordinates.",
            imzml_path,
            artifacts=artifacts,
            metrics={
                "total_coordinate_count": len(coordinate_rows),
                "selected_coordinate_count": len(selected_coordinates),
                "selected_ratio": selected_ratio,
                "image_width": image_meta["width"],
                "image_height": image_meta["height"],
            },
            details={
                "mask_png_path": mask_png_path,
                "image_meta": image_meta,
                "selection_summary": selection_summary,
                "selected_coordinates_preview": selected_coordinates[:20],
                "recommended_next_action": (
                    "Use selected_coordinates_json as the ROI input for downstream key m/z extraction "
                    "and region-restricted chemical annotation."
                ),
            },
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("apply_spatial_png_mask failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to apply the PNG mask to the dataset.",
            imzml_path,
            errors=[str(exc)],
        )

    artifact_path = write_result_json(result, str(output_root), f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
_validate_mask_shape = validate_mask_shape
