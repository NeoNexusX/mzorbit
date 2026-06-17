from __future__ import annotations

from typing import Any

from mzorbit.core.reasoning.recommender import build_recommendation_plan
from mzorbit.data.artifacts import write_result_json
from mzorbit.models.result import ToolResult
from mzorbit.tools.qc import dataset_qc_summary


def recommend_preprocessing_plan(
    imzml_path: str,
    *,
    biological_metadata: dict[str, Any] | None = None,
    biological_metadata_json: str | None = None,
    biological_metadata_path: str | None = None,
    sample_size: int = 16,
    noise_method: str = "sd",
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Recommend preprocessing operations from QC evidence."""

    tool_name = "recommend_preprocessing_plan"
    qc_result = dataset_qc_summary(
        imzml_path,
        biological_metadata=biological_metadata,
        biological_metadata_json=biological_metadata_json,
        biological_metadata_path=biological_metadata_path,
        sample_size=sample_size,
        noise_method=noise_method,
        max_threads=max_threads,
        output_dir=output_dir,
    )
    if not qc_result.ok:
        return ToolResult.failure(
            tool_name,
            "Failed to recommend preprocessing plan because QC did not complete.",
            imzml_path,
            errors=qc_result.errors,
            warnings=qc_result.warnings,
        )

    dataset_summary = qc_result.details.get("dataset", {})
    qc_metrics = qc_result.metrics
    plan = build_recommendation_plan(dataset_summary=dataset_summary, qc_metrics=qc_metrics)

    result = ToolResult.success(
        tool_name,
        "Recommended a preprocessing plan from dataset QC evidence.",
        imzml_path,
        metrics={
            "recommended_operation_count": len(plan["recommended_operations"]),
            "needs_preprocessing": bool(plan["recommended_operations"]),
            "risk_level": plan["risk_level"],
        },
        details={
            "qc": qc_result.to_dict(),
            "plan": plan,
        },
        warnings=list(qc_result.warnings),
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
