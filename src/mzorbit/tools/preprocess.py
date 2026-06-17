from __future__ import annotations

import logging
from typing import Any

from mzorbit.core.preprocess import (
    DEFAULT_PREPROCESS_OPERATIONS,
    build_preprocess_comparison,
    normalize_preprocess_operations,
)
from mzorbit.core.qc import build_qc_metrics
from mzorbit.data.artifacts import ensure_directory, write_result_json
from mzorbit.data.imzml import build_dataset_summary, open_imzml_data_manager, sample_qc_rows
from mzorbit.data.preprocess import persist_processed_dataset, run_massflow_preprocessor
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def run_preprocessing(
    imzml_path: str,
    *,
    operations: list[dict[str, Any]] | None = None,
    batch_size: int = 256,
    max_threads: int = 8,
    keep_order: bool = False,
    noise_method: str = "sd",
    qc_sample_size: int = 12,
    output_dir: str | None = None,
) -> ToolResult:
    """Execute a preprocessing pipeline and persist the processed imzML pair."""
    tool_name = "run_preprocessing"
    warnings: list[str] = []

    normalized_operations = normalize_preprocess_operations(operations)
    if not normalized_operations:
        return ToolResult.failure(
            tool_name,
            "No preprocessing operations were provided.",
            imzml_path,
            errors=["At least one preprocessing operation is required."],
        )

    output_root = ensure_directory(output_dir, temp_prefix="massflow_preprocess")
    processed_data_manager = None

    try:
        with open_imzml_data_manager(imzml_path, max_threads=max_threads) as data_manager:
            data_manager.load_head_data()
            before_dataset = build_dataset_summary(data_manager, warnings)
            before_samples = sample_qc_rows(
                data_manager,
                sample_size=qc_sample_size,
                noise_method=noise_method,
                top_peak_limit=5,
                warnings=warnings,
            )
            before_qc = build_qc_metrics(before_samples)

            processed_data_manager = run_massflow_preprocessor(
                data_manager,
                operations=normalized_operations,
                batch_size=batch_size,
                temp_dir=str(output_root / "staging"),
                keep_order=keep_order,
            )

        if processed_data_manager is None:
            raise RuntimeError("Preprocessor returned no output data manager.")

        try:
            after_dataset = build_dataset_summary(processed_data_manager, warnings)
            after_samples = sample_qc_rows(
                processed_data_manager,
                sample_size=qc_sample_size,
                noise_method=noise_method,
                top_peak_limit=5,
                warnings=warnings,
            )
            after_qc = build_qc_metrics(after_samples)
            persisted_artifacts = persist_processed_dataset(
                processed_data_manager,
                imzml_path=imzml_path,
                destination_dir=output_root / "processed",
            )
        finally:
            processed_data_manager.close()

        comparison = build_preprocess_comparison(before_qc, after_qc)
        metrics = {
            "operations_count": len(normalized_operations),
            "output_spectra_count": after_dataset["coordinates"]["spectra_count"],
            "snr_median_delta": comparison["snr_median_delta"],
            "tic_median_delta": comparison["tic_median_delta"],
        }
        result = ToolResult.success(
            tool_name,
            "Preprocessing pipeline completed and processed imzML was persisted.",
            imzml_path,
            artifacts=persisted_artifacts,
            metrics=metrics,
            details={
                "operations": normalized_operations,
                "before": {
                    "dataset": before_dataset,
                    "qc": before_qc,
                    "sampled_spectra": before_samples,
                },
                "after": {
                    "dataset": after_dataset,
                    "qc": after_qc,
                    "sampled_spectra": after_samples,
                },
                "comparison": comparison,
            },
            warnings=warnings,
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("run_preprocessing failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to execute preprocessing pipeline.",
            imzml_path,
            errors=[str(exc)],
            warnings=warnings,
        )

    artifact_path = write_result_json(result, str(output_root), f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


_normalize_operations = normalize_preprocess_operations
_build_preprocess_comparison = build_preprocess_comparison
