from __future__ import annotations

import logging
from typing import Any

from mzorbit.core.biology.context import build_biological_context, build_instrument_context
from mzorbit.core.qc import build_qc_flags, build_qc_metrics
from mzorbit.data.artifacts import write_result_json
from mzorbit.data.imzml import (
    build_dataset_summary,
    open_imzml_data_manager,
    sample_qc_rows,
)
from mzorbit.data.metadata import resolve_dataset_metadata
from mzorbit.core.reasoning.evidence import build_statistical_evidence
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def dataset_qc_summary(
    imzml_path: str,
    *,
    sample_size: int = 16,
    noise_method: str = "sd",
    top_peak_limit: int = 5,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    biological_metadata: dict[str, Any] | None = None,
    biological_metadata_json: str | None = None,
    biological_metadata_path: str | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Run a lightweight QC pass using evenly sampled spectra."""
    tool_name = "dataset_qc_summary"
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
                allow_inference=True,
                biological_metadata=biological_metadata,
                biological_metadata_json=biological_metadata_json,
                biological_metadata_path=biological_metadata_path,
                imzml_path=imzml_path,
                warnings=warnings,
            )
            dataset_summary = build_dataset_summary(data_manager, warnings)
            biological_context = build_biological_context(
                dataset_metadata.biological,
                source=_biological_metadata_source(
                    biological_metadata=biological_metadata,
                    biological_metadata_json=biological_metadata_json,
                    biological_metadata_path=biological_metadata_path,
                ),
            )
            dataset_summary["biological_context"] = biological_context
            dataset_summary["instrument_context"] = build_instrument_context(
                dataset_metadata.instrument
            )
            sample_rows = sample_qc_rows(
                data_manager,
                sample_size=sample_size,
                noise_method=noise_method,
                top_peak_limit=top_peak_limit,
                warnings=warnings,
            )
            qc_metrics = build_qc_metrics(sample_rows)
            qc_flags = build_qc_flags(dataset_summary, qc_metrics)
            statistical_evidence = build_statistical_evidence(
                dataset_summary=dataset_summary,
                qc_metrics=qc_metrics,
                qc_flags=qc_flags,
                sampled_spectra=sample_rows,
            )
            warnings.extend(flag for flag in qc_flags if flag not in warnings)

            result = ToolResult.success(
                tool_name,
                "Generated lightweight QC summary from sampled spectra.",
                imzml_path,
                metrics=qc_metrics,
                details={
                    "dataset": dataset_summary,
                    "sampled_spectra": sample_rows,
                    "qc_flags": qc_flags,
                    "statistical_evidence": statistical_evidence,
                },
                warnings=warnings,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("dataset_qc_summary failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to generate QC summary.",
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
