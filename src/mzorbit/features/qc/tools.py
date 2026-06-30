from __future__ import annotations

import logging
from typing import Any

from mzorbit.features.metadata.biological import build_biological_context
from mzorbit.features.metadata.instrument import build_instrument_context
from mzorbit.features.qc.core import build_qc_flags, build_qc_metrics
from mzorbit.data.artifacts import write_result_json

from mzorbit.data.imzml import (
    build_dataset_summary,
    extract_instrument_from_imzml,
    open_imzml_dataset,
    sample_qc_rows,
)
from mzorbit.features.metadata.data import load_dataset_metadata_sidecar
from mzorbit.features.metadata.resolution import resolve_dataset_metadata
from mzorbit.features.reasoning.evidence import build_statistical_evidence
from mzorbit.models.result import ToolResult

logger = logging.getLogger(__name__)


def dataset_qc_summary(
    imzml_path: str,
    *,
    sample_size: int = 16,
    noise_method: str = "sd",
    top_peak_limit: int = 5,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    metadata: dict[str, Any] | str | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Run a lightweight QC pass using evenly sampled spectra."""
    tool_name = "dataset_qc_summary"
    warnings: list[str] = []

    try:
        with open_imzml_dataset(
            imzml_path,
            max_threads=max_threads,
            target_locs=target_locs,
        ) as data_manager:
            file_fields = extract_instrument_from_imzml(
                data_manager, allow_inference=True, warnings=warnings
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
            biological_context = build_biological_context(
                dataset_metadata.biological,
                source=dataset_metadata.source,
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


def _maybe_load_sidecar(
    metadata: dict[str, Any] | str | None,
    imzml_path: str,
    warnings: list[str],
) -> dict[str, Any] | None:
    if metadata is not None and metadata != "":
        return None  # inline payload takes precedence
    return load_dataset_metadata_sidecar(imzml_path, warnings)
