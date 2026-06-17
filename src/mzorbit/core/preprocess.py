from __future__ import annotations

from typing import Any


DEFAULT_PREPROCESS_OPERATIONS: list[dict[str, Any]] = [
    {"name": "baseline_correction", "params": {"method": "locmin_numba"}},
    {"name": "noise_reduction", "params": {"method": "gaussian_numba"}},
    {"name": "normalization", "params": {"method": "tic_numba"}},
]

SUPPORTED_PREPROCESS_OPERATIONS = {
    "baseline_correction",
    "noise_reduction",
    "normalization",
    "peak_pick",
    "peak_align",
}


def normalize_preprocess_operations(
    operations: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    source = operations or DEFAULT_PREPROCESS_OPERATIONS
    normalized: list[dict[str, Any]] = []

    for item in source:
        name = str(item.get("name", "")).strip()
        params = item.get("params", {})
        if name not in SUPPORTED_PREPROCESS_OPERATIONS:
            raise ValueError(f"Unsupported preprocessing operation: {name}")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise TypeError(f"Operation params for {name} must be a dict.")
        normalized.append({"name": name, "params": dict(params)})

    return normalized


def build_preprocess_comparison(
    before_qc: dict[str, Any],
    after_qc: dict[str, Any],
) -> dict[str, Any]:
    return {
        "snr_median_before": before_qc["snr_summary"]["median"],
        "snr_median_after": after_qc["snr_summary"]["median"],
        "snr_median_delta": safe_delta(
            before_qc["snr_summary"]["median"],
            after_qc["snr_summary"]["median"],
        ),
        "tic_median_before": before_qc["tic_summary"]["median"],
        "tic_median_after": after_qc["tic_summary"]["median"],
        "tic_median_delta": safe_delta(
            before_qc["tic_summary"]["median"],
            after_qc["tic_summary"]["median"],
        ),
        "peak_count_mean_before": before_qc["peak_count_summary"]["mean"],
        "peak_count_mean_after": after_qc["peak_count_summary"]["mean"],
        "peak_count_mean_delta": safe_delta(
            before_qc["peak_count_summary"]["mean"],
            after_qc["peak_count_summary"]["mean"],
        ),
    }


def safe_delta(before_value: Any, after_value: Any) -> float | None:
    if before_value is None or after_value is None:
        return None
    return float(after_value) - float(before_value)
