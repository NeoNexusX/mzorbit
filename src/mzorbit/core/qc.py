from __future__ import annotations

from typing import Any

import numpy as np

from mzorbit.core.stats import summarize_numeric


def build_qc_metrics(sample_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tic_values = [float(row["tic"]) for row in sample_rows]
    base_peak_values = [float(row["base_peak_intensity"]) for row in sample_rows]
    peak_counts = [float(row["peak_count"]) for row in sample_rows]
    snr_values = [float(row["snr"]) for row in sample_rows if row["snr"] is not None]

    return {
        "sampled_spectra_count": len(sample_rows),
        "tic_summary": summarize_numeric(tic_values),
        "base_peak_summary": summarize_numeric(base_peak_values),
        "peak_count_summary": summarize_numeric(peak_counts),
        "snr_summary": summarize_numeric(snr_values),
    }


def build_qc_flags(
    dataset_summary: dict[str, Any],
    qc_metrics: dict[str, Any],
) -> list[str]:
    flags: list[str] = []
    occupancy_ratio = dataset_summary["occupancy"]["occupancy_ratio"]
    snr_median = qc_metrics["snr_summary"]["median"]
    peak_count_mean = qc_metrics["peak_count_summary"]["mean"]

    if occupancy_ratio is not None and occupancy_ratio < 0.1:
        flags.append("Occupancy ratio is low; verify ROI or sparse sampling assumptions.")
    if snr_median is not None and snr_median < 3.0:
        flags.append("Sampled median SNR is low; denoising or baseline correction may be needed.")
    if peak_count_mean is not None and peak_count_mean < 50:
        flags.append("Sampled spectra appear short; confirm centroid/processed data expectations.")

    return flags


def extract_top_peaks(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    *,
    top_peak_limit: int,
) -> list[dict[str, float]]:
    if top_peak_limit <= 0 or mz_array.size == 0 or intensity_array.size == 0:
        return []

    limit = min(int(top_peak_limit), int(intensity_array.size))
    top_indices = np.argsort(intensity_array)[-limit:][::-1]
    peaks: list[dict[str, float]] = []
    for peak_index in top_indices.tolist():
        peaks.append(
            {
                "mz": float(mz_array[peak_index]),
                "intensity": float(intensity_array[peak_index]),
            }
        )
    return peaks
