from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np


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


# -- statistical helpers -----------------------------------------------------

def build_even_sample_indices(total: int, sample_size: int) -> list[int]:
    """Pick evenly distributed sample indices without duplicates."""
    if total <= 0 or sample_size <= 0:
        return []

    if sample_size >= total:
        return list(range(total))

    raw = np.linspace(0, total - 1, num=sample_size, dtype=int)
    unique = sorted(set(int(index) for index in raw.tolist()))

    if len(unique) == sample_size:
        return unique

    seen = set(unique)
    for candidate in range(total):
        if candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
        if len(unique) == sample_size:
            break

    return sorted(unique)


def summarize_numeric(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return a compact summary for a numeric sequence."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
        }

    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
    }


def summarize_coordinates(
    coordinates: Iterable[tuple[int, int, int]],
) -> dict[str, int | float | None]:
    """Summarize a coordinate stream for agent consumption."""
    coords = list(coordinates)
    if not coords:
        return {
            "spectra_count": 0,
            "min_x": None,
            "max_x": None,
            "min_y": None,
            "max_y": None,
            "min_z": None,
            "max_z": None,
            "unique_z_count": 0,
        }

    xs = np.asarray([coord[0] for coord in coords], dtype=np.int32)
    ys = np.asarray([coord[1] for coord in coords], dtype=np.int32)
    zs = np.asarray([coord[2] for coord in coords], dtype=np.int32)
    return {
        "spectra_count": int(len(coords)),
        "min_x": int(np.min(xs)),
        "max_x": int(np.max(xs)),
        "min_y": int(np.min(ys)),
        "max_y": int(np.max(ys)),
        "min_z": int(np.min(zs)),
        "max_z": int(np.max(zs)),
        "unique_z_count": int(len(set(int(z) for z in zs.tolist()))),
    }
