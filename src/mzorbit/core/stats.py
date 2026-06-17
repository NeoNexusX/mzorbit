from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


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
