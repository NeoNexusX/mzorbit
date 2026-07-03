from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import numpy as np

from massflow.data_manager import MSDataManagerImzML


@contextmanager
def open_imzml_dataset(
    imzml_path: str,
    *,
    max_threads: int = 8,
    target_locs: tuple[tuple[int, int], tuple[int, int]] | None = None,
    load_head: bool = True,
) -> Iterator[MSDataManagerImzML]:
    """Open an imzML dataset and yield a ready-to-query MassFlow data manager.

    This is the single entry point through which mzorbit instantiates
    ``MSDataManagerImzML``; tool functions go through here so they never import
    MassFlow directly. By default the dataset header is loaded before yielding.
    """
    with MSDataManagerImzML(
        filepath=imzml_path,
        max_threads=max_threads,
        target_locs=target_locs,
    ) as data_manager:
        if load_head:
            data_manager.load_head_data()
        yield data_manager

META_FIELDS = (
    "name",
    "continuous",
    "processed",
    "centroid_spectrum",
    "profile_spectrum",
    "instrument_model",
    "ms1_spectrum",
    "msn_spectrum",
    "pixel_size_x",
    "pixel_size_y",
    "max_count_of_pixels_x",
    "max_count_of_pixels_y",
    "spectrum_count_num",
)
"""Fields read from the imzML metadata section during data ingestion."""


def build_dataset_summary(
    data_manager: MSDataManagerImzML,
    warnings: list[str],
) -> dict[str, Any]:
    """Extract a high-level summary of an imzML dataset.

    Returns a dict with metadata fields, spatial coordinate range, length of the
    shared m/z axis, and pixel occupancy stats.  This is the first thing every
    tool calls after loading a dataset — it's the "identity card" of the imzML.
    """
    meta = data_manager.ms.meta
    coordinates = summarize_coordinates(
        (int(spectrum.x), int(spectrum.y), int(spectrum.z)) for spectrum in data_manager.ms
    )
    occupancy = build_occupancy_summary(data_manager, warnings)

    meta_summary = {field: getattr(meta, field, None) for field in META_FIELDS}
    meta_summary["target_locs"] = data_manager.target_locs
    meta_summary["imzml_path"] = data_manager.imzml_filepath
    meta_summary["ibd_path"] = data_manager.ibd_filepath

    shared_mz_length = 0
    if data_manager.ms.shared_mz_list is not None:
        shared_mz_length = int(len(data_manager.ms.shared_mz_list))

    return {
        "meta": meta_summary,
        "coordinates": coordinates,
        "shared_mz_length": shared_mz_length,
        "occupancy": occupancy,
    }


def build_occupancy_summary(
    data_manager: MSDataManagerImzML,
    warnings: list[str],
) -> dict[str, float | int | None]:
    """Compute pixel occupancy: how many grid positions actually hold a spectrum.

    MassFlow builds a binary mask (1 = pixel present, 0 = empty).  This returns
    expected, occupied, and ratio.  If the mask cannot be built the occupied
    fields are None.
    """
    meta = data_manager.ms.meta
    width = int(meta.max_count_of_pixels_x) if meta.max_count_of_pixels_x else 0
    height = int(meta.max_count_of_pixels_y) if meta.max_count_of_pixels_y else 0
    expected_pixels = width * height if width and height else None

    def result(occupied_pixels: int | None) -> dict[str, float | int | None]:
        ratio = None
        if occupied_pixels is not None and expected_pixels:
            ratio = float(occupied_pixels / expected_pixels)
        return {
            "expected_pixels": expected_pixels,
            "occupied_pixels": occupied_pixels,
            "occupancy_ratio": ratio,
        }

    try:
        data_manager.create_ms_meta_mask()
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"Failed to build occupancy mask: {exc}")
        return result(None)

    if meta.mask is None:
        warnings.append("Occupancy mask was not generated.")
        return result(None)

    return result(int(np.sum(meta.mask)))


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


def sample_representative_mz_values(
    data_manager: MSDataManagerImzML,
    *,
    sample_size: int,
    top_peak_limit: int,
    max_mz_values: int,
    warnings: list[str],
) -> list[float]:
    """Sample evenly-distributed spectra and collect representative top-peak m/z values.

    Samples spectra across the entire dataset (not just the first N), keeps the
    top-N most intense peaks per spectrum, and deduplicates m/z values until
    ``max_mz_values`` is reached. Used to feed candidate m/z values into chemical
    annotation without materializing full per-spectrum statistics.
    """
    indices = _build_even_sample_indices(len(data_manager.ms), sample_size)
    values: list[float] = []
    seen: set[float] = set()

    for index in indices:
        spectrum = data_manager.ms[index]
        try:
            mz_array = np.asarray(spectrum.mz_list, dtype=np.float64)
            intensity_array = np.asarray(spectrum.intensity, dtype=np.float64)
            for mz_value in _extract_top_peak_mz_values(mz_array, intensity_array, top_peak_limit):
                if mz_value in seen:
                    continue
                seen.add(mz_value)
                values.append(mz_value)
                if len(values) >= max_mz_values:
                    return values
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Failed to inspect sampled spectrum {index}: {exc}")
        finally:
            spectrum.clear_data()

    return values


def _build_even_sample_indices(total: int, sample_size: int) -> list[int]:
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


def _extract_top_peak_mz_values(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    top_peak_limit: int,
) -> list[float]:
    """Return the m/z values of the most intense peaks, highest intensity first."""
    if top_peak_limit <= 0 or mz_array.size == 0 or intensity_array.size == 0:
        return []

    limit = min(int(top_peak_limit), int(intensity_array.size))
    top_indices = np.argsort(intensity_array)[-limit:][::-1]
    return [float(mz_array[index]) for index in top_indices.tolist()]
