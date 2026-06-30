from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from massflow.data_manager import MSDataManagerImzML
from massflow.preprocess.helper.est_noise_helper import estimator as estimate_noise
from massflow.tools.infer_spectrum_type import resolve_spectrum_type

from mzorbit.features.qc.core import build_even_sample_indices, extract_top_peaks, summarize_coordinates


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

    try:
        data_manager.create_ms_meta_mask()
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"Failed to build occupancy mask: {exc}")
        return {
            "expected_pixels": expected_pixels,
            "occupied_pixels": None,
            "occupancy_ratio": None,
        }

    mask = meta.mask
    if mask is None:
        warnings.append("Occupancy mask was not generated.")
        return {
            "expected_pixels": expected_pixels,
            "occupied_pixels": None,
            "occupancy_ratio": None,
        }

    occupied_pixels = int(np.sum(mask))
    occupancy_ratio = None
    if expected_pixels:
        occupancy_ratio = float(occupied_pixels / expected_pixels)

    return {
        "expected_pixels": expected_pixels,
        "occupied_pixels": occupied_pixels,
        "occupancy_ratio": occupancy_ratio,
    }


def sample_qc_rows(
    data_manager: MSDataManagerImzML,
    *,
    sample_size: int,
    noise_method: str,
    top_peak_limit: int,
    warnings: list[str],
) -> list[dict[str, Any]]:
    """Draw evenly-distributed sample spectra and extract per-spectrum QC metrics.

    Samples spectra across the entire dataset (not just the first N), extracts
    TIC, base peak, SNR, m/z range, and top-N peaks, then immediately clears
    each spectrum from memory to avoid blowing up RAM on large datasets.
    """
    indices = build_even_sample_indices(len(data_manager.ms), sample_size)
    sample_rows: list[dict[str, Any]] = []

    for index in indices:
        spectrum = data_manager.ms[index]
        try:
            mz_array = np.asarray(spectrum.mz_list, dtype=np.float64)
            intensity_array = np.asarray(spectrum.intensity, dtype=np.float64)
            tic = float(np.sum(intensity_array, dtype=np.float64))
            base_peak = float(np.max(intensity_array)) if intensity_array.size else 0.0
            snr_value = safe_snr(spectrum, noise_method, warnings, index)
            sample_rows.append(
                {
                    "index": int(index),
                    "coordinate": [int(spectrum.x), int(spectrum.y), int(spectrum.z)],
                    "peak_count": int(intensity_array.size),
                    "mz_min": float(np.min(mz_array)) if mz_array.size else None,
                    "mz_max": float(np.max(mz_array)) if mz_array.size else None,
                    "tic": tic,
                    "base_peak_intensity": base_peak,
                    "snr": snr_value,
                    "top_peaks": extract_top_peaks(
                        mz_array,
                        intensity_array,
                        top_peak_limit=top_peak_limit,
                    ),
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            warnings.append(f"Failed to inspect sampled spectrum {index}: {exc}")
        finally:
            spectrum.clear_data()

    return sample_rows


def safe_snr(
    spectrum: Any,
    noise_method: str,
    warnings: list[str],
    sample_index: int,
) -> float | None:
    """Calculate SNR with exception and non-finite guarding.

    Individual spectra can have pathological data (all zeros, empty arrays,
    etc.); this wraps the core SNR calculation so one bad spectrum doesn't
    crash the entire QC sampling pass.
    """
    try:
        snr_value = calculate_snr(spectrum, method=noise_method)
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"Failed to calculate SNR for sampled spectrum {sample_index}: {exc}")
        return None

    if np.isfinite(snr_value):
        return snr_value

    warnings.append(f"Sampled spectrum {sample_index} produced a non-finite SNR.")
    return None


def calculate_snr(spectrum: Any, *, method: str = "sd") -> float:
    """Single-spectrum SNR = 95th-percentile signal over mean estimated noise."""
    intensity = np.asarray(spectrum.intensity, dtype=np.float64)
    if intensity.size == 0 or not np.isfinite(intensity).any():
        raise ValueError("spectrum intensity is empty or has no finite values")

    signal_level = float(np.percentile(intensity, 95))
    noise_values = np.asarray(estimate_noise(intensity, method=method), dtype=np.float64)
    finite_noise = noise_values[np.isfinite(noise_values)]
    if finite_noise.size == 0:
        raise ValueError("noise estimate has no finite values")

    noise = float(np.mean(finite_noise))
    return float(signal_level / noise) if noise > 0 else float("inf")


def extract_instrument_from_imzml(
    data_manager: Any,
    *,
    allow_inference: bool,
    warnings: list[str] | None = None,
) -> dict[str, tuple[Any, str]]:
    """Read file-owned instrument fields from the imzML metadata."""
    warnings = warnings if warnings is not None else []
    meta = getattr(getattr(data_manager, "ms", None), "meta", None)
    if meta is None:
        return {}

    fields: dict[str, tuple[Any, str]] = {}

    spectrum_mode, spectrum_provenance = _resolve_spectrum_mode(data_manager, meta, allow_inference, warnings)
    if spectrum_mode is not None:
        fields["spectrum_mode"] = (spectrum_mode, spectrum_provenance)

    if getattr(meta, "continuous", None):
        fields["storage_mode"] = ("continuous", "imzml")
    elif getattr(meta, "processed", None):
        fields["storage_mode"] = ("processed", "imzml")

    instrument_model = getattr(meta, "instrument_model", None)
    if instrument_model:
        fields["instrument"] = (str(instrument_model), "imzml")

    pixel_x = _to_float(getattr(meta, "pixel_size_x", None))
    if pixel_x is not None:
        fields["pixel_size_x_um"] = (pixel_x, "imzml")
    pixel_y = _to_float(getattr(meta, "pixel_size_y", None))
    if pixel_y is not None:
        fields["pixel_size_y_um"] = (pixel_y, "imzml")

    fields["acquisition_mode"] = ("MSI", "imzml")
    return fields


def _resolve_spectrum_mode(
    data_manager: Any,
    meta: Any,
    allow_inference: bool,
    warnings: list[str],
) -> tuple[str | None, str]:
    """Determine spectrum mode (profile/centroid) and its provenance.

    When allow_inference is True and the imzML flags are ambiguous, delegates
    to massflow's spectrum-type inference.  Returns (mode, provenance) where
    provenance is "imzml" or "inferred".
    """
    if not allow_inference:
        return _spectrum_mode_from_flags(meta), "imzml"

    try:
        spectrum_mode = resolve_spectrum_type(data_manager)
    except Exception as exc:  # pylint: disable=broad-except
        warnings.append(f"Could not resolve spectrum type from imzML: {exc}")
        return _spectrum_mode_from_flags(meta), "imzml"

    provenance = "imzml" if _flags_decisive(meta) else "inferred"
    return spectrum_mode, provenance


def _spectrum_mode_from_flags(meta: Any) -> str | None:
    """Read spectrum mode from unambiguous imzML flags.

    Returns "profile" when only profile_spectrum is True, "centroid" when only
    centroid_spectrum is True, or None when the flags are missing or
    contradictory.
    """
    profile = getattr(meta, "profile_spectrum", None)
    centroid = getattr(meta, "centroid_spectrum", None)
    if profile is True and centroid is None:
        return "profile"
    if centroid is True and profile is None:
        return "centroid"
    return None


def _flags_decisive(meta: Any) -> bool:
    """True when the imzML flags unambiguously declare exactly one spectrum mode."""
    profile = getattr(meta, "profile_spectrum", None)
    centroid = getattr(meta, "centroid_spectrum", None)
    return (profile is True and centroid is None) or (profile is None and centroid is True)


def _to_float(value: Any) -> float | None:
    """Safely coerce a value to float, returning None on failure or empty input."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
