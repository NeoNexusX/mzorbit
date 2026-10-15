"""Mass-axis profiling for imzML datasets.

Characterises the m/z axis: acquired range, sampling interval, uniformity,
and sampling density. Continuous data is read from its single shared axis;
processed data is summarised from a spread-out sample of spectra.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from mzorbit.analysis.models import MassAxisProfile

_UNIFORM_SPREAD_TOL = 1e-3


def _representation(meta: Any) -> Optional[str]:
    """Return the spectrum representation from metadata presence flags."""
    if getattr(meta, "centroid_spectrum", None) is not None:
        return "centroid"
    if getattr(meta, "profile_spectrum", None) is not None:
        return "profile"
    return None


def _spacing_stats(diffs: np.ndarray) -> tuple[float, bool]:
    """Return (median Δm/z, is_uniform) for a set of consecutive differences."""
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return 0.0, False
    median = float(np.median(diffs))
    if median <= 0:
        return median, False
    spread = (float(diffs.max()) - float(diffs.min())) / median
    return median, bool(spread < _UNIFORM_SPREAD_TOL)


def _sample_indices(n_pixels: int, sample_size: int) -> np.ndarray:
    """Return spread-out spectrum indices covering the dataset."""
    count = max(1, min(int(sample_size), n_pixels))
    return np.unique(np.linspace(0, n_pixels - 1, count).astype(np.int64))


def compute_mass_axis_profile(dm: Any, sample_size: int = 100) -> MassAxisProfile:
    """Compute the m/z-axis profile for an imzML data manager.

    Continuous datasets are characterised from their single shared axis;
    processed datasets are summarised across up to sample_size spectra.
    """
    meta = getattr(getattr(dm, "ms", None), "meta", None)
    is_continuous = getattr(meta, "continuous", None)
    is_continuous = None if is_continuous is None else bool(is_continuous)
    representation = _representation(meta)

    parser = dm.parser
    n_pixels = len(parser.coordinates)
    if n_pixels == 0:
        raise ValueError("imzML parser exposed no spectra.")

    # Read a spread-out sample once: it gives the axes (processed data), the
    # sortedness MassFlow's pipeline requires, and how many spectra are empty.
    indices = _sample_indices(n_pixels, sample_size)
    mz_min = np.inf
    mz_max = -np.inf
    all_diffs: list[np.ndarray] = []
    lengths: list[int] = []
    sorted_ok = True
    empty = 0
    for idx in indices:
        mz_raw, intensity = parser.getspectrum(int(idx))
        mz_arr = np.asarray(mz_raw, dtype=np.float64)
        if mz_arr.size == 0 or not np.any(np.asarray(intensity) > 0):
            empty += 1
        if mz_arr.size == 0:
            continue
        diffs = np.diff(mz_arr)
        sorted_ok = sorted_ok and bool(np.all(diffs >= 0))
        mz_min = min(mz_min, float(mz_arr.min()))
        mz_max = max(mz_max, float(mz_arr.max()))
        lengths.append(int(mz_arr.size))
        if mz_arr.size > 1:
            all_diffs.append(diffs)

    if not lengths:
        raise ValueError("Sampled spectra were all empty.")

    if is_continuous:
        mz_axis = np.asarray(parser.getspectrum(0)[0], dtype=np.float64)
        spacing_median, uniform = _spacing_stats(np.diff(mz_axis))
        span = float(mz_axis.max()) - float(mz_axis.min())
        return MassAxisProfile(
            axis_kind="shared_profile",
            is_continuous=True,
            representation=representation,
            mz_min=float(mz_axis.min()),
            mz_max=float(mz_axis.max()),
            n_mz_bins=int(mz_axis.size),
            mz_spacing_median=spacing_median,
            mz_spacing_uniform=uniform,
            sampling_density=(mz_axis.size / span) if span > 0 else 0.0,
            n_spectra_sampled=len(indices),
            mz_sorted=sorted_ok,
            points_per_spectrum_median=float(mz_axis.size),
            empty_spectra_sampled=empty,
        )

    diffs = np.concatenate(all_diffs) if all_diffs else np.zeros(0)
    spacing_median, uniform = _spacing_stats(diffs)
    span = mz_max - mz_min
    median_length = float(np.median(lengths))
    return MassAxisProfile(
        axis_kind="per_spectrum",
        is_continuous=False if is_continuous is None else is_continuous,
        representation=representation,
        mz_min=float(mz_min),
        mz_max=float(mz_max),
        n_mz_bins=None,
        mz_spacing_median=spacing_median,
        mz_spacing_uniform=uniform,
        sampling_density=(median_length / span) if span > 0 else 0.0,
        n_spectra_sampled=len(lengths),
        mz_sorted=sorted_ok,
        points_per_spectrum_median=median_length,
        empty_spectra_sampled=empty,
    )
