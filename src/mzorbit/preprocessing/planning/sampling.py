"""Load a small, spread-out sample of spectra for planning/verification.

The sample is a flat batch in the same shape the preprocessing helpers consume
(``mz_data``, flat ``intensity``, per-spectrum ``lengths``), so it can be fed
straight into ``FlatPreprocess`` and measured cheaply.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np


@dataclass
class VerificationSample:
    """A flat batch of sampled spectra.

    For continuous data ``mz_data`` is the single shared axis (length = each
    spectrum's length); for processed data it is the concatenated per-spectrum
    m/z values. ``intensity`` is always the concatenated flat intensity.
    """

    mz_data: np.ndarray
    intensity: np.ndarray
    lengths: np.ndarray
    is_continuous: bool


def load_verification_sample(
    dm: Any, sample_size: int = 128, seed: int = 0
) -> VerificationSample:
    """Read ``sample_size`` spread-out spectra into a flat verification sample."""
    parser = dm.parser
    n_pixels = len(parser.coordinates)
    if n_pixels == 0:
        raise ValueError("imzML parser exposed no spectra to sample.")
    count = max(1, min(int(sample_size), n_pixels))
    indices = np.unique(np.linspace(0, n_pixels - 1, count).astype(np.int64))

    is_continuous = bool(getattr(getattr(dm.ms, "meta", None), "continuous", False))
    intensity_parts: list[np.ndarray] = []
    mz_parts: list[np.ndarray] = []
    lengths: list[int] = []
    shared_mz: np.ndarray | None = None

    for idx in indices:
        mz_arr, int_arr = parser.getspectrum(int(idx))
        int_arr = np.asarray(int_arr, dtype=np.float32)
        if int_arr.size == 0:
            continue
        intensity_parts.append(int_arr)
        lengths.append(int(int_arr.size))
        if is_continuous:
            if shared_mz is None:
                shared_mz = np.asarray(mz_arr, dtype=np.float64)
        else:
            mz_parts.append(np.asarray(mz_arr, dtype=np.float64))

    if not lengths:
        raise ValueError("Sampled spectra were all empty.")

    intensity = np.concatenate(intensity_parts)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    if is_continuous:
        mz_data = shared_mz if shared_mz is not None else np.arange(lengths_arr[0], dtype=np.float64)
    else:
        mz_data = np.concatenate(mz_parts)
    return VerificationSample(mz_data, intensity, lengths_arr, is_continuous)


def iter_spectra(intensity: np.ndarray, lengths: np.ndarray) -> Iterator[np.ndarray]:
    """Yield each spectrum's intensity slice from a flat batch."""
    start = 0
    for length in lengths:
        length = int(length)
        yield intensity[start : start + length]
        start += length
