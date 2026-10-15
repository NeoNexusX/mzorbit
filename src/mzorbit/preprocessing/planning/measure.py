"""Cheap per-sample measurements that drive Tier 1 (execute?) and Tier 2 (verify).

All operate on a :class:`VerificationSample` and reuse MassFlow's own baseline
and noise estimators (the same backends the pipeline applies) so the planning
numbers match what the actual steps would do.
"""
from __future__ import annotations

import numpy as np

from massflow.preprocess.helper.baseline_correction_helper import baseline_corrector
from massflow.preprocess.helper.est_noise_helper import estimator
from massflow.preprocess.numba.est_noise_numba import (
    _nanmedian_numba,
    _nanquantile_numba,
)
from massflow.tools.funs import lengths_to_offsets
from mzorbit.preprocessing.planning.sampling import VerificationSample, iter_spectra
from mzorbit.preprocessing.planning.plan_types import DEFAULT_INIT_PARAMS

_EPS = 1e-12


def per_spectrum_max(sample: VerificationSample) -> np.ndarray:
    """Peak height (max intensity) per spectrum."""
    return np.array(
        [float(s.max()) if s.size else 0.0 for s in iter_spectra(sample.intensity, sample.lengths)]
    )


def per_spectrum_floor(sample: VerificationSample, percentile: float = 10.0) -> np.ndarray:
    """Low-intensity floor (a percentile) per spectrum — a baseline outcome proxy."""
    q = percentile / 100.0
    return np.array(
        [
            _nanquantile_numba(np.asarray(s, dtype=np.float64), q) if s.size else 0.0
            for s in iter_spectra(sample.intensity, sample.lengths)
        ]
    )


def per_spectrum_noise(sample: VerificationSample) -> np.ndarray:
    """Per-spectrum noise level from MassFlow's estimator in a single batched call.

    ``estimate_flat_numba(nbins=1)`` fills every spectrum's segment with that
    spectrum's scalar noise, so we read one value per segment via
    :func:`lengths_to_offsets`. Same estimator (and defaults) MassFlow's SNR
    uses, but computed for the whole sample at once instead of one dispatch per
    spectrum. Aligned 1:1 with the sample's spectra (``NaN`` for empty ones).
    """
    intensity = np.asarray(sample.intensity, dtype=np.float64)
    lengths = np.asarray(sample.lengths, dtype=np.int64)
    noise = np.full(lengths.size, np.nan, dtype=np.float64)
    if intensity.size == 0 or lengths.size == 0:
        return noise
    noise_flat = np.asarray(
        estimator(
            intensity=intensity,
            lengths=lengths,
            method="sd",
            nbins=1,
            denoise_method="gaussian_numba",
        ),
        dtype=np.float64,
    )
    offsets = lengths_to_offsets(lengths)
    for i in range(lengths.size):
        if lengths[i] > 0:
            noise[i] = noise_flat[offsets[i]]
    return noise


def per_spectrum_snr(sample: VerificationSample) -> np.ndarray:
    """Per-spectrum SNR aligned 1:1 with the sample's spectra (``NaN`` if undefined).

    Same definition as :func:`massflow.tools.snr.calculate_snr_details`
    (95th-percentile signal over the noise-estimator level), but the noise term
    comes from one batched :func:`per_spectrum_noise` call rather than a
    per-spectrum estimator dispatch, so ``before``/``after`` samples can be
    paired per pixel without the per-spectrum overhead.

    MassFlow's noise estimator has no positive floor, so a flat (e.g. all-zero)
    spectrum yields 0/0: that is left ``NaN`` (undefined) rather than ``inf``.
    A positive signal over zero noise is ``inf``.
    """
    noise = per_spectrum_noise(sample)
    snrs = np.full(noise.size, np.nan, dtype=np.float64)
    for i, s in enumerate(iter_spectra(sample.intensity, sample.lengths)):
        n = noise[i]
        if s.size == 0 or not np.isfinite(s).any() or not np.isfinite(n):
            continue
        signal = _nanquantile_numba(np.asarray(s, dtype=np.float64), 0.95)
        if n > 0:
            snrs[i] = signal / n
        elif signal > 0:
            snrs[i] = np.inf
    return snrs


# --- Tier 1 signals ---------------------------------------------------------


def measure_baseline_ratio(sample: VerificationSample) -> float:
    """Median per-spectrum baseline/peak ratio using MassFlow's baseline estimator.

    Runs the same estimator the baseline_correction step applies (with the
    step's default params) on the sample and measures how tall the *estimated*
    baseline sits under each spectrum's peak. Replaces the old 10th-percentile
    floor proxy so the Tier 1 decision reflects the baseline the step would
    actually remove.
    """
    intensity = np.asarray(sample.intensity, dtype=np.float64)
    lengths = np.asarray(sample.lengths, dtype=np.int64)
    if intensity.size == 0 or lengths.size == 0:
        return 0.0
    _, baseline = baseline_corrector(
        intensity,
        lengths=lengths,
        return_baseline=True,
        **DEFAULT_INIT_PARAMS["baseline_correction"],
    )
    baseline = np.asarray(baseline, dtype=np.float64)
    offsets = lengths_to_offsets(lengths)
    peaks = per_spectrum_max(sample)
    ratios = np.full(lengths.size, np.nan, dtype=np.float64)
    for i in range(lengths.size):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b > a:
            ratios[i] = _nanmedian_numba(baseline[a:b]) / max(float(peaks[i]), _EPS)
    ratio = float(_nanmedian_numba(ratios))
    return ratio if np.isfinite(ratio) else 0.0


def measure_snr(sample: VerificationSample) -> float:
    """Median finite per-spectrum SNR (see :func:`per_spectrum_snr`)."""
    snrs = per_spectrum_snr(sample)
    finite = snrs[np.isfinite(snrs)]
    if finite.size == 0:
        return 0.0
    snr = float(_nanmedian_numba(finite))
    return snr if np.isfinite(snr) else 0.0
