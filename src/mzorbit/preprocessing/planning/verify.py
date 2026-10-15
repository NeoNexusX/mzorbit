"""Tier 2 verification: did a step actually help, without damaging the peaks?

Each verifier compares a ``before`` and ``after`` sample and returns a
:class:`VerifyResult` carrying both an improvement score and a fidelity guard.
"""
from __future__ import annotations

import numpy as np

from mzorbit.preprocessing.planning.measure import (
    per_spectrum_floor,
    per_spectrum_max,
    per_spectrum_snr,
)
from mzorbit.preprocessing.planning.sampling import VerificationSample
from mzorbit.preprocessing.planning.plan_types import (
    VERIFY_FIDELITY_MAD_K,
    VERIFY_FIDELITY_TAIL_QUANTILE,
    VERIFY_MIN_MEDIAN_RETENTION,
    VERIFY_NET_BENEFIT_QUANTILE,
    VerifyResult,
)
from massflow.preprocess.numba.est_noise_numba import (
    _mad_numba,
    _nanmedian_numba,
    _nanquantile_numba,
)

_EPS = 1e-12


def _peak_retention_pixels(
    before: VerificationSample, after: VerificationSample
) -> np.ndarray:
    """Per-spectrum peak-height retention (after/before), aligned per pixel."""
    before_max = per_spectrum_max(before)
    after_max = per_spectrum_max(after)
    n = min(before_max.size, after_max.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    return after_max[:n] / np.maximum(before_max[:n], _EPS)


def _peak_retention(before: VerificationSample, after: VerificationSample) -> float:
    """Median per-spectrum peak-height retention (after/before)."""
    ratio = _peak_retention_pixels(before, after)
    return float(_nanmedian_numba(ratio)) if ratio.size else 0.0


def verify_baseline(
    before: VerificationSample,
    after: VerificationSample,
    *,
    target: float,
    fidelity_min: float,
) -> VerifyResult:
    floor_before = float(_nanmedian_numba(per_spectrum_floor(before)))
    floor_after = float(_nanmedian_numba(per_spectrum_floor(after)))
    score = 1.0 - floor_after / max(floor_before, _EPS)  # fraction of floor removed
    retention = _peak_retention(before, after)
    fidelity_ok = retention >= fidelity_min
    passed = score >= target and fidelity_ok
    return VerifyResult(
        passed=passed,
        metric="baseline_floor_reduction",
        before=floor_before,
        after=floor_after,
        score=score,
        target=target,
        fidelity_ok=fidelity_ok,
        note=f"floor reduced {score:.0%}, peak retention {retention:.3f}",
    )


def verify_noise(
    before: VerificationSample,
    after: VerificationSample,
    *,
    target: float | None = None,
    fidelity_min: float | None = None,
) -> VerifyResult:
    """Adaptive acceptance for denoising.

    ``target`` / ``fidelity_min`` are ignored: rather than fixed cutoffs, the
    decision is derived from the sample's own per-pixel distributions.

    * Net benefit: per-pixel ``SNR gain x peak retention`` must exceed 1.0 for a
      robust majority of pixels -- noise must drop faster than signal is
      attenuated (real denoising) rather than everything blurring together.
    * Fidelity: the lower tail of per-pixel retention must stay within a robust
      band of the median, tolerating uniform attenuation while rejecting the
      outlier peak destruction that over-smoothing produces. Uniform attenuation
      itself is bounded by ``VERIFY_MIN_MEDIAN_RETENTION``: a window wider than
      the peaks lowers every peak alike, which the band alone cannot see.
    """
    snr_b = per_spectrum_snr(before)
    snr_a = per_spectrum_snr(after)
    retention = _peak_retention_pixels(before, after)

    n = min(snr_b.size, snr_a.size, retention.size)
    b, a, ret = snr_b[:n], snr_a[:n], retention[:n]
    valid = np.isfinite(b) & np.isfinite(a) & np.isfinite(ret) & (b > _EPS)
    gains = a[valid] / b[valid]
    ret_valid = ret[valid]

    # --- adaptive improvement bar (net benefit, no fixed gain target) ---
    net_benefit = gains * ret_valid
    q_low_benefit = (
        float(_nanquantile_numba(net_benefit, VERIFY_NET_BENEFIT_QUANTILE / 100.0))
        if net_benefit.size
        else 0.0
    )
    improved = q_low_benefit > 1.0

    # --- adaptive fidelity guard (uniform attenuation ok, destruction not) ---
    ret_median = float(_nanmedian_numba(ret_valid)) if ret_valid.size else 0.0
    ret_tail = (
        float(_nanquantile_numba(ret_valid, VERIFY_FIDELITY_TAIL_QUANTILE / 100.0))
        if ret_valid.size
        else 0.0
    )
    # _mad_numba returns 1.4826*MAD (a robust sigma), so the band is K robust sigmas.
    fidelity_floor = ret_median - VERIFY_FIDELITY_MAD_K * _mad_numba(ret_valid)
    uniform_ok = ret_median >= VERIFY_MIN_MEDIAN_RETENTION
    fidelity_ok = ret_tail >= fidelity_floor and uniform_ok

    passed = improved and fidelity_ok

    snr_before = float(_nanmedian_numba(b)) if np.isfinite(b).any() else 0.0
    snr_after = float(_nanmedian_numba(a)) if np.isfinite(a).any() else 0.0
    median_gain = float(_nanmedian_numba(gains)) if gains.size else 0.0
    return VerifyResult(
        passed=passed,
        metric="snr_gain",
        before=snr_before,
        after=snr_after,
        score=median_gain,
        target=1.0,  # adaptive pivot: net benefit must clear 1.0 for a robust majority
        fidelity_ok=fidelity_ok,
        note=(
            f"SNR {snr_before:.1f}->{snr_after:.1f} (median {median_gain:.2f}x); "
            f"net-benefit P{VERIFY_NET_BENEFIT_QUANTILE:.0f}={q_low_benefit:.2f}; "
            f"retention med={ret_median:.3f} tail={ret_tail:.3f} floor={fidelity_floor:.3f}"
            + ("" if uniform_ok else f" (median below {VERIFY_MIN_MEDIAN_RETENTION:g}: peaks broadened)")
        ),
    )


VERIFY = {
    "baseline_correction": verify_baseline,
    "noise_reduction": verify_noise,
}
