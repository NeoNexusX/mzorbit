"""Tier 0 (metadata gate) + Tier 1 (sampled measurement) -> a full plan.

Smoothing and peak picking use MassFlow's defaults; the measured peak shape only
narrows a window the narrowest peaks are too few samples wide for (under-sampled
peaks: smallest pick window, no smoothing). The bin width or measured peak
width sets the isotope/adduct tolerances, and the ion polarity comes from the
file or its sidecar (see :mod:`mzorbit.core.acquisition`).
"""
from __future__ import annotations

from typing import Any

from mzorbit.core.acquisition import recommend_parameters
from mzorbit.core.dataset import spectrum_type_of
from mzorbit.preprocessing.planning.apply import api_default_params
from mzorbit.preprocessing.planning.facts import collect_facts
from mzorbit.preprocessing.planning.measure import measure_baseline_ratio, measure_snr
from mzorbit.preprocessing.planning.sampling import load_verification_sample
from mzorbit.preprocessing.planning.plan_types import (
    APPLY_ORDER,
    DEFAULT_EXECUTE_THRESHOLDS,
    DEFAULT_INIT_PARAMS,
    DEFAULT_MAX_ATTEMPTS,
    PreprocessingPlan,
    StepPlan,
)


def _fixed_step(
    step: str,
    execute: bool,
    reason: str,
    params: dict | None = None,
    *,
    decision: str = "auto",
    evidence: dict[str, Any] | None = None,
) -> StepPlan:
    """A non-tunable step: no sampled verification."""
    return StepPlan(
        step=step,
        execute=execute,
        params=dict(params or {}),
        reason=reason,
        decision=decision,
        evidence=dict(evidence or {}),
    )


def _sampling_evidence(facts: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "points_per_fwhm", "narrow_points_per_fwhm", "narrow_peak_mz", "peak_fwhm_ppm",
        "resolving_power", "bin_width_da", "sampling_limited",
    )
    return {key: facts[key] for key in keys if facts.get(key) is not None}


def compute_preprocessing_plan(
    dm: Any,
    *,
    imzml_path: str,
    sample_size: int = 128,
) -> PreprocessingPlan:
    """Build the ordered preprocessing plan for an imzML data manager."""
    spectrum_type = spectrum_type_of(dm)
    is_centroid = spectrum_type == "centroid"
    is_continuous = bool(getattr(dm.ms.meta, "continuous", False))
    is_aligned = is_centroid and is_continuous

    sample = load_verification_sample(dm, sample_size=sample_size)
    facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type, sample=sample)
    recs = recommend_parameters(facts)
    sampling = _sampling_evidence(facts)
    steps: dict[str, StepPlan] = {}

    # --- baseline_correction / noise_reduction (profile only) ---
    if is_centroid:
        steps["baseline_correction"] = _fixed_step(
            "baseline_correction", False, "centroid data: peaks already extracted, no baseline"
        )
        steps["noise_reduction"] = _fixed_step(
            "noise_reduction", False, "centroid data: no raw signal to denoise"
        )
    else:
        ratio = measure_baseline_ratio(sample)
        threshold = DEFAULT_EXECUTE_THRESHOLDS["baseline_correction"]
        leaning = "suggests a baseline worth removing" if ratio >= threshold else "suggests little or no baseline"
        steps["baseline_correction"] = StepPlan(
            step="baseline_correction",
            execute=False,
            params=dict(DEFAULT_INIT_PARAMS["baseline_correction"]),
            reason=(
                f"estimated baseline/peak ratio {ratio:.3f} {leaning} (threshold {threshold:g}); "
                "confirm visually with preview_baseline before applying"
            ),
            metric="baseline_to_peak_ratio",
            target=threshold,
            measured=ratio,
            decision="user",
            evidence={"baseline_to_peak_ratio": round(ratio, 4)},
        )
        snr = measure_snr(sample)
        rec = recs.get("noise_reduction")
        params = dict(DEFAULT_INIT_PARAMS["noise_reduction"])
        if rec:
            params.update(rec["params"])
        if rec and rec.get("undersampled"):
            steps["noise_reduction"] = StepPlan(
                step="noise_reduction",
                execute=False,
                params=params,
                reason=f"skip: {rec['basis']} (median SNR={snr:.1f})",
                metric="snr_gain",
                measured=snr,
                decision="auto",
                evidence={"median_snr": round(snr, 3), **sampling},
            )
        else:
            basis = f"; {rec['basis']}" if rec else ""
            steps["noise_reduction"] = StepPlan(
                step="noise_reduction",
                execute=True,  # adaptive Tier 2 verify keeps or drops it
                params=params,
                reason=f"median SNR={snr:.1f}; attempt denoising, try_step keeps or drops it{basis}",
                metric="snr_gain",
                target=None,  # adaptive: acceptance is computed from the sample at verify time
                max_attempts=DEFAULT_MAX_ATTEMPTS,
                measured=snr,
                tunable=True,
                decision="verify",
                evidence={"median_snr": round(snr, 3), **sampling},
            )

    # --- normalization (user-driven: OFF by default) ---
    steps["normalization"] = _fixed_step(
        "normalization",
        False,
        "off by default; the user selects the method and parameters "
        "(see compare_normalization), unless they asked for hands-off processing",
        params=DEFAULT_INIT_PARAMS["normalization"],
        decision="user",
    )

    # --- peak_pick (metadata-gated, data-derived window) ---
    pick_params = api_default_params("peak_pick")
    pick_basis = ""
    if "peak_pick" in recs:
        pick_params.update(recs["peak_pick"]["params"])
        pick_basis = f"; width: {recs['peak_pick']['basis']}"
    steps["peak_pick"] = _fixed_step(
        "peak_pick",
        not is_centroid,
        (
            "profile data: centroiding needed with MassFlow's defaults, keeping every candidate "
            "peak (peak_align's min_frequency and the peak filters screen noise later)" + pick_basis
        )
        if not is_centroid
        else "already centroided: skip",
        params=pick_params,
        evidence=sampling if not is_centroid else None,
    )

    # --- peak_align (skipped when the input is already on a shared axis) ---
    steps["peak_align"] = _fixed_step(
        "peak_align",
        not is_aligned,
        "already aligned: the data share one m/z axis" if is_aligned
        else "align peaks across pixels; MassFlow estimates the tolerance from the data",
        params=api_default_params("peak_align"),
    )

    # --- optional peak-list filters (user-driven: OFF by default) ---
    iso_params = {**api_default_params("filter_peaks_by_isotopes"), **recs["filter_peaks_by_isotopes"]["params"]}
    steps["filter_peaks_by_isotopes"] = _fixed_step(
        "filter_peaks_by_isotopes",
        False,
        "not applicable: data is already on a shared aligned m/z axis, and isotope "
        "filtering needs per-spectrum centroid peaks (after peak_pick, before peak_align)"
        if is_aligned
        else "optional, off by default: keeps the monoisotopic peak of each isotope cluster "
        f"per spectrum (after peak_pick, before peak_align); tolerance: {recs['filter_peaks_by_isotopes']['basis']}",
        params=iso_params,
        decision="user",
        evidence=sampling,
    )
    adduct_params = {**api_default_params("filter_peaks_by_adducts"), **recs["filter_peaks_by_adducts"]["params"]}
    if facts.get("polarity") not in ("positive", "negative"):
        adduct_params["polarity"] = None  # never present the API's "positive" default as a decision
    polarity_note = (
        f"polarity {facts['polarity']} ({facts.get('polarity_source')})"
        if adduct_params.get("polarity")
        else "polarity unknown: ask the user"
    )
    steps["filter_peaks_by_adducts"] = _fixed_step(
        "filter_peaks_by_adducts",
        False,
        "optional, off by default: CAMERA-style adduct redundancy reduction on the aligned "
        f"m/z axis; preview with preview_adduct_filter first; {polarity_note}; tolerance: "
        f"{recs['filter_peaks_by_adducts']['basis']}",
        params=adduct_params,
        decision="user",
        evidence=sampling,
    )
    steps["filter_peaks_by_stats"] = _fixed_step(
        "filter_peaks_by_stats",
        False,
        "optional, off by default: drops aligned peaks by detection count/frequency or "
        "intensity; preview with preview_peak_filter to choose thresholds",
        params=api_default_params("filter_peaks_by_stats"),
        decision="user",
    )

    ordered = [steps[name] for name in APPLY_ORDER]
    context = {
        "spectrum_type": spectrum_type,
        "n_spectra": len(dm.parser.coordinates),
        "n_spectra_sampled": int(sample.lengths.size),
        "is_continuous": is_continuous,
        "is_aligned": is_aligned,
        "acquisition": facts,
        "notes": list(getattr(dm, "mzorbit_notes", [])),
    }
    return PreprocessingPlan(spectrum_type=spectrum_type, context=context, steps=ordered)
