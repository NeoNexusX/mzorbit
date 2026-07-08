"""Tier 0 (metadata gate) + Tier 1 (sampled measurement) -> a full plan."""
from __future__ import annotations

from typing import Any

from massflow.tools.infer_spectrum_type import resolve_spectrum_type
from mzorbit.preprocessing.planning.measure import measure_snr
from mzorbit.preprocessing.planning.sampling import load_verification_sample
from mzorbit.preprocessing.planning.plan_types import (
    APPLY_ORDER,
    DEFAULT_INIT_PARAMS,
    DEFAULT_MAX_ATTEMPTS,
    PreprocessingPlan,
    StepPlan,
)


def _fixed_step(
    step: str, execute: bool, reason: str, params: dict | None = None
) -> StepPlan:
    """A non-tunable step: default params, no verification."""
    return StepPlan(step=step, execute=execute, params=dict(params or {}), reason=reason)


def compute_preprocessing_plan(
    dm: Any,
    *,
    sample_size: int = 128,
) -> PreprocessingPlan:
    """Build the ordered preprocessing plan for an imzML data manager."""
    spectrum_type = resolve_spectrum_type(dm)
    is_centroid = spectrum_type == "centroid"

    # A sample is only needed to measure baseline/noise on profile data;
    # centroid data is decided entirely from metadata (zero data reads).
    sample = None if is_centroid else load_verification_sample(dm, sample_size=sample_size)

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
        # Baseline is judged visually, not by a numeric gate: preview_baseline
        # renders spectra, the model reads them and proposes a call, and the user
        # confirms (user decides). Off in the plan until that confirmation.
        steps["baseline_correction"] = _fixed_step(
            "baseline_correction",
            False,
            "pending visual review via preview_baseline (model proposes, user confirms) "
            "— not gated by a numeric threshold",
            params=DEFAULT_INIT_PARAMS["baseline_correction"],
        )
        snr = measure_snr(sample)
        steps["noise_reduction"] = StepPlan(
            step="noise_reduction",
            execute=True,  # always attempt on profile data; adaptive Tier 2 verify decides retention
            params=dict(DEFAULT_INIT_PARAMS["noise_reduction"]),
            reason=f"median SNR={snr:.1f}; attempt denoising, adaptive verify keeps or drops it",
            metric="snr_gain",
            target=None,  # adaptive: acceptance is computed from the sample at verify time
            max_attempts=DEFAULT_MAX_ATTEMPTS,
            measured=snr,
            tunable=True,
        )

    # --- normalization (user-driven: OFF by default) ---
    # The model must not decide normalization autonomously. It is off unless the
    # user explicitly chooses a method/params (surfaced via compare_normalization);
    # only then is it added to accepted_steps for finalize_preprocessing.
    steps["normalization"] = _fixed_step(
        "normalization",
        False,
        "off by default; the user selects the method and parameters "
        "(see compare_normalization) — the model must not decide this",
        params=DEFAULT_INIT_PARAMS["normalization"],
    )

    # --- peak_pick (metadata-gated, default params) ---
    steps["peak_pick"] = _fixed_step(
        "peak_pick",
        not is_centroid,
        "profile data: centroiding needed" if not is_centroid else "already centroided: skip",
    )

    # --- peak_align (always run with defaults) ---
    steps["peak_align"] = _fixed_step(
        "peak_align", True, "align peaks across pixels with default reference/tolerance"
    )

    ordered = [steps[name] for name in APPLY_ORDER]
    context = {
        "spectrum_type": spectrum_type,
        "n_spectra_sampled": 0 if sample is None else int(sample.lengths.size),
        "is_continuous": None if sample is None else sample.is_continuous,
    }
    return PreprocessingPlan(spectrum_type=spectrum_type, context=context, steps=ordered)
