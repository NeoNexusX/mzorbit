"""Dataclasses and shared constants for preprocessing planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from mzorbit.core.acquisition import MIN_PEAK_RETENTION

# Canonical apply order; mirrors MassFlow's pipeline planner (_OPERATION_ORDER),
# which re-sorts registered tasks into this order anyway. The first five are the
# core steps; the three filter_peaks_* steps are optional peak-list curation.
APPLY_ORDER: tuple[str, ...] = (
    "baseline_correction",
    "noise_reduction",
    "normalization",
    "peak_pick",
    "filter_peaks_by_isotopes",
    "peak_align",
    "filter_peaks_by_adducts",
    "filter_peaks_by_stats",
)

# Steps that need per-spectrum (processed) centroid peaks: MassFlow rejects a
# shared m/z axis here, so they run after peak_pick and before peak_align.
PER_SPECTRUM_CENTROID_STEPS: frozenset[str] = frozenset({"filter_peaks_by_isotopes"})

# Steps that need a shared (aligned, continuous) m/z axis: after peak_align.
SHARED_AXIS_STEPS: frozenset[str] = frozenset({"filter_peaks_by_adducts", "filter_peaks_by_stats"})

# Batch-scope steps that can be applied to an in-memory sample for previews.
SAMPLE_PREVIEW_STEPS: frozenset[str] = frozenset(
    {"baseline_correction", "noise_reduction", "normalization", "peak_pick"}
)

# The steps whose execution and parameters are data-driven and verified (Tier 1/2).
# normalization is NOT here: it has no valid data-driven acceptance metric. It is
# user-driven — OFF by default; the user chooses the method/params (the model only
# when the user asked for hands-off processing), so it is not planned as tunable
# nor applied automatically.
TUNABLE_STEPS: tuple[str, ...] = ("baseline_correction", "noise_reduction")

# Steps skipped entirely when the data is already centroided.
SKIP_IF_CENTROID: frozenset[str] = frozenset(
    {"baseline_correction", "noise_reduction", "peak_pick"}
)

# Initial parameters (aligned 1:1 with PreprocessorAPI signatures).
# normalization is only a *suggested* method for when the user opts in; it is not
# applied by default (execute=False in the plan) — the user picks method/params.
DEFAULT_INIT_PARAMS: dict[str, dict[str, Any]] = {
    "baseline_correction": {"method": "locmin_numba", "span": 0.1, "niter": 15, "width": 5},
    "noise_reduction": {"method": "gaussian_numba", "window": 5},
    "normalization": {"method": "rms_numba"},
}

# Tier 1 execute thresholds: run the step only if the measured signal crosses these.
# noise_reduction has no fixed gate: on profile data it is always attempted and
# the adaptive Tier 2 verify decides whether to keep it.
DEFAULT_EXECUTE_THRESHOLDS: dict[str, float] = {
    "baseline_correction": 0.1,   # baseline/signal ratio above this -> worth correcting
}

# Tier 2 acceptance targets for the verify step.
# noise_reduction is absent: its acceptance is computed adaptively from the
# sample's own per-pixel distributions (see VERIFY_* constants below).
DEFAULT_TARGETS: dict[str, float] = {
    "baseline_correction": 0.5,   # floor reduced by >= 50%
}

# Fidelity guards: the step must not damage the peaks it is supposed to preserve.
DEFAULT_FIDELITY: dict[str, float] = {
    "baseline_correction": 0.95,  # peak-height retention
}

# Adaptive Tier 2 verify for noise_reduction. These are distribution *shape*
# parameters (robustness bands), not per-dataset quality levels, so they hold
# across datasets and replace the old fixed 1.3x gain / 0.98 fidelity numbers.
#   - Net benefit: per-pixel (SNR gain x peak retention) must exceed 1.0 for a
#     robust majority of pixels, i.e. noise must drop faster than signal
#     (real denoising) rather than everything blurring together.
#   - Fidelity: the lower tail of per-pixel peak retention must stay within a
#     robust band of the median retention, tolerating uniform attenuation while
#     rejecting genuine (outlier) peak destruction.
VERIFY_NET_BENEFIT_QUANTILE: float = 25.0    # net benefit must hold for >= 75% of pixels
VERIFY_FIDELITY_TAIL_QUANTILE: float = 10.0  # inspect the lower 10% of retention
# Band width in robust sigmas: est_noise_numba._mad_numba returns 1.4826*MAD,
# so the fidelity floor is median_retention - K*(robust sigma).
VERIFY_FIDELITY_MAD_K: float = 4.0
# Uniform attenuation is tolerated only down to this median peak-height
# retention. Smoothing that keeps less broadens the peaks by more than ~18%, so
# small or closely spaced neighbours merge (e.g. Gaussian window 5 kept ~84% of
# peaks four samples wide, and ~35% of peaks one bin wide).
VERIFY_MIN_MEDIAN_RETENTION: float = MIN_PEAK_RETENTION

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_SAMPLE_SIZE = 128


@dataclass
class StepPlan:
    """Plan for one preprocessing step.

    ``metric``/``target``/``max_attempts`` are None for the fixed steps
    (peak_pick, peak_align, the peak filters) which have no sampled verification.
    ``decision`` says who settles the step: ``auto`` (the plan's call stands),
    ``verify`` (try_step decides), or ``user`` (normalization, filters, and the
    visual baseline review). ``evidence`` holds the numbers behind ``reason``.
    """

    step: str
    execute: bool
    params: dict[str, Any]
    reason: str
    metric: Optional[str] = None
    target: Optional[float] = None
    max_attempts: Optional[int] = None
    measured: Optional[float] = None
    tunable: bool = False
    decision: str = "auto"
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessingPlan:
    """Full ordered plan produced by Tier 0 + Tier 1."""

    spectrum_type: str
    context: dict[str, Any]
    steps: list[StepPlan]
    apply_order: list[str] = field(default_factory=lambda: list(APPLY_ORDER))


@dataclass
class VerifyResult:
    """Outcome of verifying one applied step on a sample."""

    passed: bool
    metric: str
    before: float
    after: float
    score: float
    target: float
    fidelity_ok: bool
    note: str


@dataclass
class StepAttemptResult:
    """Result of one try_step attempt (one apply + verify on a sample)."""

    step: str
    attempt: int
    max_attempts: int
    outcome: str  # accepted | retry | escalate_to_user
    verify: VerifyResult
    suggestion: Optional[dict[str, Any]] = None
    user_question: Optional[dict[str, Any]] = None
