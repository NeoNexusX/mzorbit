"""Dataclasses and shared constants for preprocessing planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Canonical apply order of the five preprocessing steps.
APPLY_ORDER: tuple[str, ...] = (
    "baseline_correction",
    "noise_reduction",
    "normalization",
    "peak_pick",
    "peak_align",
)

# The steps whose execution and parameters are data-driven and verified (Tier 1/2).
# normalization is NOT here: it has no valid data-driven acceptance metric. It is
# user-driven — OFF by default; the user chooses the method/params (never the
# model), so it is not planned as tunable nor applied automatically.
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

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_SAMPLE_SIZE = 128


@dataclass
class StepPlan:
    """Plan for one preprocessing step.

    ``metric``/``target``/``max_attempts`` are None for the fixed steps
    (peak_pick, peak_align) which run with defaults and no verification.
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
