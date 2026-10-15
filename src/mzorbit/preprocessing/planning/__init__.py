"""Preprocessing planning: decide which steps to run, with what params.

Three decision tiers:
    - Tier 0 (gating): metadata-only, zero data reads — spectrum type gates which
      steps are even candidates (centroid skips baseline/noise/peak_pick).
    - Tier 1 (measure): sample the data to decide execute + initial params — the
      peak shape sets smoothing/peak-picking windows and filter tolerances, and
      under-sampled peaks switch smoothing off (see mzorbit.core.acquisition).
    - Tier 2 (verify): apply a candidate step on a sample and check it actually
      helped; the agent (or tune_step) adjusts params and retries until it passes
      or the attempt budget is spent (then it escalates to the user).

peak_pick and peak_align are fixed: data-derived params, no sampled
verification (peak_pick is metadata-gated; peak_align is skipped for input that
is already aligned). normalization and the peak-list filters
(filter_peaks_by_isotopes / _by_adducts / _by_stats) are user-driven — OFF by
default; the user picks them, each with a preview to decide on.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from mzorbit.preprocessing.planning.plan_types import (
    PreprocessingPlan,
    StepAttemptResult,
    StepPlan,
    VerifyResult,
)
from mzorbit.preprocessing.planning.planner import compute_preprocessing_plan
from mzorbit.preprocessing.planning.executor import (
    build_and_run_pipeline,
    check_step_prerequisites,
    resolve_pipeline_steps,
    run_step_attempt,
    tune_step,
)
from mzorbit.preprocessing.planning.facts import collect_facts

__all__ = [
    "PreprocessingPlan",
    "StepPlan",
    "VerifyResult",
    "StepAttemptResult",
    "compute_preprocessing_plan",
    "run_step_attempt",
    "tune_step",
    "build_and_run_pipeline",
    "resolve_pipeline_steps",
    "check_step_prerequisites",
    "collect_facts",
]
