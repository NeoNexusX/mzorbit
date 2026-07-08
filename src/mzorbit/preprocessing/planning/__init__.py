"""Preprocessing planning: decide which of the 5 steps to run, with what params.

Three decision tiers:
    - Tier 0 (gating): metadata-only, zero data reads — spectrum type gates which
      steps are even candidates (centroid skips baseline/noise/peak_pick).
    - Tier 1 (measure): sample the data to decide execute + initial params for the
      two verifiable steps (baseline_correction, noise_reduction).
    - Tier 2 (verify): apply a candidate step on a sample and check it actually
      helped; the agent adjusts params and retries until it passes or the attempt
      budget is spent (then it escalates to the user).

peak_pick and peak_align are fixed: default params, always applied (peak_pick
metadata-gated), with no data-driven verification. normalization is user-driven —
OFF by default; the user picks the method/params (never the model or the data).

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
    run_step_attempt,
)

__all__ = [
    "PreprocessingPlan",
    "StepPlan",
    "VerifyResult",
    "StepAttemptResult",
    "compute_preprocessing_plan",
    "run_step_attempt",
    "build_and_run_pipeline",
]
