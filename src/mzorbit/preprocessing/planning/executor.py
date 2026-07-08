"""Tier 2 executor (one attempt) and the final full-dataset pipeline builder."""
from __future__ import annotations

from typing import Any

from massflow.preprocess.preprocessor import Preprocessor
from mzorbit.preprocessing.planning.apply import (
    SAMPLE_APPLICABLE_STEPS,
    apply_step_on_sample,
)
from mzorbit.preprocessing.planning.sampling import load_verification_sample
from mzorbit.preprocessing.planning.suggest import suggest_params
from mzorbit.preprocessing.planning.plan_types import (
    APPLY_ORDER,
    DEFAULT_FIDELITY,
    DEFAULT_TARGETS,
    StepAttemptResult,
)
from mzorbit.preprocessing.planning.verify import VERIFY

_STEP_OPTIONS = {
    "baseline_correction": ["increase niter", "widen span", "lower baseline_scale", "skip baseline"],
    "noise_reduction": ["increase window", "switch to savgol", "relax target", "skip denoising"],
}


def _build_user_question(step: str, verify, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": (
            f"{step} did not meet its target ({verify.metric}={verify.score:.3f}, "
            f"target {verify.target}, fidelity_ok={verify.fidelity_ok}). How should we proceed?"
        ),
        "current_params": params,
        "options": _STEP_OPTIONS.get(step, ["adjust params", "relax target", "skip step"]),
    }


def _apply_accepted_chain(dm: Any, sample, accepted_steps, current_step):
    """Replay the already-accepted tunable steps (in canonical order) onto the sample."""
    accepted = {
        s["step"]: s.get("params", {})
        for s in accepted_steps
        if s.get("step") in SAMPLE_APPLICABLE_STEPS and s.get("step") != current_step
    }
    for step in APPLY_ORDER:
        if step in accepted:
            sample = apply_step_on_sample(dm, sample, step, accepted[step])
    return sample


def run_step_attempt(
    dm: Any,
    *,
    step: str,
    params: dict[str, Any],
    accepted_steps: list[dict[str, Any]] | None = None,
    attempt: int = 1,
    max_attempts: int = 3,
    sample_size: int = 128,
    seed: int = 0,
    target: float | None = None,
) -> StepAttemptResult:
    """Apply ``step`` on a sample (after the accepted chain), verify, and decide."""
    if step not in SAMPLE_APPLICABLE_STEPS:
        raise ValueError(
            f"{step!r} is fixed (default params, no verification); only "
            f"{sorted(SAMPLE_APPLICABLE_STEPS)} go through try_step."
        )

    sample = load_verification_sample(dm, sample_size=sample_size, seed=seed)
    before = _apply_accepted_chain(dm, sample, accepted_steps or [], step)
    after = apply_step_on_sample(dm, before, step, params)

    verify = VERIFY[step](
        before,
        after,
        target=DEFAULT_TARGETS.get(step) if target is None else target,
        fidelity_min=DEFAULT_FIDELITY.get(step),
    )

    if verify.passed:
        outcome, suggestion, question = "accepted", None, None
    elif attempt < max_attempts:
        outcome, suggestion, question = "retry", suggest_params(step, verify, params), None
    else:
        outcome, suggestion, question = "escalate_to_user", None, _build_user_question(step, verify, params)

    return StepAttemptResult(
        step=step,
        attempt=attempt,
        max_attempts=max_attempts,
        outcome=outcome,
        verify=verify,
        suggestion=suggestion,
        user_question=question,
    )


def build_and_run_pipeline(
    dm: Any,
    accepted_steps: list[dict[str, Any]],
    *,
    output_path: str,
    batch_size: int = 256,
    temp_dir: str = "./temp",
):
    """Run the accepted steps on the whole dataset via the PreprocessorAPI chain."""
    pp = Preprocessor(
        data_manager=dm,
        batch_size=batch_size,
        temp_dir=temp_dir,
        output_path=output_path,
    )
    accepted = {s["step"]: s.get("params", {}) for s in accepted_steps if s.get("step")}
    for step in APPLY_ORDER:
        if step in accepted:
            getattr(pp, step)(**accepted[step])
    return pp.start()
