"""Tier 2 executor (one attempt, or a self-tuning loop) and the full-dataset pipeline."""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from massflow.preprocess.preprocessor import Preprocessor
from mzorbit.core.acquisition import MAX_SMOOTHING_WINDOW, estimate_peak_shape, smoothing_window
from mzorbit.core.dataset import spectrum_type_of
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
    PER_SPECTRUM_CENTROID_STEPS,
    SHARED_AXIS_STEPS,
    StepAttemptResult,
)
from mzorbit.preprocessing.planning.verify import VERIFY

_STEP_OPTIONS = {
    "baseline_correction": ["increase niter", "widen span", "lower baseline_scale", "skip baseline"],
    "noise_reduction": ["change window (3-9)", "switch to savgol", "skip denoising"],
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


def apply_accepted_chain(dm: Any, sample, accepted_steps, current_step):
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


def _widest_safe_window(sample) -> int:
    """Widest smoothing window that keeps MIN_PEAK_RETENTION of the sample's narrowest peaks."""
    shape = estimate_peak_shape(
        sample.mz_data, sample.intensity, sample.lengths, is_continuous=sample.is_continuous
    )
    if not shape:
        return MAX_SMOOTHING_WINDOW
    return smoothing_window(shape["narrow_points_per_fwhm"], start=MAX_SMOOTHING_WINDOW)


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
    before = apply_accepted_chain(dm, sample, accepted_steps or [], step)
    after = apply_step_on_sample(dm, before, step, params)

    verify = VERIFY[step](
        before,
        after,
        target=DEFAULT_TARGETS.get(step) if target is None else target,
        fidelity_min=DEFAULT_FIDELITY.get(step),
    )

    if verify.passed:
        outcome, suggestion, question = "accepted", None, None
    else:
        suggestion = None
        if attempt < max_attempts:
            limit = _widest_safe_window(before) if step == "noise_reduction" else MAX_SMOOTHING_WINDOW
            suggestion = suggest_params(step, verify, params, max_window=limit)
        if suggestion is not None:
            outcome, question = "retry", None
        else:  # attempts spent, or nothing left to adjust in the needed direction
            outcome, question = "escalate_to_user", _build_user_question(step, verify, params)

    return StepAttemptResult(
        step=step,
        attempt=attempt,
        max_attempts=max_attempts,
        outcome=outcome,
        verify=verify,
        suggestion=suggestion,
        user_question=question,
    )


def tune_step(
    dm: Any,
    *,
    step: str,
    params: dict[str, Any],
    accepted_steps: list[dict[str, Any]] | None = None,
    max_attempts: int = 3,
    sample_size: int = 128,
    seed: int = 0,
) -> tuple[StepAttemptResult, list[dict[str, Any]]]:
    """Run attempts, following each suggestion, until accepted or the budget is spent.

    The sample and seed stay fixed, so every attempt is measured on the same
    spectra. Returns the final attempt plus a compact history of all attempts.
    """
    history: list[dict[str, Any]] = []
    current = dict(params)
    result: StepAttemptResult | None = None
    max_attempts = max(1, int(max_attempts))
    for attempt in range(1, max_attempts + 1):
        result = run_step_attempt(
            dm,
            step=step,
            params=current,
            accepted_steps=accepted_steps,
            attempt=attempt,
            max_attempts=max_attempts,
            sample_size=sample_size,
            seed=seed,
        )
        history.append({"attempt": attempt, "params": dict(current), "outcome": result.outcome, "verify": asdict(result.verify)})
        if result.outcome != "retry" or result.suggestion is None:
            break
        current = result.suggestion
    return result, history  # type: ignore[return-value] - at least one attempt ran


# ---------------------------------------------------------------------------
# Full-dataset pipeline
# ---------------------------------------------------------------------------


def default_adduct_report_path(output_path: str | Path) -> Path:
    """Audit CSV written next to the output (``x.imzML`` -> ``x.adduct_report.csv``)."""
    output = Path(output_path)
    return output.with_name(f"{output.stem}.adduct_report.csv")


def resolve_pipeline_steps(
    accepted_steps: list[dict[str, Any]],
    *,
    output_path: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate ``accepted_steps`` and return them in canonical order, plus warnings.

    Unknown step names raise instead of being dropped silently. The output
    location belongs to finalize_preprocessing, so a step-level ``output_path``
    is removed, and the adduct filter always writes its audit report.
    """
    by_step: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for entry in accepted_steps:
        if not isinstance(entry, dict) or not entry.get("step"):
            raise ValueError(f"Each accepted step must be an object with a 'step' name, got {entry!r}.")
        step = entry["step"]
        if step not in APPLY_ORDER:
            raise ValueError(f"Unknown preprocessing step {step!r}; valid steps: {list(APPLY_ORDER)}.")
        params = entry.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"params for {step} must be an object, got {type(params).__name__}.")
        params = dict(params)
        if params.pop("output_path", None) is not None:
            warnings.append(f"Ignored {step}.output_path: the output is set by finalize_preprocessing's output_path.")
        if step in by_step:
            warnings.append(f"{step} was given more than once; using the last params.")
        by_step[step] = params

    if "filter_peaks_by_adducts" in by_step:
        by_step["filter_peaks_by_adducts"].setdefault(
            "report_path", str(default_adduct_report_path(output_path))
        )
    ordered = [{"step": step, "params": by_step[step]} for step in APPLY_ORDER if step in by_step]
    return ordered, warnings


def check_step_prerequisites(
    steps: list[dict[str, Any]],
    *,
    spectrum_type: str,
    is_continuous: bool,
) -> None:
    """Reject peak filters whose required peak layout cannot exist at their position.

    Isotope filtering needs per-spectrum centroid peaks (after peak_pick, before
    peak_align); the adduct/stats filters need centroid peaks on a shared axis
    (after peak_align, or on input that is already aligned). The adduct filter
    also needs an explicit polarity.
    """
    names = {entry["step"] for entry in steps}
    centroided = spectrum_type == "centroid" or "peak_pick" in names
    aligned_input = spectrum_type == "centroid" and is_continuous
    for step in sorted(PER_SPECTRUM_CENTROID_STEPS & names):
        if not centroided:
            raise ValueError(f"{step} needs centroid peaks; include peak_pick for profile data.")
        if aligned_input:
            raise ValueError(
                f"{step} needs per-spectrum peaks, but this dataset is already aligned to a "
                "shared m/z axis; drop the step (it must run before peak_align)."
            )
    for step in sorted(SHARED_AXIS_STEPS & names):
        if not centroided:
            raise ValueError(f"{step} needs centroid peaks; include peak_pick and peak_align for profile data.")
        if not (aligned_input or "peak_align" in names):
            raise ValueError(f"{step} needs a shared aligned m/z axis; include peak_align.")
    for entry in steps:
        if entry["step"] == "filter_peaks_by_adducts" and entry["params"].get("polarity") not in ("positive", "negative"):
            raise ValueError(
                "filter_peaks_by_adducts needs polarity 'positive' or 'negative' matching the "
                "acquisition; it is not recorded in this file, so ask the user (or set_acquisition)."
            )


def _is_resource_failure(exc: BaseException) -> bool:
    """True when the pipeline failed by stalling or running out of memory."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (TimeoutError, MemoryError)):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def build_and_run_pipeline(
    dm: Any,
    accepted_steps: list[dict[str, Any]],
    *,
    output_path: str,
    batch_size: int = 256,
    pipeline_stall_timeout: float = 300.0,
    notes: list[str] | None = None,
):
    """Run the accepted steps on the whole dataset via the PreprocessorAPI chain.

    Intermediate files go to a scratch folder next to the output (same disk,
    removed afterwards). A run that stalls or runs out of memory is retried
    once with a quarter of the batch size; the retry is reported in ``notes``.
    """
    steps, _ = resolve_pipeline_steps(accepted_steps, output_path=output_path)
    check_step_prerequisites(
        steps,
        spectrum_type=spectrum_type_of(dm),
        is_continuous=bool(getattr(dm.ms.meta, "continuous", False)),
    )
    output_dir = Path(output_path).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts = [(batch_size, pipeline_stall_timeout), (max(16, batch_size // 4), pipeline_stall_timeout * 2)]
    for index, (size, stall) in enumerate(attempts):
        temp_dir = tempfile.mkdtemp(prefix=".mzorbit_tmp_", dir=output_dir)
        try:
            pp = Preprocessor(
                data_manager=dm,
                batch_size=size,
                temp_dir=temp_dir,
                output_path=output_path,
                pipeline_stall_timeout=stall,
            )
            for entry in steps:
                getattr(pp, entry["step"])(**entry["params"])
            return pp.start()
        except Exception as exc:  # pylint: disable=broad-except
            if index + 1 < len(attempts) and _is_resource_failure(exc):
                if notes is not None:
                    notes.append(
                        f"Pipeline {type(exc).__name__} at batch_size={size}; retried with "
                        f"batch_size={attempts[index + 1][0]}."
                    )
                continue
            raise
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    raise RuntimeError("unreachable")  # pragma: no cover
