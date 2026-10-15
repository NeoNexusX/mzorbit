"""Apply one preprocessing step to a verification sample.

The step is registered through MassFlow's ``PreprocessorAPI`` (the same
agent-facing surface the full pipeline uses), so the method selection and the
complete, canonical kwarg set come from the API rather than being re-specified
here. The task the API produces is then executed on the in-memory sample, so
what the planner verifies matches exactly what ``finalize`` will run.
"""
from __future__ import annotations

import inspect
from typing import Any

import numpy as np

from massflow.preprocess.api import PreprocessorAPI
from massflow.preprocess.preprocessor import Preprocessor
from mzorbit.preprocessing.planning.plan_types import SAMPLE_PREVIEW_STEPS
from mzorbit.preprocessing.planning.sampling import VerificationSample

# Steps that can be verified on a sample (the tunable, per-spectrum steps).
SAMPLE_APPLICABLE_STEPS: frozenset[str] = frozenset(
    {"baseline_correction", "noise_reduction"}
)

# API kwargs that are not tuning parameters: the backend choice, and the output
# locations finalize_preprocessing owns.
_NON_TUNING_KWARGS: frozenset[str] = frozenset({"backend", "output_path", "report_path"})


def api_default_params(step: str) -> dict[str, Any]:
    """Return ``step``'s default tuning kwargs straight from PreprocessorAPI.

    Reading the signature keeps planned defaults in sync with MassFlow instead
    of re-specifying them here.
    """
    signature = inspect.signature(getattr(PreprocessorAPI, step))
    return {
        name: param.default
        for name, param in signature.parameters.items()
        if param.kind is inspect.Parameter.KEYWORD_ONLY and name not in _NON_TUNING_KWARGS
    }


def _resolve_task_via_api(dm: Any, step: str, params: dict[str, Any]):
    """Register ``step`` through PreprocessorAPI and return its (apply_fn, kwargs).

    Building a throwaway ``Preprocessor`` (without running it) lets the API
    resolve the method and fill in its default parameters exactly as the real
    pipeline would.
    """
    registrar = Preprocessor(data_manager=dm)
    getattr(registrar, step)(**params)
    task = registrar._tasks[-1]  # noqa: SLF001 - reuse the API-built task spec
    if task.scope != "batch":
        # e.g. backend="cardinal": a whole-dataset R task that cannot run on a
        # flat in-memory sample.
        raise ValueError(
            f"{step} with backend={params.get('backend')!r} runs dataset-wide and cannot "
            "be verified on a sample; sample checks use the python backend only. Apply "
            "the cardinal backend in finalize_preprocessing."
        )
    return task.apply_fn, task.kwargs


def apply_preview_step(
    dm: Any, sample: VerificationSample, step: str, params: dict[str, Any]
) -> VerificationSample:
    """Return a new sample with any batch-scope ``step`` applied (previews included).

    peak_pick turns each spectrum into its own peak list, so the result is no
    longer on a shared axis.
    """
    if step not in SAMPLE_PREVIEW_STEPS:
        raise ValueError(f"{step!r} cannot be applied to a sample; previewable: {sorted(SAMPLE_PREVIEW_STEPS)}.")
    apply_fn, kwargs = _resolve_task_via_api(dm, step, params)
    result = apply_fn(sample.mz_data, sample.intensity, sample.lengths, **kwargs)
    lengths = np.asarray(result.lengths, dtype=np.int64)
    return VerificationSample(
        mz_data=np.asarray(result.mz_data, dtype=np.float64),
        intensity=np.asarray(result.intensity, dtype=np.float64),
        lengths=lengths,
        is_continuous=sample.is_continuous and step != "peak_pick",
    )


def apply_step_on_sample(
    dm: Any, sample: VerificationSample, step: str, params: dict[str, Any]
) -> VerificationSample:
    """Return a new sample with tunable ``step`` applied under PreprocessorAPI's resolved params."""
    if step not in SAMPLE_APPLICABLE_STEPS:
        raise ValueError(f"{step!r} is not a sample-applicable tunable step.")
    return apply_preview_step(dm, sample, step, params)
