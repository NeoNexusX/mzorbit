"""Apply one tunable preprocessing step to a verification sample.

The step is registered through MassFlow's ``PreprocessorAPI`` (the same
agent-facing surface the full pipeline uses), so the method selection and the
complete, canonical kwarg set come from the API rather than being re-specified
here. The task the API produces is then executed on the in-memory sample, so
what the planner verifies matches exactly what ``finalize`` will run.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from massflow.preprocess.preprocessor import Preprocessor
from mzorbit.preprocessing.planning.sampling import VerificationSample

# Steps that can be verified on a sample (the tunable, per-spectrum steps).
SAMPLE_APPLICABLE_STEPS: frozenset[str] = frozenset(
    {"baseline_correction", "noise_reduction"}
)


def _resolve_task_via_api(dm: Any, step: str, params: dict[str, Any]):
    """Register ``step`` through PreprocessorAPI and return its (apply_fn, kwargs).

    Building a throwaway ``Preprocessor`` (without running it) lets the API
    resolve the method and fill in its default parameters exactly as the real
    pipeline would.
    """
    registrar = Preprocessor(data_manager=dm)
    getattr(registrar, step)(**params)
    task = registrar._tasks[-1]  # noqa: SLF001 - reuse the API-built task spec
    return task.apply_fn, task.kwargs


def apply_step_on_sample(
    dm: Any, sample: VerificationSample, step: str, params: dict[str, Any]
) -> VerificationSample:
    """Return a new sample with ``step`` applied under PreprocessorAPI's resolved params."""
    if step not in SAMPLE_APPLICABLE_STEPS:
        raise ValueError(f"{step!r} is not a sample-applicable tunable step.")
    apply_fn, kwargs = _resolve_task_via_api(dm, step, params)
    result = apply_fn(sample.mz_data, sample.intensity, sample.lengths, **kwargs)
    return VerificationSample(
        mz_data=result.mz_data,
        intensity=np.asarray(result.intensity, dtype=np.float64),
        lengths=np.asarray(result.lengths, dtype=np.int64),
        is_continuous=sample.is_continuous,
    )
