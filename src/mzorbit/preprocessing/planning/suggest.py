"""Heuristic parameter adjustments returned on a failed attempt.

These are *suggestions*: the agent stays in the loop and may follow them,
combine them with domain knowledge, or choose its own params (Design A).
"""
from __future__ import annotations

from typing import Any

from mzorbit.preprocessing.planning.plan_types import VerifyResult


def suggest_params(step: str, verify: VerifyResult, params: dict[str, Any]) -> dict[str, Any]:
    """Return an adjusted copy of ``params`` addressing the verification shortfall."""
    updated = dict(params)

    if step == "noise_reduction":
        window = int(params.get("window", 5))
        if not verify.fidelity_ok:
            # Peaks distorted -> smooth less, or switch to a shape-preserving filter.
            updated["window"] = max(3, window - 2)
            if params.get("method") == "gaussian_numba":
                updated["method"] = "savgol_numba"
        else:
            updated["window"] = window + 2  # under-smoothed -> widen

    elif step == "baseline_correction":
        if not verify.fidelity_ok:
            # Correction ate into peaks -> gentler (wider span, smaller scale).
            updated["span"] = min(0.5, float(params.get("span", 0.1)) * 1.5)
            updated["baseline_scale"] = float(params.get("baseline_scale", 1.0)) * 0.8
        else:
            updated["niter"] = int(params.get("niter", 15)) + 10  # under-removed -> iterate more

    return updated
