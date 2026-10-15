"""Heuristic parameter adjustments returned on a failed attempt.

These are *suggestions*: the agent stays in the loop and may follow them,
combine them with domain knowledge, or choose its own params (Design A).
"""
from __future__ import annotations

from typing import Any

from mzorbit.core.acquisition import MAX_SMOOTHING_WINDOW
from mzorbit.preprocessing.planning.plan_types import VerifyResult

# Savitzky-Golay with polyorder 3 over 5 points keeps ~94% of a peak three
# samples wide, Gaussian window 3 ~89%: the gentlest smoother at hand.
_GENTLEST_SAVGOL = {"method": "savgol_numba", "window": 5, "polyorder": 3}


def suggest_params(
    step: str,
    verify: VerifyResult,
    params: dict[str, Any],
    *,
    max_window: int = MAX_SMOOTHING_WINDOW,
) -> dict[str, Any] | None:
    """Return an adjusted copy of ``params`` addressing the verification shortfall.

    ``max_window`` caps how far an under-smoothed noise_reduction may widen (the
    widest window that keeps the narrowest peaks' height). None means no
    adjustment is left in that direction: escalate instead of retrying.
    """
    updated = dict(params)

    if step == "noise_reduction":
        window = int(params.get("window", 5))
        method = params.get("method", "gaussian_numba")
        if not verify.fidelity_ok:
            # Peaks damaged -> smooth less: a narrower window first, then the
            # shape-preserving Savitzky-Golay filter. A savgol window below 5
            # leaves polyorder <= 1, a plain moving average, so it stops there.
            if method == "savgol_numba":
                if window <= 5:
                    return None
                updated["window"] = window - 2
            elif window > 3:
                updated["window"] = window - 2
            else:
                updated = {**updated, **_GENTLEST_SAVGOL}
        else:
            if window + 2 > min(int(max_window), MAX_SMOOTHING_WINDOW):
                return None
            updated["window"] = window + 2  # under-smoothed -> widen
        if updated.get("method") == "savgol_numba":
            # polyorder >= window - 1 fits every point exactly (an identity filter),
            # and polyorder >= window is rejected by MassFlow.
            updated["polyorder"] = max(0, min(int(updated.get("polyorder", 3)), int(updated["window"]) - 2))

    elif step == "baseline_correction":
        if not verify.fidelity_ok:
            # Correction ate into peaks -> gentler (wider span, smaller scale).
            updated["span"] = min(0.5, float(params.get("span", 0.1)) * 1.5)
            updated["baseline_scale"] = float(params.get("baseline_scale", 1.0)) * 0.8
        else:
            updated["niter"] = int(params.get("niter", 15)) + 10  # under-removed -> iterate more

    return updated
