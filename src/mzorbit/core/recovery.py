"""Turn exceptions into failures an agent can act on.

Each failure carries ``details.error_type`` and, when the cause is recognisable,
``details.recovery``: the concrete next step (re-run with other inputs, ask the
user for a fact, fall back to another backend) instead of a bare stack trace.
"""
from __future__ import annotations

import logging

from mzorbit.core.dataset import DatasetError
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

# (phrases in the lower-cased error, recovery hint); first match wins, so the
# specific rules come before the general ones.
_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("polarity",), "Ask the user for the ion polarity (positive/negative), record it with "
     "set_acquisition, and call again."),
    (("processed + centroided", "per-spectrum peaks"), "Isotope filtering needs per-spectrum centroid "
     "peaks: run it in the same finalize_preprocessing call as peak_pick, before peak_align, on the "
     "unaligned input."),
    (("shared m/z axis", "run peak_align", "needs aligned", "continuous data", "only applicable to continuous"),
     "This step needs aligned centroid data: run finalize_preprocessing with peak_pick (profile data) "
     "and peak_align, then use that output."),
    (("sorted in ascending",), "Spectra have unsorted m/z values; re-export the dataset from the vendor "
     "software, or ask the user how it was converted."),
    (("rpy2", "cardinal", "r environment", "rscript"), "The cardinal backend needs R with Cardinal "
     "(docs/en/r_environment_setup.md); use the default python backend instead."),
    (("no progress", "stall", "timed out", "timeout"), "The pipeline stalled; retry with a smaller "
     "batch_size or fewer max_threads."),
    (("memory",), "Out of memory: lower sample_size, batch_size or max_threads."),
    (("n_clusters",), "n_clusters must be between 1 and 20."),
)


def recovery_hint(exc: BaseException) -> str | None:
    """Return the recovery step for a recognisable failure, else None."""
    if isinstance(exc, MemoryError):
        return "Out of memory: lower sample_size, batch_size or max_threads."
    text = str(exc).lower()
    for needles, hint in _HINTS:
        if any(needle in text for needle in needles):
            return hint
    if isinstance(exc, FileNotFoundError):
        return "Check the path: the .imzML and its .ibd must sit together with the same base name."
    return None


def failure_from_exception(
    tool_name: str,
    message: str,
    input_path: str | None,
    exc: BaseException,
    *,
    warnings: list[str] | None = None,
) -> ToolResult:
    """Build a failure result (logging unexpected errors with their traceback)."""
    details = {"error_type": type(exc).__name__}
    if isinstance(exc, DatasetError):
        message = str(exc)  # already says what is wrong and how to fix it
    else:
        logger.exception("%s failed for %s", tool_name, input_path)
        hint = recovery_hint(exc)
        if hint:
            details["recovery"] = hint
    return ToolResult.failure(
        tool_name, message, input_path, errors=[str(exc)], warnings=warnings, details=details
    )
