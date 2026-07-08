"""Preprocessing planning tools: plan → try_step (verify/retry) → finalize.

Thin adapters over ``mzorbit.preprocessing.planning``. The agent drives the
retry loop (Design A): ``try_step`` runs one attempt and reports back; the agent
adjusts params and calls again until accepted or the budget escalates to the user.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mzorbit.preprocessing import (
    build_and_run_pipeline,
    compute_preprocessing_plan,
    render_baseline_previews,
    render_noise_previews,
    run_step_attempt,
)
from mzorbit.tools.visualize import render_normalization_previews

from mzorbit.core.dataset import open_dataset
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

_NORM_COMPARE_GUIDANCE = (
    "Normalization is OFF by default and the model must NOT choose it — the user "
    "decides. Show the user these three TIC images: raw (tissue-morphology "
    "reference), after tic_numba, and after rms_numba. Explain the trade-off: TIC "
    "normalization equalises total ion current, so its TIC image is ~uniform within "
    "tissue by construction; RMS normalization keeps a residual pattern; ref_numba "
    "normalizes to a chosen reference m/z. Then ask the user which to apply (or "
    "none) and with which parameters. Only after the user answers, run "
    "finalize_preprocessing: include a normalization step with the user's chosen "
    "params if they opted in, or omit normalization entirely if they chose none."
)

# Question surfaced to the user (the model relays it and must not answer it itself).
_NORM_USER_QUESTION = {
    "prompt": (
        "Normalization is off by default. Which normalization would you like to "
        "apply to this dataset?"
    ),
    "options": [
        "none — no normalization (default)",
        "tic_numba — equalise total ion current per pixel",
        "rms_numba — root-mean-square scaling per pixel",
        "ref_numba — normalize to a reference m/z (needs ref, optional ref_tolerance)",
    ],
    "params": {
        "method": "<none | tic_numba | rms_numba | ref_numba>",
        "scale": "optional float (target scale)",
        "ref": "required m/z for ref_numba",
        "ref_tolerance": "m/z window for ref_numba (default 0.1)",
    },
}


def plan_preprocessing(
    imzml_path: str,
    *,
    sample_size: int = 128,
    max_threads: int = 8,
    output_dir: str | None = None,  # noqa: ARG001 - kept for tool signature symmetry
) -> ToolResult:
    """Plan which of the 5 preprocessing steps to run, with initial params."""
    tool_name = "plan_preprocessing"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            plan = compute_preprocessing_plan(dm, sample_size=sample_size)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to plan preprocessing.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        f"Planned preprocessing for {plan.spectrum_type} data.",
        imzml_path,
        details=asdict(plan),
    )


def try_step(
    imzml_path: str,
    *,
    step: str,
    params: dict[str, Any],
    accepted_steps: list[dict[str, Any]] | None = None,
    attempt: int = 1,
    max_attempts: int = 3,
    sample_size: int = 128,
    seed: int = 0,
    max_threads: int = 8,
) -> ToolResult:
    """Apply one tunable step on a sample, verify it, and report accept/retry/escalate."""
    tool_name = "try_step"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            result = run_step_attempt(
                dm,
                step=step,
                params=params or {},
                accepted_steps=accepted_steps or [],
                attempt=attempt,
                max_attempts=max_attempts,
                sample_size=sample_size,
                seed=seed,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to run preprocessing step attempt.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        f"{step} attempt {result.attempt}/{result.max_attempts}: {result.outcome}.",
        imzml_path,
        details=asdict(result),
    )


def compare_normalization(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render raw / TIC-norm / RMS-norm TIC images for the *user* to choose from.

    Normalization is off by default; the model must present these previews and let
    the user pick the method and parameters rather than deciding autonomously.
    """
    tool_name = "compare_normalization"
    try:
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(imzml_path).resolve().parent / "normalization_preview"
        )
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            paths = render_normalization_previews(dm, out_dir, max_threads=max_threads)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to render normalization previews.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        "Rendered raw / TIC-norm / RMS-norm TIC images; ask the user to choose a "
        "normalization method (off by default) — do not decide for them.",
        imzml_path,
        details={
            "methods": ["none", "tic_numba", "rms_numba", "ref_numba"],
            "default": "none",
            "guidance": _NORM_COMPARE_GUIDANCE,
            "user_question": _NORM_USER_QUESTION,
        },
        artifacts={f"tic_{key}": str(path) for key, path in paths.items()},
    )


_BASELINE_GUIDANCE = (
    "Baseline offset is judged visually, not by a single number (the locmin baseline "
    "level is noise-sensitive and dataset-dependent, so no fixed threshold "
    "generalises). Each image overlays a sampled spectrum's raw trace (Original) and "
    "its baseline-corrected trace (Preprocessed = raw minus the estimated locmin "
    "baseline), for spectra spanning low/mid/high baseline level. FIRST inspect the "
    "images yourself and read the vertical GAP at the low-intensity floor: if the "
    "Preprocessed (green) trace sits visibly below the Original (yellow) across the "
    "floor, a real pedestal was removed -> the data has a baseline -> propose applying "
    "baseline_correction with method='locmin_numba'; if the two traces sit on top of "
    "each other at the floor (nothing removed), propose skipping. STATE your "
    "preliminary call and the visual evidence, THEN ask the user to look at the same "
    "images and confirm. If the user disagrees, the user's decision wins. Only after "
    "the user confirms, include a baseline_correction step (with method locmin_numba "
    "and the plan's default params) in finalize_preprocessing, or omit it if skipping."
)

# Question the model surfaces to the user AFTER stating its own preliminary read.
_BASELINE_USER_QUESTION = {
    "prompt": (
        "I inspected these spectra and formed a preliminary read of whether there is a "
        "baseline offset to remove. Please look at the same images and confirm or "
        "correct my call — your decision wins."
    ),
    "options": [
        "apply — remove the baseline with locmin_numba",
        "skip — no baseline correction (floor already near zero)",
    ],
}


def preview_baseline(
    imzml_path: str,
    *,
    sample_size: int = 128,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render raw+estimated-baseline spectra for the model to read, then the user to confirm.

    Baseline is not auto-decided by a numeric threshold. The model inspects these
    images, proposes apply/skip with visual evidence, and the user confirms (user
    wins). Images are saved next to the imzML.
    """
    tool_name = "preview_baseline"
    try:
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(imzml_path).resolve().parent / "baseline_preview"
        )
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            paths = render_baseline_previews(dm, out_dir, sample_size=sample_size)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to render baseline previews.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        "Rendered raw+estimated-baseline spectra next to the imzML. Inspect them, "
        "state your preliminary baseline call with the visual evidence, then ask the "
        "user to confirm (the user's decision wins).",
        imzml_path,
        details={
            "method": "locmin_numba",
            "guidance": _BASELINE_GUIDANCE,
            "user_question": _BASELINE_USER_QUESTION,
        },
        artifacts={f"spectrum_{name}": str(path) for name, path in paths.items()},
    )


_NOISE_PREVIEW_GUIDANCE = (
    "This is the VISUAL companion to the SNR-based denoising decision -- verify_noise "
    "still decides acceptance numerically; this preview does not change that. Each "
    "image overlays a sampled spectrum's raw trace (Original) and its denoised trace "
    "(Preprocessed = after gaussian smoothing), for the noisiest / typical / cleanest "
    "sampled spectra. Denoising is a LOCAL effect, so each plot is cropped to a narrow "
    "~10 m/z window around a prominent peak (a global view hides it) -- pass mz_min/"
    "mz_max to inspect a specific window, or mz_window to change the width. Inspect at "
    "this resolution that the smoothing flattens the high-frequency jitter between/on "
    "peaks WITHOUT lowering or shifting the real peak: the Preprocessed peak should "
    "keep its height and position while the surrounding wiggle gets smooth. Show the "
    "user these images alongside the SNR verdict. If the Preprocessed trace visibly "
    "clips the peak height, denoising is too aggressive -> reduce 'window' and preview "
    "again. The SNR verify stays the acceptance gate; the user may veto if the visual "
    "shows over-smoothing."
)


def preview_noise_reduction(
    imzml_path: str,
    *,
    params: dict[str, Any] | None = None,
    sample_size: int = 128,
    mz_min: float | None = None,
    mz_max: float | None = None,
    mz_window: float = 10.0,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render raw-vs-denoised spectra so the effect of noise_reduction is visible.

    Companion to the SNR-based decision (try_step / verify_noise): the numeric SNR
    verify decides acceptance; this shows what the smoothing does so over-smoothing
    can be caught by eye. Denoising is inspected locally — each plot is cropped to a
    ~10 m/z window around the tallest peak, or to an explicit ``mz_min``/``mz_max``
    range. Images are saved next to the imzML.
    """
    tool_name = "preview_noise_reduction"
    try:
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(imzml_path).resolve().parent / "noise_preview"
        )
        mz_range = (mz_min, mz_max) if (mz_min is not None and mz_max is not None) else None
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            paths = render_noise_previews(
                dm,
                out_dir,
                params=params or {},
                sample_size=sample_size,
                mz_range=mz_range,
                mz_window=mz_window,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to render denoising previews.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        "Rendered raw-vs-denoised spectra next to the imzML. Inspect them to confirm "
        "denoising cleans grass without flattening real peaks; the SNR verify remains "
        "the acceptance gate.",
        imzml_path,
        details={
            "method": (params or {}).get("method", "gaussian_numba"),
            "guidance": _NOISE_PREVIEW_GUIDANCE,
        },
        artifacts={f"spectrum_{name}": str(path) for name, path in paths.items()},
    )


def finalize_preprocessing(
    imzml_path: str,
    *,
    accepted_steps: list[dict[str, Any]],
    output_path: str,
    batch_size: int = 256,
    max_threads: int = 8,
) -> ToolResult:
    """Run the accepted steps on the whole dataset via the PreprocessorAPI chain."""
    tool_name = "finalize_preprocessing"
    if not accepted_steps:
        return ToolResult.failure(
            tool_name,
            "No accepted_steps provided; plan and verify steps first.",
            imzml_path,
            errors=["accepted_steps is required."],
        )
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            processed = build_and_run_pipeline(
                dm, accepted_steps, output_path=output_path, batch_size=batch_size
            )
            applied = [s.get("step") for s in accepted_steps if s.get("step")]
            try:
                processed.close()
            except Exception:  # pylint: disable=broad-except
                pass
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to run preprocessing pipeline.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        f"Applied {len(applied)} step(s): {', '.join(applied)}.",
        imzml_path,
        details={"applied_steps": applied},
        artifacts={"output": output_path},
    )
