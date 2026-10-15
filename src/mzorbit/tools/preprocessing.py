"""Preprocessing tools: plan → preview / try_step → finalize, plus the filter previews.

Thin adapters over ``mzorbit.preprocessing``. Parameters left unset are filled
from the dataset's measured acquisition facts (peak sampling, bin width,
polarity; see ``mzorbit.core.acquisition``) and every result says where each
value came from. The agent drives the retry loop (Design A) — or lets
``try_step(auto_tune=True)`` follow the suggestions itself — and the previews
show each decision's effect so the model can propose and the user decide.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mzorbit.core.acquisition import INHERITABLE_KEYS, recommend_parameters
from mzorbit.core.cache import inherit_into
from mzorbit.core.dataset import ensure_spectra, open_dataset, spectrum_type_of
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult
from mzorbit.preprocessing import (
    build_and_run_pipeline,
    check_step_prerequisites,
    collect_facts,
    compute_preprocessing_plan,
    render_adduct_filter_preview,
    render_baseline_previews,
    render_noise_previews,
    render_normalization_previews,
    render_peak_filter_preview,
    render_peak_pick_previews,
    resolve_pipeline_steps,
    run_step_attempt,
    summarize_adduct_result,
    summarize_peak_filter,
    tune_step,
)
from mzorbit.preprocessing.planning.apply import api_default_params
from mzorbit.preprocessing.planning.measure import measure_baseline_ratio
from mzorbit.preprocessing.planning.plan_types import DEFAULT_EXECUTE_THRESHOLDS, SKIP_IF_CENTROID
from mzorbit.preprocessing.planning.sampling import load_verification_sample


def _notes(dm: Any) -> list[str]:
    return list(getattr(dm, "mzorbit_notes", []))


def _out_dir(imzml_path: str, output_dir: str | None, name: str) -> Path:
    return Path(output_dir) if output_dir else Path(imzml_path).resolve().parent / name


def _not_applicable(tool_name: str, imzml_path: str, why: str, notes: list[str]) -> ToolResult:
    return ToolResult.success(tool_name, why, imzml_path, details={"applicable": False}, warnings=notes)


# ---------------------------------------------------------------------------
# Plan and verify
# ---------------------------------------------------------------------------


def plan_preprocessing(
    imzml_path: str,
    *,
    sample_size: int = 128,
    max_threads: int = 8,
    output_dir: str | None = None,  # noqa: ARG001 - kept for tool signature symmetry
) -> ToolResult:
    """Plan the preprocessing chain with data-derived params and say who decides each step."""
    tool_name = "plan_preprocessing"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            plan = compute_preprocessing_plan(dm, imzml_path=imzml_path, sample_size=sample_size)
            notes = _notes(dm)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to plan preprocessing.", imzml_path, exc)

    details = asdict(plan)
    auto = [s for s in plan.steps if s.execute and s.decision == "auto"]
    verify = [s for s in plan.steps if s.execute and s.decision == "verify"]
    user = [s for s in plan.steps if s.decision == "user" and "not applicable" not in s.reason]
    details["auto_steps"] = [{"step": s.step, "params": s.params} for s in auto]
    details["verify_steps"] = [{"step": s.step, "params": s.params} for s in verify]
    details["user_decisions"] = [{"step": s.step, "reason": s.reason} for s in user]
    message = (
        f"Planned preprocessing for {plan.spectrum_type} data. Run as planned: "
        f"{', '.join(s.step for s in auto) or 'nothing'}. Verify with try_step: "
        f"{', '.join(s.step for s in verify) or 'nothing'}. Decide with previews: "
        f"{', '.join(s.step for s in user) or 'nothing'}."
    )
    return ToolResult.success(tool_name, message, imzml_path, details=details, warnings=notes)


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
    auto_tune: bool = False,
    max_threads: int = 8,
) -> ToolResult:
    """Apply one tunable step on a sample, verify it, and report accept/retry/escalate.

    With ``auto_tune`` the tool follows its own suggestions until a parameter
    set is accepted or the attempt budget is spent, and returns the history.
    """
    tool_name = "try_step"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = _notes(dm)
            if auto_tune:
                result, history = tune_step(
                    dm,
                    step=step,
                    params=params or {},
                    accepted_steps=accepted_steps or [],
                    max_attempts=max_attempts,
                    sample_size=sample_size,
                    seed=seed,
                )
            else:
                history = None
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
        return failure_from_exception(tool_name, "Failed to run preprocessing step attempt.", imzml_path, exc)

    details = asdict(result)
    final_params = history[-1]["params"] if history else (params or {})
    if history:
        details["history"] = history
    if result.outcome == "accepted":
        details["accepted_step"] = {"step": step, "params": final_params}
    tuned = f" after {len(history)} auto-tuned attempt(s)" if history else ""
    return ToolResult.success(
        tool_name,
        f"{step} attempt {result.attempt}/{result.max_attempts}: {result.outcome}{tuned}.",
        imzml_path,
        details=details,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Visual decisions: normalization, baseline, noise, peak picking
# ---------------------------------------------------------------------------

_NORM_COMPARE_GUIDANCE = (
    "Normalization is OFF by default and is the user's choice: do not pick it yourself "
    "unless the user asked for hands-off processing (then choose, and report the choice "
    "with its evidence and how to change it). Show the user these three TIC images: "
    "raw (tissue-morphology reference), after tic_numba, and after rms_numba. Explain "
    "the trade-off: TIC normalization equalises total ion current, so its TIC image is "
    "~uniform within tissue by construction; RMS normalization keeps a residual pattern; ref_numba "
    "normalizes to a chosen reference m/z. details.uniformity gives each image's "
    "coefficient of variation within the acquired region (cv) for the same comparison "
    "in numbers. Then ask the user which to apply (or none) and with which parameters. "
    "Only after the decision, run finalize_preprocessing: include a normalization "
    "step with the chosen params, or omit normalization entirely for none."
)

# Question surfaced to the user (the model relays it; it answers it only in hands-off processing).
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


def compare_normalization(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render raw / TIC-norm / RMS-norm TIC images for the *user* to choose from.

    Normalization is off by default and the user's choice; the model presents these
    previews and lets the user pick the method and parameters, deciding itself only
    when the user asked for hands-off processing.
    """
    tool_name = "compare_normalization"
    try:
        out_dir = _out_dir(imzml_path, output_dir, "normalization_preview")
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            paths, uniformity = render_normalization_previews(dm, out_dir, max_threads=max_threads)
            notes = _notes(dm)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render normalization previews.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        "Rendered raw / TIC-norm / RMS-norm TIC images; ask the user to choose a "
        "normalization method (off by default) — decide only if they asked for hands-off processing.",
        imzml_path,
        details={
            "methods": ["none", "tic_numba", "rms_numba", "ref_numba"],
            "default": "none",
            "uniformity": uniformity,
            "guidance": _NORM_COMPARE_GUIDANCE,
            "user_question": _NORM_USER_QUESTION,
        },
        artifacts={f"tic_{key}": str(path) for key, path in paths.items()},
        warnings=notes,
    )


_BASELINE_GUIDANCE = (
    "Baseline offset is judged visually, supported by one number. Each image overlays "
    "a sampled spectrum's raw trace (Original) and its baseline-corrected trace "
    "(Preprocessed = raw minus the estimated locmin baseline), for spectra spanning "
    "low/mid/high baseline level. Read the vertical GAP at the low-intensity floor: if "
    "the Preprocessed (green) trace sits visibly below the Original (yellow) across the "
    "floor, a real pedestal was removed -> propose applying baseline_correction with "
    "method='locmin_numba'; if the traces sit on top of each other at the floor, propose "
    "skipping. details.baseline_to_peak_ratio is the median estimated-baseline height "
    "relative to each spectrum's tallest peak; it supports but does not replace the "
    "visual call (the locmin level is noise-sensitive). STATE your preliminary call and "
    "the evidence, THEN ask the user to confirm; the user's decision wins (in hands-off "
    "processing your call stands: report it with the evidence). Only after the decision, "
    "include a baseline_correction step (method locmin_numba and the plan's params) in "
    "finalize_preprocessing, or omit it."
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
    """Render raw+estimated-baseline spectra for the model to read, then the user to confirm."""
    tool_name = "preview_baseline"
    try:
        out_dir = _out_dir(imzml_path, output_dir, "baseline_preview")
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            notes = _notes(dm)
            if spectrum_type_of(dm) == "centroid":
                return _not_applicable(
                    tool_name, imzml_path, "Centroid data: baseline correction does not apply; skip it.", notes
                )
            paths = render_baseline_previews(dm, out_dir, sample_size=sample_size)
            ratio = measure_baseline_ratio(load_verification_sample(dm, sample_size=sample_size))
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render baseline previews.", imzml_path, exc)

    threshold = DEFAULT_EXECUTE_THRESHOLDS["baseline_correction"]
    return ToolResult.success(
        tool_name,
        f"Rendered raw+estimated-baseline spectra (baseline/peak ratio {ratio:.3f}, numeric "
        f"leaning: {'apply' if ratio >= threshold else 'skip'}). State your call with the "
        "visual evidence, then ask the user to confirm unless processing is hands-off.",
        imzml_path,
        details={
            "method": "locmin_numba",
            "baseline_to_peak_ratio": round(ratio, 4),
            "ratio_threshold": threshold,
            "numeric_leaning": "apply" if ratio >= threshold else "skip",
            "guidance": _BASELINE_GUIDANCE,
            "user_question": _BASELINE_USER_QUESTION,
        },
        artifacts={f"spectrum_{name}": str(path) for name, path in paths.items()},
        warnings=notes,
    )


_NOISE_PREVIEW_GUIDANCE = (
    "This is the VISUAL companion to the SNR-based denoising decision -- verify_noise "
    "still decides acceptance numerically; this preview does not change that. Each "
    "image overlays a sampled spectrum's raw trace (Original) and its denoised trace "
    "(Preprocessed = after gaussian smoothing), for the noisiest / typical / cleanest "
    "sampled spectra. By default the same spectra are shown at 10, 20, and 50 m/z "
    "widths around a prominent peak. Use 10 m/z to inspect peak height/position/width "
    "and high-frequency jitter; 20 m/z to inspect neighbouring peaks, shoulders, local "
    "baseline, and peak merging; and 50 m/z to inspect broader attenuation, baseline "
    "drift, relative-intensity changes, and loss of low-abundance peaks. Pass mz_min/"
    "mz_max for a specific scientific region, or mz_window for one custom width. Reject "
    "or reduce smoothing if real peaks are clipped, shifted, broadened, merged, or lost "
    "at any scale. Show the images alongside the try_step SNR/fidelity verdict; the "
    "numeric verify remains the acceptance gate, while the visual review can veto "
    "over-smoothing."
)

_DEFAULT_NOISE_PREVIEW_WINDOWS = (10.0, 20.0, 50.0)


def preview_noise_reduction(
    imzml_path: str,
    *,
    params: dict[str, Any] | None = None,
    sample_size: int = 128,
    mz_min: float | None = None,
    mz_max: float | None = None,
    mz_window: float | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render raw-vs-denoised spectra so the effect of noise_reduction is visible.

    Companion to the SNR-based decision (try_step / verify_noise): the numeric SNR
    verify decides acceptance; this shows what the smoothing does so over-smoothing
    can be caught by eye. Without an explicit range or custom ``mz_window``, matched
    10, 20, and 50 m/z views are rendered around each selected spectrum's tallest
    peak. Images are saved next to the imzML.
    """
    tool_name = "preview_noise_reduction"
    try:
        out_dir = _out_dir(imzml_path, output_dir, "noise_preview")
        mz_range = (mz_min, mz_max) if (mz_min is not None and mz_max is not None) else None
        preview_windows = (
            None
            if mz_range is not None
            else (_DEFAULT_NOISE_PREVIEW_WINDOWS if mz_window is None else (float(mz_window),))
        )
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            notes = _notes(dm)
            spectrum_type = spectrum_type_of(dm)
            if spectrum_type == "centroid":
                return _not_applicable(
                    tool_name, imzml_path, "Centroid data: no raw signal to denoise; skip noise reduction.", notes
                )
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type)
            # Unset params follow the plan: MassFlow's default window, narrowed for narrow peaks.
            params = {**recommend_parameters(facts).get("noise_reduction", {}).get("params", {}), **(params or {})}
            paths = render_noise_previews(
                dm,
                out_dir,
                params=params,
                sample_size=sample_size,
                mz_range=mz_range,
                mz_windows=preview_windows,
            )
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render denoising previews.", imzml_path, exc)

    if facts.get("sampling_limited"):
        notes.append(
            f"Peaks span ~{facts.get('points_per_fwhm')} sample(s) per FWHM: any smoothing "
            "window merges neighbouring bins, so expect lowered and broadened peaks."
        )
    return ToolResult.success(
        tool_name,
        "Rendered raw-vs-denoised spectra next to the imzML. Inspect them to confirm "
        "denoising cleans grass without flattening real peaks; the SNR verify remains "
        "the acceptance gate.",
        imzml_path,
        details={
            "method": params.get("method", "gaussian_numba"),
            "params": params,
            "mz_range": list(mz_range) if mz_range is not None else None,
            "mz_windows": list(preview_windows) if preview_windows is not None else None,
            "sampling": {
                k: facts.get(k)
                for k in ("points_per_fwhm", "narrow_points_per_fwhm", "peak_fwhm_ppm", "bin_width_da", "sampling_limited")
            },
            "guidance": _NOISE_PREVIEW_GUIDANCE,
        },
        artifacts={f"spectrum_{name}": str(path) for name, path in paths.items()},
        warnings=notes,
    )


_PEAK_PICK_GUIDANCE = (
    "Peak picking should keep every candidate peak: noise is screened afterwards by "
    "peak_align's min_frequency and the optional peak filters, so never raise snr or "
    "width just to get fewer picks. The params start from MassFlow's defaults (the plan "
    "narrows the width only for narrow or under-sampled peaks; details.param_basis says "
    "why); change one only for a problem in details.stats.problems or in the images. "
    "window_check 'too_wide': the local-maximum window is wider than MassFlow's default "
    "(fewer candidates kept) or reaches past 0.46 FWHM of the narrowest peaks (it can "
    "hide a resolved neighbour) -> use suggested_params (the widest safe width, picks "
    "per spectrum compared in the basis); the narrow_width<N> close-ups show the "
    "narrowest peaks picked with it. "
    "noise_check 'collapsed': the noise estimate is zero in many spectra (often "
    "zero-filled bins), so the SNR test passes every positive point -> preview again "
    "with a prominence a few times the typical grass height and compare. In the images "
    "(raw trace = line, picks = stems; noisiest/typical/cleanest spectra at 10 and 50 "
    "m/z), a visible peak without a stem means picking is too strict, and stems on "
    "shoulders instead of apexes mean the peaks were distorted (check the smoothing). "
    "stats.snr_sweep and stats.weak_pick_fraction describe how many picks sit near the "
    "noise or far below the base peak; many such picks are normal and no reason to "
    "change snr. Use details.finalize_step (or suggested_params when a problem was "
    "found) as the peak_pick step for finalize."
)


def preview_peak_pick(
    imzml_path: str,
    *,
    params: dict[str, Any] | None = None,
    accepted_steps: list[dict[str, Any]] | None = None,
    sample_size: int = 128,
    seed: int = 0,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Pick peaks on a sample and show them over the raw trace, checking for clear problems.

    Unset params come from MassFlow's defaults, narrowed only for narrow or
    under-sampled peaks; the accepted baseline/noise steps are replayed first,
    as finalize would. A change is suggested only when the window can hide
    resolved peaks or the noise estimate has collapsed.
    """
    tool_name = "preview_peak_pick"
    try:
        out_dir = _out_dir(imzml_path, output_dir, "peak_pick_preview")
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = _notes(dm)
            spectrum_type = spectrum_type_of(dm)
            if spectrum_type == "centroid":
                return _not_applicable(tool_name, imzml_path, "Centroid data: peaks are already picked.", notes)
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type)
            recommended = recommend_parameters(facts).get("peak_pick", {})
            resolved = api_default_params("peak_pick")
            resolved.update(recommended.get("params", {}))
            resolved.update(params or {})
            param_basis = {key: "caller" for key in (params or {})}
            if "width" not in param_basis:
                param_basis["width"] = recommended.get("basis", "MassFlow default")
            paths, stats = render_peak_pick_previews(
                dm,
                out_dir,
                params=resolved,
                accepted_steps=accepted_steps or [],
                sample_size=sample_size,
                seed=seed,
            )
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to preview peak picking.", imzml_path, exc)

    details: dict[str, Any] = {
        "params": resolved,
        "param_basis": param_basis,
        "stats": stats,
        "finalize_step": {"step": "peak_pick", "params": resolved},
        "guidance": _PEAK_PICK_GUIDANCE,
    }
    if stats["suggested_params"]:
        details["suggested_params"] = stats["suggested_params"]
    peaks = stats["peaks_per_spectrum"]
    verdict = (
        "problem: " + "; ".join(stats["problems"]) + " (see suggested_params and guidance)"
        if stats["problems"]
        else "no window or noise problem found: keep these params"
    )
    return ToolResult.success(
        tool_name,
        f"Picked a median of {peaks['median']:.0f} peaks per spectrum (p10 {peaks['p10']:.0f}, "
        f"p90 {peaks['p90']:.0f}) from {stats['raw_points_per_spectrum']:.0f} points with width "
        f"{resolved.get('width')}, snr {float(resolved.get('snr', 2.0)):g}; {verdict}.",
        imzml_path,
        details=details,
        artifacts={f"peak_pick_{name}": str(path) for name, path in paths.items()},
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Peak-list filter previews (aligned data)
# ---------------------------------------------------------------------------

_ADDUCT_PREVIEW_GUIDANCE = (
    "This previews MassFlow's adduct filter WITHOUT modifying the data. Aligned peaks "
    "whose neutral masses agree under the CAMERA primary adduct rules for this polarity "
    "(within 2*ppm*M + mzabs) and whose ion images are spatially correlated "
    "(>= min_spatial_correlation) form a group; every member except the most intense "
    "one would be removed. Left panel: one point per removed peak (x = removed m/z, "
    "y = removed minus kept m/z; color = removed-peak rule, marker = kept-peak rule); "
    "points near y = 0 are near-duplicate aligned peaks. Right panel: spatial-correlation "
    "histograms of all candidate pairs, the pairs passing the threshold, and the evidence "
    "behind each removal, with the threshold line. Read summary.unique_removed_peaks / "
    "removal_fraction, removed_by_rule, and summary.removal_correlation; "
    "examples_lowest_correlation lists the borderline removals. Adduct labels are "
    "redundancy hypotheses, not molecular identifications. If the filter is accepted, "
    "run finalize_preprocessing on this same aligned imzML with details.finalize_step "
    "as the accepted step (identical params) and a new output_path."
)

# Question the model surfaces to the user AFTER stating its own preliminary read.
_ADDUCT_USER_QUESTION = {
    "prompt": (
        "I reviewed the adduct-filter preview and formed a preliminary call. Please look "
        "at the same figure and numbers and decide; your decision wins."
    ),
    "options": [
        "apply — remove the flagged adduct peaks with these parameters",
        "adjust — preview again with different ppm / mzabs / min_spatial_correlation",
        "skip — keep every aligned peak",
    ],
}


def _require_aligned(dm: Any, purpose: str) -> None:
    """Raise a ValueError unless ``dm`` holds aligned centroid data on a shared axis."""
    ensure_spectra(dm)
    if spectrum_type_of(dm) != "centroid" or not bool(dm.ms.meta.continuous) or dm.ms.shared_mz_list is None:
        raise ValueError(
            f"{purpose} needs aligned centroid data on a shared m/z axis; run peak_align first."
        )


def preview_adduct_filter(
    imzml_path: str,
    *,
    polarity: str = "auto",
    ppm: float | None = None,
    mzabs: float | None = None,
    require_quasi: bool = True,
    min_spatial_correlation: float = 0.7,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Preview what filter_peaks_by_adducts would remove, for a decision.

    ``polarity="auto"`` uses the recorded/detected acquisition polarity; unset
    ``ppm``/``mzabs`` come from the data (bin width or peak width). Nothing is
    removed; the figure and audit CSV are saved next to the imzML.
    """
    tool_name = "preview_adduct_filter"
    try:
        out_dir = _out_dir(imzml_path, output_dir, "adduct_filter_preview")
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = _notes(dm)
            _require_aligned(dm, "Adduct filtering")
            facts = collect_facts(dm, imzml_path, spectrum_type="centroid")
            recommended = recommend_parameters(facts)["filter_peaks_by_adducts"]
            resolved_polarity = facts.get("polarity") if polarity in (None, "", "auto") else polarity
            if resolved_polarity not in ("positive", "negative"):
                return ToolResult.failure(
                    tool_name,
                    "Ion polarity is unknown for this dataset (no cvParam, no recorded fact, no "
                    "name hint): ask the user, record it with set_acquisition, and call again.",
                    imzml_path,
                    errors=[f"polarity={polarity!r} could not be resolved."],
                    details={"recovery": "Ask the user for the ion polarity (positive/negative)."},
                    warnings=notes,
                )
            params = {
                "polarity": resolved_polarity,
                "ppm": float(ppm) if ppm is not None else recommended["params"]["ppm"],
                "mzabs": float(mzabs) if mzabs is not None else recommended["params"]["mzabs"],
                "require_quasi": bool(require_quasi),
                "min_spatial_correlation": float(min_spatial_correlation),
            }
            result, paths = render_adduct_filter_preview(dm, out_dir, **params)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to preview the adduct filter.", imzml_path, exc)

    summary = summarize_adduct_result(result)
    sources = {
        "polarity": facts.get("polarity_source") if polarity in (None, "", "auto") else "caller",
        "tolerance": "caller" if ppm is not None and mzabs is not None else recommended["basis"],
    }
    return ToolResult.success(
        tool_name,
        f"Adduct filter would remove {summary['unique_removed_peaks']} of "
        f"{summary['total_peaks']} aligned peaks ({summary['removal_fraction']:.1%}) with "
        f"polarity {params['polarity']}, ppm {params['ppm']:g}, mzabs {params['mzabs']:g}; "
        "nothing was removed.",
        imzml_path,
        details={
            "params": params,
            "param_sources": sources,
            "summary": summary,
            "finalize_step": {"step": "filter_peaks_by_adducts", "params": params},
            "guidance": _ADDUCT_PREVIEW_GUIDANCE,
            "user_question": _ADDUCT_USER_QUESTION,
        },
        artifacts={
            "adduct_filter_plot": str(paths["plot"]),
            "adduct_filter_report": str(paths["report"]),
        },
        warnings=notes,
    )


_PEAK_FILTER_GUIDANCE = (
    "Left histogram: in how many spectra each aligned m/z is detected (frequency); right: "
    "its mean (or summed) intensity, with the candidate thresholds as dashed lines. "
    "Peaks seen in only a handful of pixels are often noise or alignment fragments, but "
    "a small, sharply localised structure can also produce rare peaks: check the "
    "dataset's smallest region of interest (as a fraction of acquired pixels) before "
    "choosing min_frequency, and prefer the smaller of the two. "
    "summary.removed_by_frequency_cutoff tabulates the removal at several cut-offs. "
    "intensity_quantile removes the weakest fraction of positions regardless of how "
    "often they occur. Use details.finalize_step as the filter_peaks_by_stats step."
)


def preview_peak_filter(
    imzml_path: str,
    *,
    min_count: int | None = None,
    min_frequency: float | None = 0.01,
    intensity_method: str = "mean",
    min_intensity: float | None = None,
    intensity_quantile: float | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Preview filter_peaks_by_stats: distributions, and what the thresholds remove."""
    tool_name = "preview_peak_filter"
    thresholds = {
        "min_count": min_count,
        "min_frequency": min_frequency,
        "intensity_method": intensity_method,
        "min_intensity": min_intensity,
        "intensity_quantile": intensity_quantile,
    }
    if all(thresholds[k] is None for k in ("min_count", "min_frequency", "min_intensity", "intensity_quantile")):
        return ToolResult.failure(
            tool_name,
            "Set at least one threshold (min_count, min_frequency, min_intensity or intensity_quantile).",
            imzml_path,
            errors=["No peak-filter threshold given."],
        )
    try:
        out_dir = _out_dir(imzml_path, output_dir, "peak_filter_preview")
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = _notes(dm)
            _require_aligned(dm, "Statistical peak filtering")
            profile, path = render_peak_filter_preview(dm, out_dir, **thresholds)
            summary = summarize_peak_filter(profile, **thresholds)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to preview the peak filter.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        f"Thresholds would remove {summary['peaks_removed']} of {summary['total_peaks']} aligned "
        f"peaks ({summary['removal_fraction']:.1%}); nothing was removed.",
        imzml_path,
        details={
            "summary": summary,
            "finalize_step": {"step": "filter_peaks_by_stats", "params": thresholds},
            "guidance": _PEAK_FILTER_GUIDANCE,
        },
        artifacts={"peak_filter_plot": str(path)},
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Full-dataset execution
# ---------------------------------------------------------------------------


def safe_output_path(output_path: str) -> tuple[Path, list[str]]:
    """Return the path MassFlow will really write, and notes on any rewrite.

    MassFlow forces the ``.imzML`` suffix and strips every dot-suffix from the
    base name, so ``run.v2.imzML`` would silently become ``run.imzML``; dots in
    the stem are therefore replaced up front.
    """
    path = Path(output_path).expanduser()
    stem = path.stem if path.suffix.lower() in (".imzml", ".ibd") else path.name
    notes = []
    if "." in stem:
        notes.append(f"Output name {path.name!r} has dots MassFlow would strip; writing {stem.replace('.', '_')}.imzML.")
        stem = stem.replace(".", "_")
    return path.with_name(f"{stem}.imzML"), notes


def overwrites_input(target: Path, imzml_path: str) -> bool:
    """True when ``target`` is the input dataset itself: inputs are never overwritten."""
    return target.exists() and Path(imzml_path).exists() and os.path.samefile(target, imzml_path)


def output_scratch_dir(target: Path, prefix: str) -> Path:
    """Scratch folder next to ``target``: intermediates can be as large as the dataset,
    so they go to the output's disk rather than a possibly small system temp."""
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=target.parent))


def _dataset_summary(imzml_path: str | Path) -> dict[str, Any]:
    """Pixel count, representation and feature count of a written dataset."""
    with open_dataset(imzml_path) as dm:
        continuous = bool(getattr(dm.ms.meta, "continuous", False))
        summary: dict[str, Any] = {
            "n_spectra": len(dm.parser.coordinates),
            "continuous": continuous,
            "representation": spectrum_type_of(dm),
        }
        if continuous:
            summary["n_mz_features"] = int(len(dm.parser.getspectrum(0)[0]))
    return summary


def record_provenance(output: str | Path, source: str, facts: dict[str, Any], record: dict[str, Any]) -> None:
    """Store inherited acquisition facts, biometa and the processing record next to ``output``."""
    inherited = {key: facts.get(key) for key in INHERITABLE_KEYS if facts.get(key) is not None}
    inherit_into(output, source, inherited, {**record, "timestamp": datetime.now(timezone.utc).isoformat()})


def finalize_preprocessing(
    imzml_path: str,
    *,
    accepted_steps: list[dict[str, Any]],
    output_path: str,
    batch_size: int = 256,
    max_threads: int = 8,
) -> ToolResult:
    """Run the accepted steps on the whole dataset via the PreprocessorAPI chain.

    Steps run in MassFlow's apply order; unknown or misplaced steps are rejected
    before anything runs; a missing adduct polarity is filled from the recorded
    acquisition facts; stalls/out-of-memory are retried with a smaller batch.
    The output's sidecar inherits the input's acquisition facts, biometa and the
    processing record, so later tools keep using them automatically.
    """
    tool_name = "finalize_preprocessing"
    if not accepted_steps:
        return ToolResult.failure(
            tool_name,
            "No accepted_steps provided; plan and verify steps first.",
            imzml_path,
            errors=["accepted_steps is required."],
        )
    target, warnings = safe_output_path(output_path)
    try:
        steps, step_warnings = resolve_pipeline_steps(accepted_steps, output_path=str(target))
    except ValueError as exc:
        return ToolResult.failure(tool_name, "Invalid accepted_steps.", imzml_path, errors=[str(exc)])
    warnings.extend(step_warnings)
    if overwrites_input(target, imzml_path):
        return ToolResult.failure(
            tool_name,
            "output_path would overwrite the input dataset; choose a new output path.",
            imzml_path,
            errors=[f"{target} is the input file."],
        )

    run_notes: list[str] = []
    try:
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            warnings.extend(_notes(dm))
            spectrum_type = spectrum_type_of(dm)
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type)
            for entry in steps:
                if entry["step"] == "filter_peaks_by_adducts" and entry["params"].get("polarity") in (None, "", "auto"):
                    if facts.get("polarity") in ("positive", "negative"):
                        entry["params"]["polarity"] = facts["polarity"]
                        warnings.append(
                            f"filter_peaks_by_adducts polarity set to {facts['polarity']} "
                            f"({facts.get('polarity_source')})."
                        )
            try:
                check_step_prerequisites(
                    steps,
                    spectrum_type=spectrum_type,
                    is_continuous=bool(getattr(dm.ms.meta, "continuous", False)),
                )
            except ValueError as exc:
                return ToolResult.failure(
                    tool_name,
                    "accepted_steps do not fit this dataset's peak layout.",
                    imzml_path,
                    errors=[str(exc)],
                    warnings=warnings,
                    details={"recovery": str(exc)},  # the check says exactly what to change
                )
            n_input = len(dm.parser.coordinates)
            processed = build_and_run_pipeline(
                dm, steps, output_path=str(target), batch_size=batch_size, notes=run_notes
            )
            written = getattr(processed, "imzml_filepath", None) or str(target)
            try:
                processed.close()
            except Exception:  # pylint: disable=broad-except
                pass
        output_summary = _dataset_summary(written)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(
            tool_name, "Failed to run preprocessing pipeline.", imzml_path, exc, warnings=warnings + run_notes
        )
    warnings.extend(run_notes)

    applied = [entry["step"] for entry in steps]
    if spectrum_type == "centroid":
        # MassFlow's planner drops profile-only steps on centroid input.
        dropped = [step for step in applied if step in SKIP_IF_CENTROID]
        if dropped:
            warnings.append(f"Centroid input: MassFlow skipped profile-only step(s) {', '.join(dropped)}.")
            applied = [step for step in applied if step not in SKIP_IF_CENTROID]
    if output_summary["n_spectra"] != n_input:
        warnings.append(f"Pixel count changed: {n_input} in, {output_summary['n_spectra']} out.")

    record_provenance(
        written,
        imzml_path,
        facts,
        {"tool": tool_name, "input": imzml_path, "output": written, "steps": steps},
    )
    artifacts = {"output": written}
    for entry in steps:
        if entry["step"] == "filter_peaks_by_adducts":
            artifacts["adduct_report"] = entry["params"]["report_path"]
    features = output_summary.get("n_mz_features")
    return ToolResult.success(
        tool_name,
        f"Applied {len(applied)} step(s) in pipeline order: {', '.join(applied)}. Output: "
        f"{output_summary['n_spectra']} spectra, {output_summary['representation']}"
        + (f", {features} aligned m/z features" if features else "")
        + ".",
        imzml_path,
        details={
            "applied_steps": applied,
            "steps": steps,
            "input_spectra": n_input,
            "output_summary": output_summary,
        },
        artifacts=artifacts,
        warnings=warnings,
    )
