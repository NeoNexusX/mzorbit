"""Agent preprocessing planning and preview: planner, executor, verify, and visual previews.

Re-exported from this package for convenience, though internal callers typically
import from the submodules directly.
"""
from mzorbit.preprocessing.planning import (
    build_and_run_pipeline,
    check_step_prerequisites,
    collect_facts,
    compute_preprocessing_plan,
    resolve_pipeline_steps,
    run_step_attempt,
    tune_step,
)
from mzorbit.preprocessing.adduct_preview import render_adduct_filter_preview, summarize_adduct_result
from mzorbit.preprocessing.baseline_preview import render_baseline_previews
from mzorbit.preprocessing.noise_preview import render_noise_previews
from mzorbit.preprocessing.peak_filter_preview import render_peak_filter_preview, summarize_peak_filter
from mzorbit.preprocessing.peak_pick_preview import render_peak_pick_previews
from mzorbit.preprocessing.spectrum_preview import render_overlay_previews
from mzorbit.preprocessing.normalization_preview import render_normalization_previews

__all__ = [
    "compute_preprocessing_plan",
    "collect_facts",
    "run_step_attempt",
    "tune_step",
    "build_and_run_pipeline",
    "resolve_pipeline_steps",
    "check_step_prerequisites",
    "render_adduct_filter_preview",
    "summarize_adduct_result",
    "render_baseline_previews",
    "render_noise_previews",
    "render_peak_filter_preview",
    "summarize_peak_filter",
    "render_peak_pick_previews",
    "render_overlay_previews",
    "render_normalization_previews",
]
