"""Render a few sampled spectra before vs after denoising, for visual inspection.

Denoising acceptance is decided numerically (the adaptive SNR verify in
``verify_noise``); this preview is the *visual* companion to that decision. It
overlays a few representative spectra as ``raw`` (Original) vs ``denoised``
(Preprocessed) so the model and the user can see what the smoothing actually does
-- e.g. whether it cleans grass without flattening real peaks (over-smoothing).

The denoising is applied through the same ``PreprocessorAPI`` path the pipeline
runs, so the preview matches what ``finalize`` would produce for those params.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mzorbit.preprocessing.planning.apply import apply_step_on_sample
from mzorbit.preprocessing.planning.measure import per_spectrum_snr
from mzorbit.preprocessing.planning.sampling import load_verification_sample
from mzorbit.preprocessing.planning.plan_types import DEFAULT_INIT_PARAMS
from mzorbit.preprocessing.spectrum_preview import render_overlay_previews


def render_noise_previews(
    dm: Any,
    output_dir: str | Path,
    *,
    params: dict[str, Any] | None = None,
    n_spectra: int = 3,
    sample_size: int = 128,
    seed: int = 0,
    mz_range: tuple[float, float] | None = None,
    mz_window: float = 10.0,
    dpi: int = 150,
    figsize: tuple[float, float] = (14, 4),
) -> dict[str, Path]:
    """Render ``n_spectra`` raw-vs-denoised overlays and return their paths.

    Spectra are chosen by ascending SNR, so the noisiest (where denoising matters
    most) and cleaner ones are both shown. Denoising is inspected *locally*: each
    plot is cropped to ``mz_window`` m/z (<= ~10) around the spectrum's tallest peak
    so the per-peak smoothing is visible, unless an explicit ``mz_range`` is given.
    """
    sample = load_verification_sample(dm, sample_size=sample_size, seed=seed)

    step_params = {**DEFAULT_INIT_PARAMS["noise_reduction"], **(params or {})}
    after = apply_step_on_sample(dm, sample, "noise_reduction", step_params)

    # Pick by raw per-spectrum SNR: noisiest -> typical -> cleanest.
    levels = per_spectrum_snr(sample)

    return render_overlay_previews(
        sample,
        after.intensity,
        levels=levels,
        output_dir=output_dir,
        prefix="noise",
        names=["noisiest", "typical", "cleanest"],
        n_spectra=n_spectra,
        mz_range=mz_range,
        mz_window=None if mz_range is not None else mz_window,
        dpi=dpi,
        figsize=figsize,
    )
