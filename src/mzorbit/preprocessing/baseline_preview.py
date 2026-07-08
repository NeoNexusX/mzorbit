"""Render a few sampled spectra with their baseline correction overlaid.

Whether a dataset has a baseline offset worth removing is judged *visually*, not
by a single number: the locmin baseline level is noise-sensitive and
dataset-dependent, so no fixed threshold generalises. We render a handful of
representative spectra as ``raw`` (Original) vs ``raw - baseline`` (Preprocessed),
save them next to the imzML, and let the model read them and propose a call that
the user then confirms.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mzorbit.preprocessing.planning.sampling import load_verification_sample
from mzorbit.preprocessing.planning.plan_types import DEFAULT_INIT_PARAMS
from mzorbit.preprocessing.spectrum_preview import render_overlay_previews
from massflow.preprocess.helper.baseline_correction_helper import baseline_corrector
from massflow.tools.funs import lengths_to_offsets


def render_baseline_previews(
    dm: Any,
    output_dir: str | Path,
    *,
    n_spectra: int = 3,
    sample_size: int = 128,
    seed: int = 0,
    dpi: int = 150,
    figsize: tuple[float, float] = (14, 4),
) -> dict[str, Path]:
    """Render ``n_spectra`` raw-vs-baseline-corrected overlays and return their paths."""
    sample = load_verification_sample(dm, sample_size=sample_size, seed=seed)
    intensity = np.asarray(sample.intensity, dtype=np.float64)
    lengths = np.asarray(sample.lengths, dtype=np.int64)

    # Same estimator (and default params) the baseline_correction step would apply.
    # ``corrected`` (raw - baseline) is overlaid as the "Preprocessed" series so the
    # plot labels stay truthful; the baseline shows up as the downward gap at the floor.
    corrected, baseline = baseline_corrector(
        intensity,
        lengths=lengths,
        return_baseline=True,
        **DEFAULT_INIT_PARAMS["baseline_correction"],
    )
    corrected = np.asarray(corrected, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)

    # Pick spectra by estimated baseline level (low/mid/high), so the range is shown.
    offsets = lengths_to_offsets(lengths)
    levels = np.full(lengths.size, np.nan, dtype=np.float64)
    for i in range(lengths.size):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b > a:
            levels[i] = np.median(baseline[a:b])

    return render_overlay_previews(
        sample,
        corrected,
        levels=levels,
        output_dir=output_dir,
        prefix="baseline",
        n_spectra=n_spectra,
        dpi=dpi,
        figsize=figsize,
    )
