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

from collections.abc import Sequence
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
    mz_windows: Sequence[float] | None = None,
    dpi: int = 150,
    figsize: tuple[float, float] = (14, 4),
) -> dict[str, Path]:
    """Render ``n_spectra`` raw-vs-denoised overlays and return their paths.

    Spectra are chosen by ascending SNR, so the noisiest (where denoising matters
    most) and cleaner ones are both shown. Unless an explicit ``mz_range`` is
    supplied, ``mz_windows`` can request matched views at several widths around
    each spectrum's tallest peak. ``mz_window`` remains the single-width fallback.
    """
    sample = load_verification_sample(dm, sample_size=sample_size, seed=seed)

    step_params = {**DEFAULT_INIT_PARAMS["noise_reduction"], **(params or {})}
    after = apply_step_on_sample(dm, sample, "noise_reduction", step_params)

    # Pick by raw per-spectrum SNR: noisiest -> typical -> cleanest.
    levels = per_spectrum_snr(sample)

    common = {
        "levels": levels,
        "prefix": "noise",
        "names": ["noisiest", "typical", "cleanest"],
        "n_spectra": n_spectra,
        "dpi": dpi,
        "figsize": figsize,
    }
    if mz_range is not None:
        return render_overlay_previews(
            sample,
            after.intensity,
            output_dir=output_dir,
            mz_range=mz_range,
            mz_window=None,
            **common,
        )

    windows = [float(value) for value in (mz_windows or (mz_window,))]
    if not windows or any(not np.isfinite(value) or value <= 0 for value in windows):
        raise ValueError("Noise-preview m/z windows must be finite positive values.")

    paths: dict[str, Path] = {}
    multiscale = len(windows) > 1
    for window in windows:
        label = f"{window:g}"
        scale_dir = Path(output_dir) / f"window_{label}mz" if multiscale else output_dir
        scale_paths = render_overlay_previews(
            sample,
            after.intensity,
            output_dir=scale_dir,
            mz_range=None,
            mz_window=window,
            **common,
        )
        for name, path in scale_paths.items():
            key = f"{label}mz_{name}" if multiscale else name
            paths[key] = path
    return paths
