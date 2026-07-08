"""Shared helper: render raw-vs-processed spectrum overlays for visual review.

Both baseline and noise-reduction previews follow the same shape: sample a few
spectra, apply the step, and overlay each raw spectrum with its processed trace
(via :func:`massflow.tools.plot.plot_spectrum`) so the model and the user can see
the effect directly. This module holds the part they share; the step-specific
"how to process" and "which spectra to show" live in the per-step preview modules.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from mzorbit.preprocessing.planning.sampling import VerificationSample
from massflow.module.spectrum import Spectrum
from massflow.tools.funs import lengths_to_offsets
from massflow.tools.plot import plot_spectrum


def select_representative(levels: np.ndarray, n: int) -> list[int]:
    """Pick n spectra spanning low->high ``levels`` (so the user sees the range,
    not one lucky spectrum). Selection only — it does not decide anything."""
    order = np.argsort(levels)
    order = order[np.isfinite(levels[order])]
    if order.size == 0:
        return []
    if order.size <= n:
        return [int(i) for i in order]
    picks = np.linspace(0, order.size - 1, n).round().astype(int)
    return [int(order[p]) for p in picks]


def render_overlay_previews(
    sample: VerificationSample,
    processed: np.ndarray,
    *,
    levels: np.ndarray,
    output_dir: str | Path,
    prefix: str,
    names: Sequence[str] | None = None,
    n_spectra: int = 3,
    mz_range: tuple[float, float] | None = None,
    mz_window: float | None = None,
    dpi: int = 150,
    figsize: tuple[float, float] = (14, 4),
) -> dict[str, Path]:
    """Overlay raw vs ``processed`` for a few representative spectra; return paths.

    ``processed`` is a flat intensity array aligned 1:1 with ``sample`` (same
    lengths); ``levels`` is a per-spectrum scalar used only to pick which spectra
    to show (sorted low->high).

    m/z view (both forwarded to :func:`plot_spectrum`):
      * ``mz_range`` -- an explicit ``(lo, hi)`` window applied to every plot
        (e.g. baseline is judged over the *full* range, so leave this None).
      * ``mz_window`` -- when ``mz_range`` is None, auto-crop each plot to a window
        of this width (m/z) centred on that spectrum's tallest peak. Use this for a
        *local* view (e.g. noise, which must be inspected within ~10 m/z), where a
        global view hides the per-peak effect.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intensity = np.asarray(sample.intensity, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)
    lengths = np.asarray(sample.lengths, dtype=np.int64)
    mz = np.asarray(sample.mz_data, dtype=np.float64)
    is_continuous = bool(getattr(sample, "is_continuous", True))
    offsets = lengths_to_offsets(lengths)

    idxs = select_representative(np.asarray(levels, dtype=np.float64), n_spectra)
    if not idxs:
        raise ValueError(f"No non-empty spectra to render for {prefix} preview.")
    if names is None:
        names = (
            ["low", "mid", "high"][: len(idxs)]
            if len(idxs) <= 3
            else [f"s{k}" for k in range(len(idxs))]
        )

    paths: dict[str, Path] = {}
    for name, i in zip(names, idxs):
        a, b = int(offsets[i]), int(offsets[i + 1])
        inten_i = intensity[a:b]
        mz_i = mz if (is_continuous and mz.size == inten_i.size) else mz[a:b]
        raw_spec = Spectrum(mz_list=np.asarray(mz_i), intensity=inten_i, coordinate=[int(i), 0, 0])
        proc_spec = Spectrum(mz_list=np.asarray(mz_i), intensity=processed[a:b], coordinate=[int(i), 0, 0])

        this_range = mz_range
        if this_range is None and mz_window is not None and inten_i.size:
            center = float(mz_i[int(np.argmax(inten_i))])  # centre on the tallest peak
            half = float(mz_window) / 2.0
            this_range = (center - half, center + half)

        path = out_dir / f"{prefix}_{name}.png"
        plot_spectrum(
            base=raw_spec,
            target=proc_spec,
            overlay=True,
            save_path=str(path),
            dpi=dpi,
            figsize=figsize,
            mz_range=this_range,
            metrics_box=False,
        )
        paths[name] = path
    return paths
