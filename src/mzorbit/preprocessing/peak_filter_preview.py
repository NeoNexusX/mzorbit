"""Preview MassFlow's statistical peak filter on aligned data.

``filter_peaks_by_stats`` keeps a shared m/z position when it is detected in
enough spectra (count/frequency) AND is intense enough (absolute or quantile
threshold). This renders MassFlow's histogram preview and reports what the
candidate thresholds would remove, plus a small table of alternative frequency
cut-offs so the threshold can be chosen from the data's own distribution.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from massflow.preprocess.helper.stat_filter_helper import (
    PeakFilterProfile,
    _build_count_mask,
    _build_intensity_mask,
)
from massflow.tools.plot_peak_filter import plot_peak_filter_histogram

# Frequency cut-offs tabulated for comparison (fraction of spectra detecting a peak).
FREQUENCY_GRID: tuple[float, ...] = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)


def render_peak_filter_preview(
    dm: Any,
    output_dir: str | Path,
    *,
    min_count: int | None = None,
    min_frequency: float | None = None,
    intensity_method: str = "mean",
    min_intensity: float | None = None,
    intensity_quantile: float | None = None,
    dpi: int = 150,
) -> tuple[PeakFilterProfile, Path]:
    """Compute peak statistics (no removal) and save MassFlow's histogram preview."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(
        f"{name}{value:g}"
        for name, value in (
            ("count", min_count),
            ("freq", min_frequency),
            ("int", min_intensity),
            ("q", intensity_quantile),
        )
        if value is not None
    ) or "none"
    path = out_dir / f"peak_filter_{intensity_method}_{tag}.png"
    profile = plot_peak_filter_histogram(
        dm,
        count_display="frequency",
        intensity_method=intensity_method,  # type: ignore[arg-type]
        min_count=min_count,
        min_frequency=min_frequency,
        min_intensity=min_intensity,
        quantile=intensity_quantile,
        show=False,
        output_path=path,
        dpi=dpi,
    )
    return profile, path


def summarize_peak_filter(
    profile: PeakFilterProfile,
    *,
    min_count: int | None = None,
    min_frequency: float | None = None,
    intensity_method: str = "mean",
    min_intensity: float | None = None,
    intensity_quantile: float | None = None,
) -> dict[str, Any]:
    """What the thresholds keep/remove (MassFlow's exact mask), plus the distributions."""
    keep = _build_count_mask(profile, min_count=min_count, min_frequency=min_frequency) & _build_intensity_mask(
        profile, method=intensity_method, min_intensity=min_intensity, quantile=intensity_quantile  # type: ignore[arg-type]
    )
    frequencies = np.asarray(profile.frequencies, dtype=np.float64)
    intensity = np.asarray(profile.intensity(intensity_method), dtype=np.float64)  # type: ignore[arg-type]
    total = int(frequencies.size)
    removed = int(total - np.count_nonzero(keep))
    return {
        "total_peaks": total,
        "spectrum_count": int(profile.spectrum_count),
        "peaks_kept": total - removed,
        "peaks_removed": removed,
        "removal_fraction": removed / total if total else 0.0,
        "frequency_quantiles": {
            f"p{q}": float(np.percentile(frequencies, q)) for q in (5, 10, 25, 50, 75)
        },
        "intensity_quantiles": {
            f"p{q}": float(np.percentile(intensity, q)) for q in (1, 5, 25, 50, 95)
        },
        "removed_by_frequency_cutoff": [
            {"min_frequency": cutoff, "peaks_removed": int(np.count_nonzero(frequencies < cutoff))}
            for cutoff in FREQUENCY_GRID
        ],
        "thresholds": {
            "min_count": min_count,
            "min_frequency": min_frequency,
            "intensity_method": intensity_method,
            "min_intensity": min_intensity,
            "intensity_quantile": intensity_quantile,
        },
    }
