"""Quantify the usual acquisition artifacts in a TIC image.

The TIC image is the first QC view of an MSI run. Besides tissue morphology it
shows instrument artifacts, which these numbers measure so they are not judged
by eye alone:

* **striping** — line-to-line intensity jumps along the raster: residual of the
  row (or column) mean profile after removing its slow trend, relative to the
  median signal. Laser energy drift, stage/raster timing, or a meandering scan
  whose alternate lines differ all show up here;
* **edge effect** — signal on the outer boundary of the acquired region relative
  to its interior (matrix accumulation, drying fronts, or partial ablation at
  section edges);
* **hot pixels** — robust outliers far above the bulk (arcing, contamination,
  saturated spectra);
* **dropouts** — acquired pixels with almost no signal (missed shots, holes,
  bare slide inside the raster).
"""
from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-12


def _line_striping(image: np.ndarray, acquired: np.ndarray, axis: int) -> float | None:
    """Robust line-to-line variation of the per-line mean, relative to its median.

    Each line is compared with the mean of its two neighbours (a second
    difference): smooth trends cancel, while alternating lines (period-2
    stripes of a meandering raster) or banding show up at full size. The
    spread is a robust standard deviation around zero (median |residual|),
    which unlike the MAD does not collapse for two-valued residuals.
    """
    counts = acquired.sum(axis=axis)
    sums = np.where(acquired, image, 0.0).sum(axis=axis)
    keep = counts >= 3
    if keep.sum() < 7:
        return None
    means = sums[keep] / counts[keep]
    scale = float(np.median(means))
    if scale <= _EPS:
        return None
    residual = means[1:-1] - 0.5 * (means[:-2] + means[2:])
    spread = float(np.median(np.abs(residual))) * 1.4826
    return round(spread / scale, 4)


def tic_quality(tic: np.ndarray, acquired: np.ndarray) -> dict[str, Any]:
    """Return signal statistics and artifact indices for a TIC image."""
    image = np.asarray(tic, dtype=np.float64)
    mask = np.asarray(acquired, dtype=bool) & np.isfinite(image)
    values = image[mask]
    if values.size == 0:
        return {"acquired_pixels": 0}
    median = float(np.median(values))
    mean = float(values.mean())
    mad = float(np.median(np.abs(values - median))) * 1.4826
    padded = np.pad(~mask, 1, constant_values=True)
    boundary = mask & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    interior = mask & ~boundary
    # Medians, so a few hot or dropout pixels cannot mask or fake an edge effect.
    edge_ratio = (
        round(float(np.median(image[boundary])) / max(float(np.median(image[interior])), _EPS), 3)
        if boundary.any() and interior.any()
        else None
    )
    return {
        "acquired_pixels": int(values.size),
        "median": median,
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "cv": round(float(values.std()) / mean, 4) if mean > _EPS else None,
        "dynamic_range_p99_p01": round(float(np.percentile(values, 99)) / max(float(np.percentile(values, 1)), _EPS), 2),
        "dropout_fraction": round(float(np.mean(values < 0.05 * median)), 4) if median > _EPS else None,
        "hot_pixels": int(np.count_nonzero(values > median + 10.0 * mad)) if mad > _EPS else 0,
        "row_striping": _line_striping(image, mask, axis=1),
        "column_striping": _line_striping(image, mask, axis=0),
        "edge_to_interior_ratio": edge_ratio,
    }


def tic_flags(quality: dict[str, Any], scan: dict[str, Any] | None = None) -> list[str]:
    """Plain-language findings from :func:`tic_quality` (thresholds are review triggers)."""
    flags = []
    scan = scan or {}
    rows, cols = quality.get("row_striping"), quality.get("column_striping")
    for name, value, other, line in (("row", rows, cols, "horizontal"), ("column", cols, rows, "vertical")):
        if value is not None and value >= 0.08 and (other is None or value >= 1.5 * other):
            flags.append(
                f"{line.capitalize()} striping ({name} index {value:g} vs {other}): line-to-line "
                f"intensity jumps along the raster (scan type {scan.get('scan_type', 'unknown')}, "
                f"pattern {scan.get('scan_pattern', 'unknown')}); an acquisition artifact, not chemistry."
            )
    edge = quality.get("edge_to_interior_ratio")
    if edge is not None and (edge >= 1.5 or edge <= 0.5):
        direction = "higher" if edge >= 1.5 else "lower"
        flags.append(
            f"Edge signal is {edge:g}x the interior ({direction}): possible matrix/ionization/"
            "acquisition edge effect; interpret edge pixels with care."
        )
    dropout = quality.get("dropout_fraction")
    if dropout is not None and dropout >= 0.05:
        flags.append(f"{dropout:.0%} of acquired pixels carry <5% of the median TIC: dropouts, holes or bare slide.")
    cv, spread = quality.get("cv"), quality.get("dynamic_range_p99_p01")
    if cv is not None and spread is not None and cv < 0.1 and spread < 1.6:
        flags.append(
            f"TIC is nearly uniform (CV {cv:g}, p99/p01 {spread:g}): the data were probably already "
            "TIC-normalized upstream. Do not normalize again, and do not read absolute intensities "
            "or use TIC to find background."
        )
    if quality.get("hot_pixels"):
        flags.append(f"{quality['hot_pixels']} hot pixel(s) far above the bulk signal: check before colour scaling.")
    return flags
