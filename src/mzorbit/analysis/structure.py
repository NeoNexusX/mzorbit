"""Score ion images by spatial-structural information they carry.

For each candidate m/z: how many tissue pixels carry signal (effective pixels)
and how spatially coherent that signal is (lag-1 Moran's I). Scores and ranks;
does not pick — the model combines these with biological knowledge.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from massflow.tools.plot_ion_image import read_ion_image, _valid_region_mask
from mzorbit.analysis.models import IonStructureScore

_EPS = 1e-12


def _morans_i(image: np.ndarray, mask: np.ndarray) -> float:
    """Lag-1 (4-neighbour) spatial autocorrelation within the tissue mask."""
    z = np.asarray(image, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n < 3:
        return 0.0
    zc = np.where(m, z - z[m].mean(), 0.0)
    denom = float((zc[m] ** 2).sum())
    if denom <= _EPS:
        return 0.0

    num = 0.0
    weight = 0
    edge = m[:, :-1] & m[:, 1:]
    num += float((zc[:, :-1][edge] * zc[:, 1:][edge]).sum())
    weight += int(edge.sum())
    edge = m[:-1, :] & m[1:, :]
    num += float((zc[:-1, :][edge] * zc[1:, :][edge]).sum())
    weight += int(edge.sum())
    if weight == 0:
        return 0.0
    return float(n * num / (weight * denom))


def score_ion_structure(
    dm: Any,
    mzs: Sequence[float],
    *,
    mz_tolerance: float | None = None,
    detection_quantile: float = 0.5,
    batch_size: int = 256,
    max_threads: int = 2,
) -> list[IonStructureScore]:
    """Score each m/z's ion image, ranked by effective pixel count (desc)."""
    scores: list[IonStructureScore] = []
    for mz in mzs:
        image = read_ion_image(
            dm, mz=float(mz), batch_size=batch_size, max_threads=max_threads, mz_tolerance=mz_tolerance
        )
        mask = np.asarray(_valid_region_mask(dm, image.shape), dtype=bool)
        tissue_pixels = int(mask.sum())
        in_mask = image[mask]
        positive = in_mask[in_mask > 0]

        if positive.size == 0 or tissue_pixels == 0:
            scores.append(IonStructureScore(float(mz), 0, tissue_pixels, 0.0, 0.0, 0.0))
            continue

        threshold = detection_quantile * float(np.percentile(positive, 99))
        effective = int(np.count_nonzero(in_mask > threshold))
        occupancy = effective / tissue_pixels
        dynamic_range = float(positive.max() / max(float(np.median(positive)), _EPS))
        autocorr = _morans_i(image, mask)
        scores.append(
            IonStructureScore(
                mz=float(mz),
                effective_pixels=effective,
                tissue_pixels=tissue_pixels,
                occupancy_fraction=occupancy,
                spatial_autocorr=autocorr,
                dynamic_range=dynamic_range,
            )
        )

    scores.sort(key=lambda s: s.effective_pixels, reverse=True)
    return scores
