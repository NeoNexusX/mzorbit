"""Adduct chemistry: neutral mass -> ion m/z, matched against dataset axis.

Given a compound's monoisotopic (neutral) mass, apply adduct rules to get
theoretical m/z, then find the nearest peak on the dataset's real m/z axis.
All arithmetic is deterministic and lives here as pure functions.

Key correction: [M+H]+ adds a proton (1.007276), not a hydrogen atom
(1.007825) — the difference is one electron mass.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from mzorbit.analysis.models import Adduct, AdductHit, CompoundAnnotation

_PROTON = 1.0072765
_ELECTRON = 0.0005486
_H2O = 18.0105646
_NA = 22.9897693
_K = 38.9637065
_N, _H, _O, _C = 14.0030740, 1.0078250, 15.9949146, 12.0000000
_NH4 = _N + 4 * _H
_CL = 34.9688527
_HCOO = _C + _H + 2 * _O
_CH3COO = 2 * _C + 3 * _H + 2 * _O

POLARITIES = ("positive", "negative", "both")

_ADDUCTS: tuple[Adduct, ...] = (
    Adduct("[M+H]+", "positive", 1, _PROTON, is_default=True),
    Adduct("[M+Na]+", "positive", 1, _NA - _ELECTRON, is_default=False,
           ion_sources=frozenset({"MALDI", "ESI", "DESI"})),
    Adduct("[M+K]+", "positive", 1, _K - _ELECTRON, is_default=False,
           ion_sources=frozenset({"MALDI", "ESI", "DESI"})),
    Adduct("[M+NH4]+", "positive", 1, _NH4 - _ELECTRON, is_default=False,
           ion_sources=frozenset({"ESI", "DESI"})),
    Adduct("[M+H-H2O]+", "positive", 1, _PROTON - _H2O, is_default=False,
           ion_sources=frozenset({"ESI", "DESI"})),
    Adduct("[M-H]-", "negative", 1, -_PROTON, is_default=True),
    Adduct("[M+Cl]-", "negative", 1, _CL + _ELECTRON, is_default=False,
           ion_sources=frozenset({"MALDI", "ESI", "DESI"})),
    # Salt adducts of acidic species; the same rules as MassFlow's CAMERA preset.
    Adduct("[M-2H+Na]-", "negative", 1, _NA - _ELECTRON - 2 * _PROTON, is_default=False,
           ion_sources=frozenset({"MALDI", "ESI", "DESI"})),
    Adduct("[M-2H+K]-", "negative", 1, _K - _ELECTRON - 2 * _PROTON, is_default=False,
           ion_sources=frozenset({"MALDI", "ESI", "DESI"})),
    Adduct("[M+HCOO]-", "negative", 1, _HCOO + _ELECTRON, is_default=False,
           ion_sources=frozenset({"ESI", "DESI"})),
    Adduct("[M+CH3COO]-", "negative", 1, _CH3COO + _ELECTRON, is_default=False,
           ion_sources=frozenset({"ESI", "DESI"})),
)


def adducts_for(polarity: str = "both", ion_source: str | None = None) -> list[Adduct]:
    """Adducts for a polarity and (optional) ion source.

    With ion_source=None only the defaults ([M+H]+ / [M-H]-) are returned.
    """
    polarity = (polarity or "both").lower()
    if polarity not in POLARITIES:
        raise ValueError(f"polarity must be one of {POLARITIES}, got {polarity!r}")
    wanted = {"positive", "negative"} if polarity == "both" else {polarity}
    source = ion_source.upper() if ion_source else None

    selected: list[Adduct] = []
    for adduct in _ADDUCTS:
        if adduct.polarity not in wanted:
            continue
        if source is None:
            if adduct.is_default:
                selected.append(adduct)
        elif adduct.ion_sources is None or source in adduct.ion_sources:
            selected.append(adduct)
    return selected


def compute_mz(neutral_mass: float, adduct: Adduct) -> float:
    """Theoretical m/z of adduct applied to a neutral monoisotopic mass."""
    return (neutral_mass * adduct.n_mer + adduct.mass_shift) / adduct.charge


def _nearest(target: float, sorted_axis: np.ndarray) -> tuple[float, float]:
    """Return (nearest observed m/z, ppm error) for target on a sorted axis."""
    idx = int(np.searchsorted(sorted_axis, target))
    candidates: list[float] = []
    if idx < sorted_axis.size:
        candidates.append(float(sorted_axis[idx]))
    if idx > 0:
        candidates.append(float(sorted_axis[idx - 1]))
    nearest = min(candidates, key=lambda v: abs(v - target))
    ppm = (nearest - target) / target * 1e6
    return nearest, ppm


def annotate_compound(
    name: str,
    neutral_mass: float,
    adducts: Sequence[Adduct],
    observed_mz: np.ndarray | None = None,
    ppm_tol: float = 100.0,
) -> CompoundAnnotation:
    """Compute each adduct's m/z; match to nearest observed peak; pick the best."""
    hits: list[AdductHit] = []
    for adduct in adducts:
        mz = compute_mz(neutral_mass, adduct)
        matched_mz: float | None = None
        ppm: float | None = None
        within = False
        if observed_mz is not None and observed_mz.size:
            near, err = _nearest(mz, observed_mz)
            matched_mz, ppm = round(near, 5), round(err, 2)
            within = abs(err) <= ppm_tol
        hits.append(
            AdductHit(
                adduct=adduct.name,
                polarity=adduct.polarity,
                theoretical_mz=round(mz, 5),
                matched_mz=matched_mz,
                ppm=ppm,
                within_tol=within,
                matched=matched_mz is not None,
            )
        )

    best = min(
        (h for h in hits if h.matched_mz is not None), key=lambda h: abs(h.ppm), default=None
    )
    if best is not None:
        best.is_best = True
    return CompoundAnnotation(
        name=name,
        monoisotopic_mass=round(float(neutral_mass), 6),
        best_adduct=best.adduct if best else None,
        best_mz=best.matched_mz if best else None,
        best_ppm=best.ppm if best else None,
        best_within_tol=best.within_tol if best else False,
        hits=hits,
    )


def representation_of(dm: Any) -> Optional[str]:
    """Return 'centroid' / 'profile' / None from the dataset's metadata."""
    meta = getattr(getattr(dm, "ms", None), "meta", None)
    if getattr(meta, "centroid_spectrum", None) is not None:
        return "centroid"
    if getattr(meta, "profile_spectrum", None) is not None:
        return "profile"
    return None


def observed_mz_pool(dm: Any, sample_size: int = 100) -> np.ndarray:
    """Sorted pool of observed m/z (the peak list to match against).

    Continuous datasets expose one shared axis; per-spectrum datasets are
    pooled from a spread-out sample of spectra.
    """
    meta = getattr(getattr(dm, "ms", None), "meta", None)
    parser = dm.parser
    n_pixels = len(parser.coordinates)
    if n_pixels == 0:
        raise ValueError("imzML parser exposed no spectra.")

    if getattr(meta, "continuous", None):
        return np.sort(np.asarray(parser.getspectrum(0)[0], dtype=np.float64))

    count = max(1, min(int(sample_size), n_pixels))
    indices = np.unique(np.linspace(0, n_pixels - 1, count).astype(np.int64))
    pools = [
        mz
        for idx in indices
        if (mz := np.asarray(parser.getspectrum(int(idx))[0], dtype=np.float64)).size
    ]
    return np.sort(np.concatenate(pools)) if pools else np.zeros(0, dtype=np.float64)
