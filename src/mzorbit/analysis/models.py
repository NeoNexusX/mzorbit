"""Domain models for MSI analysis results."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Adduct:
    """One adduct ionization rule.

    ``mass_shift`` is the net mass added to the neutral M to form the ion.
    """
    name: str
    polarity: str
    charge: int
    mass_shift: float
    n_mer: int = 1
    is_default: bool = True
    ion_sources: Optional[frozenset[str]] = None


@dataclass
class AdductHit:
    """One candidate adduct's m/z and its nearest observed peak."""
    adduct: str
    polarity: str
    theoretical_mz: float
    matched_mz: Optional[float] = None
    ppm: Optional[float] = None
    within_tol: bool = False
    matched: bool = False
    is_best: bool = False


@dataclass
class CompoundAnnotation:
    """All adduct candidates for one compound with the best dataset match."""
    name: str
    monoisotopic_mass: float
    best_adduct: Optional[str] = None
    best_mz: Optional[float] = None
    best_ppm: Optional[float] = None
    best_within_tol: bool = False
    hits: list[AdductHit] = field(default_factory=list)


@dataclass
class MassAxisProfile:
    """Descriptive m/z-axis characteristics of an imzML acquisition."""
    axis_kind: str
    is_continuous: Optional[bool]
    representation: Optional[str]
    mz_min: float
    mz_max: float
    n_mz_bins: Optional[int]
    mz_spacing_median: float
    mz_spacing_uniform: bool
    sampling_density: float
    n_spectra_sampled: int
    mz_sorted: Optional[bool] = None
    points_per_spectrum_median: Optional[float] = None
    empty_spectra_sampled: int = 0


@dataclass
class SpatialProfile:
    """Descriptive spatial layout of an imzML acquisition."""
    image_shape: tuple[int, int]
    n_pixels_acquired: int
    n_pixels_grid: Optional[int]
    occupancy: Optional[float]
    bounding_box: dict[str, int]
    pixel_size_um: tuple[Optional[float], Optional[float]]
    physical_extent_mm: tuple[Optional[float], Optional[float]]
    duplicate_coordinates: int = 0
    z_levels: int = 1
    coordinate_base: int = 1
    bounding_box_fill: Optional[float] = None


@dataclass
class IonStructureScore:
    """Structural-information metrics for one ion image."""
    mz: float
    effective_pixels: int
    tissue_pixels: int
    occupancy_fraction: float
    spatial_autocorr: float
    dynamic_range: float


@dataclass
class ClusterMarkers:
    """The most enriched m/z for one cluster."""
    cluster: int
    color: str
    n_pixels: int
    markers: list[dict[str, float]] = field(default_factory=list)
