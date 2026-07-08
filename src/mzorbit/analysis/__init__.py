"""Pure calculation and data models for MSI analysis.

This module contains deterministic domain-layer computations that turn raw
imzML datasets into descriptive profiles and annotations. No agent/MCP/JSON
concepts live here; it's a pure computation layer.
"""

from mzorbit.analysis.models import (
    Adduct,
    AdductHit,
    CompoundAnnotation,
    MassAxisProfile,
    SpatialProfile,
    IonStructureScore,
    ClusterMarkers,
)
from mzorbit.analysis.annotation import (
    adducts_for,
    annotate_compound,
    compute_mz,
    observed_mz_pool,
    representation_of,
)
from mzorbit.analysis.mass_axis import compute_mass_axis_profile
from mzorbit.analysis.spatial import compute_spatial_profile
from mzorbit.analysis.clusters import cluster_marker_ions
from mzorbit.analysis.structure import score_ion_structure

__all__ = [
    "Adduct",
    "AdductHit",
    "CompoundAnnotation",
    "MassAxisProfile",
    "SpatialProfile",
    "IonStructureScore",
    "ClusterMarkers",
    "adducts_for",
    "annotate_compound",
    "compute_mz",
    "observed_mz_pool",
    "representation_of",
    "compute_mass_axis_profile",
    "compute_spatial_profile",
    "cluster_marker_ions",
    "score_ion_structure",
]
