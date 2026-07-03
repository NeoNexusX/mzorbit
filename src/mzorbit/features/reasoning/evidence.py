from __future__ import annotations

from typing import Any

from mzorbit.features.chemical.core import build_chemical_annotation_context


def build_unified_evidence(
    *,
    biological_context: dict[str, Any] | None = None,
    instrument_context: dict[str, Any] | None = None,
    chemical_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one evidence object for downstream agent reasoning.

    Empty placeholders for biological/instrument context are a minimal
    ``{"provided": False}`` marker; chemical context still uses
    ``build_chemical_annotation_context(None)`` to define its shape.
    """
    biological = biological_context or {"provided": False}
    instrument = instrument_context or {"provided": False}
    chemical = chemical_context or build_chemical_annotation_context(None)
    primary_sources = []
    if biological.get("provided"):
        primary_sources.append("biological")
    if chemical.get("provided"):
        primary_sources.append("chemical")

    return {
        "primary_sources": primary_sources,
        "biological_context": biological,
        "instrument_context": instrument,
        "chemical_context": chemical,
        "ready_for_integrated_conclusion": bool(primary_sources),
    }
