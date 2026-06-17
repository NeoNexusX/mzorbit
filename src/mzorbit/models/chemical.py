from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CHEMICAL_ANNOTATION_SCHEMA_VERSION = "1.0"

CHEMICAL_CONFIDENCE_LEVELS: tuple[str, ...] = (
    "high",
    "medium",
    "low",
    "unknown",
)

CHEMICAL_SOURCE_TYPES: tuple[str, ...] = (
    "public_database",
    "local_library",
    "rule_based",
    "manual",
    "unknown",
)

DEFAULT_CHEMICAL_DB_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "source_record_id": (
        "source_record_id",
        "lm_id",
        "LM_ID",
        "accession",
        "hmdb_id",
        "HMDB_ID",
        "chebi_id",
        "CHEBI_ID",
        "id",
        "ID",
    ),
    "compound_name": (
        "compound_name",
        "name",
        "NAME",
        "Common Name",
        "common_name",
        "SYSTEMATIC_NAME",
    ),
    "formula": (
        "formula",
        "FORMULA",
        "chemical_formula",
        "Chemical Formula",
    ),
    "exact_mass": (
        "exact_mass",
        "exactmass",
        "EXACT_MASS",
        "monoisotopic_mass",
        "Monoisotopic Mass",
        "monoisotopic_molecular_weight",
    ),
    "smiles": (
        "smiles",
        "SMILES",
        "canonical_smiles",
        "Canonical SMILES",
        "SMILES (pH7)",
    ),
    "inchi_key": (
        "inchi_key",
        "INCHI_KEY",
        "inchikey",
        "InChIKey",
    ),
    "class_label": (
        "class_label",
        "CATEGORY",
        "MAIN_CLASS",
        "SUB_CLASS",
        "Class",
        "class",
    ),
}


class ChemicalAnnotationValidationError(ValueError):
    """Raised when a chemical annotation payload is invalid."""


class ChemicalLibraryValidationError(ValueError):
    """Raised when local chemical library records are malformed."""


@dataclass(slots=True)
class ChemicalAnnotationCandidate:
    """One candidate molecular annotation for a target m/z."""

    formula: str
    smiles: str | None = None
    compound_name: str | None = None
    adduct: str | None = None
    charge: int | None = None
    ppm_error: float | None = None
    score: float | None = None
    confidence_level: str = "unknown"
    source_type: str = "unknown"
    source_name: str | None = None
    source_record_id: str | None = None
    notes: str | None = None
    additional_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChemicalAnnotationRecord:
    """All candidate annotations for one observed m/z target."""

    mz: float
    candidates: list[ChemicalAnnotationCandidate]
    intensity: float | None = None
    rank_strategy: str | None = None
    ppm_tolerance: float | None = None
    ion_mode: str | None = None
    query_label: str | None = None
    schema_version: str = CHEMICAL_ANNOTATION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChemicalLibraryEntry:
    """Normalized entry loaded from a local chemical annotation database."""

    source_name: str
    source_record_id: str | None
    compound_name: str | None
    formula: str
    exact_mass: float
    smiles: str | None = None
    inchi_key: str | None = None
    class_label: str | None = None
    additional_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdductRule:
    name: str
    ion_mode: str
    mass_delta: float
    charge: int
