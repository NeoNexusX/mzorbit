from __future__ import annotations

from typing import Any, Iterable, Mapping

from mzorbit.features.chemical.models import (
    CHEMICAL_ANNOTATION_SCHEMA_VERSION,
    CHEMICAL_CONFIDENCE_LEVELS,
    CHEMICAL_SOURCE_TYPES,
    AdductRule,
    ChemicalAnnotationCandidate,
    ChemicalAnnotationRecord,
    ChemicalAnnotationValidationError,
    ChemicalLibraryEntry,
    ChemicalLibraryValidationError,
    DEFAULT_CHEMICAL_DB_FIELD_ALIASES,
)

PROTON_MASS = 1.007276466812
SODIUM_MASS = 22.989218
POTASSIUM_MASS = 38.963158
AMMONIUM_MASS = 18.033823
WATER_MASS = 18.010565

COMMON_ADDUCT_RULES: tuple[AdductRule, ...] = (
    AdductRule(name="[M+H]+", ion_mode="positive", mass_delta=PROTON_MASS, charge=1),
    AdductRule(name="[M+Na]+", ion_mode="positive", mass_delta=SODIUM_MASS, charge=1),
    AdductRule(name="[M+K]+", ion_mode="positive", mass_delta=POTASSIUM_MASS, charge=1),
    AdductRule(name="[M+NH4]+", ion_mode="positive", mass_delta=AMMONIUM_MASS, charge=1),
    AdductRule(name="[M-H2O+H]+", ion_mode="positive", mass_delta=PROTON_MASS - WATER_MASS, charge=1),
    AdductRule(name="[M-H]-", ion_mode="negative", mass_delta=-PROTON_MASS, charge=-1),
    AdductRule(name="[M+Cl]-", ion_mode="negative", mass_delta=34.968853, charge=-1),
    AdductRule(name="[M+FA-H]-", ion_mode="negative", mass_delta=44.997654, charge=-1),
)


# -- m/z annotation engine ---------------------------------------------------

def annotate_mz_values(
    mz_values: Iterable[float],
    *,
    library_entries: list[ChemicalLibraryEntry],
    ion_mode: str = "positive",
    ppm_tolerance: float = 5.0,
    max_candidates_per_mz: int = 5,
    query_label_prefix: str = "mz",
) -> list[ChemicalAnnotationRecord]:
    """Annotate one or more observed m/z values using a local library."""
    normalized_ion_mode = _normalize_ion_mode(ion_mode)
    relevant_adducts = [rule for rule in COMMON_ADDUCT_RULES if rule.ion_mode == normalized_ion_mode]
    annotations: list[ChemicalAnnotationRecord] = []
    for index, mz in enumerate(mz_values):
        annotations.append(
            annotate_single_mz(
                float(mz),
                library_entries=library_entries,
                adduct_rules=relevant_adducts,
                ion_mode=normalized_ion_mode,
                ppm_tolerance=ppm_tolerance,
                max_candidates=max_candidates_per_mz,
                query_label=f"{query_label_prefix}_{index + 1}",
            )
        )
    return annotations


def annotate_single_mz(
    mz: float,
    *,
    library_entries: list[ChemicalLibraryEntry],
    adduct_rules: list[AdductRule] | tuple[AdductRule, ...] = COMMON_ADDUCT_RULES,
    ion_mode: str = "positive",
    ppm_tolerance: float = 5.0,
    max_candidates: int = 5,
    query_label: str | None = None,
) -> ChemicalAnnotationRecord:
    """Annotate a single m/z value against a normalized local chemical library."""
    normalized_ion_mode = _normalize_ion_mode(ion_mode)
    matches: list[dict[str, object]] = []
    for entry in library_entries:
        for adduct_rule in adduct_rules:
            if adduct_rule.ion_mode != normalized_ion_mode:
                continue
            theoretical_mz = _compute_theoretical_mz(entry.exact_mass, adduct_rule)
            ppm_error = _compute_ppm_error(observed_mz=mz, theoretical_mz=theoretical_mz)
            if abs(ppm_error) > ppm_tolerance:
                continue
            matches.append(
                {
                    "formula": entry.formula,
                    "smiles": entry.smiles,
                    "compound_name": entry.compound_name,
                    "adduct": adduct_rule.name,
                    "charge": adduct_rule.charge,
                    "ppm_error": ppm_error,
                    "score": _score_match(ppm_error=ppm_error, has_smiles=bool(entry.smiles)),
                    "confidence_level": _confidence_from_ppm(ppm_error),
                    "source_type": "public_database",
                    "source_name": entry.source_name,
                    "source_record_id": entry.source_record_id,
                    "notes": None,
                    "class_label": entry.class_label,
                    "theoretical_mz": theoretical_mz,
                }
            )

    matches.sort(key=lambda item: (abs(float(item["ppm_error"])), -float(item["score"] or 0.0)))
    limited_matches = matches[:max_candidates]
    return build_chemical_annotation_record(
        {
            "mz": mz,
            "ppm_tolerance": ppm_tolerance,
            "ion_mode": normalized_ion_mode,
            "rank_strategy": "ppm_error_then_score",
            "query_label": query_label,
            "candidates": limited_matches or [_build_unannotated_candidate()],
        }
    )


# -- chemical annotation schema builders -------------------------------------

def build_chemical_annotation_record(payload: Mapping[str, Any]) -> ChemicalAnnotationRecord:
    if not isinstance(payload, Mapping):
        raise ChemicalAnnotationValidationError("Chemical annotation record must be a mapping.")

    mz = _coerce_float(payload.get("mz"), field_name="mz", required=True)
    candidates_payload = payload.get("candidates")
    if not isinstance(candidates_payload, list) or not candidates_payload:
        raise ChemicalAnnotationValidationError(
            "Chemical annotation record requires a non-empty candidates list."
        )

    candidates = [build_chemical_annotation_candidate(item) for item in candidates_payload]
    return ChemicalAnnotationRecord(
        mz=mz,
        candidates=candidates,
        intensity=_coerce_float(payload.get("intensity"), field_name="intensity"),
        rank_strategy=_coerce_optional_str(payload.get("rank_strategy")),
        ppm_tolerance=_coerce_float(payload.get("ppm_tolerance"), field_name="ppm_tolerance"),
        ion_mode=_coerce_optional_str(payload.get("ion_mode")),
        query_label=_coerce_optional_str(payload.get("query_label")),
    )


def build_chemical_annotation_candidate(payload: Mapping[str, Any]) -> ChemicalAnnotationCandidate:
    """Validate and normalize one candidate annotation payload."""

    if not isinstance(payload, Mapping):
        raise ChemicalAnnotationValidationError("Chemical annotation candidate must be a mapping.")

    formula = _coerce_optional_str(payload.get("formula"))
    if not formula:
        raise ChemicalAnnotationValidationError("Chemical annotation candidate requires formula.")

    confidence_level = _normalize_enum(
        payload.get("confidence_level"),
        allowed=CHEMICAL_CONFIDENCE_LEVELS,
        field_name="confidence_level",
        default="unknown",
    )
    source_type = _normalize_enum(
        payload.get("source_type"),
        allowed=CHEMICAL_SOURCE_TYPES,
        field_name="source_type",
        default="unknown",
    )
    additional_fields = _extract_additional_fields(payload)
    return ChemicalAnnotationCandidate(
        formula=formula,
        smiles=_coerce_optional_str(payload.get("smiles")),
        compound_name=_coerce_optional_str(payload.get("compound_name")),
        adduct=_coerce_optional_str(payload.get("adduct")),
        charge=_coerce_int(payload.get("charge"), field_name="charge"),
        ppm_error=_coerce_float(payload.get("ppm_error"), field_name="ppm_error"),
        score=_coerce_float(payload.get("score"), field_name="score"),
        confidence_level=confidence_level,
        source_type=source_type,
        source_name=_coerce_optional_str(payload.get("source_name")),
        source_record_id=_coerce_optional_str(payload.get("source_record_id")),
        notes=_coerce_optional_str(payload.get("notes")),
        additional_fields=additional_fields,
    )


def build_chemical_annotation_template() -> dict[str, Any]:
    """Return a JSON-friendly template for chemical annotation outputs."""

    return {
        "schema_version": CHEMICAL_ANNOTATION_SCHEMA_VERSION,
        "mz": 0.0,
        "intensity": None,
        "rank_strategy": "ppm_error_then_score",
        "ppm_tolerance": 5.0,
        "ion_mode": "positive",
        "query_label": "",
        "candidates": [
            {
                "formula": "",
                "smiles": "",
                "compound_name": "",
                "adduct": "",
                "charge": 1,
                "ppm_error": 0.0,
                "score": 0.0,
                "confidence_level": "unknown",
                "source_type": "public_database",
                "source_name": "",
                "source_record_id": "",
                "notes": "",
            }
        ],
    }


def build_chemical_annotation_context(
    annotations: list[ChemicalAnnotationRecord] | None,
) -> dict[str, Any]:
    """Build an agent-friendly context summary from chemical annotations."""

    if not annotations:
        return {
            "provided": False,
            "schema_version": CHEMICAL_ANNOTATION_SCHEMA_VERSION,
            "annotation_count": 0,
            "candidate_count": 0,
            "top_hits": [],
        }

    top_hits: list[dict[str, Any]] = []
    candidate_count = 0
    for record in annotations:
        candidate_count += len(record.candidates)
        top_candidate = record.candidates[0]
        top_hits.append(
            {
                "mz": record.mz,
                "formula": top_candidate.formula,
                "smiles": top_candidate.smiles,
                "compound_name": top_candidate.compound_name,
                "confidence_level": top_candidate.confidence_level,
                "source_name": top_candidate.source_name,
            }
        )

    return {
        "provided": True,
        "schema_version": CHEMICAL_ANNOTATION_SCHEMA_VERSION,
        "annotation_count": len(annotations),
        "candidate_count": candidate_count,
        "top_hits": top_hits,
    }


# -- internal helpers --------------------------------------------------------

def _compute_theoretical_mz(exact_mass: float, adduct_rule: AdductRule) -> float:
    return (exact_mass + adduct_rule.mass_delta) / abs(adduct_rule.charge)


def _compute_ppm_error(*, observed_mz: float, theoretical_mz: float) -> float:
    return ((observed_mz - theoretical_mz) / theoretical_mz) * 1_000_000.0


def _score_match(*, ppm_error: float, has_smiles: bool) -> float:
    base_score = max(0.0, 1.0 - (abs(ppm_error) / 10.0))
    if has_smiles:
        base_score += 0.05
    return round(base_score, 6)


def _confidence_from_ppm(ppm_error: float) -> str:
    error = abs(ppm_error)
    if error <= 2.0:
        return "high"
    if error <= 5.0:
        return "medium"
    return "low"


def _normalize_ion_mode(ion_mode: str) -> str:
    normalized = str(ion_mode).strip().lower()
    if normalized in {"positive", "pos", "+"}:
        return "positive"
    if normalized in {"negative", "neg", "-"}:
        return "negative"
    raise ValueError(f"Unsupported ion_mode: {ion_mode!r}")


def _build_unannotated_candidate() -> dict[str, object]:
    return {
        "formula": "unannotated",
        "smiles": None,
        "compound_name": None,
        "adduct": None,
        "charge": None,
        "ppm_error": None,
        "score": 0.0,
        "confidence_level": "unknown",
        "source_type": "unknown",
        "source_name": None,
        "source_record_id": None,
        "notes": "No candidate matched the local library under the configured ppm tolerance.",
    }


def _coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_float(value: Any, *, field_name: str, required: bool = False) -> float | None:
    if value is None or value == "":
        if required:
            raise ChemicalAnnotationValidationError(f"{field_name} is required.")
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ChemicalAnnotationValidationError(f"{field_name} must be numeric.") from exc


def _coerce_int(value: Any, *, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ChemicalAnnotationValidationError(f"{field_name} must be an integer.") from exc


def _normalize_enum(
    value: Any,
    *,
    allowed: tuple[str, ...],
    field_name: str,
    default: str,
) -> str:
    normalized = _coerce_optional_str(value)
    if normalized is None:
        return default
    lowered = normalized.casefold()
    for item in allowed:
        if lowered == item.casefold():
            return item
    raise ChemicalAnnotationValidationError(
        f"{field_name} must be one of {', '.join(allowed)}, got {normalized!r}."
    )


def _extract_additional_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    known_fields = {
        "formula",
        "smiles",
        "compound_name",
        "adduct",
        "charge",
        "ppm_error",
        "score",
        "confidence_level",
        "source_type",
        "source_name",
        "source_record_id",
        "notes",
    }
    return {str(key): value for key, value in payload.items() if str(key) not in known_fields}


# -- chemical library parsing (merged from core/chemical/library.py) --


def parse_chemical_library_rows(
    rows: list[list[str]],
    *,
    source_name: str,
    field_aliases: dict[str, tuple[str, ...]] | None = None,
) -> list[ChemicalLibraryEntry]:
    """Parse tabular rows from a chemical library export into normalized entries."""
    if not rows:
        raise ChemicalLibraryValidationError("Chemical library table is empty.")

    aliases = field_aliases or DEFAULT_CHEMICAL_DB_FIELD_ALIASES
    header_index = detect_header_row(rows, field_aliases=aliases)
    header = rows[header_index]
    if not any(alias in header for alias in aliases["exact_mass"]):
        raise ChemicalLibraryValidationError(
            "Chemical library table requires an exact mass column "
            f"(e.g. {', '.join(aliases['exact_mass'][:3])})."
        )

    data_rows = rows[header_index + 1 :]
    dict_rows = [dict(zip(header, row, strict=False)) for row in data_rows]

    entries: list[ChemicalLibraryEntry] = []
    for row in dict_rows:
        if not any(_normalize_text(value) is not None for value in row.values()):
            continue
        try:
            entries.append(
                build_chemical_library_entry(row, source_name=source_name, field_aliases=aliases)
            )
        except ChemicalLibraryValidationError:
            continue

    if not entries:
        raise ChemicalLibraryValidationError(
            "No valid chemical library entries were found after parsing the table."
        )
    return entries


def build_chemical_library_entry(
    row: dict[str, Any],
    *,
    source_name: str,
    field_aliases: dict[str, tuple[str, ...]] | None = None,
) -> ChemicalLibraryEntry:
    """Normalize one row from a downloaded chemical library table."""
    aliases = field_aliases or DEFAULT_CHEMICAL_DB_FIELD_ALIASES
    formula = _extract_first_value(row, aliases["formula"])
    exact_mass_raw = _extract_first_value(row, aliases["exact_mass"])
    if formula is None:
        raise ChemicalLibraryValidationError("Chemical library entry requires a formula column.")
    if exact_mass_raw is None:
        raise ChemicalLibraryValidationError("Chemical library entry requires an exact mass column.")

    try:
        exact_mass = float(exact_mass_raw)
    except (TypeError, ValueError) as exc:
        raise ChemicalLibraryValidationError(
            f"Chemical library entry exact mass must be numeric, got {exact_mass_raw!r}."
        ) from exc

    return ChemicalLibraryEntry(
        source_name=source_name,
        source_record_id=_extract_first_value(row, aliases["source_record_id"]),
        compound_name=_extract_first_value(row, aliases["compound_name"]),
        formula=formula,
        exact_mass=exact_mass,
        smiles=_extract_first_value(row, aliases["smiles"]),
        inchi_key=_extract_first_value(row, aliases["inchi_key"]),
        class_label=_extract_first_value(row, aliases["class_label"]),
        additional_fields=_extract_additional_library_fields(row, aliases),
    )


def summarize_chemical_library(entries: Iterable[ChemicalLibraryEntry]) -> dict[str, Any]:
    """Return a lightweight summary for a loaded local chemical library."""
    entries_list = list(entries)
    source_names = sorted({entry.source_name for entry in entries_list})
    formulas = sorted({entry.formula for entry in entries_list if entry.formula})
    return {
        "entry_count": len(entries_list),
        "source_names": source_names,
        "unique_formula_count": len(formulas),
        "entries_with_smiles": sum(1 for entry in entries_list if entry.smiles),
    }


def detect_header_row(
    rows: list[list[str]],
    *,
    field_aliases: dict[str, tuple[str, ...]],
) -> int:
    required_aliases = set(field_aliases["formula"]) | set(field_aliases["exact_mass"])
    for index, row in enumerate(rows[:10]):
        if required_aliases.intersection(set(row)):
            return index
    raise ChemicalLibraryValidationError(
        "Failed to detect a supported header row in the first 10 lines of the chemical library table."
    )


def _extract_first_value(row: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if alias in row:
            normalized = _normalize_text(row[alias])
            if normalized is not None:
                return normalized
    return None


def _normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_additional_library_fields(
    row: dict[str, Any],
    aliases: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    known_fields = {alias for options in aliases.values() for alias in options}
    return {key: value for key, value in row.items() if key not in known_fields}
