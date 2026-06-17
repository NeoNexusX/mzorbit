from __future__ import annotations

from typing import Any, Iterable

from mzorbit.models.chemical import (
    DEFAULT_CHEMICAL_DB_FIELD_ALIASES,
    ChemicalLibraryEntry,
    ChemicalLibraryValidationError,
)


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
        additional_fields=_extract_additional_fields(row, aliases),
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


def _extract_additional_fields(
    row: dict[str, Any],
    aliases: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    known_fields = {alias for options in aliases.values() for alias in options}
    return {key: value for key, value in row.items() if key not in known_fields}
