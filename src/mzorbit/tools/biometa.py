"""Biological sample metadata (biometa) — user-provided, durably cached.

Organism, organism part and condition describe the *sample*, not the file, so
they cannot be parsed from the imzML. They are collected from the user and
stored as a top-level ``biometa`` block inside the shared ``<base>.metadata.json``
sidecar — a sub-item of the metadata cache, alongside (never inside) the parsed
file metadata. Although they share a file, biometa is *not* fingerprint-gated:
``cache.write_metadata`` carries the block forward on every refresh, so a
metadata refresh or reprocessing never wipes user-provided sample facts.

Two agent-facing tools:
    - ``get_biometa``: read the stored fields and report which are still missing
      so the agent can ask the user for them.
    - ``set_biometa``: merge-write the fields the user supplied (partial updates
      allowed); calling it repeatedly fills the record incrementally.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import logging

from mzorbit.core import cache
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

# The biometa fields, in ask/display order.
BIOMETA_FIELDS: tuple[str, ...] = ("organism", "organism_part", "condition")


def read_biometa(imzml_path: str | Path) -> dict[str, Any]:
    """Return the stored biometa values, or an empty dict when none exist.

    Read straight from the raw sidecar payload (ungated), so user-provided
    sample facts stay valid even when the parsed metadata is stale.
    """
    values = cache.read_payload(imzml_path).get("biometa")
    return values if isinstance(values, dict) else {}


def write_biometa(
    imzml_path: str | Path, updates: dict[str, Any]
) -> tuple[dict[str, Any], Path | None]:
    """Merge non-empty ``updates`` into the sidecar; return (merged, path|None).

    Existing values are preserved unless overwritten, so the record can be built
    up over several calls. The rest of the metadata sidecar (parsed metadata,
    source fingerprint) is left untouched. A best-effort atomic write; an
    unwritable directory yields ``None`` for the path without losing the merged
    values in memory.
    """
    payload = cache.read_payload(imzml_path)
    merged = dict(payload.get("biometa") if isinstance(payload.get("biometa"), dict) else {})
    for field in BIOMETA_FIELDS:
        value = updates.get(field)
        if isinstance(value, str):
            value = value.strip()
        if value:
            merged[field] = value

    payload.setdefault("schema_version", cache.SCHEMA_VERSION)
    payload["biometa"] = merged
    path = cache.write_payload(imzml_path, payload)
    if path is None:
        logger.warning("Could not persist biometa into metadata sidecar for %s", imzml_path)
    return merged, path


def normalized_view(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return (all-fields view with None for blanks, list of missing fields)."""
    view = {field: (values.get(field) or None) for field in BIOMETA_FIELDS}
    missing = [field for field in BIOMETA_FIELDS if not view[field]]
    return view, missing


def get_biometa(imzml_path: str) -> ToolResult:
    """Read biometa; report which fields are missing so the agent can ask the user."""
    tool_name = "get_biometa"
    view, missing = normalized_view(read_biometa(imzml_path))
    if missing:
        message = (
            "Biometa incomplete. Ask the user for: "
            + ", ".join(missing)
            + "; then call set_biometa with the answers."
        )
    else:
        message = "Biometa is complete."
    return ToolResult.success(
        tool_name,
        message,
        imzml_path,
        details={
            "biometa": view,
            "missing": missing,
            "complete": not missing,
            "needs_user_input": bool(missing),
        },
    )


def set_biometa(
    imzml_path: str,
    *,
    organism: str | None = None,
    organism_part: str | None = None,
    condition: str | None = None,
) -> ToolResult:
    """Persist biometa collected from the user (partial updates are merged in)."""
    tool_name = "set_biometa"
    updates = {
        "organism": organism,
        "organism_part": organism_part,
        "condition": condition,
    }
    provided = {k: v for k, v in updates.items() if isinstance(v, str) and v.strip()}
    if not provided:
        return ToolResult.failure(
            tool_name,
            "No biometa fields provided. Supply at least one of: "
            + ", ".join(BIOMETA_FIELDS)
            + ".",
            imzml_path,
            errors=["At least one biometa field is required."],
        )

    merged, path = write_biometa(imzml_path, updates)
    view, missing = normalized_view(merged)
    message = (
        "Saved biometa; all fields set."
        if not missing
        else "Saved biometa. Still missing: " + ", ".join(missing) + "."
    )
    return ToolResult.success(
        tool_name,
        message,
        imzml_path,
        details={
            "biometa": view,
            "missing": missing,
            "complete": not missing,
            "saved_fields": sorted(provided),
        },
        artifacts={"metadata_json": str(path)} if path else None,
        warnings=None if path else ["Sidecar directory not writable; biometa not persisted to disk."],
    )
