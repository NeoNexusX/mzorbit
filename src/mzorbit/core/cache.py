"""Sidecar cache for extracted imzML metadata.

The first successful load writes the categorized metadata to a
``<base>.metadata.json`` file next to the imzML. Later loads read it back
directly — as long as the source files are unchanged — so the imzML is parsed
only once. The cache is best-effort: an unwritable directory is not an error.

The same sidecar also carries top-level blocks that are *not* derived from the
file's parsed content and are therefore not fingerprint-gated:

* ``biometa`` — user-provided sample facts (see ``mzorbit.tools.biometa``);
* ``manual_metadata`` — agent-supplied fields supplementing structured extraction;
* ``acquisition`` — acquisition facts confirmed by the user (``user``) or
  inherited from the dataset a processing run started from (``inherited``),
  e.g. the ion polarity MassFlow's writer drops (see ``mzorbit.core.acquisition``);
* ``processing`` — provenance written by ``finalize_preprocessing`` and the other
  writers: input file, applied steps and parameters, timestamp.

``write_metadata`` preserves all of them when it regenerates the parsed
metadata, so a refresh or reprocessing never wipes them.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import os

from mzorbit.core.result import make_json_safe

SCHEMA_VERSION = 1

# Sidecar blocks that survive metadata refreshes (not fingerprint-gated).
DURABLE_BLOCKS: tuple[str, ...] = ("biometa", "manual_metadata", "acquisition", "processing")


def sidecar_path(imzml_path: str | Path) -> Path:
    """Return the sidecar path (``example.imzML`` -> ``example.metadata.json``)."""
    base = Path(imzml_path)
    return base.with_name(base.stem + ".metadata.json")


def _fingerprint(imzml_path: str | Path) -> dict[str, Any]:
    """Identity of the source files; any change invalidates the cache."""
    base = Path(imzml_path)
    ibd = base.with_name(base.stem + ".ibd")
    fp: dict[str, Any] = {"name": base.name}
    for label, path in (("imzml", base), ("ibd", ibd)):
        try:
            stat = path.stat()
            fp[f"{label}_mtime"], fp[f"{label}_size"] = stat.st_mtime, stat.st_size
        except OSError:
            fp[f"{label}_mtime"] = fp[f"{label}_size"] = None
    return fp


def read_payload(imzml_path: str | Path) -> dict[str, Any]:
    """Return the raw sidecar payload, or an empty dict when absent/unreadable.

    This is ungated: it does not check the schema version or source fingerprint,
    so callers that need durable, non-file metadata (e.g. biometa) can read it
    even when the parsed metadata is stale.
    """
    path = sidecar_path(imzml_path)
    if not path.exists():
        return {}
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return cached if isinstance(cached, dict) else {}


def write_payload(imzml_path: str | Path, payload: dict[str, Any]) -> Path | None:
    """Atomically write ``payload`` to the sidecar; None if the dir is unwritable."""
    path = sidecar_path(imzml_path)
    try:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return path
    except OSError:
        return None


def read_metadata(imzml_path: str | Path) -> dict[str, Any] | None:
    """Return cached metadata when the sidecar is present and still fresh."""
    cached = read_payload(imzml_path)
    if not cached or cached.get("schema_version") != SCHEMA_VERSION:
        return None
    if cached.get("source") != _fingerprint(imzml_path):
        return None
    return cached.get("metadata")


def read_metadata_notes(imzml_path: str | Path) -> list[str]:
    """Notes recorded when the cached metadata was parsed (automatic repairs)."""
    notes = read_payload(imzml_path).get("notes")
    return [str(note) for note in notes] if isinstance(notes, list) else []


def write_metadata(
    imzml_path: str | Path, metadata: dict[str, Any], notes: list[str] | None = None
) -> Path | None:
    """Persist metadata (and the parse notes) to the sidecar with an atomic write.

    Existing durable blocks (see :data:`DURABLE_BLOCKS`) are carried over
    unchanged: none is derived from the file's parsed content, so a
    fingerprint-driven refresh must not discard them.

    Returns the sidecar path, or None when the directory is not writable — the
    caller still has its result, so a failed cache write is not fatal.
    """
    existing = read_payload(imzml_path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": _fingerprint(imzml_path),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": make_json_safe(metadata),
    }
    if notes:
        payload["notes"] = list(notes)
    for block in DURABLE_BLOCKS:
        if isinstance(existing.get(block), dict):
            payload[block] = existing[block]
    return write_payload(imzml_path, payload)


def read_block(imzml_path: str | Path, block: str) -> dict[str, Any]:
    """Return one durable sidecar block, or {} when absent."""
    values = read_payload(imzml_path).get(block)
    return values if isinstance(values, dict) else {}


def write_block(imzml_path: str | Path, block: str, values: dict[str, Any]) -> Path | None:
    """Replace one durable sidecar block, leaving the rest of the sidecar untouched."""
    payload = read_payload(imzml_path)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload[block] = make_json_safe(values)
    return write_payload(imzml_path, payload)


def record_user_acquisition(imzml_path: str | Path, facts: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
    """Merge user-confirmed acquisition facts (e.g. polarity) into the sidecar."""
    block = read_block(imzml_path, "acquisition")
    user = dict(block.get("user") or {})
    user.update({key: value for key, value in facts.items() if value not in (None, "")})
    block["user"] = user
    return block, write_block(imzml_path, "acquisition", block)


def inherit_into(output_path: str | Path, source_path: str | Path, facts: dict[str, Any], processing: dict[str, Any]) -> Path | None:
    """Give a newly written dataset its source's acquisition facts, biometa and provenance.

    MassFlow's writer drops facts such as the ion polarity; storing them in the
    output's sidecar lets every later tool keep using them automatically.
    """
    payload = read_payload(output_path)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    source_payload = read_payload(source_path)
    acquisition = dict(payload.get("acquisition") or {})
    acquisition["inherited"] = make_json_safe({k: v for k, v in facts.items() if v is not None})
    acquisition["inherited_from"] = str(source_path)
    source_user = (source_payload.get("acquisition") or {}).get("user")
    if isinstance(source_user, dict) and source_user:
        acquisition["user"] = {**source_user, **(acquisition.get("user") or {})}
    payload["acquisition"] = acquisition
    if isinstance(source_payload.get("biometa"), dict) and not isinstance(payload.get("biometa"), dict):
        payload["biometa"] = source_payload["biometa"]
    history = list((source_payload.get("processing") or {}).get("history") or [])
    history.append(make_json_safe(processing))
    payload["processing"] = {"history": history}
    return write_payload(output_path, payload)


def read_manual_metadata(imzml_path: str | Path) -> dict[str, dict[str, Any]]:
    """Return the stored manual-metadata block, or {} when none exists.

    Read straight from the raw sidecar payload (ungated), so agent-supplied
    supplementary fields stay valid even when the parsed metadata is stale.
    """
    values = read_payload(imzml_path).get("manual_metadata")
    return values if isinstance(values, dict) else {}


def write_manual_metadata(
    imzml_path: str | Path, updates: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], Path | None]:
    """Merge ``updates`` ({category: {field: value}}) into the sidecar's manual block.

    Existing values are preserved unless overwritten, so the block can be built
    up over several calls -- mirrors ``biometa.write_biometa``'s merge shape,
    one level deeper (per-category instead of flat).
    """
    payload = read_payload(imzml_path)
    merged = {
        category: dict(fields)
        for category, fields in payload.get("manual_metadata", {}).items()
        if isinstance(fields, dict)
    } if isinstance(payload.get("manual_metadata"), dict) else {}

    for category, fields in updates.items():
        if not isinstance(fields, dict):
            continue
        target = merged.setdefault(category, {})
        for key, value in fields.items():
            if value is None:
                continue
            target[key] = value

    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload["manual_metadata"] = merged
    path = write_payload(imzml_path, payload)
    return merged, path
