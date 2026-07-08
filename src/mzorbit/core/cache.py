"""Sidecar cache for extracted imzML metadata.

The first successful load writes the categorized metadata to a
``<base>.metadata.json`` file next to the imzML. Later loads read it back
directly — as long as the source files are unchanged — so the imzML is parsed
only once. The cache is best-effort: an unwritable directory is not an error.

The same sidecar also carries a top-level ``biometa`` key holding user-provided
sample facts (see ``mzorbit.tools.biometa``), and a top-level ``manual_metadata``
key holding agent-supplied fields that supplement gaps in structured extraction
(see ``mzorbit.tools.metadata.update_metadata``). Both are *not*
fingerprint-gated: ``write_metadata`` deliberately preserves existing
``biometa``/``manual_metadata`` blocks when it regenerates the parsed metadata,
so a refresh or reprocessing never wipes them.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import os

from mzorbit.core.result import make_json_safe

SCHEMA_VERSION = 1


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


def write_metadata(imzml_path: str | Path, metadata: dict[str, Any]) -> Path | None:
    """Persist metadata to the sidecar with an atomic write.

    Any existing ``biometa``/``manual_metadata`` blocks are carried over
    unchanged: neither is derived from the file's parsed content, so a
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
    if isinstance(existing.get("biometa"), dict):
        payload["biometa"] = existing["biometa"]
    if isinstance(existing.get("manual_metadata"), dict):
        payload["manual_metadata"] = existing["manual_metadata"]
    return write_payload(imzml_path, payload)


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
