"""imzML metadata loading — a thin, direct wrapper over MassFlow.

``load_imzml`` is the agent-facing tool: it parses an imzML dataset's metadata
through ``MSDataManagerImzML``, groups it by category, and caches the result in
a sidecar so the file is parsed only once. It also reports the acquisition
facts MassFlow's metadata lacks — the ion polarity and its evidence, analyzer
class and ion source (see ``mzorbit.core.acquisition``) — and any automatic
repairs made while opening the file.

``set_acquisition`` records facts the user confirms (most often the polarity of
a processed file, whose imzML no longer carries it); every later tool picks
them up automatically.
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from massflow.data_manager import MSDataManagerImzML

from mzorbit.tools.biometa import normalized_view, read_biometa
from mzorbit.core.acquisition import assemble_facts
from mzorbit.core.cache import (
    read_block,
    read_manual_metadata,
    read_metadata,
    read_metadata_notes,
    record_user_acquisition,
    write_manual_metadata,
    write_metadata,
)
from mzorbit.core.dataset import check_imzml_files, open_dataset
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult, write_result_json

logger = logging.getLogger(__name__)

# MassFlow groups imzML metadata into sections keyed by the raw imzML element
# names. These labels rename each section to an agent-friendly category; unknown
# sections fall back to their raw name.
_SECTION_LABELS = {
    "fileDescription": "file_description",
    "referenceableParamGroupList": "spectrum_representation",
    "scanSettingsList": "scan_settings",
    "instrumentConfigurationList": "instrument_configuration",
    "other": "general",
}


def extract_categorized_metadata(
    data_manager: MSDataManagerImzML,
) -> dict[str, dict[str, Any]]:
    """Return the parsed imzML metadata grouped by agent-friendly category.

    Delegates the grouping to MassFlow's ``MetaDataBase.get_section`` so mzorbit
    stays a thin wrapper. Empty categories are omitted, and array-valued fields
    (e.g. the computed pixel mask) are dropped as internal artifacts.
    """
    meta = data_manager.ms.meta
    categorized: dict[str, dict[str, Any]] = {}
    for section in meta.sections():
        fields = {
            name: value
            for name, value in meta.get_section(section).items()
            if not isinstance(value, np.ndarray)
        }
        if fields:
            categorized[_SECTION_LABELS.get(section, section)] = fields
    return categorized


def _parse_metadata(imzml_path: str, *, max_threads: int) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Parse imzML metadata through MassFlow (no spectra loaded); return it with repair notes."""
    with open_dataset(imzml_path, max_threads=max_threads) as dm:
        return extract_categorized_metadata(dm), list(dm.mzorbit_notes)


def acquisition_summary(imzml_path: str, metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Polarity, analyzer and source facts from the file, the sidecar and the name."""
    instrument = metadata.get("instrument_configuration") or {}
    meta = SimpleNamespace(analyzer=instrument.get("analyzer"), source=instrument.get("source"))
    facts = assemble_facts(imzml_path, meta, recorded=read_block(imzml_path, "acquisition"))
    return {key: value for key, value in facts.items() if value is not None}


def _describe(metadata: dict[str, dict[str, Any]]) -> str:
    representation = metadata.get("spectrum_representation") or {}
    storage = metadata.get("file_description") or {}
    kind = (
        "profile" if representation.get("profile_spectrum")
        else "centroid" if representation.get("centroid_spectrum")
        else "unknown representation"
    )
    layout = "continuous" if storage.get("continuous") else "processed" if storage.get("processed") else "unknown storage"
    return f"{kind}, {layout}"


def _merge_categorized(
    parsed: dict[str, dict[str, Any]], manual: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Layer agent-supplied ``manual`` fields under the structured ``parsed`` ones.

    Manual fields only fill gaps -- a category or field the parser already
    populated wins, since ``update_metadata`` is meant to supplement missing
    content, not correct or override what was actually extracted from the file.
    """
    merged = {category: dict(fields) for category, fields in parsed.items()}
    for category, fields in manual.items():
        target = merged.setdefault(category, {})
        for key, value in fields.items():
            target.setdefault(key, value)
    return merged


def load_imzml(
    imzml_path: str,
    *,
    max_threads: int = 8,
    refresh: bool = False,
    output_dir: str | None = None,
) -> ToolResult:
    """Load an imzML dataset and return its parsed metadata grouped by category.

    The metadata is cached in a ``<base>.metadata.json`` sidecar next to the
    imzML. Unless ``refresh`` is set, a fresh sidecar is returned without
    re-parsing the file. ``details.acquisition`` adds the polarity (with its
    evidence), analyzer class and ion source; ``warnings`` lists automatic
    repairs made while opening the file.
    """
    tool_name = "load_imzml"
    try:
        imzml, ibd = check_imzml_files(imzml_path)
        metadata = None if refresh else read_metadata(imzml_path)
        cache_state = "hit"
        notes = read_metadata_notes(imzml_path)
        if metadata is None:
            metadata, notes = _parse_metadata(imzml_path, max_threads=max_threads)
            write_metadata(imzml_path, metadata, notes)
            cache_state = "miss"
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to load imzML dataset.", imzml_path, exc)

    # Surface user-provided biometa alongside (never inside) the file metadata.
    # It shares the sidecar as a top-level ``biometa`` block but is not
    # fingerprint-gated: write_metadata carries it across refreshes.
    biometa_view, _ = normalized_view(read_biometa(imzml_path))
    acquisition = acquisition_summary(imzml_path, metadata)
    polarity = acquisition.get("polarity")
    processing = read_block(imzml_path, "processing").get("history") or []

    result = ToolResult.success(
        tool_name,
        f"Loaded {imzml.name} ({_describe(metadata)}); polarity "
        f"{polarity or 'unknown'}"
        + (f" ({acquisition.get('polarity_source')})" if polarity else " — ask the user if adduct steps are needed")
        + (f"; produced by {len(processing)} recorded processing run(s)" if processing else "")
        + ".",
        imzml_path,
        details={
            "metadata": metadata,
            "biometa": biometa_view,
            "acquisition": acquisition,
            "processing_history": processing,
            "files": {
                "imzml_mb": round(imzml.stat().st_size / 1e6, 2),
                "ibd": ibd.name,
                "ibd_mb": round(ibd.stat().st_size / 1e6, 2),
            },
        },
        metrics={"cache": cache_state},
        warnings=notes,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


_POLARITIES = ("positive", "negative")


def set_acquisition(
    imzml_path: str,
    *,
    polarity: str | None = None,
    analyzer: str | None = None,
    ion_source: str | None = None,
) -> ToolResult:
    """Record acquisition facts the user confirmed; they override file evidence from now on.

    Use it when ``load_imzml`` reports the polarity as unknown (processed files
    lose the cvParam) or when the user corrects a detected value.
    """
    tool_name = "set_acquisition"
    if polarity is not None and polarity not in _POLARITIES:
        return ToolResult.failure(tool_name, f"polarity must be one of {_POLARITIES}.", imzml_path)
    facts = {"polarity": polarity, "analyzer": analyzer, "ion_source": ion_source}
    if all(value in (None, "") for value in facts.values()):
        return ToolResult.failure(
            tool_name, "Provide at least one of polarity, analyzer, ion_source.", imzml_path
        )
    try:
        check_imzml_files(imzml_path)
        block, path = record_user_acquisition(imzml_path, facts)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to record acquisition facts.", imzml_path, exc)
    return ToolResult.success(
        tool_name,
        "Recorded user-confirmed acquisition facts: "
        + ", ".join(f"{key}={value}" for key, value in facts.items() if value)
        + ".",
        imzml_path,
        details={"user": block.get("user", {})},
        artifacts={"metadata_json": str(path)} if path else None,
        warnings=None if path else ["Sidecar directory not writable; facts not persisted to disk."],
    )
