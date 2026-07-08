"""imzML metadata loading — a thin, direct wrapper over MassFlow.

``load_imzml`` is the agent-facing tool: it parses an imzML dataset's metadata
through ``MSDataManagerImzML``, groups it by category, and caches the result in
a sidecar so the file is parsed only once.

Structured extraction only recognizes the CV terms MassFlow's META_INDEX knows
about; a file using vendor-specific or otherwise uncovered terms can come back
with gaps. ``probe_imzml_header`` and ``update_metadata`` are the fallback for
that: the agent reads the raw XML header itself, then persists whatever it
finds as a supplement (see their docstrings for the intended sequence).
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any

import numpy as np
from massflow.data_manager import MSDataManagerImzML

from mzorbit.tools.biometa import normalized_view, read_biometa
from mzorbit.core.cache import (
    read_manual_metadata,
    read_metadata,
    write_manual_metadata,
    write_metadata,
)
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


def _parse_metadata(imzml_path: str, *, max_threads: int) -> dict[str, dict[str, Any]]:
    """Parse imzML metadata directly through MassFlow (no spectra are loaded)."""
    with MSDataManagerImzML(filepath=imzml_path, max_threads=max_threads) as dm:
        dm.extract_metadata()  # populate dm.ms.meta from the parser
        return extract_categorized_metadata(dm)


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
    re-parsing the file.
    """
    tool_name = "load_imzml"
    try:
        metadata = None if refresh else read_metadata(imzml_path)
        cache_state = "hit"
        if metadata is None:
            metadata = _parse_metadata(imzml_path, max_threads=max_threads)
            write_metadata(imzml_path, metadata)
            cache_state = "miss"
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("load_imzml failed for %s", imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to load imzML dataset.",
            imzml_path,
            errors=[str(exc)],
        )

    # Surface user-provided biometa alongside (never inside) the file metadata.
    # It shares the sidecar as a top-level ``biometa`` block but is not
    # fingerprint-gated: write_metadata carries it across refreshes.
    biometa_view, _ = normalized_view(read_biometa(imzml_path))

    result = ToolResult.success(
        tool_name,
        "Loaded imzML dataset and extracted metadata by category.",
        imzml_path,
        details={"metadata": metadata, "biometa": biometa_view},
        metrics={"cache": cache_state},
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
