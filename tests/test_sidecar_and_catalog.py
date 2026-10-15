"""Tests for sidecar inheritance (polarity/biometa/provenance) and catalog integrity."""

from __future__ import annotations

import inspect
import json

from mzorbit.catalog import TOOL_CATALOG
from mzorbit.core import cache
from mzorbit.tools.metadata import set_acquisition


def test_user_acquisition_is_recorded_and_merged(tmp_path) -> None:
    imzml = tmp_path / "a.imzML"
    imzml.write_text("<mzML/>")
    (tmp_path / "a.ibd").write_bytes(b"\0")

    first = set_acquisition(str(imzml), polarity="negative")
    second = set_acquisition(str(imzml), ion_source="MALDI")

    assert first.ok and second.ok
    assert cache.read_block(imzml, "acquisition")["user"] == {"polarity": "negative", "ion_source": "MALDI"}


def test_set_acquisition_rejects_bad_polarity(tmp_path) -> None:
    assert set_acquisition(str(tmp_path / "a.imzML"), polarity="both").ok is False


def test_outputs_inherit_facts_biometa_and_history(tmp_path) -> None:
    raw, mid, final = tmp_path / "raw.imzML", tmp_path / "mid.imzML", tmp_path / "final.imzML"
    cache.write_payload(raw, {"biometa": {"organism": "mouse"}, "acquisition": {"user": {"polarity": "negative"}}})

    cache.inherit_into(mid, raw, {"polarity": "negative", "bin_width_da": 0.12}, {"tool": "finalize", "steps": [1]})
    cache.inherit_into(final, mid, {"polarity": "negative"}, {"tool": "finalize", "steps": [2]})

    payload = json.loads(cache.sidecar_path(final).read_text())
    assert payload["biometa"] == {"organism": "mouse"}
    assert payload["acquisition"]["user"] == {"polarity": "negative"}
    assert payload["acquisition"]["inherited_from"] == str(mid)
    assert [entry["steps"] for entry in payload["processing"]["history"]] == [[1], [2]]


def test_metadata_refresh_keeps_durable_blocks(tmp_path) -> None:
    imzml = tmp_path / "x.imzML"
    cache.write_payload(imzml, {"acquisition": {"user": {"polarity": "positive"}}, "processing": {"history": [1]}})

    cache.write_metadata(imzml, {"general": {"name": "x"}}, notes=["repaired"])

    payload = cache.read_payload(imzml)
    assert payload["acquisition"]["user"]["polarity"] == "positive"
    assert payload["processing"] == {"history": [1]}
    assert cache.read_metadata_notes(imzml) == ["repaired"]


def test_every_catalog_param_is_accepted_by_its_function() -> None:
    names = [spec.name for spec in TOOL_CATALOG]
    assert len(names) == len(set(names))
    for spec in TOOL_CATALOG:
        spec.signature()  # required-before-optional ordering
        accepted = inspect.signature(spec.load_fn()).parameters
        missing = [p.name for p in spec.params if p.destination not in accepted]
        assert not missing, f"{spec.name}: {missing}"
