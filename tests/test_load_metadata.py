"""Tests for load_imzml: categorized-metadata extraction and sidecar caching."""

from __future__ import annotations

import numpy as np

from massflow.module.ms_meta_data_imzml import MetaDataImzMl

from mzorbit.core import cache
from mzorbit.tools import biometa
from mzorbit.tools.metadata import extract_categorized_metadata, load_imzml


class _StubMS:
    def __init__(self, meta: MetaDataImzMl) -> None:
        self.meta = meta


class _StubDataManager:
    """Minimal stand-in exposing the ``ms.meta`` extract path relies on."""

    def __init__(self, meta: MetaDataImzMl) -> None:
        self.ms = _StubMS(meta)


def _populated_meta() -> MetaDataImzMl:
    meta = MetaDataImzMl(name="sample")
    meta.processed = True
    meta.profile_spectrum = True
    meta.ms1_spectrum = True
    meta.max_count_of_pixels_x = 238
    meta.max_count_of_pixels_y = 372
    meta.pixel_size_x = 20.0
    meta.scan_pattern = "flyback"
    meta.mask = np.zeros((4, 3), dtype=np.int8)  # array-valued: must be dropped
    return meta


# --- categorized metadata extraction ---------------------------------------


def test_extract_groups_metadata_by_category() -> None:
    metadata = extract_categorized_metadata(_StubDataManager(_populated_meta()))

    assert metadata["file_description"] == {"processed": True}
    assert metadata["spectrum_representation"] == {
        "profile_spectrum": True,
        "ms1_spectrum": True,
    }
    assert metadata["scan_settings"]["max_count_of_pixels_x"] == 238
    assert metadata["scan_settings"]["pixel_size_x"] == 20.0
    assert metadata["scan_settings"]["scan_pattern"] == "flyback"
    assert metadata["general"]["name"] == "sample"


def test_extract_drops_array_valued_fields() -> None:
    metadata = extract_categorized_metadata(_StubDataManager(_populated_meta()))

    for fields in metadata.values():
        assert "mask" not in fields
        assert all(not isinstance(value, np.ndarray) for value in fields.values())


def test_extract_omits_empty_categories() -> None:
    metadata = extract_categorized_metadata(_StubDataManager(MetaDataImzMl(name="bare")))

    assert "scan_settings" not in metadata
    assert metadata["general"]["name"] == "bare"


def test_load_imzml_missing_file_returns_failure() -> None:
    result = load_imzml("does_not_exist.imzML")

    assert result.ok is False
    assert result.tool_name == "load_imzml"
    assert result.errors


# --- sidecar cache ----------------------------------------------------------


def _make_sources(tmp_path):
    """Create a paired imzML/ibd so fingerprinting has real files to stat."""
    imzml = tmp_path / "sample.imzML"
    imzml.write_bytes(b"<xml/>")
    (tmp_path / "sample.ibd").write_bytes(b"ibd-bytes")
    return imzml


def test_cache_round_trip(tmp_path) -> None:
    imzml = _make_sources(tmp_path)

    assert cache.read_metadata(imzml) is None

    meta = {"scan_settings": {"pixel_size_x": 20.0}}
    path = cache.write_metadata(imzml, meta)

    assert path == tmp_path / "sample.metadata.json"
    assert cache.read_metadata(imzml) == meta


def test_cache_invalidated_when_source_changes(tmp_path) -> None:
    imzml = _make_sources(tmp_path)
    cache.write_metadata(imzml, {"general": {"name": "sample"}})
    assert cache.read_metadata(imzml) is not None

    imzml.write_bytes(b"<xml/>-modified-and-larger")  # size + mtime change
    assert cache.read_metadata(imzml) is None


def test_load_imzml_writes_then_reuses_sidecar(tmp_path, monkeypatch) -> None:
    imzml = _make_sources(tmp_path)

    calls = {"n": 0}

    def fake_parse(path, *, max_threads):
        calls["n"] += 1
        return {"general": {"name": "sample"}}, []  # (metadata, repair notes)

    monkeypatch.setattr("mzorbit.tools.metadata._parse_metadata", fake_parse)

    first = load_imzml(str(imzml))
    assert first.ok
    assert first.metrics["cache"] == "miss"
    assert first.details["metadata"] == {"general": {"name": "sample"}}
    assert (tmp_path / "sample.metadata.json").exists()

    second = load_imzml(str(imzml))
    assert second.ok
    assert second.metrics["cache"] == "hit"
    assert calls["n"] == 1  # served from the sidecar, no re-parse

    third = load_imzml(str(imzml), refresh=True)
    assert third.metrics["cache"] == "miss"
    assert calls["n"] == 2  # refresh bypasses the cache


# --- biometa lives inside the shared metadata sidecar -----------------------


def test_biometa_round_trips_in_metadata_sidecar(tmp_path) -> None:
    imzml = _make_sources(tmp_path)

    assert biometa.read_biometa(imzml) == {}

    merged, path = biometa.write_biometa(imzml, {"organism": "mouse"})

    assert path == tmp_path / "sample.metadata.json"
    assert merged == {"organism": "mouse"}
    assert biometa.read_biometa(imzml) == {"organism": "mouse"}
    # No separate biometa sidecar is created.
    assert not (tmp_path / "sample.biometa.json").exists()


def test_write_biometa_preserves_parsed_metadata(tmp_path) -> None:
    imzml = _make_sources(tmp_path)
    cache.write_metadata(imzml, {"general": {"name": "sample"}})

    biometa.write_biometa(imzml, {"organism": "mouse", "condition": "control"})

    # Parsed metadata untouched; biometa added alongside it.
    assert cache.read_metadata(imzml) == {"general": {"name": "sample"}}
    assert biometa.read_biometa(imzml) == {"organism": "mouse", "condition": "control"}


def test_metadata_refresh_preserves_biometa(tmp_path) -> None:
    imzml = _make_sources(tmp_path)
    biometa.write_biometa(imzml, {"organism": "mouse"})

    # A source change invalidates the parsed-metadata cache...
    imzml.write_bytes(b"<xml/>-modified-and-larger")
    assert cache.read_metadata(imzml) is None

    # ...but biometa survives, and a re-parse must not wipe it.
    assert biometa.read_biometa(imzml) == {"organism": "mouse"}
    cache.write_metadata(imzml, {"general": {"name": "reparsed"}})
    assert biometa.read_biometa(imzml) == {"organism": "mouse"}
    assert cache.read_metadata(imzml) == {"general": {"name": "reparsed"}}


def test_write_biometa_merges_partial_updates(tmp_path) -> None:
    imzml = _make_sources(tmp_path)

    biometa.write_biometa(imzml, {"organism": "mouse"})
    merged, _ = biometa.write_biometa(imzml, {"condition": "PM2.5 exposure"})

    assert merged == {"organism": "mouse", "condition": "PM2.5 exposure"}
