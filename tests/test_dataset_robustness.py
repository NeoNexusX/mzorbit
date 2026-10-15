"""Tests for automatic repairs made while opening datasets, and for recovery hints."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from mzorbit.core import dataset
from mzorbit.core.dataset import DatasetError, check_imzml_files
from mzorbit.core.recovery import failure_from_exception, recovery_hint


def _pair(tmp_path, stem="sample", ibd_suffix=".ibd"):
    imzml = tmp_path / f"{stem}.imzML"
    imzml.write_text("<mzML/>")
    (tmp_path / f"{stem}{ibd_suffix}").write_bytes(b"\0" * 16)
    return imzml


def test_missing_file_lists_candidates(tmp_path) -> None:
    _pair(tmp_path, "real")

    with pytest.raises(DatasetError, match="real.imzML"):
        check_imzml_files(tmp_path / "typo.imzML")


def test_missing_ibd_is_explained(tmp_path) -> None:
    imzml = tmp_path / "lonely.imzML"
    imzml.write_text("<mzML/>")

    with pytest.raises(DatasetError, match="must share a base name"):
        check_imzml_files(imzml)


def test_empty_ibd_is_rejected(tmp_path) -> None:
    imzml = _pair(tmp_path)
    (tmp_path / "sample.ibd").write_bytes(b"")

    with pytest.raises(DatasetError, match="empty"):
        check_imzml_files(imzml)


def test_dotted_names_open_through_links(tmp_path) -> None:
    imzml = _pair(tmp_path, "run.v2")
    notes: list[str] = []

    with ExitStack() as stack:
        opened = dataset._openable_path(imzml, tmp_path / "run.v2.ibd", stack, notes)
        assert opened.name == "run_v2.imzML"
        assert (opened.parent / "run_v2.ibd").resolve() == (tmp_path / "run.v2.ibd").resolve()
        link_dir = opened.parent
    assert not link_dir.exists()  # cleaned up on exit
    assert notes and "dot-free" in notes[0]


def test_plain_names_open_directly(tmp_path) -> None:
    imzml = _pair(tmp_path)

    with ExitStack() as stack:
        assert dataset._openable_path(imzml, tmp_path / "sample.ibd", stack, []) == imzml


def test_geometry_filled_from_coordinates() -> None:
    meta = SimpleNamespace(max_count_of_pixels_x=None, max_count_of_pixels_y=5)
    dm = SimpleNamespace(
        parser=SimpleNamespace(coordinates=[(1, 1, 1), (12, 3, 1), (4, 9, 1)]),
        ms=SimpleNamespace(meta=meta),
    )
    notes: list[str] = []

    dataset._repair_geometry(dm, notes)

    assert (meta.max_count_of_pixels_x, meta.max_count_of_pixels_y) == (12, 9)
    assert len(notes) == 2


def test_empty_coordinate_list_is_a_dataset_error() -> None:
    dm = SimpleNamespace(parser=SimpleNamespace(coordinates=[]), ms=SimpleNamespace(meta=SimpleNamespace()))

    with pytest.raises(DatasetError, match="no spectra"):
        dataset._repair_geometry(dm, [])


def test_conflicting_spectrum_flags_are_inferred_and_written_back(monkeypatch) -> None:
    meta = SimpleNamespace(profile_spectrum=False, centroid_spectrum=None)
    dm = SimpleNamespace(ms=SimpleNamespace(meta=meta), mzorbit_notes=[])
    monkeypatch.setattr(dataset, "ensure_spectra", lambda manager: None)
    monkeypatch.setattr(dataset, "infer_spectrum_type", lambda manager: "centroid")

    assert dataset.spectrum_type_of(dm) == "centroid"
    assert (meta.profile_spectrum, meta.centroid_spectrum) == (None, True)
    assert "inferred 'centroid'" in dm.mzorbit_notes[0]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("filter_peaks_by_isotopes needs per-spectrum peaks, but this dataset is already aligned to a shared m/z axis", "Isotope filtering"),
        ("Adduct filtering requires aligned/shared m/z data. Run peak_align first.", "aligned centroid data"),
        ("filter_peaks_by_adducts needs polarity 'positive' or 'negative'", "polarity"),
        ("pipeline input batch 0: m/z values must be sorted in ascending order", "re-export"),
        ("something unexpected", None),
    ],
)
def test_recovery_hints(message, expected) -> None:
    hint = recovery_hint(ValueError(message))

    assert (hint is None) if expected is None else (expected in hint)


def test_dataset_errors_carry_no_misleading_hint(tmp_path) -> None:
    exc = DatasetError("imzML file not found: x.imzML. imzML files in d: ['a_picked_aligned.imzML'].")

    result = failure_from_exception("load_imzml", "Failed.", "x.imzML", exc)

    assert result.message.startswith("imzML file not found")
    assert "recovery" not in result.details
    assert result.details["error_type"] == "DatasetError"
