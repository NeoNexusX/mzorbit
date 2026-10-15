"""Tests for finalize_preprocessing: validation, overwrite guard, auto-filled facts, reporting."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from mzorbit.tools import preprocessing as preprocessing_tools


class _DummyMS:
    def __init__(self, *, continuous: bool) -> None:
        self.meta = SimpleNamespace(continuous=continuous)

    def __len__(self) -> int:
        return 1


def _patch(monkeypatch, *, spectrum_type: str, continuous: bool, written: str, polarity: str | None = "negative") -> dict:
    calls: dict[str, object] = {}
    manager = SimpleNamespace(
        ms=_DummyMS(continuous=continuous),
        parser=SimpleNamespace(coordinates=[(1, 1, 1)] * 3),
        mzorbit_notes=[],
    )

    @contextmanager
    def fake_open(*args, **kwargs):
        yield manager

    def fake_run(dm, steps, **kwargs):
        calls["steps"] = steps
        return SimpleNamespace(imzml_filepath=written, close=lambda: None)

    monkeypatch.setattr(preprocessing_tools, "open_dataset", fake_open)
    monkeypatch.setattr(preprocessing_tools, "spectrum_type_of", lambda dm: spectrum_type)
    monkeypatch.setattr(preprocessing_tools, "collect_facts", lambda dm, path, spectrum_type: {"polarity": polarity, "polarity_source": "imzML cvParam"})
    monkeypatch.setattr(preprocessing_tools, "build_and_run_pipeline", fake_run)
    monkeypatch.setattr(
        preprocessing_tools,
        "_dataset_summary",
        lambda path: {"n_spectra": 3, "continuous": True, "representation": "centroid", "n_mz_features": 42},
    )
    monkeypatch.setattr(preprocessing_tools, "record_provenance", lambda *args, **kwargs: calls.setdefault("provenance", args))
    return calls


def test_finalize_orders_steps_fills_polarity_and_records_provenance(monkeypatch, tmp_path) -> None:
    out = tmp_path / "clean.imzML"
    calls = _patch(monkeypatch, spectrum_type="profile", continuous=True, written=str(out))

    result = preprocessing_tools.finalize_preprocessing(
        str(tmp_path / "raw.imzML"),
        accepted_steps=[
            {"step": "filter_peaks_by_adducts", "params": {}},
            {"step": "peak_align", "params": {}},
            {"step": "peak_pick", "params": {}},
        ],
        output_path=str(out),
    )

    assert result.ok, result.errors
    assert result.details["applied_steps"] == ["peak_pick", "peak_align", "filter_peaks_by_adducts"]
    assert calls["steps"][2]["params"]["polarity"] == "negative"
    assert any("polarity set to negative" in w for w in result.warnings)
    assert result.artifacts["adduct_report"] == str(tmp_path / "clean.adduct_report.csv")
    assert result.details["output_summary"]["n_mz_features"] == 42
    assert "provenance" in calls


def test_finalize_rejects_adducts_without_any_polarity(monkeypatch, tmp_path) -> None:
    calls = _patch(monkeypatch, spectrum_type="centroid", continuous=True, written="unused", polarity=None)

    result = preprocessing_tools.finalize_preprocessing(
        str(tmp_path / "aligned.imzML"),
        accepted_steps=[{"step": "filter_peaks_by_adducts", "params": {}}],
        output_path=str(tmp_path / "out.imzML"),
    )

    assert result.ok is False and "steps" not in calls
    assert "polarity" in result.details["recovery"]


def test_finalize_rejects_misplaced_filter_before_running(monkeypatch, tmp_path) -> None:
    calls = _patch(monkeypatch, spectrum_type="centroid", continuous=True, written="unused")

    result = preprocessing_tools.finalize_preprocessing(
        str(tmp_path / "aligned.imzML"),
        accepted_steps=[{"step": "filter_peaks_by_isotopes", "params": {}}],
        output_path=str(tmp_path / "out.imzML"),
    )

    assert result.ok is False and "steps" not in calls
    assert "peak layout" in result.message
    assert "before peak_align" in result.details["recovery"]


def test_finalize_refuses_to_overwrite_input(monkeypatch, tmp_path) -> None:
    raw = tmp_path / "raw.imzML"
    raw.write_text("placeholder")
    calls = _patch(monkeypatch, spectrum_type="profile", continuous=True, written="unused")

    # MassFlow forces the .imzML suffix, so "raw.imzml" would land on raw.imzML.
    result = preprocessing_tools.finalize_preprocessing(
        str(raw), accepted_steps=[{"step": "peak_pick", "params": {}}], output_path=str(tmp_path / "raw.imzml")
    )

    assert result.ok is False and "overwrite" in result.message and "steps" not in calls


def test_finalize_flags_profile_only_steps_dropped_on_centroid(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch, spectrum_type="centroid", continuous=True, written=str(tmp_path / "o.imzML"))

    result = preprocessing_tools.finalize_preprocessing(
        str(tmp_path / "aligned.imzML"),
        accepted_steps=[{"step": "noise_reduction", "params": {}}, {"step": "peak_align", "params": {}}],
        output_path=str(tmp_path / "o.imzML"),
    )

    assert result.ok
    assert result.details["applied_steps"] == ["peak_align"]
    assert any("noise_reduction" in w for w in result.warnings)


def test_safe_output_path_replaces_dots_and_forces_suffix(tmp_path) -> None:
    path, notes = preprocessing_tools.safe_output_path(str(tmp_path / "k35.aligned.v2.imzml"))

    assert path.name == "k35_aligned_v2.imzML"
    assert notes
    assert preprocessing_tools.safe_output_path(str(tmp_path / "plain"))[0].name == "plain.imzML"
