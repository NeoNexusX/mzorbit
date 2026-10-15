"""Tests for the adduct-filter preview tool and its summary."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from massflow.preprocess.helper.adduct_filter_helper import (
    AdductAnnotation,
    AdductGroup,
    AdductPairEvidence,
)

from mzorbit.preprocessing.adduct_preview import summarize_adduct_result
from mzorbit.tools import preprocessing as preprocessing_tools

_RULES = ("[M-H]-", "[M-2H+Na]-", "[M-2H+K]-", "[M+Cl]-")


def _annotation(removed: int, kept: int, corr: float, removed_rule: str, kept_rule: str) -> AdductAnnotation:
    return AdductAnnotation(
        neutral_mass=500.0, neutral_mass_span=0.001, representative_peak=kept, removed_peak=removed,
        representative_mz=100.0 + kept, removed_mz=100.0 + removed, representative_rule=kept_rule,
        removed_rule=removed_rule, support_peak=kept, support_mz=100.0 + kept, support_rule=kept_rule,
        spatial_correlation=corr, correlation_threshold=0.7,
    )


def _fake_result() -> SimpleNamespace:
    """Ten peaks; peaks 3 and 5 removed (peak 5 backed by two evidence rows)."""
    return SimpleNamespace(
        mz_axis=np.linspace(100.0, 109.0, 10),
        annotations=(
            _annotation(3, 1, 0.95, "[M+Cl]-", "[M-H]-"),
            _annotation(5, 1, 0.72, "[M-2H+K]-", "[M-H]-"),
            _annotation(5, 7, 0.80, "[M-2H+K]-", "[M+Cl]-"),
        ),
        groups=(
            AdductGroup(500.0, (1, 3, 5), (0, 3, 2), (500.0, 500.0, 500.0), 1, (1, 1, 1), (1.0, 0.95, 0.72)),
            AdductGroup(510.0, (5, 7), (2, 3), (510.0, 510.0), 7, (7, 7), (0.8, 1.0)),
        ),
        pair_evidence=(
            AdductPairEvidence(500.0, 1, 3, 0, 3, 0.95, True),
            AdductPairEvidence(500.0, 1, 5, 0, 2, 0.72, True),
            AdductPairEvidence(510.0, 5, 7, 2, 3, 0.80, True),
            AdductPairEvidence(520.0, 2, 8, 0, 1, 0.20, False),
        ),
        rule_names=_RULES,
    )


def test_summary_counts_unique_removals_not_evidence_rows() -> None:
    summary = summarize_adduct_result(_fake_result())

    assert (summary["total_peaks"], summary["unique_removed_peaks"], summary["evidence_rows"]) == (10, 2, 3)
    assert summary["removal_fraction"] == pytest.approx(0.2)
    assert summary["removed_by_rule"] == {"[M+Cl]-": 1, "[M-2H+K]-": 1}
    assert summary["kept_by_rule"] == {"[M-H]-": 1, "[M+Cl]-": 1}
    # Peak 5 is represented by its strongest row (0.80), listed first as the weakest removal.
    assert [row["spatial_correlation"] for row in summary["examples_lowest_correlation"]] == [0.80, 0.95]


def test_summary_handles_no_removals() -> None:
    empty = SimpleNamespace(mz_axis=np.arange(5.0), annotations=(), groups=(), pair_evidence=(), rule_names=_RULES)

    summary = summarize_adduct_result(empty)

    assert summary["unique_removed_peaks"] == 0 and summary["removal_correlation"] is None


class _DummyMS:
    def __init__(self, *, continuous: bool, shared: bool) -> None:
        self.meta = SimpleNamespace(continuous=continuous)
        self.shared_mz_list = np.arange(3.0) if shared else None

    def __len__(self) -> int:
        return 1


def _patch_dataset(monkeypatch, *, spectrum_type: str, polarity: str | None, shared: bool = True) -> None:
    manager = SimpleNamespace(ms=_DummyMS(continuous=shared, shared=shared), mzorbit_notes=[])

    @contextmanager
    def fake_open(*args, **kwargs):
        yield manager

    monkeypatch.setattr(preprocessing_tools, "open_dataset", fake_open)
    monkeypatch.setattr(preprocessing_tools, "spectrum_type_of", lambda dm: spectrum_type)
    monkeypatch.setattr(
        preprocessing_tools,
        "collect_facts",
        lambda dm, path, spectrum_type: {
            "polarity": polarity, "polarity_source": "file name", "bin_width_da": 0.1225, "sampling_limited": True,
        },
    )


def test_preview_requires_aligned_centroid_data(monkeypatch, tmp_path) -> None:
    _patch_dataset(monkeypatch, spectrum_type="profile", polarity="negative")

    result = preprocessing_tools.preview_adduct_filter("x.imzML", output_dir=str(tmp_path))

    assert result.ok is False
    assert "peak_align" in result.errors[0]
    assert "aligned centroid data" in result.details["recovery"]


def test_preview_with_unknown_polarity_asks_the_user(monkeypatch, tmp_path) -> None:
    _patch_dataset(monkeypatch, spectrum_type="centroid", polarity=None)

    result = preprocessing_tools.preview_adduct_filter("x.imzML", output_dir=str(tmp_path))

    assert result.ok is False
    assert "set_acquisition" in result.message


def test_preview_fills_polarity_and_binned_tolerance(monkeypatch, tmp_path) -> None:
    _patch_dataset(monkeypatch, spectrum_type="centroid", polarity="negative")
    captured: dict[str, object] = {}

    def fake_render(dm, out_dir, **params):
        captured.update(params)
        return _fake_result(), {"plot": tmp_path / "a.png", "report": tmp_path / "a.csv"}

    monkeypatch.setattr(preprocessing_tools, "render_adduct_filter_preview", fake_render)

    result = preprocessing_tools.preview_adduct_filter("x.imzML", output_dir=str(tmp_path))

    assert result.ok
    assert (captured["polarity"], captured["mzabs"], captured["ppm"]) == ("negative", 0.1225, 5.0)
    assert result.details["param_sources"]["polarity"] == "file name"
    assert result.details["finalize_step"] == {"step": "filter_peaks_by_adducts", "params": result.details["params"]}
