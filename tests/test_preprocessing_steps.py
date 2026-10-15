"""Tests for the full MassFlow step chain: ordering, validation, defaults, backends, plan."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mzorbit.preprocessing.planning import executor, planner
from mzorbit.preprocessing.planning.apply import api_default_params, apply_preview_step, apply_step_on_sample
from mzorbit.preprocessing.planning.executor import check_step_prerequisites, resolve_pipeline_steps
from mzorbit.preprocessing.planning.plan_types import APPLY_ORDER, VerifyResult
from mzorbit.preprocessing.planning.sampling import VerificationSample
from mzorbit.preprocessing.planning.suggest import suggest_params


def test_resolve_orders_steps_like_massflow_planner() -> None:
    steps, warnings = resolve_pipeline_steps(
        [
            {"step": "filter_peaks_by_stats", "params": {"min_frequency": 0.05}},
            {"step": "filter_peaks_by_adducts", "params": {"polarity": "negative"}},
            {"step": "peak_align", "params": {}},
            {"step": "filter_peaks_by_isotopes"},
            {"step": "peak_pick", "params": {}},
        ],
        output_path="/out/sample.imzML",
    )

    assert [entry["step"] for entry in steps] == [
        "peak_pick", "filter_peaks_by_isotopes", "peak_align", "filter_peaks_by_adducts", "filter_peaks_by_stats",
    ]
    assert warnings == []
    assert steps[3]["params"]["report_path"] == "/out/sample.adduct_report.csv"


def test_resolve_rejects_unknown_steps_and_bad_params() -> None:
    with pytest.raises(ValueError, match="Unknown preprocessing step 'deisotope'"):
        resolve_pipeline_steps([{"step": "deisotope"}], output_path="/out/x.imzML")
    with pytest.raises(ValueError, match="must be an object"):
        resolve_pipeline_steps([{"step": "peak_pick", "params": [1, 2]}], output_path="/out/x.imzML")


def test_resolve_keeps_explicit_none_params() -> None:
    steps, _ = resolve_pipeline_steps(
        [{"step": "peak_align", "params": {"min_frequency": None}}], output_path="/out/x.imzML"
    )

    assert steps[0]["params"] == {"min_frequency": None}  # None disables the 0.01 default


def test_resolve_strips_step_output_path_and_flags_duplicates() -> None:
    steps, warnings = resolve_pipeline_steps(
        [
            {"step": "filter_peaks_by_stats", "params": {"output_path": "/elsewhere.imzML"}},
            {"step": "filter_peaks_by_stats", "params": {"min_frequency": 0.02}},
        ],
        output_path="/out/x.imzML",
    )

    assert steps == [{"step": "filter_peaks_by_stats", "params": {"min_frequency": 0.02}}]
    assert any("output_path" in w for w in warnings) and any("more than once" in w for w in warnings)


def _steps(*names: str, polarity: str | None = "negative") -> list[dict]:
    return [
        {"step": name, "params": {"polarity": polarity} if name == "filter_peaks_by_adducts" else {}}
        for name in names
    ]


def test_prerequisites_reject_misplaced_filters() -> None:
    with pytest.raises(ValueError, match="must run before peak_align"):
        check_step_prerequisites(_steps("filter_peaks_by_isotopes"), spectrum_type="centroid", is_continuous=True)
    with pytest.raises(ValueError, match="include peak_pick"):
        check_step_prerequisites(_steps("filter_peaks_by_isotopes", "peak_align"), spectrum_type="profile", is_continuous=True)
    for step in ("filter_peaks_by_adducts", "filter_peaks_by_stats"):
        with pytest.raises(ValueError, match="include peak_align"):
            check_step_prerequisites(_steps("peak_pick", step), spectrum_type="profile", is_continuous=True)


def test_prerequisites_require_adduct_polarity() -> None:
    with pytest.raises(ValueError, match="needs polarity"):
        check_step_prerequisites(
            _steps("filter_peaks_by_adducts", polarity=None), spectrum_type="centroid", is_continuous=True
        )


def test_valid_chains_pass_prerequisites() -> None:
    check_step_prerequisites(
        _steps("peak_pick", "filter_peaks_by_isotopes", "peak_align", "filter_peaks_by_adducts"),
        spectrum_type="profile",
        is_continuous=True,
    )
    check_step_prerequisites(
        _steps("filter_peaks_by_adducts", "filter_peaks_by_stats"), spectrum_type="centroid", is_continuous=True
    )


def test_api_default_params_track_massflow() -> None:
    assert api_default_params("filter_peaks_by_adducts")["min_spatial_correlation"] == 0.7
    for step in APPLY_ORDER:
        assert not {"backend", "output_path", "report_path"} & api_default_params(step).keys()


def _profile_sample(n: int = 2, points: int = 64) -> VerificationSample:
    x = np.linspace(0, 12, points)
    row = np.abs(np.sin(x)) * 50 + np.exp(-((x - 6) ** 2) / 0.1) * 400 + 1.0
    return VerificationSample(np.linspace(400.0, 401.0, points), np.tile(row, n), np.full(n, points), True)


def test_sample_checks_reject_cardinal_backend() -> None:
    with pytest.raises(ValueError, match="python backend only"):
        apply_step_on_sample(object(), _profile_sample(), "noise_reduction", {"backend": "cardinal"})


def test_peak_pick_preview_turns_sample_into_peak_lists() -> None:
    picked = apply_preview_step(object(), _profile_sample(), "peak_pick", {"snr": 2.0, "width": 5})

    assert picked.is_continuous is False
    assert int(picked.lengths.sum()) == picked.mz_data.size
    assert 0 < picked.lengths[0] < 64


def _verify(fidelity_ok: bool) -> VerifyResult:
    return VerifyResult(False, "snr_gain", 1.0, 1.1, 1.1, 1.0, fidelity_ok, "")


def test_damaged_peaks_narrow_the_window_then_switch_to_savgol() -> None:
    first = suggest_params("noise_reduction", _verify(False), {"method": "gaussian_numba", "window": 5})
    second = suggest_params("noise_reduction", _verify(False), first)
    third = suggest_params("noise_reduction", _verify(False), second)

    assert first == {"method": "gaussian_numba", "window": 3}
    assert second == {"method": "savgol_numba", "window": 5, "polyorder": 3}
    assert third is None  # nothing gentler is left: escalate


def test_suggestions_never_turn_savgol_into_an_identity_or_moving_average() -> None:
    narrowed = suggest_params("noise_reduction", _verify(False), {"method": "savgol_numba", "window": 7, "polyorder": 5})

    assert narrowed == {"method": "savgol_numba", "window": 5, "polyorder": 3}


def test_under_smoothing_widens_up_to_the_cap() -> None:
    params = {"method": "gaussian_numba", "window": 5}

    assert suggest_params("noise_reduction", _verify(True), params) == {**params, "window": 7}
    assert suggest_params("noise_reduction", _verify(True), {**params, "window": 9}) is None
    assert suggest_params("noise_reduction", _verify(True), params, max_window=5) is None


def test_attempt_escalates_when_no_adjustment_is_left(monkeypatch) -> None:
    sample = _profile_sample()
    monkeypatch.setattr(executor, "load_verification_sample", lambda dm, sample_size, seed: sample)
    monkeypatch.setitem(executor.VERIFY, "noise_reduction", lambda before, after, **kwargs: _verify(False))

    result = executor.run_step_attempt(
        object(), step="noise_reduction", params={"method": "savgol_numba", "window": 5, "polyorder": 3}
    )

    assert (result.outcome, result.suggestion) == ("escalate_to_user", None)
    assert result.user_question is not None


def test_plan_for_aligned_centroid_lists_full_chain(monkeypatch) -> None:
    monkeypatch.setattr(planner, "spectrum_type_of", lambda dm: "centroid")
    monkeypatch.setattr(planner, "load_verification_sample", lambda dm, sample_size: _profile_sample())
    monkeypatch.setattr(
        planner,
        "collect_facts",
        lambda dm, path, spectrum_type, sample: {"polarity": None, "analyzer_class": "tof", "sampling_limited": False},
    )
    dm = SimpleNamespace(
        ms=SimpleNamespace(meta=SimpleNamespace(continuous=True)),
        parser=SimpleNamespace(coordinates=[(1, 1, 1)] * 4),
        mzorbit_notes=[],
    )

    plan = planner.compute_preprocessing_plan(dm, imzml_path="x.imzML")
    steps = {step.step: step for step in plan.steps}

    assert [step.step for step in plan.steps] == list(APPLY_ORDER)
    assert plan.context["is_aligned"] is True
    assert steps["peak_align"].execute is False  # already on one axis
    assert "not applicable" in steps["filter_peaks_by_isotopes"].reason
    assert steps["filter_peaks_by_adducts"].params["polarity"] is None
    assert "ask the user" in steps["filter_peaks_by_adducts"].reason
    assert {s.decision for s in plan.steps if s.step.startswith("filter_peaks")} == {"user"}
