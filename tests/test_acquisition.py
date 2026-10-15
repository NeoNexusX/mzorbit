"""Tests for acquisition facts: polarity evidence, sampling, and derived parameters."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from massflow.preprocess.numba.noise_reduction_numba import smooth_signal_gaussian_numba
from mzorbit.core.acquisition import (
    DEFAULT_PICK_WIDTH,
    DEFAULT_SMOOTHING_WINDOW,
    analyzer_class,
    assemble_facts,
    detect_polarity_from_file,
    estimate_peak_shape,
    ion_source_class,
    pick_width,
    polarity_from_name,
    recommend_parameters,
    sampling_facts,
    smoothing_retention,
    smoothing_window,
)
from mzorbit.preprocessing.planning.apply import api_default_params
from mzorbit.preprocessing.planning.sampling import VerificationSample

_SPECTRUM = '<spectrum id="s{i}"><cvParam cvRef="MS" accession="{acc}" name="scan"/></spectrum>\n'


def _imzml(tmp_path, accessions, name="sample.imzML"):
    path = tmp_path / name
    body = "".join(_SPECTRUM.format(i=i, acc=acc) for i, acc in enumerate(accessions))
    path.write_text(f"<mzML><run>{body}</run></mzML>")
    return path


@pytest.mark.parametrize(
    ("accessions", "expected"),
    [
        (["MS:1000129"] * 3, "negative"),
        (["MS:1000130"] * 2, "positive"),
        (["MS:1000129", "MS:1000130"], "mixed"),
        ([], None),
    ],
)
def test_polarity_from_file_cvparams(tmp_path, accessions, expected) -> None:
    polarity, evidence = detect_polarity_from_file(_imzml(tmp_path, accessions))

    assert polarity == expected
    assert (evidence is None) == (expected is None)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Mouse_Kidney_MALDI_30_Negative_77bf5d.imzML", "negative"),
        ("brain-pos-01.imzML", "positive"),
        ("sample_neg_and_pos.imzML", None),
        ("liver.imzML", None),
        ("negligible.imzML", None),
    ],
)
def test_polarity_from_name_tokens(name, expected) -> None:
    assert polarity_from_name(name) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("time-of-flight", "tof"),
        ("orbitrap", "orbitrap"),
        ("fourier transform ion cyclotron resonance mass spectrometer", "ftms"),
        ("quadrupole", "quadrupole"),
        (None, "unknown"),
    ],
)
def test_analyzer_class(text, expected) -> None:
    assert analyzer_class(text) == expected


def test_ion_source_prefers_metadata_then_name() -> None:
    assert ion_source_class("matrix-assisted laser desorption ionization") == "MALDI"
    assert ion_source_class("desorption electrospray ionization") == "DESI"
    assert ion_source_class(None, "kidney_IR_MALDESI_neg.imzML") == "IR-MALDESI"
    assert ion_source_class(None, "plain.imzML") is None


def _gaussian_spectra(n_spectra: int, *, sigma_points: float, step: float = 0.01) -> VerificationSample:
    mz = 400.0 + np.arange(4000) * step
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n_spectra):
        y = np.zeros_like(mz)
        for center in (420.0, 445.5, 470.25, 401.0 + rng.uniform(1, 38)):
            y += 100.0 * np.exp(-0.5 * ((mz - center) / (sigma_points * step)) ** 2)
        rows.append(y)
    return VerificationSample(mz, np.concatenate(rows), np.full(n_spectra, mz.size), True)


def test_peak_shape_measures_samples_per_fwhm() -> None:
    sample = _gaussian_spectra(6, sigma_points=4.0)

    shape = estimate_peak_shape(sample.mz_data, sample.intensity, sample.lengths, is_continuous=True)

    # FWHM = 2.355 sigma = 9.4 samples; samples strictly above half height ~ 9.
    assert shape is not None
    assert 8 <= shape["points_per_fwhm"] <= 10
    assert shape["narrow_points_per_fwhm"] == pytest.approx(9.42, abs=0.5)
    assert 400.0 <= shape["narrow_peak_mz"] <= 440.0
    assert shape["peak_fwhm_ppm"] == pytest.approx(9.42 * 0.01 / 440 * 1e6, rel=0.25)


def test_window_defaults_are_massflows() -> None:
    assert DEFAULT_PICK_WIDTH == api_default_params("peak_pick")["width"]
    assert DEFAULT_SMOOTHING_WINDOW == api_default_params("noise_reduction")["window"]


@pytest.mark.parametrize("fwhm_points, window", [(3.0, 3), (4.0, 5), (6.0, 7), (12.0, 9)])
def test_retention_model_matches_massflow_smoothing(fwhm_points, window) -> None:
    x = np.arange(-60, 61, dtype=np.float64)
    offsets = np.linspace(0.0, 0.5, 5)
    peaks = [np.exp(-4.0 * np.log(2.0) * ((x - offset) / fwhm_points) ** 2) for offset in offsets]
    smoothed = smooth_signal_gaussian_numba(
        np.concatenate(peaks), window=window, lengths=np.full(len(peaks), x.size)
    ).reshape(len(peaks), x.size)
    measured = np.mean([s.max() / p.max() for s, p in zip(smoothed, peaks)])

    assert smoothing_retention(fwhm_points, window) == pytest.approx(measured, abs=0.005)


def test_windows_narrow_only_for_narrow_peaks() -> None:
    # Window 5 keeps < 85% of peaks 4 samples wide; its ±2 samples reach past 0.46 FWHM of them.
    assert (smoothing_window(4.0), pick_width(4.0)) == (3, 3)
    assert (smoothing_window(4.5), pick_width(4.5)) == (5, 5)
    assert (smoothing_window(20.0), pick_width(20.0)) == (5, 5)  # never wider than the default
    assert (smoothing_window(1.0), pick_width(1.0)) == (3, 3)  # nothing smaller exists
    # A retry may widen smoothing only as far as the peaks keep 85% of their height.
    assert [smoothing_window(points, start=9) for points in (4.5, 6.0, 15.0)] == [5, 7, 9]


def test_sampling_facts_flag_rebinned_profile() -> None:
    mz = 20.0 + np.arange(2000) * 0.1225
    rows = []
    for k in range(8):
        y = np.zeros_like(mz)
        y[100 + 50 * np.arange(20) + k] = 50.0  # isolated one-bin peaks
        y[101 + 50 * np.arange(20) + k] = 3.0
        rows.append(y)
    sample = VerificationSample(mz, np.concatenate(rows), np.full(8, mz.size), True)

    facts = sampling_facts(sample, "profile")

    assert facts["uniform_bins"] is True
    assert facts["bin_width_da"] == pytest.approx(0.1225, rel=1e-3)
    assert facts["sampling_limited"] is True


def test_sampling_facts_coarse_centroid_axis_is_binned() -> None:
    axis = np.sort(np.concatenate([100 + 0.1225 * np.arange(0, 3000, 7), 500 + 0.1225 * np.arange(0, 2000, 5)]))
    sample = VerificationSample(axis, np.ones(axis.size * 2), np.array([axis.size, axis.size]), True)

    facts = sampling_facts(sample, "centroid")

    assert facts["sampling_limited"] is True
    assert facts["bin_width_da"] >= 0.12


def test_recommendations_for_binned_maldi_negative_data() -> None:
    facts = {
        "points_per_fwhm": 1.0,
        "peak_fwhm_ppm": 875.0,
        "bin_width_da": 0.1225,
        "sampling_limited": True,
        "analyzer_class": "tof",
        "ion_source": "MALDI",
        "polarity": "negative",
    }

    recs = recommend_parameters(facts)

    assert recs["noise_reduction"]["undersampled"] is True
    assert recs["peak_pick"]["params"]["width"] == 3
    assert recs["filter_peaks_by_isotopes"]["params"] == {"mz_tolerance": 0.1, "units": "da", "max_charge": 1}
    assert recs["filter_peaks_by_adducts"]["params"] == {"ppm": 5.0, "mzabs": 0.1225, "polarity": "negative"}


def test_recommendations_for_well_sampled_orbitrap_data() -> None:
    facts = {"points_per_fwhm": 7.6, "peak_fwhm_ppm": 6.0, "sampling_limited": False, "analyzer_class": "orbitrap"}

    recs = recommend_parameters(facts)

    # MassFlow's defaults: well-sampled peaks never widen the windows.
    assert recs["noise_reduction"]["params"]["window"] == 5
    assert recs["noise_reduction"]["undersampled"] is False
    assert recs["peak_pick"]["params"]["width"] == 5
    assert recs["peak_pick"]["basis"].startswith("MassFlow default")
    assert recs["filter_peaks_by_isotopes"]["params"]["mz_tolerance"] == 5.0
    assert recs["filter_peaks_by_adducts"]["params"]["ppm"] == 2.0
    assert "polarity" not in recs["filter_peaks_by_adducts"]["params"]


def test_narrowest_peaks_narrow_both_windows() -> None:
    facts = {"points_per_fwhm": 6.0, "narrow_points_per_fwhm": 3.6, "sampling_limited": False}

    recs = recommend_parameters(facts)

    assert recs["noise_reduction"]["params"] == {"method": "gaussian_numba", "window": 3}
    assert recs["noise_reduction"]["undersampled"] is False
    assert recs["peak_pick"]["params"] == {"width": 3}
    assert "narrowest peaks" in recs["peak_pick"]["basis"]


def test_fact_precedence_user_file_inherited_name(tmp_path) -> None:
    path = _imzml(tmp_path, ["MS:1000130"], name="tissue_neg.imzML")
    meta = SimpleNamespace(analyzer=None, source=None)

    from_file = assemble_facts(path, meta, recorded={"inherited": {"polarity": "negative"}})
    from_user = assemble_facts(path, meta, recorded={"user": {"polarity": "negative"}})

    assert (from_file["polarity"], from_file["polarity_source"].startswith("imzML")) == ("positive", True)
    assert (from_user["polarity"], from_user["polarity_source"]) == ("negative", "user")


def test_inherited_sampling_beats_centroid_axis_heuristic(tmp_path) -> None:
    path = _imzml(tmp_path, [], name="processed.imzML")
    recorded = {"inherited": {"bin_width_da": 0.1225, "sampling_limited": True}, "inherited_from": "raw.imzML"}

    facts = assemble_facts(
        path,
        SimpleNamespace(analyzer=None, source=None),
        recorded=recorded,
        sampling={"sampling_limited": False, "spacing_floor_da": 0.017},
    )

    assert facts["sampling_limited"] is True
    assert facts["bin_width_da"] == 0.1225
    assert facts["bin_width_da_source"] == "inherited from raw.imzML"
