"""Peak-pick preview: picking keeps candidate peaks; only clear problems change its params."""

from __future__ import annotations

import numpy as np

from mzorbit.preprocessing import peak_pick_preview
from mzorbit.preprocessing.peak_pick_preview import noise_check, window_check
from mzorbit.preprocessing.planning.sampling import VerificationSample


def _peaks(fwhm_points: float, n_spectra: int = 8, points: int = 2000) -> VerificationSample:
    """Separated Gaussian peaks of one width on a noisy floor."""
    rng = np.random.default_rng(1)
    x = np.arange(points, dtype=np.float64)
    sigma = fwhm_points / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    rows = []
    for _ in range(n_spectra):
        y = rng.normal(5.0, 0.5, points)
        for center in np.arange(40, points - 40, 60) + rng.uniform(-0.5, 0.5):
            y += 100.0 * np.exp(-0.5 * ((x - center) / sigma) ** 2)
        rows.append(np.clip(y, 0.0, None))
    return VerificationSample(400.0 + 0.01 * x, np.concatenate(rows), np.full(n_spectra, points), True)


def _zero_filled(n_spectra: int = 8, points: int = 2000) -> VerificationSample:
    """Isolated positive bins in a sea of zeros: the noise estimate is zero."""
    rows = []
    for i in range(n_spectra):
        y = np.zeros(points)
        y[50::97] = 10.0 + i
        rows.append(y)
    return VerificationSample(400.0 + 0.01 * np.arange(points), np.concatenate(rows), np.full(n_spectra, points), True)


def test_window_check_flags_a_window_wider_than_narrow_peaks() -> None:
    check = window_check(_peaks(3.0), {"width": 5})

    assert check["status"] == "too_wide"
    assert check["safe_width"] == 3
    assert window_check(_peaks(3.0), {"width": 3})["status"] == "ok"


def test_window_check_keeps_the_default_for_well_sampled_peaks() -> None:
    check = window_check(_peaks(12.0), {"width": 5})

    assert (check["status"], check["safe_width"]) == ("ok", 5)


def test_window_check_flags_a_window_wider_than_the_default() -> None:
    # ±7 samples cannot hide a resolved neighbour of 16-sample peaks, but keeps fewer candidates.
    check = window_check(_peaks(16.0), {"width": 15})

    assert (check["status"], check["safe_width"]) == ("too_wide", 5)
    assert "wider than MassFlow's default" in check["basis"]


def test_window_check_without_measurable_peaks() -> None:
    flat = VerificationSample(np.arange(100.0), np.zeros(200), np.array([100, 100]), True)

    assert window_check(flat, {"width": 5})["status"] == "unmeasured"
    assert (window_check(flat, {"width": 9})["status"], window_check(flat, {"width": 9})["safe_width"]) == ("too_wide", 5)


def test_noise_check_finds_a_collapsed_noise_estimate() -> None:
    assert noise_check(_zero_filled(), {"snr": 2.0})["status"] == "collapsed"
    assert noise_check(_peaks(12.0), {"snr": 2.0})["status"] == "ok"
    assert noise_check(_peaks(12.0), {"snr": 0.0})["status"] == "snr_off"


def _render(monkeypatch, tmp_path, sample, params):
    monkeypatch.setattr(peak_pick_preview, "load_verification_sample", lambda dm, sample_size, seed: sample)
    monkeypatch.setattr(peak_pick_preview, "plot_spectrum", lambda **kwargs: None)
    return peak_pick_preview.render_peak_pick_previews(object(), tmp_path, params=params)


def test_preview_suggests_only_a_safe_width(monkeypatch, tmp_path) -> None:
    paths, stats = _render(monkeypatch, tmp_path, _peaks(3.0), {"width": 5, "snr": 2.0})

    assert stats["suggested_params"] == {"width": 3, "snr": 2.0}
    assert stats["window_check"]["peaks_per_spectrum_at_safe_width"] >= stats["peaks_per_spectrum"]["median"]
    assert any(key.startswith("narrow_width3_") for key in paths)


def test_preview_never_raises_snr_for_near_noise_picks(monkeypatch, tmp_path) -> None:
    _, stats = _render(monkeypatch, tmp_path, _peaks(12.0), {"width": 5, "snr": 2.0})

    assert stats["suggested_params"] is None
    assert stats["problems"] == []
    assert [row["snr"] for row in stats["snr_sweep"]] == [1.5, 2.0, 3.0, 5.0]
