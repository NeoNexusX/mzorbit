"""Tests for behaviour that follows MassFlow dev changes (noise floor, UMAP outputs, verify floor)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from mzorbit.preprocessing.planning import measure
from mzorbit.preprocessing.planning.sampling import VerificationSample
from mzorbit.preprocessing.planning.verify import verify_noise
from mzorbit.tools import analysis


def _sample(*spectra: list[float]) -> VerificationSample:
    return VerificationSample(
        mz_data=np.concatenate([np.arange(len(s), dtype=np.float64) for s in spectra]),
        intensity=np.concatenate([np.asarray(s, dtype=np.float64) for s in spectra]),
        lengths=np.array([len(s) for s in spectra]),
        is_continuous=False,
    )


def test_zero_noise_snr_is_undefined_for_flat_and_inf_for_signal(monkeypatch) -> None:
    # MassFlow's noise estimator no longer floors noise at 0.001.
    monkeypatch.setattr(measure, "per_spectrum_noise", lambda sample: np.array([0.0, 0.0, 2.0]))

    snr = measure.per_spectrum_snr(_sample([0.0] * 8, [5.0] * 8, [10.0] * 8))

    assert np.isnan(snr[0]) and np.isinf(snr[1]) and snr[2] == 5.0


def test_measure_snr_uses_finite_values_only(monkeypatch) -> None:
    monkeypatch.setattr(measure, "per_spectrum_snr", lambda sample: np.array([np.inf, np.inf, np.nan, 4.0]))
    assert measure.measure_snr(None) == 4.0
    monkeypatch.setattr(measure, "per_spectrum_snr", lambda sample: np.array([np.inf, np.nan]))
    assert measure.measure_snr(None) == 0.0


def test_uniform_heavy_attenuation_fails_fidelity(monkeypatch) -> None:
    from mzorbit.preprocessing.planning import verify

    before = _sample(*[[1.0, 10.0, 1.0]] * 20)
    after = _sample(*[[1.0, 3.0, 1.0]] * 20)  # every peak keeps 30% of its height
    monkeypatch.setattr(verify, "per_spectrum_snr", lambda s: np.full(20, 2.0 if s is before else 10.0))

    result = verify_noise(before, after)

    assert result.fidelity_ok is False and result.passed is False
    assert "peaks broadened" in result.note


def test_umap_artifacts_point_at_png_files_and_report_layout(monkeypatch, tmp_path) -> None:
    @contextmanager
    def fake_open(*args, **kwargs):
        yield SimpleNamespace(ms=SimpleNamespace(meta=SimpleNamespace(continuous=True)), mzorbit_notes=[])

    labels = np.zeros((10, 10), dtype=np.int64)
    labels[2:9, 2:9] = 1  # tissue 49 px framed by 51 px of background

    def fake_plot(dm, *, output_dir, **kwargs):
        for stem in ("umap_image", "kmeans_image"):
            (output_dir / f"{stem}.png").write_bytes(b"png")
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        return SimpleNamespace(
            label_colors={0: "blue", 1: "orange"}, kmeans_label_image=labels, umap_image=rgb, kmeans_image=rgb
        )

    monkeypatch.setattr(analysis, "open_dataset", fake_open)
    monkeypatch.setattr(analysis, "plot_umap_kmeans_image", fake_plot)
    monkeypatch.setattr(
        analysis,
        "_signal_images",
        lambda dm, threads: {"tic_image": None, "high_mass_image": np.where(labels == 0, 0.1, 0.4)},
    )

    result = analysis.run_umap_clustering("x.imzML", n_clusters=2, output_dir=str(tmp_path))

    assert result.ok, result.errors
    assert result.artifacts["cluster_image"] == str(tmp_path / "kmeans_image.png")
    assert result.details["suggested_background"] == [0]
    assert result.details["random_state"] == 0


def test_umap_refuses_unaligned_data(monkeypatch) -> None:
    @contextmanager
    def fake_open(*args, **kwargs):
        yield SimpleNamespace(ms=SimpleNamespace(meta=SimpleNamespace(continuous=False)), mzorbit_notes=[])

    monkeypatch.setattr(analysis, "open_dataset", fake_open)

    result = analysis.run_umap_clustering("x.imzML")

    assert result.ok is False and "peak_align" in result.errors[0]


def test_saved_image_falls_back_to_legacy_jpeg(tmp_path) -> None:
    (tmp_path / "kmeans_image.jpg").write_bytes(b"jpg")

    assert analysis._saved_image(tmp_path, "kmeans_image") == tmp_path / "kmeans_image.jpg"
