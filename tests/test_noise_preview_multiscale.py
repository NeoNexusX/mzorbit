from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mzorbit.preprocessing import noise_preview
from mzorbit.tools import preprocessing as preprocessing_tools


def test_render_noise_previews_uses_matched_multiscale_windows(monkeypatch, tmp_path):
    sample = SimpleNamespace(intensity=np.array([1.0, 2.0]))
    after = SimpleNamespace(intensity=np.array([0.9, 1.8]))
    calls: list[tuple[Path, float | None]] = []

    monkeypatch.setattr(noise_preview, "load_verification_sample", lambda *args, **kwargs: sample)
    monkeypatch.setattr(noise_preview, "apply_step_on_sample", lambda *args, **kwargs: after)
    monkeypatch.setattr(noise_preview, "per_spectrum_snr", lambda value: np.array([1.0, 2.0]))

    def fake_render(*args, output_dir, mz_window, **kwargs):
        output_dir = Path(output_dir)
        calls.append((output_dir, mz_window))
        return {"noisiest": output_dir / "noise_noisiest.png"}

    monkeypatch.setattr(noise_preview, "render_overlay_previews", fake_render)

    paths = noise_preview.render_noise_previews(
        object(), tmp_path, mz_windows=(10.0, 20.0, 50.0)
    )

    assert [window for _, window in calls] == [10.0, 20.0, 50.0]
    assert [directory.name for directory, _ in calls] == [
        "window_10mz",
        "window_20mz",
        "window_50mz",
    ]
    assert list(paths) == ["10mz_noisiest", "20mz_noisiest", "50mz_noisiest"]


def test_preview_noise_reduction_defaults_to_three_scales(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class DummyManager:
        ms = [object()]

    @contextmanager
    def fake_open_dataset(*args, **kwargs):
        yield DummyManager()

    def fake_render(*args, mz_windows, **kwargs):
        captured["mz_windows"] = mz_windows
        return {"10mz_noisiest": tmp_path / "noise.png"}

    monkeypatch.setattr(preprocessing_tools, "open_dataset", fake_open_dataset)
    monkeypatch.setattr(preprocessing_tools, "render_noise_previews", fake_render)
    monkeypatch.setattr(preprocessing_tools, "spectrum_type_of", lambda dm: "profile")
    monkeypatch.setattr(preprocessing_tools, "collect_facts", lambda *a, **k: {})

    result = preprocessing_tools.preview_noise_reduction(
        "example.imzML", output_dir=str(tmp_path)
    )

    assert result.ok
    assert captured["mz_windows"] == (10.0, 20.0, 50.0)
    assert result.details["mz_windows"] == [10.0, 20.0, 50.0]


def test_preview_noise_reduction_preserves_custom_single_window(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class DummyManager:
        ms = [object()]

    @contextmanager
    def fake_open_dataset(*args, **kwargs):
        yield DummyManager()

    def fake_render(*args, mz_windows, **kwargs):
        captured["mz_windows"] = mz_windows
        return {"noisiest": tmp_path / "noise.png"}

    monkeypatch.setattr(preprocessing_tools, "open_dataset", fake_open_dataset)
    monkeypatch.setattr(preprocessing_tools, "render_noise_previews", fake_render)
    monkeypatch.setattr(preprocessing_tools, "spectrum_type_of", lambda dm: "profile")
    monkeypatch.setattr(preprocessing_tools, "collect_facts", lambda *a, **k: {})

    result = preprocessing_tools.preview_noise_reduction(
        "example.imzML", mz_window=25.0, output_dir=str(tmp_path)
    )

    assert result.ok
    assert captured["mz_windows"] == (25.0,)
    assert result.details["mz_windows"] == [25.0]
