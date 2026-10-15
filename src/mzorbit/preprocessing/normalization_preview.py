"""Render TIC images of the data under each normalization for visual comparison.

Normalization quality is judged visually: render the TIC image of the raw data
and of the data after each candidate normalization, and let the model pick the
method whose image best preserves tissue structure without amplifying background.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from massflow.preprocess.flat_pre_fun import FlatPreprocess
from massflow.tools.plot_ion_image import (
    _ensure_imzml_loaded,
    _imzml_image_geometry,
    _infer_image_geometry,
    _plot_image,
    _scatter_values_into_image,
    _sum_by_lengths,
    _valid_region_mask,
)

PREVIEW_METHODS: tuple[str, ...] = ("tic_numba", "rms_numba")


def compute_normalization_tic_previews(
    dm: Any, *, batch_size: int = 256, max_threads: int = 2
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return per-pixel TIC images {raw, tic_numba, rms_numba} and the tissue mask.

    One streaming pass: for each batch, sum the raw intensities and the
    intensities after each normalization, scattering all into their images.
    """
    _ensure_imzml_loaded(dm)
    zero_based, width, height = _imzml_image_geometry(dm)
    images: dict[str, np.ndarray | None] = {"raw": None, **{m: None for m in PREVIEW_METHODS}}

    for mz_data, intensity_flat, lengths, coords in dm.flat_generator(
        batch_size=batch_size, include_mz=False, max_threads=max_threads
    ):
        intensity_flat = np.asarray(intensity_flat)
        lengths = np.asarray(lengths, dtype=np.int64)
        coords = np.asarray(coords)

        if images["raw"] is None:
            if width is None or height is None:
                zero_based, width, height = _infer_image_geometry(coords, width=width, height=height)
            for key in images:
                images[key] = np.zeros((height, width), dtype=np.float64)

        _scatter_values_into_image(
            images["raw"], coords, _sum_by_lengths(intensity_flat, lengths), zero_based=zero_based
        )
        for method in PREVIEW_METHODS:
            normalized = FlatPreprocess.normalization_flat(
                mz_data, intensity_flat, lengths, method=method
            ).intensity
            _scatter_values_into_image(
                images[method],
                coords,
                _sum_by_lengths(np.asarray(normalized), lengths),
                zero_based=zero_based,
            )

    if images["raw"] is None:
        raise ValueError("No pixels were read; cannot build normalization previews.")

    mask = np.asarray(_valid_region_mask(dm, images["raw"].shape), dtype=bool)
    return {key: img for key, img in images.items()}, mask  # type: ignore[dict-item]


def render_normalization_previews(
    dm: Any,
    output_dir: str | Path,
    *,
    dpi: int = 200,
    figsize: tuple[float, float] = (6, 5),
    batch_size: int = 256,
    max_threads: int = 2,
) -> tuple[dict[str, Path], dict[str, dict[str, float]]]:
    """Render the raw / tic_numba / rms_numba TIC images; return paths and uniformity stats.

    The stats give each image's coefficient of variation within the acquired
    region: TIC normalization drives it towards 0 by construction, so the raw
    value is the reference for how much intensity variation normalization removes.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images, mask = compute_normalization_tic_previews(
        dm, batch_size=batch_size, max_threads=max_threads
    )
    stats: dict[str, dict[str, float]] = {}
    for key, image in images.items():
        values = np.asarray(image, dtype=np.float64)[mask] if mask.any() else np.asarray(image).ravel()
        mean = float(values.mean()) if values.size else 0.0
        stats[key] = {
            "cv": round(float(values.std()) / mean, 4) if mean > 0 else 0.0,
            "p99_over_median": round(float(np.percentile(values, 99)) / max(float(np.median(values)), 1e-12), 3)
            if values.size
            else 0.0,
        }
    titles = {
        "raw": "Raw TIC (reference)",
        "tic_numba": "TIC after TIC-normalization",
        "rms_numba": "TIC after RMS-normalization",
    }
    paths: dict[str, Path] = {}
    for key, image in images.items():
        path = out_dir / f"tic_{key}.png"
        _plot_image(
            image,
            output_path=path,
            show=False,
            dpi=dpi,
            figsize=figsize,
            title=titles.get(key, key),
            structure_only=True,
            valid_mask=mask,
        )
        paths[key] = path
    return paths, stats
