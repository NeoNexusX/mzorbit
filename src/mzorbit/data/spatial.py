from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from massflow.data_manager import MSDataManagerImzML


def collect_spatial_preview_rows(
    imzml_path: str,
    *,
    max_threads: int = 8,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    tic_rows: list[tuple[int, int, float]] = []
    base_peak_rows: list[tuple[int, int, float]] = []

    with MSDataManagerImzML(filepath=imzml_path, max_threads=max_threads) as data_manager:
        data_manager.load_head_data()
        for spectrum in data_manager.ms:
            intensity = np.asarray(spectrum.intensity, dtype=np.float64)
            tic_value = float(np.sum(intensity, dtype=np.float64)) if intensity.size else 0.0
            base_peak_value = float(np.max(intensity)) if intensity.size else 0.0
            tic_rows.append((int(spectrum.x), int(spectrum.y), tic_value))
            base_peak_rows.append((int(spectrum.x), int(spectrum.y), base_peak_value))
            spectrum.clear_data()

    return tic_rows, base_peak_rows


def collect_coordinate_rows(
    imzml_path: str,
    *,
    max_threads: int = 8,
) -> list[tuple[int, int, float]]:
    with MSDataManagerImzML(filepath=imzml_path, max_threads=max_threads) as data_manager:
        data_manager.load_head_data()
        return [(int(spectrum.x), int(spectrum.y), 1.0) for spectrum in data_manager.ms]


def rasterize_coordinate_values(
    rows: list[tuple[int, int, float]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasterize x/y/value triples into an image array."""
    if not rows:
        empty_image = np.zeros((0, 0), dtype=np.float32)
        return empty_image, {
            "width": 0,
            "height": 0,
            "min_x": None,
            "max_x": None,
            "min_y": None,
            "max_y": None,
            "pixel_count": 0,
            "nonzero_pixels": 0,
            "max_value": None,
        }

    xs = np.asarray([row[0] for row in rows], dtype=np.int32)
    ys = np.asarray([row[1] for row in rows], dtype=np.int32)
    values = np.asarray([row[2] for row in rows], dtype=np.float32)

    min_x = int(np.min(xs))
    max_x = int(np.max(xs))
    min_y = int(np.min(ys))
    max_y = int(np.max(ys))
    width = max_x - min_x + 1
    height = max_y - min_y + 1

    image = np.full((height, width), np.nan, dtype=np.float32)
    for x_value, y_value, pixel_value in rows:
        image[int(y_value) - min_y, int(x_value) - min_x] = float(pixel_value)

    return image, {
        "width": width,
        "height": height,
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "pixel_count": int(len(rows)),
        "nonzero_pixels": int(np.sum(np.nan_to_num(image, nan=0.0) > 0)),
        "max_value": float(np.nanmax(image)) if not np.isnan(image).all() else None,
    }


def summarize_raster(image: np.ndarray) -> dict[str, Any]:
    if image.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None}

    valid_values = image[~np.isnan(image)]
    if valid_values.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None}

    return {
        "count": int(valid_values.size),
        "min": float(np.min(valid_values)),
        "max": float(np.max(valid_values)),
        "mean": float(np.mean(valid_values)),
    }


def write_spatial_preview_artifacts(
    output_root: Path,
    *,
    tic_image: np.ndarray,
    base_peak_image: np.ndarray,
    colormap: str,
) -> dict[str, str]:
    tic_png_path = output_root / "tic_preview.png"
    base_peak_png_path = output_root / "base_peak_preview.png"
    tic_npy_path = output_root / "tic_preview.npy"
    base_peak_npy_path = output_root / "base_peak_preview.npy"

    np.save(tic_npy_path, tic_image)
    np.save(base_peak_npy_path, base_peak_image)
    save_image(tic_image, str(tic_png_path), colormap=colormap)
    save_image(base_peak_image, str(base_peak_png_path), colormap=colormap)

    return {
        "tic_png": str(tic_png_path),
        "base_peak_png": str(base_peak_png_path),
        "tic_npy": str(tic_npy_path),
        "base_peak_npy": str(base_peak_npy_path),
    }


def save_image(image: np.ndarray, output_path: str, *, colormap: str) -> None:
    plot_image = np.nan_to_num(image, nan=0.0)
    plt.imsave(output_path, plot_image, cmap=colormap)
