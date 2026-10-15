"""Spatial layout profiling for imzML datasets.

Derives image geometry, acquisition occupancy and physical extent from the
parser's pixel coordinates plus already-parsed metadata. Reads no spectra,
so it stays cheap regardless of dataset size.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from mzorbit.analysis.models import SpatialProfile


def _coordinates_array(dm: Any) -> np.ndarray:
    """Return the parser pixel coordinates as an (n, >=2) integer array."""
    coordinates = np.asarray(dm.parser.coordinates)
    if coordinates.ndim != 2 or coordinates.shape[0] == 0:
        raise ValueError("imzML parser exposed no pixel coordinates.")
    return coordinates


def _positive_int(value: Any) -> Optional[int]:
    """Coerce a metadata value to a positive int, or None when absent/invalid."""
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _positive_float(value: Any) -> Optional[float]:
    """Coerce a metadata value to a positive float, or None when absent/invalid."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def compute_spatial_profile(dm: Any) -> SpatialProfile:
    """Compute the spatial layout profile for an imzML data manager.

    The manager must have its metadata extracted so grid dimensions and
    pixel size are available; grid dimensions fall back to the coordinate
    maxima when the metadata omits them.
    """
    coordinates = _coordinates_array(dm)
    xs = coordinates[:, 0].astype(np.int64, copy=False)
    ys = coordinates[:, 1].astype(np.int64, copy=False)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    n_pixels_acquired = int(coordinates.shape[0])

    meta = getattr(getattr(dm, "ms", None), "meta", None)
    width = _positive_int(getattr(meta, "max_count_of_pixels_x", None)) or x_max
    height = _positive_int(getattr(meta, "max_count_of_pixels_y", None)) or y_max

    n_pixels_grid = width * height if width and height else None
    occupancy = (
        n_pixels_acquired / n_pixels_grid
        if n_pixels_grid
        else None
    )

    pixel_size_x = _positive_float(getattr(meta, "pixel_size_x", None))
    pixel_size_y = _positive_float(getattr(meta, "pixel_size_y", None))
    extent_x_mm = width * pixel_size_x / 1000.0 if pixel_size_x else None
    extent_y_mm = height * pixel_size_y / 1000.0 if pixel_size_y else None

    # Repeated (x, y) positions mean overlapping rasters or a mis-exported z
    # dimension: those spectra overwrite each other in every image.
    xy = coordinates[:, :2].astype(np.int64, copy=False)
    unique_xy = np.unique(xy, axis=0).shape[0]
    z_levels = int(np.unique(coordinates[:, 2]).size) if coordinates.shape[1] > 2 else 1
    box_area = (x_max - x_min + 1) * (y_max - y_min + 1)

    return SpatialProfile(
        image_shape=(int(height), int(width)),
        n_pixels_acquired=n_pixels_acquired,
        n_pixels_grid=n_pixels_grid,
        occupancy=occupancy,
        bounding_box={
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
        },
        pixel_size_um=(pixel_size_x, pixel_size_y),
        physical_extent_mm=(extent_x_mm, extent_y_mm),
        duplicate_coordinates=n_pixels_acquired - int(unique_xy),
        z_levels=z_levels,
        coordinate_base=0 if min(x_min, y_min) == 0 else 1,
        bounding_box_fill=round(unique_xy / box_area, 4) if box_area > 0 else None,
    )
