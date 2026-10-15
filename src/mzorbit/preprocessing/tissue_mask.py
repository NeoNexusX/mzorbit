"""Tissue masking from a UMAP/KMeans result: characterise clusters, preview, apply.

Off-tissue background (bare slide, matrix) is usually one or two clusters that
surround the tissue. Each cluster is characterised by how much of it is
connected to the outside of the acquired region (``exterior_fraction``) and,
relative to the rest of the acquisition, by its share of signal in the upper
half of the m/z range (``high_mass_ratio``) and its TIC (``tic_ratio``).

The spectral share is the reliable cue: bare-slide pixels are dominated by
low-mass matrix clusters, while tissue carries lipid/metabolite signal higher
up. TIC is not: off-tissue MALDI matrix ionizes without tissue suppression and
is often *brighter* than tissue, and TIC-normalized data have no TIC contrast at
all. TIC is therefore only a fallback. The masks come from MassFlow's
segmentation functions, so preview and application select the same pixels.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from massflow.segmentation.cluster_segmentation import keep_clusters, remove_background, remove_clusters
from massflow.segmentation.segmentation_pipeline import UmapKmeansResult
from massflow.tools.funs import infer_shared_mz
from massflow.tools.plot_ion_image import (
    _ensure_imzml_loaded,
    _imzml_image_geometry,
    _infer_image_geometry,
    _scatter_values_into_image,
)

MASK_MODES: tuple[str, ...] = ("remove_clusters", "remove_background", "keep_clusters")
# A cluster counts as frame-like background when most of it touches the outside,
BACKGROUND_EXTERIOR_FRACTION = 0.6
# ... and carries clearly less high-mass (biomolecular) signal than the rest;
BACKGROUND_MAX_HIGH_MASS_RATIO = 0.7
# ... or, when no spectral evidence exists, clearly less total ion signal.
BACKGROUND_MAX_TIC_RATIO = 0.85
# Never suggest removing more than this fraction of the acquired pixels.
MAX_SUGGESTED_REMOVAL = 0.6


def load_cluster_result(result_path: str | Path) -> UmapKmeansResult:
    """Load a UMAP/KMeans result saved as .npz or .zarr."""
    path = Path(result_path)
    if not path.exists():
        raise FileNotFoundError(f"Clustering result not found: {path}; run run_umap_clustering first.")
    return UmapKmeansResult.from_zarr(path) if path.suffix == ".zarr" else UmapKmeansResult.from_npz(path)


def high_mass_fraction_image(dm: Any, *, batch_size: int = 512, max_threads: int = 2) -> tuple[np.ndarray, float]:
    """Per-pixel share of signal above the midpoint of the acquired m/z range.

    One streaming pass over the dataset; returns the image and the cut-off m/z.
    Works for a shared axis and for per-spectrum m/z arrays alike.
    """
    _ensure_imzml_loaded(dm)
    zero_based, width, height = _imzml_image_geometry(dm)
    high = total = None
    cutoff = 0.0
    for mz_data, intensity, lengths, coords in dm.flat_generator(
        batch_size=batch_size, include_mz=True, max_threads=max_threads
    ):
        mz = np.asarray(mz_data, dtype=np.float64)
        values = np.asarray(intensity, dtype=np.float64)
        lengths = np.asarray(lengths, dtype=np.int64)
        coords = np.asarray(coords)
        if high is None:
            if width is None or height is None:
                zero_based, width, height = _infer_image_geometry(coords, width=width, height=height)
            high, total = np.zeros((height, width)), np.zeros((height, width))
            cutoff = 0.5 * (float(mz.min()) + float(mz.max()))
        above = np.tile(mz >= cutoff, lengths.size) if infer_shared_mz(mz, lengths) else mz >= cutoff
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        nonempty = lengths > 0
        high_sum = np.zeros(lengths.size)
        total_sum = np.zeros(lengths.size)
        high_sum[nonempty] = np.add.reduceat(np.where(above, values, 0.0), starts[nonempty])
        total_sum[nonempty] = np.add.reduceat(values, starts[nonempty])
        _scatter_values_into_image(high, coords, high_sum, zero_based=zero_based)
        _scatter_values_into_image(total, coords, total_sum, zero_based=zero_based)
    if high is None:
        raise ValueError("No spectra were read; cannot measure the high-mass signal share.")
    return np.divide(high, total, out=np.zeros_like(high), where=total > 0), cutoff


def _exterior_boundary(acquired: np.ndarray) -> np.ndarray:
    """Acquired pixels on the image edge or next to an unacquired pixel (4-neighbour)."""
    outside = np.pad(~acquired, 1, constant_values=True)
    touching = outside[:-2, 1:-1] | outside[2:, 1:-1] | outside[1:-1, :-2] | outside[1:-1, 2:]
    return acquired & touching


def _relative_median(image: np.ndarray | None, region: np.ndarray, others: np.ndarray) -> float | None:
    """Median over ``region`` relative to the median over ``others`` (None if undefined)."""
    if image is None or not others.any():
        return None
    reference = float(np.median(image[others]))
    return round(float(np.median(image[region])) / reference, 3) if reference > 0 else None


def cluster_layout(
    result: UmapKmeansResult,
    tic_image: np.ndarray | None = None,
    high_mass_image: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Per-cluster size, share connected to the outside, and relative spectral/TIC signal."""
    labels = np.asarray(result.kmeans_label_image)
    acquired = labels >= 0
    boundary = _exterior_boundary(acquired)
    n_acquired = int(acquired.sum())

    def matching(image: np.ndarray | None) -> np.ndarray | None:
        return np.asarray(image, dtype=np.float64) if image is not None and np.shape(image) == labels.shape else None

    tic, high_mass = matching(tic_image), matching(high_mass_image)
    rows = []
    for label in sorted(int(v) for v in np.unique(labels[acquired])):
        region = labels == label
        components, _ = ndimage.label(region)
        touching_ids = np.unique(components[region & boundary])
        touching = int(np.isin(components, touching_ids[touching_ids > 0]).sum())
        size = int(region.sum())
        # Relative to all *other* acquired pixels: a background that fills most of
        # the raster would otherwise set the reference level itself.
        others = acquired & ~region
        rows.append(
            {
                "cluster": label,
                "color": str(result.label_colors.get(label, label)),
                "n_pixels": size,
                "fraction": round(size / n_acquired, 4) if n_acquired else 0.0,
                "exterior_fraction": round(touching / size, 3) if size else 0.0,
                "high_mass_ratio": _relative_median(high_mass, region, others),
                "tic_ratio": _relative_median(tic, region, others),
            }
        )
    return rows


def _looks_like_background(row: dict[str, Any]) -> bool:
    if row["exterior_fraction"] < BACKGROUND_EXTERIOR_FRACTION:
        return False
    if row.get("high_mass_ratio") is not None:
        return row["high_mass_ratio"] <= BACKGROUND_MAX_HIGH_MASS_RATIO
    if row.get("tic_ratio") is not None:
        return row["tic_ratio"] <= BACKGROUND_MAX_TIC_RATIO
    return False  # touching the edge alone is not evidence: tissue can touch it too


def suggest_background(rows: Sequence[dict[str, Any]]) -> list[int]:
    """Frame-like clusters without biomolecular signal, capped at a safe total share."""
    candidates = [row for row in rows if _looks_like_background(row)]
    candidates.sort(key=lambda row: (row.get("high_mass_ratio") or 0.0, -row["exterior_fraction"]))
    chosen, share = [], 0.0
    for row in candidates:
        if share + row["fraction"] > MAX_SUGGESTED_REMOVAL:
            continue
        chosen.append(int(row["cluster"]))
        share += row["fraction"]
    return sorted(chosen)


def build_mask(
    result: UmapKmeansResult,
    *,
    mode: str,
    labels: Sequence[int] | None,
    remove_num: int,
    preview_dir: str | Path,
) -> np.ndarray:
    """Build the region mask with MassFlow; transparent previews land in ``preview_dir``."""
    if mode not in MASK_MODES:
        raise ValueError(f"mode must be one of {MASK_MODES}, got {mode!r}.")
    labels = [int(v) for v in labels] if labels else None
    if mode == "remove_background":
        return remove_background(result, labels, remove_num=remove_num, output_dir=preview_dir)
    if not labels:
        raise ValueError(f"mode={mode!r} needs at least one cluster label.")
    if mode == "remove_clusters":
        return remove_clusters(result, labels, output_dir=preview_dir)
    return keep_clusters(result, labels, output_dir=preview_dir)


def mask_summary(result: UmapKmeansResult, mask: np.ndarray) -> dict[str, Any]:
    """How many acquired pixels the mask keeps and which clusters it touches."""
    labels = np.asarray(result.kmeans_label_image)
    acquired = labels >= 0
    keep = np.asarray(mask, dtype=bool) & acquired
    n_acquired = int(acquired.sum())
    removed = acquired & ~keep
    return {
        "acquired_pixels": n_acquired,
        "kept_pixels": int(keep.sum()),
        "removed_pixels": int(removed.sum()),
        "kept_fraction": round(int(keep.sum()) / n_acquired, 4) if n_acquired else 0.0,
        "removed_clusters": sorted(int(v) for v in np.unique(labels[removed])),
    }
