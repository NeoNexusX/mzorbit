"""Find the m/z that characterise (are enriched in) each UMAP/KMeans cluster.

Consumes a saved UmapKmeansResult (its per-pixel cluster labels) plus the
dataset's shared m/z axis, accumulates a mean spectrum per cluster, and ranks
each cluster's most enriched m/z. Requires a shared m/z axis (preprocessed data).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from massflow.segmentation.segmentation_pipeline import UmapKmeansResult
from mzorbit.analysis.models import ClusterMarkers

_EPS = 1e-12


def _load_result(result_path: str) -> UmapKmeansResult:
    """Load a UMAP/KMeans result from a .npz or .zarr path."""
    if str(result_path).endswith(".zarr"):
        return UmapKmeansResult.from_zarr(result_path)
    return UmapKmeansResult.from_npz(result_path)


def cluster_marker_ions(
    dm: Any,
    result_path: str,
    *,
    top_n: int = 5,
    batch_size: int = 256,
    max_threads: int = 2,
) -> list[ClusterMarkers]:
    """Return each cluster's top enriched m/z (mean-spectrum enrichment)."""
    result = _load_result(result_path)
    label_image = np.asarray(result.kmeans_label_image)
    height, width = label_image.shape
    colors = {int(k): str(v) for k, v in result.label_colors.items()}

    if len(dm.ms) == 0:
        dm.load_head_data()
    mz_axis = np.asarray(dm.ms.shared_mz_list, dtype=np.float64)
    if mz_axis.size == 0:
        raise ValueError("cluster_marker_ions requires a shared m/z axis (preprocessed data).")
    n_mz = int(mz_axis.size)

    coords_all = np.asarray(dm.parser.coordinates)
    zero_based = int(coords_all[:, 0].min()) == 0 or int(coords_all[:, 1].min()) == 0
    offset = 0 if zero_based else 1

    labels_present = sorted(int(v) for v in np.unique(label_image[label_image >= 0]))
    sums = {label: np.zeros(n_mz, dtype=np.float64) for label in labels_present}
    counts = {label: 0 for label in labels_present}

    for _mz, intensity_matrix, _lengths, coords in dm.matrix_generator(
        batch_size=batch_size, include_mz=False, max_threads=max_threads
    ):
        matrix = np.asarray(intensity_matrix, dtype=np.float64)
        coords = np.asarray(coords)
        x_idx = coords[:, 0].astype(np.int64) - offset
        y_idx = coords[:, 1].astype(np.int64) - offset
        valid = (x_idx >= 0) & (x_idx < width) & (y_idx >= 0) & (y_idx < height)
        pixel_labels = np.full(coords.shape[0], -1, dtype=np.int64)
        pixel_labels[valid] = label_image[y_idx[valid], x_idx[valid]]
        for label in labels_present:
            sel = pixel_labels == label
            if sel.any():
                sums[label] += matrix[sel].sum(axis=0)
                counts[label] += int(sel.sum())

    means = np.vstack(
        [sums[label] / max(counts[label], 1) for label in labels_present]
    )
    global_mean = means.mean(axis=0) + _EPS

    out: list[ClusterMarkers] = []
    for row, label in enumerate(labels_present):
        enrichment = means[row] / global_mean
        order = np.argsort(enrichment)[::-1][: int(top_n)]
        markers = [
            {"mz": float(mz_axis[j]), "enrichment": float(enrichment[j])} for j in order
        ]
        out.append(
            ClusterMarkers(
                cluster=label,
                color=colors.get(label, str(label)),
                n_pixels=counts[label],
                markers=markers,
            )
        )
    return out
