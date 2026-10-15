"""Tests for TIC artifact metrics and tissue-mask cluster characterisation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion

from massflow.segmentation.segmentation_pipeline import UmapKmeansResult

from mzorbit.analysis.tic_quality import tic_flags, tic_quality
from mzorbit.preprocessing.tissue_mask import cluster_layout, mask_summary, suggest_background


def _base_image(shape=(40, 60), seed=0):
    rng = np.random.default_rng(seed)
    return 1000.0 + rng.normal(0, 20, size=shape)


def test_alternating_rows_register_as_horizontal_striping() -> None:
    image = _base_image()
    image[::2] *= 1.4  # meandering-raster style alternate-line offset
    acquired = np.ones(image.shape, dtype=bool)

    quality = tic_quality(image, acquired)
    flags = tic_flags(quality, {"scan_type": "horizontal_line", "scan_pattern": "meandering"})

    assert quality["row_striping"] > 0.08 > quality["column_striping"]
    assert any(flag.startswith("Horizontal striping") for flag in flags)


def test_clean_image_has_no_flags() -> None:
    image = _base_image()
    image[:, 30:] *= 1.7  # two tissue regions with different signal, no artifacts

    quality = tic_quality(image, np.ones(image.shape, dtype=bool))

    assert tic_flags(quality) == []
    assert quality["dropout_fraction"] == 0.0


def test_edge_rim_dropouts_and_hot_pixels_are_measured() -> None:
    image = _base_image()
    acquired = np.zeros(image.shape, dtype=bool)
    acquired[5:35, 5:55] = True
    rim = acquired & ~binary_erosion(acquired)
    image[rim] *= 2.5
    image[20, 20] = 1e6
    image[10:12, 30:40] = 1.0

    quality = tic_quality(image, acquired)
    flags = " ".join(tic_flags(quality))

    assert quality["edge_to_interior_ratio"] > 1.5
    assert quality["hot_pixels"] >= 1
    assert quality["dropout_fraction"] > 0
    assert "Edge signal" in flags and "hot pixel" in flags


def _result(labels: np.ndarray) -> UmapKmeansResult:
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    return UmapKmeansResult(
        umap_image=rgb, kmeans_image=rgb, kmeans_label_image=labels, label_colors={0: "blue", 1: "orange", 2: "green"}
    )


def _framed_labels() -> np.ndarray:
    labels = np.zeros((30, 30), dtype=np.int64)  # cluster 0 frames the tissue
    labels[5:25, 5:25] = 1
    labels[12:18, 12:18] = 2
    return labels


def test_frame_cluster_with_low_signal_is_suggested_as_background() -> None:
    labels = _framed_labels()
    tic = np.where(labels == 0, 100.0, 1000.0)

    rows = {row["cluster"]: row for row in cluster_layout(_result(labels), tic)}

    assert rows[0]["exterior_fraction"] == 1.0 and rows[1]["exterior_fraction"] == 0.0
    assert rows[0]["tic_ratio"] < 0.85
    assert suggest_background(list(rows.values())) == [0]


def test_tic_fallback_only_flags_dimmer_frames() -> None:
    labels = _framed_labels()
    tic = np.where(labels == 0, 3000.0, 1000.0)

    assert suggest_background(cluster_layout(_result(labels), tic)) == []


def test_mask_summary_counts_kept_pixels() -> None:
    labels = _framed_labels()
    mask = (labels != 0).astype(np.uint8)

    summary = mask_summary(_result(labels), mask)

    assert summary["kept_pixels"] == 400
    assert summary["removed_clusters"] == [0]
    assert summary["kept_fraction"] == round(400 / 900, 4)


def test_bright_matrix_frame_is_background_by_spectral_evidence() -> None:
    labels = _framed_labels()
    tic = np.where(labels == 0, 3000.0, 1000.0)  # bare-slide matrix ionizes strongly
    high_mass = np.where(labels == 0, 0.1, 0.4)  # but carries little high-mass signal

    rows = {row["cluster"]: row for row in cluster_layout(_result(labels), tic, high_mass)}

    assert rows[0]["tic_ratio"] > 1 and rows[0]["high_mass_ratio"] < 0.7
    assert suggest_background(list(rows.values())) == [0]


def test_edge_touching_tissue_is_not_background() -> None:
    labels = _framed_labels()
    high_mass = np.full(labels.shape, 0.4)  # same biomolecular signal everywhere

    assert suggest_background(cluster_layout(_result(labels), None, high_mass)) == []
    assert suggest_background(cluster_layout(_result(labels))) == []  # no evidence at all


def test_near_uniform_tic_is_flagged_as_likely_normalized() -> None:
    image = 1000.0 + np.random.default_rng(1).normal(0, 30, size=(40, 60))

    flags = tic_flags(tic_quality(image, np.ones(image.shape, dtype=bool)))

    assert any("already TIC-normalized" in flag for flag in flags)
