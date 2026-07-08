"""Downstream analysis tools — UMAP + clustering for biological-structure exploration.

``run_umap_clustering`` runs UMAP + KMeans on preprocessed MSI data, saves the
spatial cluster image and the UMAP image locally, saves the cluster
label->color mapping locally, and hands the model both the images (inline) and
the color mapping so it can read each colored region as a structure.

It also carries a hard interpretation constraint: describe a structure's content
by molecular *class* only, never by specific m/z->molecule assignments (those are
usually unreliable without validation).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
from mzorbit.analysis import cluster_marker_ions as _cluster_marker_ions
from mzorbit.analysis import score_ion_structure as _score_ion_structure
from massflow.segmentation.umap_kmeans import plot_umap_kmeans_image

from mzorbit.core.dataset import open_dataset
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)

# Emphasised alongside the images/labels every time this tool returns.
_MOLECULAR_CLASS_GUIDANCE = (
    "Read each colored region in the cluster image as one biological structure, "
    "using label_colors to map color -> cluster label. When describing what a "
    "structure is chemically, give the molecular CLASS/category only "
    "(e.g. lipids, phospholipids, fatty acids, metabolites, peptides) — do NOT "
    "assign a specific m/z to a specific molecule, because m/z->molecule "
    "identifications are usually wrong without orthogonal validation."
)


def run_umap_clustering(
    imzml_path: str,
    *,
    n_clusters: int = 10,
    sample_ratio: float = 0.1,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Run UMAP + KMeans and return the cluster/UMAP images plus label colors."""
    tool_name = "run_umap_clustering"
    try:
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(imzml_path).resolve().parent / "umap_clustering"
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            result = plot_umap_kmeans_image(
                dm,
                output_dir=out_dir,
                n_clusters=n_clusters,
                sample_ratio=sample_ratio,
                save_images=True,
                save_matrix="npz",  # persist per-pixel labels for cluster_marker_ions
            )

        label_colors = {int(label): str(color) for label, color in result.label_colors.items()}
        colors_path = out_dir / "kmeans_label_colors.json"
        colors_path.write_text(
            json.dumps(label_colors, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        labels = result.kmeans_label_image
        cluster_sizes = {
            int(label): int(np.count_nonzero(labels == label))
            for label in np.unique(labels[labels >= 0])
        }
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name, "Failed to run UMAP clustering.", imzml_path, errors=[str(exc)]
        )

    return ToolResult.success(
        tool_name,
        f"Computed UMAP + {n_clusters} clusters; interpret structures by molecular class only.",
        imzml_path,
        details={
            "n_clusters": n_clusters,
            "label_colors": label_colors,
            "cluster_sizes": cluster_sizes,
            "guidance": _MOLECULAR_CLASS_GUIDANCE,
        },
        artifacts={
            "cluster_image": str(out_dir / "kmeans_image.jpg"),
            "umap_image": str(out_dir / "umap_image.jpg"),
            "label_colors_json": str(colors_path),
            "result_npz": str(out_dir / "umap_kmeans_result.npz"),
        },
    )


def cluster_marker_ions(
    imzml_path: str,
    *,
    result_path: str,
    top_n: int = 5,
    max_threads: int = 8,
) -> ToolResult:
    """Return each cluster's most enriched m/z (from a saved UMAP/KMeans result)."""
    tool_name = "cluster_marker_ions"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            markers = _cluster_marker_ions(dm, result_path, top_n=top_n)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to compute cluster marker ions.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        f"Found enriched m/z for {len(markers)} cluster(s); interpret by molecular class only.",
        imzml_path,
        details={"clusters": [asdict(m) for m in markers], "guidance": _MOLECULAR_CLASS_GUIDANCE},
    )


def score_ion_structure(
    imzml_path: str,
    *,
    mzs: list[float],
    mz_tolerance: float | None = None,
    detection_quantile: float = 0.5,
    max_threads: int = 8,
) -> ToolResult:
    """Score candidate m/z by effective pixels + spatial coherence (ranks, does not pick)."""
    tool_name = "score_ion_structure"
    if not mzs:
        return ToolResult.failure(
            tool_name,
            "No m/z provided. Pass candidate m/z (e.g. from cluster_marker_ions or profile_mass_axis).",
            imzml_path,
            errors=["'mzs' is required."],
        )
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            scores = _score_ion_structure(
                dm, [float(v) for v in mzs], mz_tolerance=mz_tolerance, detection_quantile=detection_quantile
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(tool_name, "Failed to score ion structure.", imzml_path, errors=[str(exc)])

    return ToolResult.success(
        tool_name,
        f"Scored {len(scores)} ion(s), ranked by effective pixel count.",
        imzml_path,
        details={"scores": [asdict(s) for s in scores], "detection_quantile": detection_quantile},
    )
