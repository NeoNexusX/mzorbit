"""Segmentation and downstream analysis tools.

``run_umap_clustering`` runs UMAP + KMeans on aligned MSI data, saves the
spatial cluster image (with a color -> cluster legend) and the UMAP image, and
hands the model both images plus per-cluster layout statistics: how much of each
cluster frames the tissue and how much signal it carries, which is what
identifies off-tissue background. ``preview_tissue_mask`` / ``apply_tissue_mask``
turn chosen clusters into a region mask and write a tissue-only dataset.

Interpretation carries a hard constraint: describe a structure's content by
molecular *class* only, never by specific m/z->molecule assignments (those are
usually unreliable without validation).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from massflow.segmentation.region_mask import apply_region_mask
from massflow.segmentation.umap_kmeans import plot_umap_kmeans_image
from massflow.tools.plot_ion_image import read_tic_image
from mzorbit.analysis import cluster_marker_ions as _cluster_marker_ions
from mzorbit.analysis import score_ion_structure as _score_ion_structure
from mzorbit.core.dataset import ensure_spectra, open_dataset, spectrum_type_of
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult
from mzorbit.preprocessing.planning.facts import collect_facts
from mzorbit.preprocessing.tissue_mask import (
    MASK_MODES,
    build_mask,
    cluster_layout,
    high_mass_fraction_image,
    load_cluster_result,
    mask_summary,
    suggest_background,
)

# Emphasised alongside the images/labels every time this tool returns.
_MOLECULAR_CLASS_GUIDANCE = (
    "Read each colored region in the cluster image as one biological structure, "
    "using the image's legend (color patch -> cluster number) or label_colors to map "
    "color -> cluster label. A cluster with exterior_fraction near 1 and a low "
    "high_mass_ratio (little signal in the upper half of the m/z range, i.e. matrix-"
    "dominated) frames the tissue and is likely off-tissue background (see "
    "suggested_background); TIC is not a reliable cue because bare-slide matrix often "
    "ionizes more strongly than tissue. When describing what a "
    "structure is chemically, give the molecular CLASS/category only "
    "(e.g. lipids, phospholipids, fatty acids, metabolites, peptides) — do NOT "
    "assign a specific m/z to a specific molecule, because m/z->molecule "
    "identifications are usually wrong without orthogonal validation."
)


def _saved_image(out_dir: Path, stem: str) -> Path:
    """Return the image MassFlow saved for ``stem`` (PNG now; JPEG in older MassFlow)."""
    for suffix in (".png", ".jpg"):
        candidate = out_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return out_dir / f"{stem}.png"


def _signal_images(dm: Any, max_threads: int) -> dict[str, np.ndarray | None]:
    """TIC and high-mass-share images for cluster statistics (None when unreadable)."""
    images: dict[str, np.ndarray | None] = {"tic_image": None, "high_mass_image": None}
    try:
        images["tic_image"] = np.asarray(read_tic_image(dm, max_threads=max_threads), dtype=np.float64)
    except Exception:  # pylint: disable=broad-except
        pass
    try:
        images["high_mass_image"] = high_mass_fraction_image(dm, max_threads=max_threads)[0]
    except Exception:  # pylint: disable=broad-except
        pass
    return images


def run_umap_clustering(
    imzml_path: str,
    *,
    n_clusters: int = 10,
    sample_ratio: float = 0.1,
    random_state: int | None = 0,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Run UMAP + KMeans; return the cluster/UMAP images, label colors and cluster layout."""
    tool_name = "run_umap_clustering"
    try:
        out_dir = Path(output_dir) if output_dir else Path(imzml_path).resolve().parent / "umap_clustering"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            notes = list(dm.mzorbit_notes)
            if not bool(getattr(dm.ms.meta, "continuous", False)):
                raise ValueError(
                    "UMAP/KMeans needs a shared m/z axis (continuous data): run peak_pick and "
                    "peak_align with finalize_preprocessing first."
                )
            result = plot_umap_kmeans_image(
                dm,
                output_dir=out_dir,
                n_clusters=n_clusters,
                sample_ratio=sample_ratio,
                random_state=random_state,
                save_images=True,
                save_matrix="npz",  # persist per-pixel labels for marker ions and masking
            )
            layout = cluster_layout(result, **_signal_images(dm, max_threads))

        label_colors = {int(label): str(color) for label, color in result.label_colors.items()}
        colors_path = out_dir / "kmeans_label_colors.json"
        colors_path.write_text(json.dumps(label_colors, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to run UMAP clustering.", imzml_path, exc)

    background = suggest_background(layout)
    return ToolResult.success(
        tool_name,
        f"Computed UMAP + {n_clusters} clusters; likely background clusters: "
        f"{background or 'none'}. Interpret structures by molecular class only.",
        imzml_path,
        details={
            "n_clusters": n_clusters,
            "random_state": random_state,
            "label_colors": label_colors,
            "clusters": layout,
            "suggested_background": background,
            "guidance": _MOLECULAR_CLASS_GUIDANCE,
        },
        artifacts={
            "cluster_image": str(_saved_image(out_dir, "kmeans_image")),
            "umap_image": str(_saved_image(out_dir, "umap_image")),
            "label_colors_json": str(colors_path),
            "result_npz": str(out_dir / "umap_kmeans_result.npz"),
        },
        warnings=notes,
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
        return failure_from_exception(tool_name, "Failed to compute cluster marker ions.", imzml_path, exc)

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
        return failure_from_exception(tool_name, "Failed to score ion structure.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        f"Scored {len(scores)} ion(s), ranked by effective pixel count.",
        imzml_path,
        details={"scores": [asdict(s) for s in scores], "detection_quantile": detection_quantile},
    )


# ---------------------------------------------------------------------------
# Tissue masking
# ---------------------------------------------------------------------------

_MASK_GUIDANCE = (
    "The images show the clustering with removed pixels transparent: only what remains "
    "would be kept. Check that the whole tissue section survives (compare with the TIC "
    "image), that no tissue cluster touching the acquisition edge was removed, and that "
    "the removed clusters are bare slide/matrix. mode='remove_clusters' removes exactly "
    "the given labels (most predictable); 'remove_background' peels the outermost cluster "
    "layer(s) (remove_num); 'keep_clusters' keeps the given labels plus everything they "
    "enclose. If acceptable, call apply_tissue_mask with the same mode/labels/remove_num."
)


def preview_tissue_mask(
    imzml_path: str,
    *,
    result_path: str,
    mode: str = "auto",
    labels: list[int] | None = None,
    remove_num: int = 1,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Preview a tissue mask built from a UMAP/KMeans result (nothing is written to the data).

    ``mode="auto"`` removes the clusters suggested as background (frame-like,
    lower signal); explicit modes use the given ``labels``/``remove_num``.
    """
    tool_name = "preview_tissue_mask"
    try:
        result = load_cluster_result(result_path)
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = list(dm.mzorbit_notes)
            layout = cluster_layout(result, **_signal_images(dm, max_threads))
        suggested = suggest_background(layout)
        if mode in (None, "", "auto"):
            if not suggested:
                return ToolResult.success(
                    tool_name,
                    "No cluster looks like off-tissue background (none frames the tissue with "
                    "matrix-dominated spectra); keep all pixels, or choose labels explicitly.",
                    imzml_path,
                    details={"clusters": layout, "suggested_background": []},
                    warnings=notes,
                )
            mode, labels = "remove_clusters", suggested
        tag = f"{mode}_{'-'.join(str(v) for v in (labels or [])) or remove_num}"
        preview_dir = (
            Path(output_dir) if output_dir else Path(imzml_path).resolve().parent / "tissue_mask_preview"
        ) / tag
        mask = build_mask(result, mode=mode, labels=labels, remove_num=remove_num, preview_dir=preview_dir)
        summary = mask_summary(result, mask)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to preview the tissue mask.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        f"Mask {mode} {labels or ''} keeps {summary['kept_pixels']} of {summary['acquired_pixels']} "
        f"pixels ({summary['kept_fraction']:.1%}); nothing was written.",
        imzml_path,
        details={
            "mode": mode,
            "labels": labels,
            "remove_num": remove_num,
            "summary": summary,
            "clusters": layout,
            "suggested_background": suggested,
            "apply_arguments": {"result_path": result_path, "mode": mode, "labels": labels, "remove_num": remove_num},
            "guidance": _MASK_GUIDANCE,
        },
        artifacts={
            "masked_cluster_image": str(preview_dir / "kmeans_image.png"),
            "masked_umap_image": str(preview_dir / "umap_image.png"),
        },
        warnings=notes,
    )


def apply_tissue_mask(
    imzml_path: str,
    *,
    result_path: str,
    output_path: str,
    mode: str,
    labels: list[int] | None = None,
    remove_num: int = 1,
    batch_size: int = 256,
    max_threads: int = 8,
) -> ToolResult:
    """Write a new imzML containing only the pixels the mask keeps."""
    tool_name = "apply_tissue_mask"
    from mzorbit.tools.preprocessing import (  # avoid an import cycle
        output_scratch_dir,
        overwrites_input,
        record_provenance,
        safe_output_path,
    )

    if mode not in MASK_MODES:
        return ToolResult.failure(
            tool_name, f"mode must be one of {MASK_MODES}; preview first and reuse its apply_arguments.", imzml_path
        )
    target, warnings = safe_output_path(output_path)
    if overwrites_input(target, imzml_path):
        return ToolResult.failure(
            tool_name,
            "output_path would overwrite the input dataset; choose a new output path.",
            imzml_path,
            errors=[f"{target} is the input file."],
        )
    scratch: Path | None = None
    try:
        scratch = output_scratch_dir(target, ".mzorbit_mask_")
        result = load_cluster_result(result_path)
        mask = build_mask(result, mode=mode, labels=labels, remove_num=remove_num, preview_dir=scratch)
        summary = mask_summary(result, mask)
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            warnings.extend(dm.mzorbit_notes)
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type_of(dm))
            ensure_spectra(dm)
            masked = apply_region_mask(dm, mask, target, batch_size=batch_size, temp_dir=scratch)
            written = getattr(masked, "imzml_filepath", None) or str(target)
            masked.close()
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to apply the tissue mask.", imzml_path, exc, warnings=warnings)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    record_provenance(
        written,
        imzml_path,
        facts,
        {"tool": tool_name, "input": imzml_path, "output": written, "mask": {"mode": mode, "labels": labels, "remove_num": remove_num, **summary}},
    )
    return ToolResult.success(
        tool_name,
        f"Wrote {summary['kept_pixels']} of {summary['acquired_pixels']} pixels "
        f"({summary['kept_fraction']:.1%}) to {written}.",
        imzml_path,
        details={"summary": summary, "mode": mode, "labels": labels, "remove_num": remove_num},
        artifacts={"output": written},
        warnings=warnings,
    )
