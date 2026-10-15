"""Preview MassFlow's adduct filter: what it would remove, and on which evidence.

The adduct filter groups aligned peaks whose neutral masses agree under the
CAMERA primary adduct rules and whose ion images are spatially correlated, then
removes every member except the most intense one. Whether to apply it (and with
which tolerances) is a decision, so this computes MassFlow's own preview —
figure plus audit CSV — without modifying the dataset, and condenses the
decision into a few numbers.

Author: MassFlow Development Team Bionet/dre,NeoNeuxs
License: See LICENSE file in project root
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from massflow.preprocess.helper.adduct_filter_helper import _select_summary_annotation_indices
from massflow.tools.plot_adduct_filter import plot_adduct_filter


def render_adduct_filter_preview(
    dm: Any,
    output_dir: str | Path,
    *,
    polarity: str,
    ppm: float = 5.0,
    mzabs: float = 0.015,
    require_quasi: bool = True,
    min_spatial_correlation: float = 0.7,
    batch_size: int = 256,
    dpi: int = 150,
) -> tuple[Any, dict[str, Path]]:
    """Compute the adduct decisions (no removal); save the figure and CSV report.

    Files are tagged with the settings so previews of different parameters can
    be compared side by side.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{polarity}_ppm{ppm:g}_mzabs{mzabs:g}_corr{min_spatial_correlation:g}"
        f"{'' if require_quasi else '_noquasi'}"
    )
    paths = {
        "plot": out_dir / f"adduct_filter_{tag}.png",
        "report": out_dir / f"adduct_filter_{tag}.csv",
    }
    result = plot_adduct_filter(
        dm,
        polarity=polarity,
        ppm=ppm,
        mzabs=mzabs,
        require_quasi=require_quasi,
        min_spatial_correlation=min_spatial_correlation,
        batch_size=batch_size,
        show=False,
        output_path=paths["plot"],
        report_path=paths["report"],
        dpi=dpi,
    )
    return result, paths


def summarize_adduct_result(result: Any, *, n_examples: int = 15) -> dict[str, Any]:
    """Condense an AdductAnnotationResult into the numbers a reviewer decides on.

    One evidence row per removed peak (MassFlow's own summary selection) feeds
    the rule counts, correlation quantiles and examples. Examples are sorted by
    ascending correlation, so the removals closest to the threshold come first.
    """
    selected = _select_summary_annotation_indices(result.annotations)
    summary_rows = [
        annotation for index, annotation in enumerate(result.annotations) if index in selected
    ]
    total_peaks = int(result.mz_axis.size)
    correlations = np.asarray([row.spatial_correlation for row in summary_rows], dtype=np.float64)
    kept_rules = Counter(
        result.rule_names[group.rule_indices[group.peak_indices.index(group.representative_peak)]]
        for group in result.groups
    )
    examples = sorted(summary_rows, key=lambda row: row.spatial_correlation)[:n_examples]
    return {
        "total_peaks": total_peaks,
        "candidate_relationships": len(result.pair_evidence),
        "passed_relationships": int(sum(e.passes_threshold for e in result.pair_evidence)),
        "confirmed_groups": len(result.groups),
        "unique_removed_peaks": len(summary_rows),
        "removal_fraction": len(summary_rows) / total_peaks if total_peaks else 0.0,
        "peaks_after_filter": total_peaks - len(summary_rows),
        "evidence_rows": len(result.annotations),
        "removed_by_rule": dict(Counter(row.removed_rule for row in summary_rows)),
        "kept_by_rule": dict(kept_rules),
        "removal_correlation": (
            {
                "min": float(correlations.min()),
                "p10": float(np.percentile(correlations, 10)),
                "median": float(np.median(correlations)),
                "max": float(correlations.max()),
            }
            if correlations.size
            else None
        ),
        "examples_lowest_correlation": [
            {
                "removed_mz": row.removed_mz,
                "removed_rule": row.removed_rule,
                "kept_mz": row.representative_mz,
                "kept_rule": row.representative_rule,
                "neutral_mass": row.neutral_mass,
                "spatial_correlation": row.spatial_correlation,
            }
            for row in examples
        ],
        "rules": list(result.rule_names),
    }
