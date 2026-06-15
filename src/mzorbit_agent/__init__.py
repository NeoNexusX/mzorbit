"""MassFlow Agent — the full agent layer for MassFlow.

Contains the ToolResult schema, biological/chemical annotation, evidence and
conclusion building (pure logic), plus the imzML bridge tools, end-to-end
workflow, and MCP server. Depends on the massflow core for data loading and
preprocessing. Pure-logic symbols are eagerly exported; bridge functions that
load heavy massflow modules are lazily resolved via __getattr__.
"""

from mzorbit_agent.biological import (
    BIOLOGICAL_METADATA_SCHEMA_VERSION,
    REQUIRED_BIOLOGICAL_FIELDS,
    BiologicalMetadata,
    BiologicalMetadataValidationError,
    build_biological_context,
    build_biological_metadata_template,
    resolve_biological_metadata,
)
from mzorbit_agent.chemical import (
    COMMON_ADDUCT_RULES,
    CHEMICAL_ANNOTATION_SCHEMA_VERSION,
    CHEMICAL_CONFIDENCE_LEVELS,
    CHEMICAL_SOURCE_TYPES,
    ChemicalAnnotationCandidate,
    ChemicalAnnotationRecord,
    ChemicalAnnotationValidationError,
    ChemicalLibraryEntry,
    ChemicalLibraryValidationError,
    DEFAULT_CHEMICAL_DB_FIELD_ALIASES,
    annotate_mz_values,
    annotate_single_mz,
    build_chebi_annotation_table,
    build_chemical_annotation_candidate,
    build_chemical_annotation_context,
    build_chemical_annotation_template,
    build_chemical_library_entry,
    load_chemical_library_directory,
    load_chemical_library_table,
    summarize_chemical_library,
)
from mzorbit_agent.reasoning import (
    build_integrated_conclusion,
    build_statistical_evidence,
    build_unified_evidence,
)
from mzorbit_agent.schemas import ToolResult

__all__ = [
    "BIOLOGICAL_METADATA_SCHEMA_VERSION",
    "REQUIRED_BIOLOGICAL_FIELDS",
    "BiologicalMetadata",
    "BiologicalMetadataValidationError",
    "build_biological_metadata_template",
    "build_biological_context",
    "resolve_biological_metadata",
    "COMMON_ADDUCT_RULES",
    "annotate_mz_values",
    "annotate_single_mz",
    "build_chebi_annotation_table",
    "DEFAULT_CHEMICAL_DB_FIELD_ALIASES",
    "ChemicalLibraryEntry",
    "ChemicalLibraryValidationError",
    "build_chemical_library_entry",
    "load_chemical_library_directory",
    "load_chemical_library_table",
    "summarize_chemical_library",
    "CHEMICAL_ANNOTATION_SCHEMA_VERSION",
    "CHEMICAL_CONFIDENCE_LEVELS",
    "CHEMICAL_SOURCE_TYPES",
    "ChemicalAnnotationCandidate",
    "ChemicalAnnotationRecord",
    "ChemicalAnnotationValidationError",
    "build_chemical_annotation_candidate",
    "build_chemical_annotation_context",
    "build_chemical_annotation_template",
    "annotate_mz_with_local_library",
    "build_integrated_conclusion",
    "build_statistical_evidence",
    "build_unified_evidence",
    "apply_spatial_png_mask",
    "load_mask_png",
    "normalize_mask_image",
    "binarize_mask_image",
    "select_coordinates_from_mask",
    "summarize_selected_coordinates",
    "recommend_preprocessing_plan",
    "build_spatial_preview",
    "rasterize_coordinate_values",
    "summarize_raster",
    "build_comparison_summary",
    "build_legacy_statistical_baseline",
    "build_validation_checks",
    "validate_integrated_conclusion",
    "ToolResult",
    "load_imzml",
    "dataset_qc_summary",
    "run_preprocessing",
    "analyze_imzml_end_to_end",
    "run_self_check",
]


def __getattr__(name: str):
    # Bridge functions that load heavy massflow modules (lazy to keep
    # `import mzorbit_agent` cheap and free of heavy import side effects).
    if name in {"load_imzml", "dataset_qc_summary"}:
        from mzorbit_agent.tools.qc import dataset_qc_summary, load_imzml

        return {
            "load_imzml": load_imzml,
            "dataset_qc_summary": dataset_qc_summary,
        }[name]
    if name == "run_preprocessing":
        from mzorbit_agent.tools.preprocess import run_preprocessing

        return run_preprocessing
    if name == "recommend_preprocessing_plan":
        from mzorbit_agent.tools.recommender import recommend_preprocessing_plan

        return recommend_preprocessing_plan
    if name == "analyze_imzml_end_to_end":
        from mzorbit_agent.workflow.pipeline import analyze_imzml_end_to_end

        return analyze_imzml_end_to_end
    if name == "validate_integrated_conclusion":
        from mzorbit_agent.workflow.validation import validate_integrated_conclusion

        return validate_integrated_conclusion
    if name == "run_self_check":
        from mzorbit_agent.tools.doctor import run_self_check

        return run_self_check
    if name == "annotate_mz_with_local_library":
        from mzorbit_agent.chemical.tools import annotate_mz_with_local_library

        return annotate_mz_with_local_library
    # Spatial / mask bridge functions
    if name in {
        "build_spatial_preview", "rasterize_coordinate_values", "summarize_raster",
        "apply_spatial_png_mask", "binarize_mask_image", "load_mask_png",
        "normalize_mask_image", "select_coordinates_from_mask", "summarize_selected_coordinates",
    }:
        from mzorbit_agent.tools import spatial, mask

        spatial_attrs = {
            "build_spatial_preview": spatial.build_spatial_preview,
            "rasterize_coordinate_values": spatial.rasterize_coordinate_values,
            "summarize_raster": spatial.summarize_raster,
        }
        mask_attrs = {
            "apply_spatial_png_mask": mask.apply_spatial_png_mask,
            "binarize_mask_image": mask.binarize_mask_image,
            "load_mask_png": mask.load_mask_png,
            "normalize_mask_image": mask.normalize_mask_image,
            "select_coordinates_from_mask": mask.select_coordinates_from_mask,
            "summarize_selected_coordinates": mask.summarize_selected_coordinates,
        }
        return {**spatial_attrs, **mask_attrs}[name]
    # Validation bridge functions
    if name in {
        "build_comparison_summary", "build_legacy_statistical_baseline",
        "build_validation_checks",
    }:
        from mzorbit_agent.workflow import validation

        return {
            "build_comparison_summary": validation.build_comparison_summary,
            "build_legacy_statistical_baseline": validation.build_legacy_statistical_baseline,
            "build_validation_checks": validation.build_validation_checks,
        }[name]
    raise AttributeError(name)
