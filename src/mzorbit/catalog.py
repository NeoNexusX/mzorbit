from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from inspect import Parameter, Signature
from typing import Any, Callable

from mzorbit.models.result import ToolResult

REQUIRED = object()


@dataclass(frozen=True)
class ParamSpec:
    name: str
    annotation: Any = str
    default: Any = REQUIRED
    summary: str = ""
    choices: tuple[Any, ...] | None = None
    parse_json_as: type | None = None
    target_name: str | None = None

    @property
    def destination(self) -> str:
        return self.target_name or self.name

    @property
    def mcp_default(self) -> Any:
        return Parameter.empty if self.default is REQUIRED else self.default


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str
    fn_path: str
    params: tuple[ParamSpec, ...] = field(default_factory=tuple)

    def load_fn(self) -> Callable[..., ToolResult]:
        module_name, function_name = self.fn_path.rsplit(":", 1)
        module = import_module(module_name)
        return getattr(module, function_name)

    def invoke(self, kwargs: dict[str, Any]) -> ToolResult:
        return self.load_fn()(**self.bind(kwargs))

    def bind(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for param in self.params:
            value = kwargs.get(param.name, REQUIRED)
            if value is REQUIRED:
                if param.default is REQUIRED:
                    continue
                value = param.default
            if value == "":
                value = None
            resolved[param.destination] = value
        return resolved

    def signature(self) -> Signature:
        return Signature(
            parameters=[
                Parameter(
                    param.name,
                    Parameter.POSITIONAL_OR_KEYWORD,
                    default=param.mcp_default,
                    annotation=param.annotation,
                )
                for param in self.params
            ],
            return_annotation=dict[str, Any],
        )


IMZML_INPUT = ParamSpec(
    "imzml_path",
    str,
    summary="Path to the target .imzML file.",
)
OUTPUT_DIR = ParamSpec(
    "output_dir",
    str | None,
    default=None,
    summary="Directory used to store generated artifacts.",
)
MAX_THREADS = ParamSpec(
    "max_threads",
    int,
    default=8,
    summary="Maximum worker threads for MassFlow.",
)
METADATA_JSON = ParamSpec(
    "metadata_json",
    str | None,
    default=None,
    summary=(
        "Combined biological + instrument metadata as a JSON object string: "
        '{"biological": {...}, "instrument": {...}}. '
        "When omitted, falls back to the dataset's metadata sidecar file."
    ),
    parse_json_as=dict,
    target_name="metadata",
)
SAMPLE_SIZE = ParamSpec(
    "sample_size",
    int,
    default=16,
    summary="Number of sampled spectra for QC.",
)
NOISE_METHOD = ParamSpec(
    "noise_method",
    str,
    default="sd",
    summary="Noise estimation method.",
)


TOOL_CATALOG: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="ensure_dataset_metadata",
        summary=(
            "Inspect one imzML dataset's metadata before analysis. Instrument facts are "
            "read from the file; biological context and user instrument fields are read "
            "from the metadata sidecar. Returns status='needs_input' with missing user-supplied fields."
        ),
        fn_path="mzorbit.features.metadata.tools:ensure_dataset_metadata",
        params=(IMZML_INPUT, OUTPUT_DIR, MAX_THREADS),
    ),
    ToolSpec(
        name="save_dataset_metadata",
        summary=(
            "Persist user-supplied metadata for one imzML dataset as one sidecar file next to it."
        ),
        fn_path="mzorbit.features.metadata.tools:save_dataset_metadata",
        params=(
            IMZML_INPUT,
            ParamSpec(
                "metadata_json",
                str,
                summary='Metadata as a JSON object string: {"biological": {...}, "instrument": {...}}.',
                parse_json_as=dict,
                target_name="metadata",
            ),
            OUTPUT_DIR,
        ),
    ),
    ToolSpec(
        name="load_imzml",
        summary="Load imzML header and dataset index only.",
        fn_path="mzorbit.features.load.tools:load_imzml",
        params=(IMZML_INPUT, OUTPUT_DIR, METADATA_JSON, MAX_THREADS),
    ),
    ToolSpec(
        name="run_preprocessing",
        summary="Run the stable preprocessing pipeline for one imzML dataset.",
        fn_path="mzorbit.features.preprocess.tools:run_preprocessing",
        params=(
            IMZML_INPUT,
            OUTPUT_DIR,
            ParamSpec(
                "operations_json",
                str | None,
                default=None,
                summary="JSON list of preprocessing operations.",
                parse_json_as=list,
                target_name="operations",
            ),
            ParamSpec("batch_size", int, default=256, summary="Batch size for flat pipeline."),
            MAX_THREADS,
            ParamSpec(
                "qc_sample_size",
                int,
                default=12,
                summary="QC sample size before/after preprocessing.",
            ),
        ),
    ),
    ToolSpec(
        name="build_spatial_preview",
        summary="Generate TIC and base-peak spatial preview images for one imzML dataset.",
        fn_path="mzorbit.features.spatial.tools:build_spatial_preview",
        params=(
            IMZML_INPUT,
            OUTPUT_DIR,
            MAX_THREADS,
            ParamSpec(
                "colormap", 
                str, 
                default="magma", 
                summary="Matplotlib colormap for preview images."),
        ),
    ),
    ToolSpec(
        name="apply_spatial_png_mask",
        summary="Apply a manually edited PNG mask to one imzML dataset.",
        fn_path="mzorbit.features.mask.tools:apply_spatial_png_mask",
        params=(
            IMZML_INPUT,
            ParamSpec("mask_png_path", str, summary="Path to the PNG mask file."),
            OUTPUT_DIR,
            MAX_THREADS,
            ParamSpec("threshold", float, default=0.5, summary="Threshold used to binarize the mask image."),
            ParamSpec(
                "keep_mode",
                str,
                default="white_foreground",
                choices=("white_foreground", "black_foreground"),
                summary="Interpretation of foreground pixels in the PNG mask.",
            ),
        ),
    ),
    ToolSpec(
        name="analyze_imzml_end_to_end",
        summary="Run load, QC, optional preprocessing, chemical annotation, and conclusion generation.",
        fn_path="mzorbit.workflows.analyze:analyze_imzml_end_to_end",
        params=(
            IMZML_INPUT,
            OUTPUT_DIR,
            METADATA_JSON,
            ParamSpec("chemical_library_dir", str | None, default=None, summary="Directory containing local chemical library files."),
            ParamSpec("chemical_source_name", str, default="auto", summary="Source label used in chemical annotation results."),
            ParamSpec("chemical_ion_mode", str | None, default=None, choices=("positive", "negative"), summary="Override ion mode for local chemical annotation."),
            ParamSpec("chemical_ppm_tolerance", float, default=5.0, summary="PPM tolerance used for local chemical annotation."),
            ParamSpec("chemical_max_mz_values", int, default=12, summary="Maximum representative m/z values extracted from QC."),
            ParamSpec("chemical_max_candidates_per_mz", int, default=5, summary="Maximum candidates returned for each m/z value."),
            ParamSpec(
                "run_preprocessing_first",
                bool,
                default=True,
                summary="Run preprocessing before conclusion generation.",
            ),
            ParamSpec(
                "preprocessing_operations_json",
                str | None,
                default=None,
                summary="JSON list of preprocessing operations for the workflow stage.",
                parse_json_as=list,
                target_name="preprocessing_operations",
            ),
        ),
    ),
)

TOOL_CATALOG_BY_NAME = {spec.name: spec for spec in TOOL_CATALOG}
