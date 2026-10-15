from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib import import_module
from inspect import Parameter, Signature
from typing import Annotated, Any, Callable, Literal, Mapping, get_args

from mzorbit.core.result import ToolResult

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

    @property
    def schema_annotation(self) -> Any:
        """The type an interface advertises: ``choices`` become an enum (still nullable if the type is)."""
        if not self.choices:
            return self.annotation
        allowed = Literal[self.choices]  # type: ignore[valid-type]
        return allowed | None if type(None) in get_args(self.annotation) else allowed


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str
    fn_path: str
    params: tuple[ParamSpec, ...] = field(default_factory=tuple)
    returns_images: bool = False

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

    def with_defaults(self, overrides: Mapping[str, Any]) -> ToolSpec:
        """Copy with the defaults of the named optional params replaced (runtime config)."""
        params = tuple(
            replace(param, default=overrides[param.name])
            if param.name in overrides and param.default is not REQUIRED
            else param
            for param in self.params
        )
        return replace(self, params=params)

    def signature(self) -> Signature:
        """Signature FastMCP turns into the tool's input schema, with descriptions and enums."""
        from pydantic import Field  # provided by the mcp extra; only the server builds signatures

        # Image-returning tools yield mixed content (inline images + JSON text),
        # so they must not advertise a dict structured-output schema.
        return_annotation = Any if self.returns_images else dict[str, Any]
        return Signature(
            parameters=[
                Parameter(
                    param.name,
                    Parameter.POSITIONAL_OR_KEYWORD,
                    default=param.mcp_default,
                    annotation=Annotated[param.schema_annotation, Field(description=param.summary)]
                    if param.summary
                    else param.schema_annotation,
                )
                for param in self.params
            ],
            return_annotation=return_annotation,
        )


# ---------------------------------------------------------------------------
# Shared parameters
# ---------------------------------------------------------------------------

IMZML_INPUT = ParamSpec(
    "imzml_path",
    str,
    summary="Path to the target .imzML file (its .ibd must sit next to it with the same base name).",
)
OUTPUT_DIR = ParamSpec(
    "output_dir",
    str | None,
    default=None,
    summary="Directory used to store generated artifacts (default: next to the imzML).",
)
MAX_THREADS = ParamSpec(
    "max_threads",
    int,
    default=8,
    summary="Maximum worker threads for MassFlow.",
)
REFRESH = ParamSpec(
    "refresh",
    bool,
    default=False,
    summary="Ignore the cached sidecar and re-parse the imzML.",
)
SAMPLE_SIZE = ParamSpec(
    "sample_size",
    int,
    default=100,
    summary="Number of spread-out spectra sampled for the measurement.",
)
PREVIEW_SAMPLE_SIZE = ParamSpec(
    "sample_size",
    int,
    default=128,
    summary="Number of spread-out spectra sampled for planning/verification/previews.",
)
STRUCTURE_ONLY = ParamSpec(
    "structure_only",
    bool,
    default=True,
    summary="Mask unacquired pixels so only the acquired region is shown.",
)
CLIP_PERCENTILE = ParamSpec(
    "clip_percentile",
    float,
    default=99.0,
    summary="Upper colour-scale percentile; hot spots above it saturate (lower it to reveal weak signal).",
)
MZS = ParamSpec(
    "mzs",
    list,
    summary=(
        "Target m/z values to render, as a JSON array (e.g. [255.23, 700.5]). "
        "Choose them from the acquired mass range (profile_mass_axis) and the "
        "expected biology of the sample."
    ),
    parse_json_as=list,
)
MZ_TOLERANCE = ParamSpec(
    "mz_tolerance",
    float | None,
    default=None,
    summary="m/z half-window (Da) for ion-image integration; None = half the measured peak FWHM for well-sampled profile data, else the nearest bin.",
)
PIXEL_INDEX = ParamSpec(
    "index",
    int,
    default=0,
    summary="Sequential pixel index (0..n_pixels-1) whose spectrum to render; ignored when x/y are given.",
)
PIXEL_X = ParamSpec(
    "x",
    int | None,
    default=None,
    summary="Pixel X coordinate; pair with y to select the spectrum by coordinate instead of index.",
)
PIXEL_Y = ParamSpec(
    "y",
    int | None,
    default=None,
    summary="Pixel Y coordinate; pair with x to select the spectrum by coordinate instead of index.",
)
COMPARE_IMZML = ParamSpec(
    "compare_imzml_path",
    str | None,
    default=None,
    summary="Optional second .imzML (e.g. the processed output) whose spectrum at the same x/y is overlaid.",
)
MZ_MIN = ParamSpec(
    "mz_min",
    float | None,
    default=None,
    summary="Lower m/z bound of the view window; with mz_max sets an explicit range.",
)
MZ_MAX = ParamSpec(
    "mz_max",
    float | None,
    default=None,
    summary="Upper m/z bound of the view window; pair with mz_min.",
)
MZ_WINDOW = ParamSpec(
    "mz_window",
    float | None,
    default=None,
    summary="Optional single preview width centred on the tallest peak; omit it for the standard matched 10/20/50 m/z noise-review views.",
)
ORGANISM = ParamSpec(
    "organism",
    str | None,
    default=None,
    summary="Organism the sample comes from, e.g. 'Drosophila melanogaster'.",
)
ORGANISM_PART = ParamSpec(
    "organism_part",
    str | None,
    default=None,
    summary="Organism part / tissue, e.g. 'kidney', 'spleen', 'brain'.",
)
CONDITION = ParamSpec(
    "condition",
    str | None,
    default=None,
    summary="Sample condition, e.g. 'control', 'disease', 'cancer'.",
)
ACQ_POLARITY = ParamSpec(
    "polarity",
    str | None,
    default=None,
    summary="User-confirmed ion polarity: 'positive' or 'negative'.",
    choices=("positive", "negative"),
)
ACQ_ANALYZER = ParamSpec(
    "analyzer",
    str | None,
    default=None,
    summary="User-confirmed mass analyzer, e.g. 'time-of-flight', 'orbitrap', 'FT-ICR'.",
)
ACQ_SOURCE = ParamSpec(
    "ion_source",
    str | None,
    default=None,
    summary="User-confirmed ion source, e.g. 'MALDI', 'DESI', 'IR-MALDESI', 'SIMS'.",
)

# --- preprocessing ---------------------------------------------------------

STEP = ParamSpec(
    "step",
    str,
    summary="Tunable step to verify: 'baseline_correction' or 'noise_reduction'.",
    choices=("baseline_correction", "noise_reduction"),
)
PARAMS = ParamSpec(
    "params",
    dict,
    summary=(
        "Candidate parameters for the step, as a JSON object (mirrors PreprocessorAPI kwargs; "
        "python backend only — backend='cardinal' cannot be verified on a sample)."
    ),
    parse_json_as=dict,
)
OPTIONAL_PARAMS = ParamSpec(
    "params",
    dict | None,
    default=None,
    summary="Optional parameter overrides as a JSON object; unset keys come from the plan (MassFlow's defaults, narrowed for narrow or under-sampled peaks).",
    parse_json_as=dict,
)
ACCEPTED_STEPS = ParamSpec(
    "accepted_steps",
    list | None,
    default=None,
    summary=(
        "Accepted steps as a JSON array of {step, params}. Valid steps, in MassFlow's apply order: "
        "baseline_correction, noise_reduction, normalization, peak_pick, filter_peaks_by_isotopes, "
        "peak_align, filter_peaks_by_adducts, filter_peaks_by_stats. Previews/try_step replay the "
        "accepted baseline/noise steps first."
    ),
    parse_json_as=list,
)
ATTEMPT = ParamSpec(
    "attempt",
    int,
    default=1,
    summary="1-based attempt number for this step; the agent increments it on each retry.",
)
MAX_ATTEMPTS = ParamSpec(
    "max_attempts",
    int,
    default=3,
    summary="Attempt budget for this step; on the last failed attempt try_step escalates to the user.",
)
AUTO_TUNE = ParamSpec(
    "auto_tune",
    bool,
    default=False,
    summary="Follow the tool's own suggestions across attempts (same sample/seed) and return the history.",
)
SEED = ParamSpec(
    "seed",
    int,
    default=0,
    summary="Sampling seed; keep fixed across a step's retries so metrics stay comparable.",
)
OUTPUT_PATH = ParamSpec(
    "output_path",
    str,
    summary="Destination .imzML for the written dataset (must differ from the input; dots in the name are replaced).",
)
BATCH_SIZE = ParamSpec(
    "batch_size",
    int,
    default=256,
    summary="Spectra processed per batch; lower it (e.g. 64) when a run stalls or runs out of memory.",
)
ADDUCT_POLARITY = ParamSpec(
    "polarity",
    str,
    default="auto",
    summary="'auto' (recorded/detected polarity), 'positive' or 'negative'; must match the acquisition.",
    choices=("auto", "positive", "negative"),
)
ADDUCT_PPM = ParamSpec(
    "ppm",
    float | None,
    default=None,
    summary="Relative neutral-mass tolerance (ppm); None = from the data (peak width or bin width). Cut = 2*ppm*M + mzabs.",
)
ADDUCT_MZABS = ParamSpec(
    "mzabs",
    float | None,
    default=None,
    summary="Absolute neutral-mass tolerance (Da); None = from the data (the bin width for binned data, else 0.015).",
)
REQUIRE_QUASI = ParamSpec(
    "require_quasi",
    bool,
    default=True,
    summary="Only accept adduct groups containing a quasi-molecular ion rule (e.g. [M+H]+, [M-H]-).",
)
MIN_SPATIAL_CORRELATION = ParamSpec(
    "min_spatial_correlation",
    float,
    default=0.7,
    summary="Minimum Pearson correlation between two ion images for an adduct relationship to count.",
)
MIN_COUNT = ParamSpec(
    "min_count",
    int | None,
    default=None,
    summary="Keep peaks detected in at least this many spectra.",
)
MIN_FREQUENCY = ParamSpec(
    "min_frequency",
    float | None,
    default=0.01,
    summary="Keep peaks detected in at least this fraction of spectra (0-1).",
)
INTENSITY_METHOD = ParamSpec(
    "intensity_method",
    str,
    default="mean",
    summary="Aggregate intensity per peak: 'mean' (over all spectra) or 'sum'.",
    choices=("mean", "sum"),
)
MIN_INTENSITY = ParamSpec(
    "min_intensity",
    float | None,
    default=None,
    summary="Keep peaks whose aggregate intensity is at least this value.",
)
INTENSITY_QUANTILE = ParamSpec(
    "intensity_quantile",
    float | None,
    default=None,
    summary="Remove the weakest fraction of peaks by aggregate intensity (0-1).",
)
EXPORT_FORMAT = ParamSpec(
    "output_format",
    str,
    default="ion_image_zarr",
    summary="'ion_image_zarr' / 'ion_image_h5' / 'ion_image_binary' (ion-major, needs aligned data) or 'spectra_zarr' (pixel-major).",
    choices=("ion_image_zarr", "spectra_zarr", "ion_image_h5", "ion_image_binary"),
)
COMPUTE_MEAN = ParamSpec("compute_mean_spectrum", bool, default=True, summary="Store the mean spectrum in the export.")
COMPUTE_TIC = ParamSpec("compute_tic", bool, default=True, summary="Store per-pixel TIC in the export (spectra_zarr).")
COMPUTE_RMS = ParamSpec("compute_rms", bool, default=True, summary="Store per-pixel RMS in the export.")

# --- segmentation / analysis -------------------------------------------------

N_CLUSTERS = ParamSpec(
    "n_clusters",
    int,
    default=10,
    summary="Number of KMeans clusters (1-20) to form.",
)
SAMPLE_RATIO = ParamSpec(
    "sample_ratio",
    float,
    default=0.1,
    summary="Fraction of pixels sampled to fit the UMAP embedding.",
)
RANDOM_STATE = ParamSpec(
    "random_state",
    int | None,
    default=0,
    summary="Seed for UMAP/KMeans so repeated runs give the same clusters (None = random).",
)
RESULT_PATH = ParamSpec(
    "result_path",
    str,
    summary="Path to a saved UMAP/KMeans result (the result_npz emitted by run_umap_clustering).",
)
MASK_MODE = ParamSpec(
    "mode",
    str,
    default="auto",
    summary="'auto' (remove suggested background), 'remove_clusters', 'remove_background' (outer layers), or 'keep_clusters'.",
    choices=("auto", "remove_clusters", "remove_background", "keep_clusters"),
)
APPLY_MASK_MODE = ParamSpec(
    "mode",
    str,
    summary="'remove_clusters', 'remove_background', or 'keep_clusters' (reuse preview_tissue_mask's apply_arguments).",
    choices=("remove_clusters", "remove_background", "keep_clusters"),
)
MASK_LABELS = ParamSpec(
    "labels",
    list | None,
    default=None,
    summary="Cluster labels for remove_clusters / keep_clusters (or to restrict remove_background), as a JSON array.",
    parse_json_as=list,
)
REMOVE_NUM = ParamSpec(
    "remove_num",
    int,
    default=1,
    summary="Number of outer cluster layers removed by remove_background.",
)
TOP_N = ParamSpec(
    "top_n",
    int,
    default=5,
    summary="Number of most-enriched m/z to return per cluster.",
)
DETECTION_QUANTILE = ParamSpec(
    "detection_quantile",
    float,
    default=0.5,
    summary="Detection threshold as a fraction of each ion image's 99th-percentile intensity.",
)

# --- literature / annotation -------------------------------------------------

PUBMED_QUERY = ParamSpec(
    "query",
    str,
    summary="PubMed query, e.g. 'PM2.5 exposure metabolomics' (Entrez tags/booleans allowed).",
)
PUBMED_RETMAX = ParamSpec(
    "retmax",
    int,
    default=50,
    summary="Max papers to return (1..50), default 50, relevance-sorted.",
)
PUBMED_MINDATE = ParamSpec(
    "mindate",
    str | None,
    default=None,
    summary="Optional earliest publication date. If both dates are omitted, defaults to 10 years ago.",
)
PUBMED_MAXDATE = ParamSpec(
    "maxdate",
    str | None,
    default=None,
    summary="Optional latest publication date. If both dates are omitted, defaults to today.",
)
INCLUDE_ABSTRACT = ParamSpec(
    "include_abstract",
    bool,
    default=True,
    summary="Include abstract text (set False for metadata only).",
)
COMPOUND_NAMES = ParamSpec(
    "names",
    list,
    summary="JSON array of compound names to resolve, e.g. [\"malondialdehyde\", \"8-isoprostane\"].",
    parse_json_as=list,
)
COMPOUND_NAMESPACE = ParamSpec(
    "namespace",
    str,
    default="name",
    summary="PubChem input namespace: 'name', 'cid', 'smiles', or 'inchikey'.",
    choices=("name", "cid", "smiles", "inchikey"),
)
COMPOUNDS = ParamSpec(
    "compounds",
    list,
    summary=(
        "JSON array of {name, monoisotopic_mass} records (the output of "
        "resolve_compound_mass), e.g. [{\"name\": \"malondialdehyde\", "
        "\"monoisotopic_mass\": 72.021129}]."
    ),
    parse_json_as=list,
)
POLARITY = ParamSpec(
    "polarity",
    str,
    default="auto",
    summary="Ion mode for adducts: 'auto' (the dataset's recorded/detected polarity, else both), 'positive', 'negative', or 'both'.",
    choices=("auto", "positive", "negative", "both"),
)
ION_SOURCE = ParamSpec(
    "ion_source",
    str | None,
    default=None,
    summary="'MALDI'/'ESI'/'DESI' to widen the adduct set; None keeps only [M+H]+ / [M-H]-.",
)
IMZML_OPTIONAL = ParamSpec(
    "imzml_path",
    str | None,
    default=None,
    summary="Optional centroid .imzML; when given, adduct m/z are matched to the real peaks.",
)
PPM_TOL = ParamSpec(
    "ppm_tol",
    float,
    default=100.0,
    summary="ppm tolerance that flags each nearest match as within_tol (treat as present); does not gate matching - nearest peak always taken (default 100).",
)

TOOL_CATALOG: tuple[ToolSpec, ...] = (
    # --- intake and evaluation ------------------------------------------------
    ToolSpec(
        name="load_imzml",
        summary="Load an imzML dataset's metadata by category plus acquisition facts (polarity with its evidence, analyzer, ion source), file sizes, processing history and automatic-repair notes. Start every dataset here.",
        fn_path="mzorbit.tools.metadata:load_imzml",
        params=(IMZML_INPUT, OUTPUT_DIR, MAX_THREADS, REFRESH),
    ),
    ToolSpec(
        name="set_acquisition",
        summary="Record user-confirmed acquisition facts (polarity, analyzer, ion source); they override file evidence for every later tool. Use when polarity is unknown (processed files lose it) or corrected.",
        fn_path="mzorbit.tools.metadata:set_acquisition",
        params=(IMZML_INPUT, ACQ_POLARITY, ACQ_ANALYZER, ACQ_SOURCE),
    ),
    ToolSpec(
        name="profile_spatial",
        summary="Profile spatial layout: image shape, occupancy, bounding box and fill, pixel size, physical extent, duplicate coordinates, z levels; returns flags for anomalies.",
        fn_path="mzorbit.tools.profiling:profile_spatial",
        params=(IMZML_INPUT, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="profile_mass_axis",
        summary="Profile the m/z axis: range, spacing, sortedness, empty spectra, measured peak sampling (FWHM, samples per peak, bin width) and the tolerances derived from it; returns flags (e.g. re-binned profile data).",
        fn_path="mzorbit.tools.profiling:profile_mass_axis",
        params=(IMZML_INPUT, SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="render_tic_image",
        summary="Render the TIC image (morphology / signal overview) and measure acquisition artifacts: row/column striping, edge effect, dropouts, hot pixels; returns flags.",
        fn_path="mzorbit.tools.visualize:render_tic_image",
        params=(IMZML_INPUT, STRUCTURE_ONLY, CLIP_PERCENTILE, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="render_ion_images",
        summary="Render ion images for caller-chosen m/z values; the integration window defaults to the measured peak width and the colour scale clips hot spots.",
        fn_path="mzorbit.tools.visualize:render_ion_images",
        params=(IMZML_INPUT, MZS, MZ_TOLERANCE, CLIP_PERCENTILE, STRUCTURE_ONLY, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="render_spectrum",
        summary="Render one pixel's spectrum (lines for profile, stems for centroid), selected by index or x/y, optionally cropped and overlaid on the same x/y of a second dataset (raw vs processed).",
        fn_path="mzorbit.tools.visualize:render_spectrum",
        params=(IMZML_INPUT, PIXEL_INDEX, PIXEL_X, PIXEL_Y, MZ_MIN, MZ_MAX, COMPARE_IMZML, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="get_biometa",
        summary="Read biological sample metadata (organism, organism part, condition) and report missing fields to ask the user.",
        fn_path="mzorbit.tools.biometa:get_biometa",
        params=(IMZML_INPUT,),
    ),
    ToolSpec(
        name="set_biometa",
        summary="Persist biological sample metadata after collecting it from the user (partial updates merged; processed outputs inherit it).",
        fn_path="mzorbit.tools.biometa:set_biometa",
        params=(IMZML_INPUT, ORGANISM, ORGANISM_PART, CONDITION),
    ),
    # --- preprocessing ------------------------------------------------------------
    ToolSpec(
        name="plan_preprocessing",
        summary="Plan the full chain in MassFlow's order with MassFlow's default parameters (the smoothing and peak-picking windows narrowed only for narrow or under-sampled peaks), tolerances from bin/peak width and polarity from the file, and say who decides each step: auto_steps, verify_steps (try_step), user_decisions (previews).",
        fn_path="mzorbit.tools.preprocessing:plan_preprocessing",
        params=(IMZML_INPUT, PREVIEW_SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="try_step",
        summary="Apply baseline_correction or noise_reduction on a sample and verify it numerically (denoising must keep >= 85% of peak height; retries narrow the window when peaks suffer and widen it to at most 9 when smoothing does too little); returns accepted / retry (with suggestion) / escalate_to_user. auto_tune=true follows the suggestions itself and returns the history.",
        fn_path="mzorbit.tools.preprocessing:try_step",
        params=(IMZML_INPUT, STEP, PARAMS, ACCEPTED_STEPS, ATTEMPT, MAX_ATTEMPTS, PREVIEW_SAMPLE_SIZE, SEED, AUTO_TUNE, MAX_THREADS),
    ),
    ToolSpec(
        name="compare_normalization",
        summary="Render raw / TIC-norm / RMS-norm TIC images with uniformity numbers and return a question for the USER to choose the normalization (off by default; the model chooses only when the user asked for hands-off processing).",
        fn_path="mzorbit.tools.preprocessing:compare_normalization",
        params=(IMZML_INPUT, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_baseline",
        summary="Render raw+estimated-baseline spectra and the baseline/peak ratio for the model to propose apply/skip and the user to confirm (profile data only).",
        fn_path="mzorbit.tools.preprocessing:preview_baseline",
        params=(IMZML_INPUT, PREVIEW_SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_noise_reduction",
        summary="Render matched raw-vs-denoised spectra at 10/20/50 m/z scales by default (or one custom/explicit range); unset params follow the plan; visual fidelity companion to the try_step SNR decision; warns on under-sampled peaks.",
        fn_path="mzorbit.tools.preprocessing:preview_noise_reduction",
        params=(IMZML_INPUT, PARAMS, PREVIEW_SAMPLE_SIZE, MZ_MIN, MZ_MAX, MZ_WINDOW, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_peak_pick",
        summary="Pick peaks on a sample (after accepted baseline/noise steps) with the plan's params (MassFlow defaults) or overrides, drawn as stems over the raw trace at 10/50 m/z; returns peaks per spectrum and an SNR sweep for context, and suggests a change only for a clear problem: a window that can hide resolved peaks, or a collapsed noise estimate.",
        fn_path="mzorbit.tools.preprocessing:preview_peak_pick",
        params=(IMZML_INPUT, OPTIONAL_PARAMS, ACCEPTED_STEPS, PREVIEW_SAMPLE_SIZE, SEED, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_adduct_filter",
        summary="Preview MassFlow's CAMERA-based adduct filter on ALIGNED centroid data without removing anything: removal/correlation figure, audit CSV, counts and a ready finalize_step. Polarity and tolerances default to the data's recorded facts.",
        fn_path="mzorbit.tools.preprocessing:preview_adduct_filter",
        params=(
            IMZML_INPUT,
            ADDUCT_POLARITY,
            ADDUCT_PPM,
            ADDUCT_MZABS,
            REQUIRE_QUASI,
            MIN_SPATIAL_CORRELATION,
            MAX_THREADS,
            OUTPUT_DIR,
        ),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_peak_filter",
        summary="Preview filter_peaks_by_stats on ALIGNED data: detection-frequency and intensity histograms, what the thresholds remove, and removal at alternative frequency cut-offs.",
        fn_path="mzorbit.tools.preprocessing:preview_peak_filter",
        params=(
            IMZML_INPUT,
            MIN_COUNT,
            MIN_FREQUENCY,
            INTENSITY_METHOD,
            MIN_INTENSITY,
            INTENSITY_QUANTILE,
            MAX_THREADS,
            OUTPUT_DIR,
        ),
        returns_images=True,
    ),
    ToolSpec(
        name="finalize_preprocessing",
        summary="Run the accepted steps on the whole dataset (MassFlow apply order; unknown/misplaced steps rejected before running; stalls retried with a smaller batch) and write the imzML; reports the output summary, and the output inherits polarity/biometa/provenance.",
        fn_path="mzorbit.tools.preprocessing:finalize_preprocessing",
        params=(IMZML_INPUT, OUTPUT_PATH, ACCEPTED_STEPS, BATCH_SIZE, MAX_THREADS),
    ),
    ToolSpec(
        name="run_umap_clustering",
        summary="Run UMAP + KMeans on aligned data; returns the cluster image (color -> cluster legend), UMAP image, label colors, and per-cluster layout with suggested background clusters.",
        fn_path="mzorbit.tools.analysis:run_umap_clustering",
        params=(IMZML_INPUT, N_CLUSTERS, SAMPLE_RATIO, RANDOM_STATE, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_tissue_mask",
        summary="Preview a tissue mask from a UMAP/KMeans result (mode 'auto' removes the suggested background clusters); returns masked images, kept-pixel counts and apply_arguments. Nothing is written.",
        fn_path="mzorbit.tools.analysis:preview_tissue_mask",
        params=(IMZML_INPUT, RESULT_PATH, MASK_MODE, MASK_LABELS, REMOVE_NUM, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="apply_tissue_mask",
        summary="Write a new imzML with only the pixels a confirmed tissue mask keeps (background removal); the output inherits acquisition facts and biometa.",
        fn_path="mzorbit.tools.analysis:apply_tissue_mask",
        params=(IMZML_INPUT, RESULT_PATH, OUTPUT_PATH, APPLY_MASK_MODE, MASK_LABELS, REMOVE_NUM, BATCH_SIZE, MAX_THREADS),
    ),
    ToolSpec(
        name="export_dataset",
        summary="Export an imzML to MassFlow's ion-image Zarr/HDF5/binary (aligned data) or spectra Zarr, with precomputed TIC/RMS/mean spectrum, for downstream tools and deep learning.",
        fn_path="mzorbit.tools.export:export_dataset",
        params=(IMZML_INPUT, OUTPUT_PATH, EXPORT_FORMAT, COMPUTE_MEAN, COMPUTE_TIC, COMPUTE_RMS, BATCH_SIZE, MAX_THREADS),
    ),
    # --- downstream analysis ----------------------------------------------------
    ToolSpec(
        name="cluster_marker_ions",
        summary="Return each cluster's most enriched m/z from a saved UMAP/KMeans result (describe by molecular class only).",
        fn_path="mzorbit.tools.analysis:cluster_marker_ions",
        params=(IMZML_INPUT, RESULT_PATH, TOP_N, MAX_THREADS),
    ),
    ToolSpec(
        name="score_ion_structure",
        summary="Score candidate m/z by effective pixel count + spatial coherence; ranks candidates, the model chooses which to inspect.",
        fn_path="mzorbit.tools.analysis:score_ion_structure",
        params=(IMZML_INPUT, MZS, MZ_TOLERANCE, DETECTION_QUANTILE, MAX_THREADS),
    ),
    ToolSpec(
        name="search_pubmed",
        summary="Search PubMed and return papers with abstracts so the model can extract topic-associated compounds; stops at compound names (resolve names to m/z deterministically, never guess).",
        fn_path="mzorbit.tools.literature:search_pubmed",
        params=(PUBMED_QUERY, PUBMED_RETMAX, PUBMED_MINDATE, PUBMED_MAXDATE, INCLUDE_ABSTRACT),
    ),
    ToolSpec(
        name="resolve_compound_mass",
        summary="Resolve compound names to molecular formula + monoisotopic mass via PubChem (Stage B step 1; retry synonyms/CID on a miss).",
        fn_path="mzorbit.tools.annotation:resolve_compound_mass",
        params=(COMPOUND_NAMES, COMPOUND_NAMESPACE),
    ),
    ToolSpec(
        name="annotate_adducts",
        summary="Compute adduct m/z from monoisotopic mass (polarity 'auto' = the dataset's recorded polarity) and match to a centroid dataset's nearest real peaks (nearest always taken; ppm_tol only flags within_tol), picking the closest adduct; flags profile data for preprocessing.",
        fn_path="mzorbit.tools.annotation:annotate_adducts",
        params=(COMPOUNDS, POLARITY, ION_SOURCE, IMZML_OPTIONAL, PPM_TOL, SAMPLE_SIZE),
    ),
)

TOOL_CATALOG_BY_NAME = {spec.name: spec for spec in TOOL_CATALOG}
