from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from inspect import Parameter, Signature
from typing import Any, Callable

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

    def signature(self) -> Signature:
        # Image-returning tools yield mixed content (inline images + JSON text),
        # so they must not advertise a dict structured-output schema.
        return_annotation = Any if self.returns_images else dict[str, Any]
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
            return_annotation=return_annotation,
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
    summary="Processed data: number of spectra sampled to characterise the m/z axis.",
)
STRUCTURE_ONLY = ParamSpec(
    "structure_only",
    bool,
    default=True,
    summary="Mask empty pixels so only the acquired tissue region is shown.",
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
    summary="m/z half-window for ion-image integration; None picks the nearest bin.",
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
MZ_MIN = ParamSpec(
    "mz_min",
    float | None,
    default=None,
    summary="Lower m/z bound of the spectrum-preview view window; with mz_max sets an explicit range (overrides the auto local window).",
)
MZ_MAX = ParamSpec(
    "mz_max",
    float | None,
    default=None,
    summary="Upper m/z bound of the spectrum-preview view window; pair with mz_min.",
)
MZ_WINDOW = ParamSpec(
    "mz_window",
    float,
    default=10.0,
    summary="Width (m/z) of the auto local window centred on the tallest peak when mz_min/mz_max are not given (noise is inspected within ~10 m/z).",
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
STEP = ParamSpec(
    "step",
    str,
    summary="Tunable step to verify: 'baseline_correction' or 'noise_reduction'.",
    choices=("baseline_correction", "noise_reduction"),
)
PARAMS = ParamSpec(
    "params",
    dict,
    summary="Candidate parameters for the step, as a JSON object (mirrors PreprocessorAPI kwargs).",
    parse_json_as=dict,
)
ACCEPTED_STEPS = ParamSpec(
    "accepted_steps",
    list,
    default=None,
    summary="Already-accepted steps as a JSON array of {step, params}, replayed before the candidate.",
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
SEED = ParamSpec(
    "seed",
    int,
    default=0,
    summary="Sampling seed; keep fixed across a step's retries so metrics stay comparable.",
)
OUTPUT_PATH = ParamSpec(
    "output_path",
    str,
    summary="Destination path for the processed output imzML.",
)
N_CLUSTERS = ParamSpec(
    "n_clusters",
    int,
    default=10,
    summary="Number of KMeans clusters (biological structure groups) to form.",
)
SAMPLE_RATIO = ParamSpec(
    "sample_ratio",
    float,
    default=0.1,
    summary="Fraction of pixels sampled to fit the UMAP embedding.",
)
RESULT_PATH = ParamSpec(
    "result_path",
    str,
    summary="Path to a saved UMAP/KMeans result (the .npz emitted by run_umap_clustering).",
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
PUBMED_QUERY = ParamSpec(
    "query",
    str,
    summary="PubMed query, e.g. 'PM2.5 exposure metabolomics' (Entrez tags/booleans allowed).",
)
PUBMED_RETMAX = ParamSpec(
    "retmax",
    int,
    default=10,
    summary="Max papers to return (1..50), relevance-sorted.",
)
PUBMED_MINDATE = ParamSpec(
    "mindate",
    str | None,
    default=None,
    summary="Optional earliest publication year, e.g. '2015'.",
)
PUBMED_MAXDATE = ParamSpec(
    "maxdate",
    str | None,
    default=None,
    summary="Optional latest publication year, e.g. '2024'.",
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
    default="both",
    summary="Ion-mode for adducts: 'positive', 'negative', or 'both' (metadata has no polarity).",
    choices=("positive", "negative", "both"),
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
    default=10.0,
    summary="Match tolerance in ppm between theoretical adduct m/z and observed peaks.",
)
TOOL_CATALOG: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="load_imzml",
        summary="Load an imzML dataset's metadata grouped by category (cached in a sidecar).",
        fn_path="mzorbit.tools.metadata:load_imzml",
        params=(IMZML_INPUT, OUTPUT_DIR, MAX_THREADS, REFRESH),
    ),
    ToolSpec(
        name="profile_spatial",
        summary="Profile spatial layout: image shape, occupancy, physical extent, bounding box.",
        fn_path="mzorbit.tools.profiling:profile_spatial",
        params=(IMZML_INPUT, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="profile_mass_axis",
        summary="Profile the m/z axis: range, spacing, uniformity, sampling density.",
        fn_path="mzorbit.tools.profiling:profile_mass_axis",
        params=(IMZML_INPUT, SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="render_tic_image",
        summary="Render the TIC image (tissue morphology / signal overview) as a PNG.",
        fn_path="mzorbit.tools.visualize:render_tic_image",
        params=(IMZML_INPUT, STRUCTURE_ONLY, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="render_ion_images",
        summary="Render ion images for caller-chosen target m/z values (agent selects the m/z).",
        fn_path="mzorbit.tools.visualize:render_ion_images",
        params=(IMZML_INPUT, MZS, MZ_TOLERANCE, STRUCTURE_ONLY, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="render_spectrum",
        summary="Render one pixel's mass spectrum (intensity vs m/z) as a PNG; select the pixel by sequential index or by x/y coordinate, optionally cropped to an m/z window.",
        fn_path="mzorbit.tools.visualize:render_spectrum",
        params=(IMZML_INPUT, PIXEL_INDEX, PIXEL_X, PIXEL_Y, MZ_MIN, MZ_MAX, MAX_THREADS, OUTPUT_DIR),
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
        summary="Persist biological sample metadata after collecting it from the user (partial updates merged).",
        fn_path="mzorbit.tools.biometa:set_biometa",
        params=(IMZML_INPUT, ORGANISM, ORGANISM_PART, CONDITION),
    ),
    ToolSpec(
        name="plan_preprocessing",
        summary="Plan which of the 5 preprocessing steps to run and with what initial params (metadata gate + sampled measurement).",
        fn_path="mzorbit.tools.preprocessing:plan_preprocessing",
        params=(IMZML_INPUT, SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
    ),
    ToolSpec(
        name="try_step",
        summary="Apply one tunable step on a sample and verify it; returns accepted / retry (with suggestion) / escalate_to_user.",
        fn_path="mzorbit.tools.preprocessing:try_step",
        params=(IMZML_INPUT, STEP, PARAMS, ACCEPTED_STEPS, ATTEMPT, MAX_ATTEMPTS, SAMPLE_SIZE, SEED, MAX_THREADS),
    ),
    ToolSpec(
        name="compare_normalization",
        summary="Render raw / TIC-norm / RMS-norm TIC images inline and return a question to ask the USER which normalization to apply (off by default; the model must not choose autonomously).",
        fn_path="mzorbit.tools.preprocessing:compare_normalization",
        params=(IMZML_INPUT, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_baseline",
        summary="Render raw+estimated-baseline spectra inline for the MODEL to read and propose apply/skip, then ask the USER to confirm (baseline is judged visually, not by a numeric threshold; user's decision wins).",
        fn_path="mzorbit.tools.preprocessing:preview_baseline",
        params=(IMZML_INPUT, SAMPLE_SIZE, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="preview_noise_reduction",
        summary="Render raw-vs-denoised spectra inline (noisiest/typical/cleanest) cropped to a local m/z window (~10 m/z) so the per-peak smoothing is visible; visual companion to the SNR-based decision — inspect for over-smoothing (the SNR verify still gates acceptance).",
        fn_path="mzorbit.tools.preprocessing:preview_noise_reduction",
        params=(IMZML_INPUT, PARAMS, SAMPLE_SIZE, MZ_MIN, MZ_MAX, MZ_WINDOW, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
    ToolSpec(
        name="finalize_preprocessing",
        summary="Run the accepted steps on the whole dataset via the PreprocessorAPI chain and write the processed imzML.",
        fn_path="mzorbit.tools.preprocessing:finalize_preprocessing",
        params=(IMZML_INPUT, OUTPUT_PATH, ACCEPTED_STEPS, MAX_THREADS),
    ),
    ToolSpec(
        name="run_umap_clustering",
        summary="Run UMAP + KMeans on preprocessed data; returns the cluster & UMAP images plus label colors for biological-structure interpretation (molecular class only).",
        fn_path="mzorbit.tools.analysis:run_umap_clustering",
        params=(IMZML_INPUT, N_CLUSTERS, SAMPLE_RATIO, MAX_THREADS, OUTPUT_DIR),
        returns_images=True,
    ),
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
        summary="Compute adduct m/z ([M+H]+/[M-H]- by default) from monoisotopic mass and match to a centroid dataset's nearest real peaks (nearest always taken; ppm_tol only flags within_tol), picking the closest adduct; flags profile data for preprocessing.",
        fn_path="mzorbit.tools.annotation:annotate_adducts",
        params=(COMPOUNDS, POLARITY, ION_SOURCE, IMZML_OPTIONAL, PPM_TOL, SAMPLE_SIZE),
    ),
)

TOOL_CATALOG_BY_NAME = {spec.name: spec for spec in TOOL_CATALOG}
