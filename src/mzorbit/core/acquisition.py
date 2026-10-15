"""Acquisition facts that drive automatic parameter choices.

MassFlow's parsed metadata carries the instrument strings but not the ion
polarity, and MassFlow's imzML writer drops the polarity cvParam, so a
processed file no longer says how it was acquired. This module recovers the
facts a processing agent needs and turns them into parameters:

* **polarity** — user-confirmed value in the sidecar, else the file's own
  cvParams (``MS:1000129`` negative / ``MS:1000130`` positive scan), else the
  value a processing run inherited into the sidecar, else the file name;
* **analyzer class / ion source** — parsed instrument configuration, else
  inherited sidecar facts, else (source only) the file name;
* **m/z sampling** — whether the axis is a uniform bin grid, its bin width,
  and for profile data the measured peak FWHM and samples per FWHM. Data whose
  peaks span fewer than three samples is *sampling-limited*: its resolution is
  set by the bins, not the instrument, which changes every tolerance.

Smoothing and peak picking start from MassFlow's defaults. The measured peak
shape only ever narrows them: a window is reduced when the narrowest peaks are
too few samples wide for it (smoothing would lower them by more than 15%, or
the local-maximum window could hide a resolved neighbour), never widened.

Facts a user confirms or a processing run inherits are stored in the sidecar's
``acquisition`` block (see :mod:`mzorbit.core.cache`); everything else is
recomputed on demand, which is cheap (header scan + a small spectrum sample).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

_POLARITY_PATTERN = re.compile(rb"""accession=["']MS:10001(29|30)["']""")
_POLARITY_BY_CODE = {b"29": "negative", b"30": "positive"}
_HEADER_SCAN_BYTES = 4_000_000

# Typical single-peak m/z accuracy (ppm) by analyzer class in imaging mode.
ANALYZER_TYPICAL_PPM: dict[str, float] = {
    "tof": 20.0,          # MALDI-TOF reflectron: R 10k-40k, 10-50 ppm
    "orbitrap": 5.0,      # R 60k-240k @ m/z 200, 1-5 ppm
    "ftms": 2.0,          # FT-ICR: R 100k-1M+, < 1-2 ppm
    "quadrupole": 300.0,  # unit resolution
    "unknown": 10.0,
}

# Samples per FWHM below which peaks are under-sampled (smoothing merges bins).
MIN_POINTS_PER_FWHM = 3.0
# Spacing floor (Da) above which a centroid axis is treated as coarse/binned.
COARSE_AXIS_DA = 0.05
# MassFlow's isotope filter caps its tolerance at 100 ppm / 0.1 Da.
_ISOTOPE_MAX_PPM, _ISOTOPE_MAX_DA = 100.0, 0.1

# MassFlow's PreprocessorAPI defaults for the two windows the peak shape can narrow.
DEFAULT_SMOOTHING_WINDOW = 5
DEFAULT_PICK_WIDTH = 5
# Widest smoothing window a retry may widen to.
MAX_SMOOTHING_WINDOW = 9
# Smoothing must keep at least this share of a peak's height (also try_step's
# acceptance floor): below it the peak is broadened by more than ~18% and small
# or closely spaced neighbours start to merge into it.
MIN_PEAK_RETENTION = 0.85
# Two-Gaussian model: when a peak's valley to a taller neighbour is at least 10%
# of its height, the neighbour's flank never rises above it closer than 0.46 FWHM.
# A local-maximum window whose radius stays below that cannot hide the peak.
SAFE_PICK_RADIUS_FWHM = 0.46
# The narrowest measured peaks: this percentile of samples per FWHM.
NARROW_PEAK_PERCENTILE = 10.0


# ---------------------------------------------------------------------------
# Polarity, analyzer and source
# ---------------------------------------------------------------------------


def detect_polarity_from_file(imzml_path: str | Path) -> tuple[str | None, str | None]:
    """Return ``(polarity, evidence)`` from the imzML's own scan-polarity cvParams.

    Reads only the first few MB (header plus the first spectra), so it is cheap
    even for very large files. Mixed polarity is reported as ``"mixed"``.
    """
    try:
        with open(imzml_path, "rb") as handle:
            head = handle.read(_HEADER_SCAN_BYTES)
    except OSError:
        return None, None
    codes = _POLARITY_PATTERN.findall(head)
    negative = sum(1 for code in codes if _POLARITY_BY_CODE[code] == "negative")
    positive = len(codes) - negative
    if negative and positive:
        return "mixed", f"imzML cvParams: {negative} negative-scan and {positive} positive-scan terms"
    if negative:
        return "negative", "imzML cvParam MS:1000129 (negative scan)"
    if positive:
        return "positive", "imzML cvParam MS:1000130 (positive scan)"
    return None, None


def polarity_from_name(imzml_path: str | Path) -> str | None:
    """Guess polarity from file-name tokens such as ``_Negative_`` or ``-pos``."""
    tokens = set(re.split(r"[^a-z0-9]+", Path(imzml_path).stem.lower()))
    negative = bool(tokens & {"negative", "neg", "nega"})
    positive = bool(tokens & {"positive", "pos", "posi"})
    if negative != positive:
        return "negative" if negative else "positive"
    return None


def analyzer_class(analyzer: Any) -> str:
    """Map an analyzer description to tof / orbitrap / ftms / quadrupole / unknown."""
    text = str(analyzer or "").lower()
    if "orbitrap" in text:
        return "orbitrap"
    if any(key in text for key in ("cyclotron", "ft-icr", "fticr", "ftms", "fourier")):
        return "ftms"
    if "time-of-flight" in text or "time of flight" in text or re.search(r"\btof\b", text):
        return "tof"
    if "quadrupole" in text or "ion trap" in text:
        return "quadrupole"
    return "unknown"


_SOURCE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("maldesi", "IR-MALDESI"),
    ("laser desorption electrospray", "IR-MALDESI"),
    ("laser ablation electrospray", "LAESI"),
    ("desorption electrospray", "DESI"),
    ("secondary ion", "SIMS"),
    ("matrix-assisted laser desorption", "MALDI"),
    ("maldi", "MALDI"),
    ("desi", "DESI"),
    ("sims", "SIMS"),
    ("laesi", "LAESI"),
    ("electrospray", "ESI"),
)


def ion_source_class(source: Any, imzml_path: str | Path | None = None) -> str | None:
    """Map a source description (or, failing that, the file name) to a short label."""
    for text in (str(source or "").lower(), Path(imzml_path).stem.lower() if imzml_path else ""):
        for needle, label in _SOURCE_PATTERNS:
            if needle in text:
                return label
    return None


# ---------------------------------------------------------------------------
# m/z sampling
# ---------------------------------------------------------------------------


def estimate_peak_shape(
    mz_data: np.ndarray,
    intensity: np.ndarray,
    lengths: np.ndarray,
    *,
    is_continuous: bool,
    peaks_per_spectrum: int = 15,
) -> dict[str, float | int] | None:
    """Measure FWHM (ppm), resolving power and samples per FWHM on profile spectra.

    For each spectrum the tallest local maxima are taken; the half-height
    crossings are linearly interpolated on both sides, and a peak is skipped
    when a taller point appears before its half height is reached (overlap).
    Returns medians over all measured peaks, plus the narrowest peaks' width in
    samples (``narrow_points_per_fwhm``, a low percentile) and their median m/z,
    or None when nothing was measurable.
    """
    mz = np.asarray(mz_data, dtype=np.float64)
    values = np.asarray(intensity, dtype=np.float64)
    fwhm_ppm: list[float] = []
    points: list[float] = []
    samples: list[float] = []  # interpolated FWHM in units of the local spacing
    apex_mz: list[float] = []
    start = 0
    for length in np.asarray(lengths, dtype=np.int64):
        end = start + int(length)
        y = values[start:end]
        x = mz if (is_continuous and mz.size == y.size) else mz[start:end]
        start = end
        if y.size < 7 or not np.isfinite(y).all() or y.max() <= 0:
            continue
        interior = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 0.05 * y.max())
        candidates = np.flatnonzero(interior) + 1
        for p in candidates[np.argsort(y[candidates])[::-1][:peaks_per_spectrum]]:
            half = y[p] / 2.0
            left = p
            while left > 0 and y[left] > half and y[left - 1] <= y[p]:
                left -= 1
            right = p
            while right < y.size - 1 and y[right] > half and y[right + 1] <= y[p]:
                right += 1
            if y[left] > half or y[right] > half:
                continue  # no clean half-height crossing on one side
            x_left = np.interp(half, [y[left], y[left + 1]], [x[left], x[left + 1]])
            x_right = np.interp(half, [y[right], y[right - 1]], [x[right], x[right - 1]])
            width = x_right - x_left
            if width <= 0 or x[p] <= 0:
                continue
            fwhm_ppm.append(width / x[p] * 1e6)
            points.append(float(right - left - 1))
            samples.append(width * (right - left) / (x[right] - x[left]))
            apex_mz.append(float(x[p]))
    if len(fwhm_ppm) < 5:
        return None
    median_ppm = float(np.median(fwhm_ppm))
    widths = np.asarray(samples)
    narrow = float(np.percentile(widths, NARROW_PEAK_PERCENTILE))
    return {
        "peak_fwhm_ppm": round(median_ppm, 2),
        "resolving_power": int(round(1e6 / median_ppm)),
        "points_per_fwhm": round(float(np.median(points)), 2),
        "narrow_points_per_fwhm": round(narrow, 2),
        "narrow_peak_mz": round(float(np.median(np.asarray(apex_mz)[widths <= narrow])), 2),
        "n_peaks_measured": len(fwhm_ppm),
    }


def describe_axis(mz_axis: np.ndarray) -> dict[str, Any]:
    """Spacing facts for one m/z axis: uniform bin grid or not, and its spacing floor."""
    mz = np.asarray(mz_axis, dtype=np.float64)
    diffs = np.diff(mz)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return {}
    median = float(np.median(diffs))
    uniform = bool((float(np.percentile(diffs, 95)) - float(np.percentile(diffs, 5))) / median < 1e-3)
    floor = float(np.percentile(diffs, 5))
    return {
        "uniform_bins": uniform,
        "bin_width_da": round(median, 6) if uniform else None,
        "spacing_floor_da": round(floor, 6),
        "spacing_floor_ppm_at_500": round(floor / 500.0 * 1e6, 1),
    }


def sampling_facts(sample: Any, spectrum_type: str) -> dict[str, Any]:
    """Describe how the m/z axis samples peaks, from a VerificationSample.

    Profile data gets a measured peak shape; a centroid axis whose spacing
    floor is coarser than :data:`COARSE_AXIS_DA` is treated as binned.
    """
    lengths = np.asarray(sample.lengths, dtype=np.int64)
    first = np.asarray(sample.mz_data, dtype=np.float64)
    if not sample.is_continuous and lengths.size:
        first = first[: int(lengths[0])]
    facts: dict[str, Any] = describe_axis(first)
    if spectrum_type == "profile":
        shape = estimate_peak_shape(
            sample.mz_data, sample.intensity, sample.lengths, is_continuous=sample.is_continuous
        )
        if shape:
            facts.update(shape)
            facts["sampling_limited"] = shape["points_per_fwhm"] < MIN_POINTS_PER_FWHM
    elif sample.is_continuous and facts.get("spacing_floor_da", 0.0) >= COARSE_AXIS_DA:
        facts["sampling_limited"] = True
        if facts.get("bin_width_da") is None:
            facts["bin_width_da"] = facts["spacing_floor_da"]
    else:
        facts["sampling_limited"] = False
    if facts.get("sampling_limited") and facts.get("bin_width_da") is None and first.size > 1:
        # Under-sampled profile on a non-uniform axis: the local spacing is the limit.
        facts["bin_width_da"] = round(float(np.median(np.diff(first))), 6)
    return facts


# ---------------------------------------------------------------------------
# Fact assembly and parameter recommendations
# ---------------------------------------------------------------------------

# Keys a processing run copies from its input into the output's sidecar.
INHERITABLE_KEYS: tuple[str, ...] = (
    "polarity",
    "analyzer",
    "analyzer_class",
    "ion_source",
    "peak_fwhm_ppm",
    "resolving_power",
    "points_per_fwhm",
    "bin_width_da",
    "sampling_limited",
)


def assemble_facts(
    imzml_path: str | Path,
    meta: Any,
    *,
    recorded: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine file evidence, recorded sidecar facts and sampling measurements.

    Precedence for each fact: user-confirmed (``recorded["user"]``) > the file
    itself > inherited from the processing run that wrote the file > file name.
    Every fact carries a ``*_source`` entry saying where it came from.
    """
    recorded = recorded or {}
    user = recorded.get("user") or {}
    inherited = recorded.get("inherited") or {}
    facts: dict[str, Any] = {}

    def choose(key: str, from_file: Any, file_label: str, fallback: tuple[Any, str] | None = None) -> None:
        for value, source in (
            (user.get(key), "user"),
            (from_file, file_label),
            (inherited.get(key), f"inherited from {recorded.get('inherited_from', 'source dataset')}"),
            fallback or (None, ""),
        ):
            if value not in (None, "", "unknown"):
                facts[key], facts[f"{key}_source"] = value, source
                return
        facts[key], facts[f"{key}_source"] = None, None

    file_polarity, polarity_evidence = detect_polarity_from_file(imzml_path)
    choose("polarity", file_polarity, polarity_evidence or "", (polarity_from_name(imzml_path), "file name"))
    analyzer = getattr(meta, "analyzer", None)
    choose("analyzer", analyzer, "imzML instrument configuration")
    choose("analyzer_class", analyzer_class(analyzer) if analyzer else None, "imzML instrument configuration")
    if facts["analyzer_class"] is None and facts["analyzer"]:
        facts["analyzer_class"], facts["analyzer_class_source"] = analyzer_class(facts["analyzer"]), facts["analyzer_source"]
    choose(
        "ion_source",
        ion_source_class(getattr(meta, "source", None)),
        "imzML instrument configuration",
        (ion_source_class(None, imzml_path), "file name"),
    )

    measured = dict(sampling or {})
    # A profile measurement beats everything but the user; a centroid axis only
    # yields a spacing heuristic, so facts inherited from the raw profile win.
    profile_measured = "points_per_fwhm" in measured
    inherited_label = f"inherited from {recorded.get('inherited_from', 'source dataset')}"
    for key in ("peak_fwhm_ppm", "resolving_power", "points_per_fwhm", "bin_width_da", "sampling_limited"):
        value = measured.get(key)
        if key in user:
            value, source = user[key], "user"
        elif key in inherited and (value is None or not profile_measured):
            value, source = inherited[key], inherited_label
        else:
            source = "measured" if value is not None else None
        facts[key] = value
        if value is not None:
            facts[f"{key}_source"] = source
    for key in (
        "uniform_bins", "spacing_floor_da", "spacing_floor_ppm_at_500", "n_peaks_measured",
        "narrow_points_per_fwhm", "narrow_peak_mz",
    ):
        if key in measured:
            facts[key] = measured[key]
    return facts


def smoothing_retention(points_per_fwhm: float, window: int) -> float:
    """Share of its height a Gaussian peak keeps after MassFlow's Gaussian smoothing.

    The peak spans ``points_per_fwhm`` samples at half height; the kernel is
    MassFlow's (odd ``window``, ``sd = window / 4``). Averaged over apex
    positions between two samples.
    """
    fwhm = max(float(points_per_fwhm), 1e-6)
    window = int(window) | 1  # MassFlow rounds an even window up
    taps = np.arange(-(window // 2), window // 2 + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (taps / (window / 4.0)) ** 2)
    kernel /= kernel.sum()
    half_span = int(np.ceil(3.0 * fwhm)) + window
    kept = []
    for offset in np.linspace(0.0, 0.5, 5):
        x = np.arange(-half_span, half_span + 1, dtype=np.float64) - offset
        peak = np.exp(-4.0 * np.log(2.0) * (x / fwhm) ** 2)
        kept.append(np.convolve(peak, kernel, mode="same").max() / peak.max())
    return float(np.mean(kept))


def smoothing_window(points_per_fwhm: float, start: int = DEFAULT_SMOOTHING_WINDOW) -> int:
    """Widest odd window up to ``start`` (at least 3) keeping MIN_PEAK_RETENTION of such peaks."""
    for window in range(int(start) | 1, 2, -2):
        if smoothing_retention(points_per_fwhm, window) >= MIN_PEAK_RETENTION:
            return window
    return 3


def pick_width(points_per_fwhm: float, start: int = DEFAULT_PICK_WIDTH) -> int:
    """Widest odd peak_pick width up to ``start`` (at least 3) that cannot hide a resolved neighbour."""
    for width in range(int(start) | 1, 2, -2):
        if width // 2 < SAFE_PICK_RADIUS_FWHM * float(points_per_fwhm):
            return width
    return 3


def recommend_parameters(facts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Turn acquisition facts into step parameters, each with the reason behind it.

    Returns ``{step: {"params": {...}, "basis": "..."}}`` for the steps whose
    defaults depend on how the data were acquired.
    """
    klass = facts.get("analyzer_class") or "unknown"
    ppf = facts.get("points_per_fwhm")
    fwhm = facts.get("peak_fwhm_ppm")
    bin_width = facts.get("bin_width_da")
    limited = bool(facts.get("sampling_limited"))
    out: dict[str, dict[str, Any]] = {}

    if ppf is not None and limited:
        out["noise_reduction"] = {
            "params": {"method": "gaussian_numba", "window": 3},
            "undersampled": True,
            "basis": (
                f"peaks span ~{ppf:g} sample(s) per FWHM, so any smoothing window merges "
                "neighbouring bins and lowers real peaks; skip noise reduction"
            ),
        }
        out["peak_pick"] = {
            "params": {"width": 3},
            "basis": "smallest local-maximum window (±1 sample) for under-sampled peaks",
        }
    elif ppf is not None:
        narrow = float(facts.get("narrow_points_per_fwhm") or ppf)
        window = smoothing_window(narrow)
        kept = smoothing_retention(narrow, DEFAULT_SMOOTHING_WINDOW)
        out["noise_reduction"] = {
            "params": {"method": "gaussian_numba", "window": window},
            "undersampled": False,
            "basis": (
                f"MassFlow default window {window}: keeps ~{kept:.0%} of the narrowest peaks' "
                f"height (~{narrow:g} samples per FWHM)"
                if window == DEFAULT_SMOOTHING_WINDOW
                else f"window {window}: the narrowest peaks span ~{narrow:g} samples per FWHM and "
                f"the default window {DEFAULT_SMOOTHING_WINDOW} would keep only ~{kept:.0%} of their "
                f"height (below {MIN_PEAK_RETENTION:.0%})"
            ),
        }
        width = pick_width(narrow)
        out["peak_pick"] = {
            "params": {"width": width},
            "basis": (
                f"MassFlow default width {width} (±{width // 2} samples) stays within "
                f"{SAFE_PICK_RADIUS_FWHM:g} FWHM of the narrowest peaks (~{narrow:g} samples per FWHM)"
                if width == DEFAULT_PICK_WIDTH
                else f"width {width}: the default ±{DEFAULT_PICK_WIDTH // 2} samples reach past "
                f"{SAFE_PICK_RADIUS_FWHM:g} FWHM of the narrowest peaks (~{narrow:g} samples per FWHM) "
                "and could hide a resolved neighbour"
            ),
        }

    if limited and bin_width:
        tol_da = round(min(float(bin_width), _ISOTOPE_MAX_DA), 4)
        out["filter_peaks_by_isotopes"] = {
            "params": {"mz_tolerance": tol_da, "units": "da"},
            "basis": f"positions are only known to one bin ({bin_width:g} Da)"
            + (", capped at MassFlow's 0.1 Da limit" if bin_width > _ISOTOPE_MAX_DA else ""),
        }
        out["filter_peaks_by_adducts"] = {
            "params": {"ppm": 5.0, "mzabs": round(float(bin_width), 4)},
            "basis": f"two binned peaks can differ by one bin ({bin_width:g} Da), so the absolute term carries the tolerance",
        }
    else:
        if fwhm and not limited:
            accuracy, basis = min(max(float(fwhm) / 5.0, 2.0), 50.0), f"FWHM {fwhm:g} ppm / 5"
            isotope_ppm = min(max(float(fwhm) / 3.0, 5.0), _ISOTOPE_MAX_PPM)
            isotope_basis = f"a third of the peak FWHM ({fwhm:g} ppm)"
        else:
            accuracy = ANALYZER_TYPICAL_PPM.get(klass, 10.0)
            basis = f"typical {klass} accuracy (no peak shape available)"
            isotope_ppm = min(max(accuracy * 1.5, 5.0), _ISOTOPE_MAX_PPM)
            isotope_basis = f"1.5x typical {klass} accuracy"
        out["filter_peaks_by_isotopes"] = {
            "params": {"mz_tolerance": round(isotope_ppm, 1), "units": "ppm"},
            "basis": isotope_basis,
        }
        out["filter_peaks_by_adducts"] = {"params": {"ppm": round(accuracy, 1), "mzabs": 0.015}, "basis": basis}

    if facts.get("ion_source") == "MALDI":
        # MALDI yields almost only singly charged ions; searching z = 2-3 only adds
        # chances to group unrelated peaks into a fake isotope cluster.
        out["filter_peaks_by_isotopes"]["params"]["max_charge"] = 1
        out["filter_peaks_by_isotopes"]["basis"] += "; max_charge 1 (MALDI ions are singly charged)"
    if facts.get("polarity") in ("positive", "negative"):
        out["filter_peaks_by_adducts"]["params"]["polarity"] = facts["polarity"]
    return out
