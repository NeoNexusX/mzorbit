"""Dataset profiling tools — spatial layout and mass-axis characteristics.

Thin agent-facing adapters: open the dataset, delegate the numeric work to
``mzorbit.analysis`` / ``mzorbit.core.acquisition``, and wrap the result in a
``ToolResult``. Each profile adds ``flags``: findings that need attention, each
with what it means — so a QC review can start from the anomalies.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from mzorbit.analysis import (
    compute_mass_axis_profile,
    compute_spatial_profile,
)
from mzorbit.core.acquisition import DEFAULT_PICK_WIDTH, DEFAULT_SMOOTHING_WINDOW, recommend_parameters
from mzorbit.core.dataset import open_dataset, spectrum_type_of
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult, write_result_json
from mzorbit.preprocessing.planning.facts import collect_facts


def _spatial_flags(profile: Any) -> list[str]:
    flags = []
    if profile.duplicate_coordinates:
        flags.append(
            f"{profile.duplicate_coordinates} spectra repeat an (x, y) position already used: "
            "overlapping rasters or a lost z dimension; they overwrite each other in images."
        )
    if profile.z_levels > 1:
        flags.append(f"{profile.z_levels} z levels: a 3D/multi-section acquisition; images show one plane.")
    if profile.occupancy is not None and profile.occupancy < 0.3:
        flags.append(
            f"Only {profile.occupancy:.0%} of the declared grid is acquired: either a tissue-shaped "
            "acquisition region (check bounding_box_fill) or wrong grid dimensions."
        )
    if profile.pixel_size_um[0] is None:
        flags.append("No pixel size in the metadata: physical extent and scale bars are unavailable.")
    if profile.n_pixels_acquired < 100:
        flags.append(f"Only {profile.n_pixels_acquired} spectra: likely a test or debug acquisition.")
    return flags


def profile_spatial(
    imzml_path: str,
    *,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Profile the spatial layout: image shape, occupancy, extent, bounding box, duplicates."""
    tool_name = "profile_spatial"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            profile = compute_spatial_profile(dm)
            notes = list(dm.mzorbit_notes)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to compute spatial profile.", imzml_path, exc)

    details = asdict(profile)
    details["flags"] = _spatial_flags(profile)
    result = ToolResult.success(
        tool_name,
        f"Computed the spatial layout profile ({profile.n_pixels_acquired} spectra, "
        f"{len(details['flags'])} flag(s)).",
        imzml_path,
        details=details,
        warnings=notes,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result


def _mass_axis_flags(profile: Any, facts: dict[str, Any], spectrum_type: str) -> list[str]:
    flags = []
    if profile.mz_sorted is False:
        flags.append(
            "m/z values are not ascending within spectra: MassFlow's pipeline rejects this input; "
            "the data must be re-exported."
        )
    if profile.representation is None:
        flags.append(f"No profile/centroid flag in the metadata; inferred {spectrum_type} from the spectra.")
    elif profile.representation != spectrum_type:
        flags.append(
            f"Metadata says {profile.representation} but the spectra look {spectrum_type}: the "
            "metadata flag is probably wrong; treat the data as " + spectrum_type + "."
        )
    if facts.get("sampling_limited") and spectrum_type == "profile":
        flags.append(
            f"Peaks span ~{facts.get('points_per_fwhm')} sample(s) per FWHM on a "
            f"{facts.get('bin_width_da')} Da grid: the profile was re-binned coarser than the "
            "peaks, so smoothing would merge bins (skip noise reduction) and the bin width limits "
            "mass accuracy."
        )
    elif spectrum_type == "profile" and facts.get("narrow_points_per_fwhm") is not None:
        recs = recommend_parameters(facts)
        width = recs.get("peak_pick", {}).get("params", {}).get("width", DEFAULT_PICK_WIDTH)
        window = recs.get("noise_reduction", {}).get("params", {}).get("window", DEFAULT_SMOOTHING_WINDOW)
        if width < DEFAULT_PICK_WIDTH or window < DEFAULT_SMOOTHING_WINDOW:
            flags.append(
                f"The narrowest peaks span ~{facts['narrow_points_per_fwhm']} samples per FWHM (near "
                f"m/z {facts.get('narrow_peak_mz')}): preprocessing narrows MassFlow's default windows "
                f"(peak_pick width {width}, smoothing window {window}) so they are not lowered or hidden."
            )
    if profile.empty_spectra_sampled:
        flags.append(
            f"{profile.empty_spectra_sampled} of {profile.n_spectra_sampled} sampled spectra are empty "
            "(no positive intensity): off-tissue pixels or acquisition dropouts."
        )
    return flags


def profile_mass_axis(
    imzml_path: str,
    *,
    sample_size: int = 100,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Profile the m/z axis: range, spacing, sortedness, peak sampling, data-derived tolerances."""
    tool_name = "profile_mass_axis"
    try:
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            profile = compute_mass_axis_profile(dm, sample_size=sample_size)
            spectrum_type = spectrum_type_of(dm)
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type, sample_size=min(sample_size, 64))
            notes = list(dm.mzorbit_notes)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to compute mass-axis profile.", imzml_path, exc)

    sampling_keys = (
        "uniform_bins", "bin_width_da", "spacing_floor_da", "spacing_floor_ppm_at_500",
        "peak_fwhm_ppm", "resolving_power", "points_per_fwhm", "narrow_points_per_fwhm",
        "narrow_peak_mz", "sampling_limited",
    )
    details = asdict(profile)
    details["spectrum_type"] = spectrum_type
    details["sampling"] = {key: facts.get(key) for key in sampling_keys if facts.get(key) is not None}
    details["recommended_parameters"] = recommend_parameters(facts)
    details["flags"] = _mass_axis_flags(profile, facts, spectrum_type)
    result = ToolResult.success(
        tool_name,
        f"Computed the mass-axis profile ({spectrum_type}, m/z {profile.mz_min:.1f}-{profile.mz_max:.1f}, "
        f"{len(details['flags'])} flag(s)).",
        imzml_path,
        details=details,
        warnings=notes,
    )
    artifact_path = write_result_json(result, output_dir, f"{tool_name}_{result.job_id}.json")
    if artifact_path:
        result.artifacts["summary_json"] = artifact_path
    return result
