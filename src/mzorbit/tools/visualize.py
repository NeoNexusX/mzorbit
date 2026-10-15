"""Multimodal visualization tools — TIC image, ion images and spectra.

Renders PNGs a model can inspect, each with the numbers needed to read it: the
TIC image with artifact metrics (striping, edge effect, dropouts, hot pixels),
ion images integrated over a data-derived m/z window with hot-spot clipping,
and spectra drawn as lines (profile) or stems (centroid), optionally overlaid
on the same pixel of a second dataset to compare raw and processed data. Image
paths are returned in ``ToolResult.artifacts``; the MCP layer additionally
returns them as inline image content when the client supports it.
"""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np

from massflow.tools.plot import plot_spectrum
from massflow.tools.plot_ion_image import _plot_image, _valid_region_mask, read_tic_image, render_ion_gallery
from mzorbit.analysis.tic_quality import tic_flags, tic_quality
from mzorbit.core.dataset import ensure_spectra, open_dataset, spectrum_type_of
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult
from mzorbit.preprocessing.planning.facts import collect_facts


def _resolve_output_dir(imzml_path: str, output_dir: str | None) -> Path:
    """Return the directory for generated images, defaulting next to the imzML."""
    base = Path(output_dir) if output_dir else Path(imzml_path).resolve().parent / "mzorbit_images"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _percentiles(clip_percentile: float) -> tuple[float, float]:
    return (0.0, float(min(max(clip_percentile, 50.0), 100.0)))


def render_tic_image(
    imzml_path: str,
    *,
    structure_only: bool = True,
    clip_percentile: float = 99.0,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render the TIC image and measure its acquisition artifacts."""
    tool_name = "render_tic_image"
    try:
        out_dir = _resolve_output_dir(imzml_path, output_dir)
        image_path = out_dir / f"tic_{uuid4().hex}.png"
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = list(dm.mzorbit_notes)
            tic = np.asarray(read_tic_image(dm, max_threads=max_threads), dtype=np.float64)
            acquired = np.asarray(_valid_region_mask(dm, tic.shape), dtype=bool)
            scan = {
                "scan_type": getattr(dm.ms.meta, "scan_type", None),
                "scan_pattern": getattr(dm.ms.meta, "scan_pattern", None),
            }
        _plot_image(
            tic,
            output_path=image_path,
            show=False,
            dpi=200,
            figsize=(8, 6),
            title="TIC",
            valid_mask=acquired,
            structure_only=structure_only,
            percentiles=_percentiles(clip_percentile),
        )
        quality = tic_quality(tic, acquired)
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render TIC image.", imzml_path, exc)

    flags = tic_flags(quality, scan)
    return ToolResult.success(
        tool_name,
        f"Rendered the TIC image ({quality.get('acquired_pixels', 0)} acquired pixels, "
        f"{len(flags)} artifact flag(s)).",
        imzml_path,
        details={"quality": quality, "flags": flags, "clip_percentile": clip_percentile},
        artifacts={"tic_image": str(image_path)},
        warnings=notes,
    )


def render_ion_images(
    imzml_path: str,
    *,
    mzs: list[float] | None = None,
    mz_tolerance: float | None = None,
    clip_percentile: float = 99.0,
    max_threads: int = 8,
    structure_only: bool = True,
    output_dir: str | None = None,
) -> ToolResult:
    """Render ion images for the target m/z values chosen by the caller.

    The agent selects which m/z to inspect from the dataset's acquired mass
    range (see ``profile_mass_axis``) and the expected biology, then passes them
    as ``mzs``. ``mz_tolerance`` (Da, half-window) defaults to half the measured
    peak FWHM for well-sampled profile data and to the nearest bin otherwise.
    """
    tool_name = "render_ion_images"
    if not mzs:
        return ToolResult.failure(
            tool_name,
            "No target m/z provided. Choose ions from the acquired mass range "
            "(call profile_mass_axis) and the expected biology, then call again "
            "with 'mzs' set to the m/z values you want to inspect.",
            imzml_path,
            errors=["'mzs' is required: no target m/z provided."],
        )
    try:
        selected = [float(v) for v in mzs]
        out_dir = _resolve_output_dir(imzml_path, output_dir)
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            notes = list(dm.mzorbit_notes)
            tolerances: list[float | None] = [mz_tolerance] * len(selected)
            basis = "caller" if mz_tolerance is not None else "nearest bin"
            spectrum_type = spectrum_type_of(dm)
            if mz_tolerance is None and spectrum_type == "profile":
                facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type)
                if facts.get("peak_fwhm_ppm") and not facts.get("sampling_limited"):
                    tolerances = [mz * facts["peak_fwhm_ppm"] * 1e-6 / 2.0 for mz in selected]
                    basis = f"half the measured peak FWHM ({facts['peak_fwhm_ppm']:g} ppm)"
            paths = []
            for mz, tolerance in zip(selected, tolerances):
                paths += render_ion_gallery(
                    dm,
                    [mz],
                    out_dir,
                    mz_tolerance=tolerance,
                    max_threads=max_threads,
                    structure_only=structure_only,
                    percentiles=_percentiles(clip_percentile),
                )
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render ion images.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        f"Rendered {len(paths)} ion image(s) (integration window: {basis}).",
        imzml_path,
        details={
            "mzs": selected,
            "mz_tolerances": tolerances,
            "tolerance_basis": basis,
            "clip_percentile": clip_percentile,
        },
        artifacts={f"ion_{mz:.4f}": str(path) for mz, path in zip(selected, paths)},
        warnings=notes,
    )


def render_spectrum(
    imzml_path: str,
    *,
    index: int = 0,
    x: int | None = None,
    y: int | None = None,
    mz_min: float | None = None,
    mz_max: float | None = None,
    compare_imzml_path: str | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render one pixel's mass spectrum (intensity vs m/z) as a PNG.

    The pixel is selected by sequential ``index`` (default 0), or by ``x``/``y``
    coordinate when both are given (coordinate wins). Profile spectra are drawn
    as lines and centroid spectra as stems. With ``compare_imzml_path`` the same
    x/y pixel of that second dataset (e.g. the processed output) is overlaid,
    which is how preprocessing effects are checked spectrum by spectrum.
    """
    tool_name = "render_spectrum"
    if compare_imzml_path and (x is None or y is None):
        return ToolResult.failure(
            tool_name,
            "Comparing two datasets needs an x/y coordinate (sequential indices differ between files).",
            imzml_path,
        )
    try:
        out_dir = _resolve_output_dir(imzml_path, output_dir)
        by_coord = x is not None and y is not None
        mz_range = (float(mz_min), float(mz_max)) if mz_min is not None and mz_max is not None else None
        label = f"x{int(x)}_y{int(y)}" if by_coord else f"i{int(index)}"
        image_path = out_dir / f"spectrum_{label}_{uuid4().hex}.png"
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            notes = list(dm.mzorbit_notes)
            spectrum = dm.ms[int(x), int(y)] if by_coord else dm.ms[int(index)]
            modes = ["stem" if spectrum_type_of(dm) == "centroid" else "line"]
            target = None
            if compare_imzml_path:
                with open_dataset(compare_imzml_path, max_threads=max_threads) as other:
                    ensure_spectra(other)
                    target = other.ms[int(x), int(y)]
                    modes.append("stem" if spectrum_type_of(other) == "centroid" else "line")
                    _plot(spectrum, target, modes, image_path, mz_range)
            else:
                _plot(spectrum, None, modes, image_path, mz_range)
    except (IndexError, KeyError) as exc:
        return ToolResult.failure(
            tool_name,
            "No spectrum at that pixel. Use a valid sequential 'index' "
            "(0..n_pixels-1) or an acquired 'x'/'y' coordinate (see profile_spatial); when "
            "comparing, the pixel must exist in both datasets.",
            imzml_path,
            errors=[str(exc)],
        )
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, "Failed to render spectrum.", imzml_path, exc)

    return ToolResult.success(
        tool_name,
        "Rendered the pixel spectrum" + (" overlaid on the comparison dataset." if target is not None else "."),
        imzml_path,
        details={
            "selected_by": "coordinate" if by_coord else "index",
            "index": None if by_coord else int(index),
            "x": int(x) if by_coord else None,
            "y": int(y) if by_coord else None,
            "mz_range": list(mz_range) if mz_range else None,
            "plot_modes": modes,
            "compared_with": compare_imzml_path,
        },
        artifacts={"spectrum_image": str(image_path)},
        warnings=notes,
    )


def _plot(base, target, modes: list[str], path: Path, mz_range) -> None:
    plot_spectrum(
        base=base,
        target=target,
        save_path=str(path),
        overlay=target is not None,
        plot_mode=modes if target is not None else modes[:1] * 2,
        metrics_box=False,
        mz_range=mz_range,
        figsize=(14, 4),
        dpi=200,
    )
