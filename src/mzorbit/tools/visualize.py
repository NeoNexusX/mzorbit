"""Multimodal visualization tools — TIC image and ion-image gallery.

Renders PNGs a model can inspect: the TIC image for tissue morphology, plus a
small gallery of ion images (highest-intensity, random, or model-chosen m/z).
Image paths are returned in ``ToolResult.artifacts``; the MCP layer additionally
returns them as inline image content when the client supports it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from massflow.tools.plot import plot_spectrum
from massflow.tools.plot_ion_image import plot_tic_image, render_ion_gallery
from mzorbit.preprocessing.normalization_preview import render_normalization_previews

from mzorbit.core.dataset import open_dataset
from mzorbit.core.result import ToolResult

logger = logging.getLogger(__name__)


def _resolve_output_dir(imzml_path: str, output_dir: str | None) -> Path:
    """Return the directory for generated images, defaulting next to the imzML."""
    base = Path(output_dir) if output_dir else Path(imzml_path).resolve().parent / "mzorbit_images"
    base.mkdir(parents=True, exist_ok=True)
    return base


def render_tic_image(
    imzml_path: str,
    *,
    structure_only: bool = True,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render the TIC image for tissue morphology and signal-intensity overview."""
    tool_name = "render_tic_image"
    try:
        out_dir = _resolve_output_dir(imzml_path, output_dir)
        image_path = out_dir / f"tic_{uuid4().hex}.png"
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            plot_tic_image(
                dm,
                output_path=image_path,
                save_image=True,
                show=False,
                structure_only=structure_only,
                max_threads=max_threads,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to render TIC image.",
            imzml_path,
            errors=[str(exc)],
        )

    return ToolResult.success(
        tool_name,
        "Rendered the TIC image.",
        imzml_path,
        artifacts={"tic_image": str(image_path)},
    )


def render_ion_images(
    imzml_path: str,
    *,
    mzs: list[float] | None = None,
    mz_tolerance: float | None = None,
    max_threads: int = 8,
    structure_only: bool = True,
    output_dir: str | None = None,
) -> ToolResult:
    """Render ion images for the target m/z values chosen by the caller.

    The agent selects which m/z to inspect from the dataset's acquired mass
    range (see ``profile_mass_axis``) and the expected biology, then passes them
    as ``mzs``. Each value is rendered as its own ion image. ``mz_tolerance``
    sets the integration half-window; None picks the single nearest bin.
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
            paths = render_ion_gallery(
                dm,
                selected,
                out_dir,
                mz_tolerance=mz_tolerance,
                max_threads=max_threads,
                structure_only=structure_only,
            )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to render ion images.",
            imzml_path,
            errors=[str(exc)],
        )

    return ToolResult.success(
        tool_name,
        f"Rendered {len(paths)} ion image(s).",
        imzml_path,
        details={"mzs": selected, "mz_tolerance": mz_tolerance},
        artifacts={f"ion_{mz:.4f}": str(path) for mz, path in zip(selected, paths)},
    )


def render_spectrum(
    imzml_path: str,
    *,
    index: int = 0,
    x: int | None = None,
    y: int | None = None,
    mz_min: float | None = None,
    mz_max: float | None = None,
    max_threads: int = 8,
    output_dir: str | None = None,
) -> ToolResult:
    """Render one pixel's mass spectrum (intensity vs m/z) as a PNG.

    The pixel is selected by sequential ``index`` (default 0), or by ``x``/``y``
    coordinate when both are given (coordinate wins). Pass ``mz_min`` and
    ``mz_max`` together to crop the view to an m/z window; otherwise the full
    acquired range is shown. The spectrum is read through MassFlow's own data
    manager (``dm.ms``) and drawn with MassFlow's ``plot_spectrum``.
    """
    tool_name = "render_spectrum"
    try:
        out_dir = _resolve_output_dir(imzml_path, output_dir)
        by_coord = x is not None and y is not None
        with open_dataset(imzml_path, max_threads=max_threads) as dm:
            if len(dm.ms) == 0:
                dm.load_head_data()
            spectrum = dm.ms[int(x), int(y)] if by_coord else dm.ms[int(index)]
            mz_range = (
                (float(mz_min), float(mz_max))
                if mz_min is not None and mz_max is not None
                else None
            )
            label = f"x{int(x)}_y{int(y)}" if by_coord else f"i{int(index)}"
            image_path = out_dir / f"spectrum_{label}_{uuid4().hex}.png"
            plot_spectrum(
                base=spectrum,
                save_path=str(image_path),
                overlay=False,
                metrics_box=False,
                mz_range=mz_range,
                figsize=(14, 4),
                dpi=200,
            )
    except (IndexError, KeyError) as exc:
        return ToolResult.failure(
            tool_name,
            "No spectrum at that pixel. Use a valid sequential 'index' "
            "(0..n_pixels-1) or an acquired 'x'/'y' coordinate (see profile_spatial).",
            imzml_path,
            errors=[str(exc)],
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("%s failed for %s", tool_name, imzml_path)
        return ToolResult.failure(
            tool_name,
            "Failed to render spectrum.",
            imzml_path,
            errors=[str(exc)],
        )

    return ToolResult.success(
        tool_name,
        "Rendered the pixel spectrum.",
        imzml_path,
        details={
            "selected_by": "coordinate" if by_coord else "index",
            "index": None if by_coord else int(index),
            "x": int(x) if by_coord else None,
            "y": int(y) if by_coord else None,
            "mz_range": list(mz_range) if mz_range else None,
        },
        artifacts={"spectrum_image": str(image_path)},
    )
