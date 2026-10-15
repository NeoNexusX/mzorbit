"""Export a dataset to MassFlow's other storage formats.

imzML stays the working format for every mzorbit tool; export is the last step
when the data are handed to something else: a pixel-major spectra Zarr, or an
ion-major image store (Zarr / HDF5 / binary) for fast ion-image access and the
``massflow.morch`` deep-learning datasets. Per-pixel TIC/RMS and the mean
spectrum can be precomputed into the store's ``stats`` group.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from massflow.preprocess.pipeline.types import OUTPUT_FORMAT_SUFFIXES
from massflow.preprocess.preprocessor import Preprocessor
from mzorbit.core.dataset import open_dataset, spectrum_type_of
from mzorbit.core.recovery import failure_from_exception
from mzorbit.core.result import ToolResult
from mzorbit.preprocessing.planning.facts import collect_facts

EXPORT_FORMATS: tuple[str, ...] = ("ion_image_zarr", "spectra_zarr", "ion_image_h5", "ion_image_binary")
_ION_IMAGE_FORMATS = frozenset({"ion_image_zarr", "ion_image_h5", "ion_image_binary"})


def export_dataset(
    imzml_path: str,
    *,
    output_path: str,
    output_format: str = "ion_image_zarr",
    compute_mean_spectrum: bool = True,
    compute_tic: bool = True,
    compute_rms: bool = True,
    zarr_chunk_size: int = 1,
    batch_size: int = 256,
    max_threads: int = 8,
) -> ToolResult:
    """Convert an imzML dataset to ``output_format`` (ion-image formats need aligned data)."""
    tool_name = "export_dataset"
    if output_format not in EXPORT_FORMATS:
        return ToolResult.failure(
            tool_name, f"output_format must be one of {EXPORT_FORMATS}.", imzml_path, errors=[f"{output_format!r}"]
        )
    from mzorbit.tools.preprocessing import output_scratch_dir, record_provenance  # avoid an import cycle

    target = Path(output_path).expanduser()
    target = target.with_name(target.name.split(".")[0] + OUTPUT_FORMAT_SUFFIXES[output_format])  # type: ignore[index]
    scratch: Path | None = None
    try:
        scratch = output_scratch_dir(target, ".mzorbit_export_")
        with open_dataset(imzml_path, max_threads=max_threads, load_spectra=True) as dm:
            warnings = list(dm.mzorbit_notes)
            continuous = bool(getattr(dm.ms.meta, "continuous", False))
            if output_format in _ION_IMAGE_FORMATS and not continuous:
                raise ValueError(
                    f"{output_format} stores one image per shared m/z: the data must be aligned "
                    "(continuous); run peak_pick + peak_align first, or export spectra_zarr."
                )
            facts = collect_facts(dm, imzml_path, spectrum_type=spectrum_type_of(dm))
            exported = Preprocessor(
                dm,
                batch_size=batch_size,
                temp_dir=str(scratch),
                output_format=output_format,  # type: ignore[arg-type]
                output_path=str(target),
                compute_mean_spectrum=compute_mean_spectrum,
                compute_tic=compute_tic,
                compute_rms=compute_rms,
                zarr_chunk_size=zarr_chunk_size,
            ).start()
            try:
                exported.close()
            except Exception:  # pylint: disable=broad-except
                pass
    except Exception as exc:  # pylint: disable=broad-except
        return failure_from_exception(tool_name, f"Failed to export {output_format}.", imzml_path, exc)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    if not target.exists():
        return ToolResult.failure(tool_name, f"Export finished but {target} was not written.", imzml_path)
    record_provenance(
        target,
        imzml_path,
        facts,
        {"tool": tool_name, "input": imzml_path, "output": str(target), "format": output_format},
    )
    return ToolResult.success(
        tool_name,
        f"Exported {output_format} to {target}"
        + (" with precomputed TIC/RMS/mean spectrum." if compute_tic or compute_rms or compute_mean_spectrum else "."),
        imzml_path,
        details={
            "output_format": output_format,
            "stats": {"mean_spectrum": compute_mean_spectrum, "tic": compute_tic, "rms": compute_rms},
        },
        artifacts={"output": str(target)},
        warnings=warnings,
    )
