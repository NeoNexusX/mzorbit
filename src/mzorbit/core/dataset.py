"""Shared dataset entry point for mzorbit tools.

Every tool that touches an imzML file opens it the same way: construct an
``MSDataManagerImzML``, extract its metadata, and clean up afterwards. Real
files fail to open in a handful of recurring ways, so ``open_dataset`` repairs
those automatically and records each repair in ``dm.mzorbit_notes`` for the
calling tool to report:

* a missing or misnamed ``.ibd`` is diagnosed, listing the candidates found;
* a file name with extra dots is opened through dot-free links, because
  MassFlow strips every suffix (``a.b.imzML`` would otherwise be read as
  ``a.imzML``);
* missing ``scanSettings`` metadata is tolerated via MassFlow's
  ``risky_imzml_loader``;
* missing or too-small image dimensions are filled from the pixel coordinates;
* conflicting profile/centroid flags are resolved by inferring the spectrum
  type from the spectra (see :func:`spectrum_type_of`).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from massflow.data_manager import MSDataManagerImzML
from massflow.tools.imzml_monkey_patch import risky_imzml_loader
from massflow.tools.infer_spectrum_type import (
    infer_spectrum_type,
    resolve_spectrum_type,
    set_spectrum_type_metadata,
)


class DatasetError(ValueError):
    """An imzML dataset that cannot be opened; the message says how to fix it."""


def check_imzml_files(imzml_path: str | os.PathLike[str]) -> tuple[Path, Path]:
    """Return ``(imzml, ibd)`` paths, or raise :class:`DatasetError` explaining the problem."""
    path = Path(imzml_path).expanduser()
    if not path.is_file():
        siblings = sorted(p.name for p in path.parent.glob("*.imzML")) if path.parent.is_dir() else []
        hint = f" imzML files in {path.parent}: {siblings[:10]}." if siblings else ""
        raise DatasetError(f"imzML file not found: {path}.{hint}")
    if path.suffix.lower() != ".imzml":
        raise DatasetError(f"Expected an .imzML file, got {path.name}.")
    candidates = [path.with_suffix(suffix) for suffix in (".ibd", ".IBD", ".Ibd")]
    ibd = next((candidate for candidate in candidates if candidate.is_file()), None)
    if ibd is None:
        found = sorted(p.name for p in path.parent.glob("*.[iI][bB][dD]"))
        raise DatasetError(
            f"No binary data file next to {path.name}: expected {path.stem}.ibd. "
            f".ibd files in {path.parent}: {found[:10] or 'none'}. The .imzML (XML header) "
            "and .ibd (binary spectra) must share a base name."
        )
    for part in (path, ibd):
        if part.stat().st_size == 0:
            raise DatasetError(f"{part.name} is empty; the dataset was not fully written or copied.")
    return path, ibd


def _openable_path(path: Path, ibd: Path, stack: ExitStack, notes: list[str]) -> Path:
    """Return a path MassFlow resolves correctly, linking around unsafe names."""
    if "." not in path.stem and ibd.name == f"{path.stem}.ibd":
        return path
    link_dir = Path(tempfile.mkdtemp(prefix="mzorbit_open_"))
    stack.callback(shutil.rmtree, link_dir, ignore_errors=True)
    stem = path.stem.replace(".", "_")
    os.symlink(path.resolve(), link_dir / f"{stem}.imzML")
    os.symlink(ibd.resolve(), link_dir / f"{stem}.ibd")
    notes.append(
        f"Opened {path.name} through dot-free links ({stem}.imzML/.ibd): MassFlow strips "
        "every suffix from a file name."
    )
    return link_dir / f"{stem}.imzML"


def _extract_metadata(dm: MSDataManagerImzML, notes: list[str]) -> None:
    """Populate ``dm.ms.meta``, retrying with the tolerant loader on malformed headers."""
    try:
        dm.extract_metadata()
    except (AttributeError, TypeError, KeyError) as exc:
        dm._parser = None  # noqa: SLF001 - rebuild the parser under the patch
        with risky_imzml_loader():
            dm.extract_metadata()
        notes.append(
            f"The imzML header is incomplete ({type(exc).__name__}: {exc}); opened it with "
            "MassFlow's tolerant loader. Check scan settings and pixel size by hand."
        )


def _repair_geometry(dm: MSDataManagerImzML, notes: list[str]) -> None:
    """Fill or enlarge image dimensions from the coordinates MassFlow will index."""
    coordinates = np.asarray(dm.parser.coordinates)
    if coordinates.ndim != 2 or coordinates.shape[0] == 0:
        raise DatasetError("The imzML lists no spectra (empty coordinate list).")
    meta = dm.ms.meta
    zero_based = bool((coordinates[:, :2] == 0).any())
    for axis, field in ((0, "max_count_of_pixels_x"), (1, "max_count_of_pixels_y")):
        observed = int(coordinates[:, axis].max()) + (1 if zero_based else 0)
        declared = getattr(meta, field, None)
        try:
            declared_int = int(declared) if declared is not None else None
        except (TypeError, ValueError):
            declared_int = None
        if declared_int is None or declared_int < observed:
            setattr(meta, field, observed)
            notes.append(
                f"{field} was {declared!r} in the metadata but the coordinates need "
                f"{observed}; using {observed}."
            )


@contextmanager
def open_dataset(
    imzml_path: str | os.PathLike[str],
    *,
    max_threads: int = 8,
    load_spectra: bool = False,
) -> Iterator[MSDataManagerImzML]:
    """Yield an imzML data manager with metadata extracted and geometry repaired.

    The manager's parser is available and ``dm.ms.meta`` is populated, so
    profiling calculations can read geometry, pixel size and the continuous
    flag. Pass ``load_spectra=True`` to also load the spectrum placeholders
    (``dm.ms``) that pipelines, previews and coordinate lookups need. Automatic
    repairs are listed in ``dm.mzorbit_notes``.
    """
    path, ibd = check_imzml_files(imzml_path)
    notes: list[str] = []
    with ExitStack() as stack:
        open_path = _openable_path(path, ibd, stack, notes)
        dm = stack.enter_context(MSDataManagerImzML(filepath=str(open_path), max_threads=max_threads))
        dm.mzorbit_notes = notes
        _extract_metadata(dm, notes)
        _repair_geometry(dm, notes)
        if load_spectra:
            ensure_spectra(dm)
        yield dm


def ensure_spectra(dm: MSDataManagerImzML) -> None:
    """Load the spectrum placeholders once (a no-op when already loaded)."""
    if len(dm.ms) == 0:
        dm.load_head_data()


def spectrum_type_of(dm: MSDataManagerImzML) -> str:
    """Return 'profile' or 'centroid', resolving conflicting metadata flags.

    MassFlow raises on contradictory flags (e.g. ``profile_spectrum=False``).
    In that case the type is inferred from the spectra and written back to the
    metadata, so MassFlow's own pipeline resolves the same type afterwards.
    """
    try:
        if getattr(dm.ms.meta, "profile_spectrum", None) is None and getattr(
            dm.ms.meta, "centroid_spectrum", None
        ) is None:
            ensure_spectra(dm)  # MassFlow infers from dm.ms when no flag is set
        return resolve_spectrum_type(dm)
    except ValueError as exc:
        ensure_spectra(dm)
        inferred = infer_spectrum_type(dm)
        set_spectrum_type_metadata(dm.ms.meta, inferred)
        getattr(dm, "mzorbit_notes", []).append(
            f"Spectrum type flags were unusable ({exc}); inferred {inferred!r} from the spectra."
        )
        return inferred
