"""Shared dataset entry point for mzorbit tools.

Every tool that touches an imzML file opens it the same way: construct an
``MSDataManagerImzML``, extract its metadata, and clean up afterwards. This
context manager centralises that boilerplate so tool functions stay three lines
of adaptation over MassFlow.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from massflow.data_manager import MSDataManagerImzML


@contextmanager
def open_dataset(imzml_path: str, *, max_threads: int = 8) -> Iterator[MSDataManagerImzML]:
    """Yield an imzML data manager with metadata already extracted.

    The manager's parser is available and ``dm.ms.meta`` is populated, so
    profiling calculations can read geometry, pixel size and the continuous
    flag. Spectra headers are loaded lazily by the calculations that need them.
    """
    with MSDataManagerImzML(filepath=imzml_path, max_threads=max_threads) as dm:
        dm.extract_metadata()
        yield dm
