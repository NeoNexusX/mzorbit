"""mzorbit agent layer for MassFlow."""

from importlib.metadata import PackageNotFoundError, version

from mzorbit.models import (
    AdductRule,
    ChemicalAnnotationCandidate,
    ChemicalAnnotationRecord,
    ChemicalAnnotationValidationError,
    ChemicalLibraryEntry,
    ChemicalLibraryValidationError,
    ToolResult,
)

try:
    __version__ = version("mzorbit")
except PackageNotFoundError:  # pragma: no cover - editable checkout fallback
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "AdductRule",
    "ChemicalAnnotationCandidate",
    "ChemicalAnnotationRecord",
    "ChemicalAnnotationValidationError",
    "ChemicalLibraryEntry",
    "ChemicalLibraryValidationError",
    "ToolResult",
]
