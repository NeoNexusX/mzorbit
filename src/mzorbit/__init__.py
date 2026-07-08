"""mzorbit — the MassFlow tool-wrapper layer that exposes MassFlow to agents over MCP."""

from importlib.metadata import PackageNotFoundError, version

from mzorbit.core.result import ToolResult

try:
    __version__ = version("mzorbit")
except PackageNotFoundError:  # pragma: no cover - editable checkout fallback
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "ToolResult",
]
