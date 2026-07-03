from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from inspect import Parameter, Signature
from typing import Any, Callable

from mzorbit.models.result import ToolResult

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
            return_annotation=dict[str, Any],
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
TOOL_CATALOG: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="load_imzml",
        summary="Load imzML header and dataset index only.",
        fn_path="mzorbit.features.load.tools:load_imzml",
        params=(IMZML_INPUT, OUTPUT_DIR, MAX_THREADS),
    ),
)

TOOL_CATALOG_BY_NAME = {spec.name: spec for spec in TOOL_CATALOG}
