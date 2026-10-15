"""The agent-facing result envelope and its JSON serialization.

``ToolResult`` is the single shape every mzorbit tool returns. ``make_json_safe``
and ``write_result_json`` turn a result (which may hold numpy values from
MassFlow) into JSON that MCP clients and on-disk artifacts can consume.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json
import math
import uuid

import numpy as np


@dataclass(slots=True)
class ToolResult:
    """Standard result envelope for agent-facing mzorbit tools."""

    ok: bool
    tool_name: str
    message: str
    input_path: str | None = None
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @classmethod
    def success(
        cls,
        tool_name: str,
        message: str,
        input_path: str | None = None,
        *,
        artifacts: dict[str, str] | None = None,
        metrics: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> "ToolResult":
        return cls(
            ok=True,
            tool_name=tool_name,
            message=message,
            input_path=input_path,
            artifacts=artifacts or {},
            metrics=metrics or {},
            details=details or {},
            warnings=warnings or [],
        )

    @classmethod
    def failure(
        cls,
        tool_name: str,
        message: str,
        input_path: str | None = None,
        *,
        errors: list[str] | None = None,
        warnings: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            ok=False,
            tool_name=tool_name,
            message=message,
            input_path=input_path,
            details=details or {},
            warnings=warnings or [],
            errors=errors or [],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_json_safe(value: Any) -> Any:
    """Convert numpy-heavy nested objects into JSON-safe Python values.

    MassFlow uses numpy scalars and arrays extensively; ``json.dumps`` cannot
    handle them. This recurses through dicts/lists and converts every numpy type
    to its closest Python built-in. Non-finite floats (inf, nan) become None
    because JSON has no representation for them.
    """
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()  # np.float32 -> float, np.int64 -> int
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None  # +-inf / nan -> null
    return value


def write_result_json(
    result: ToolResult,
    output_dir: str | None,
    file_name: str,
) -> str | None:
    """Persist a result as JSON under ``output_dir`` and return its path.

    Returns None when ``output_dir`` is None so callers can skip disk output.
    """
    if output_dir is None:
        return None

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / file_name
    summary_path.write_text(
        json.dumps(make_json_safe(result.to_dict()), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return str(summary_path)
