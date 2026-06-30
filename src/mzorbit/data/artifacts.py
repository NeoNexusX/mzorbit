from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import math
import shutil
import tempfile

import numpy as np

from mzorbit.models.result import ToolResult


def make_json_safe(value: Any) -> Any:
    """Convert numpy-heavy nested objects into JSON-safe Python values.

    MassFlow core uses numpy scalars and arrays extensively; json.dumps cannot
    handle them.  This function recurses through dicts/lists and converts every
    numpy type to its closest Python built-in so serialization never blows up.
    Non-finite floats (inf, nan) are dropped to None because JSON has no
    representation for them.
    """
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()  # np.float32 → Python float, np.int64 → Python int
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None  # ±inf / nan → null
    return value


def write_result_json(
    result: ToolResult,
    output_dir: str | None,
    file_name: str,
) -> str | None:
    """Persist a tool result as JSON and return the artifact path.

    Serializes the full ToolResult envelope (ok, tool_name, artifacts, metrics,
    warnings, errors, ...) to a UTF-8 JSON file under output_dir.  Returns None
    when output_dir is None (callers can use this to skip disk output).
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


def ensure_directory(output_dir: str | None, *, temp_prefix: str = "mzorbit") -> Path:
    """Return a writable directory, creating a temp directory when output_dir is None.

    Used by tool functions to resolve their output destination without every
    caller needing its own mkdir / tempfile logic.
    """
    if output_dir is None:
        return Path(tempfile.mkdtemp(prefix=f"{temp_prefix}_"))

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_artifact(source_path: str | None, destination_path: Path) -> str | None:
    """Copy a file artifact when the source exists; return the destination path.

    Safe no-op when source_path is None or points to a missing file — callers
    can always call this without guarding upstream.
    """
    if source_path is None:
        return None

    source = Path(source_path)
    if not source.exists():
        return None

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination_path)
    return str(destination_path)
