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
    """Convert numpy-heavy nested objects into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    return value


def write_result_json(
    result: ToolResult,
    output_dir: str | None,
    file_name: str,
) -> str | None:
    """Persist a tool result as JSON and return the artifact path."""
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
    """Return a writable directory, creating a temp directory when absent."""
    if output_dir is None:
        return Path(tempfile.mkdtemp(prefix=f"{temp_prefix}_"))

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_artifact(source_path: str | None, destination_path: Path) -> str | None:
    """Copy a file artifact when it exists and return the copied path."""
    if source_path is None:
        return None

    source = Path(source_path)
    if not source.exists():
        return None

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination_path)
    return str(destination_path)
