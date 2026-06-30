from __future__ import annotations

import json
from typing import Any

from mzorbit.catalog import REQUIRED, ToolSpec


def parse_interface_arguments(spec: ToolSpec, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Coerce interface-level argument strings into tool-level Python values."""
    parsed = dict(kwargs)
    for param in spec.params:
        expected_type = param.parse_json_as
        if expected_type is None:
            continue

        value = parsed.get(param.name, REQUIRED)
        if value is REQUIRED or value in (None, ""):
            continue
        if isinstance(value, expected_type):
            continue
        if not isinstance(value, str):
            raise ValueError(
                f"{param.name} must be {expected_type.__name__} or a JSON string "
                f"decoding to {expected_type.__name__}, got {type(value).__name__}."
            )
        parsed[param.name] = _parse_json_argument(value,
                                                  expected_type=expected_type,
                                                  argument_name=param.name,
                                                  )
    return parsed


def _parse_json_argument(
    raw_value: str,
    *,
    expected_type: type,
    argument_name: str,
) -> Any:
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{argument_name} must be valid JSON: {exc}") from exc

    if not isinstance(parsed, expected_type):
        raise ValueError(
            f"{argument_name} must decode to {expected_type.__name__}, "
            f"got {type(parsed).__name__}."
        )
    return parsed
