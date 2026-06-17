from __future__ import annotations

from mzorbit.interfaces.cli import (
    build_parser,
    build_usage_modes_payload,
    main,
    render_usage_modes_text,
)

__all__ = [
    "build_parser",
    "build_usage_modes_payload",
    "main",
    "render_usage_modes_text",
]


if __name__ == "__main__":
    raise SystemExit(main())
