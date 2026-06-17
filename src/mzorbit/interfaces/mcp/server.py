from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from mzorbit.catalog import TOOL_CATALOG, ToolSpec
from mzorbit.config import find_runtime_config_path, load_runtime_config
from mzorbit.data.artifacts import make_json_safe
from mzorbit.interfaces.arguments import parse_interface_arguments


def build_server(**kwargs: Any) -> Any:
    """Create the FastMCP server and register catalog-defined mzorbit tools."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing optional dependency 'mcp'. Install it with "
            "`pip install -e .[mcp]` before starting the mzorbit MCP server."
        ) from exc

    server = FastMCP(
        name="mzorbit",
        instructions=(
            "Use mzorbit tools to inspect imzML datasets, run lightweight QC, "
            "apply stable preprocessing, and orchestrate the current integrated workflow.\n\n"
            "Metadata workflow: before analyzing a dataset, call ensure_dataset_metadata. "
            "If it returns status='needs_input', ask the user ONLY for the fields listed in "
            "'missing'. Then call save_dataset_metadata with the answers; later tools reuse "
            "the saved sidecars automatically."
        ),
        **kwargs,
    )
    register_massflow_tools(server)
    return server


def register_massflow_tools(server: Any) -> Any:
    """Register catalog-defined mzorbit tools on a FastMCP server instance."""
    for spec in TOOL_CATALOG:
        server.tool(name=spec.name, description=spec.summary)(_build_mcp_wrapper(spec))
    return server


def _build_mcp_wrapper(spec: ToolSpec):
    def tool_wrapper(**kwargs: Any) -> dict[str, Any]:
        result = spec.invoke(parse_interface_arguments(spec, kwargs))
        return make_json_safe(result.to_dict())

    tool_wrapper.__name__ = f"{spec.name}_tool"
    tool_wrapper.__doc__ = spec.summary
    tool_wrapper.__signature__ = spec.signature()  # type: ignore[attr-defined]
    return tool_wrapper


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mzorbit-mcp-server",
        description="Run the mzorbit MCP server.",
    )
    parser.add_argument(
        "--config",
        help="Optional path to massflow.toml. When omitted, the current directory is searched.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        help="Transport for MCP server. Use stdio for MCP clients, streamable-http for local debugging.",
    )
    parser.add_argument("--host", help="Host for HTTP transports.")
    parser.add_argument("--port", type=int, help="Port for HTTP transports.")
    parser.add_argument("--mount-path", help="Optional mount path for SSE transport.")
    parser.add_argument(
        "--print-claude-config",
        action="store_true",
        help="Print a ready-to-paste Claude Code MCP config snippet and exit.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_runtime_config(args.config)
    transport = args.transport or config.mcp_server.transport
    host = args.host or config.mcp_server.host
    port = args.port or config.mcp_server.port
    mount_path = args.mount_path if args.mount_path is not None else config.mcp_server.mount_path

    if args.print_claude_config:
        sys.stdout.write(
            json.dumps(
                build_claude_code_config(config_path=find_runtime_config_path(args.config)),
                indent=2,
                ensure_ascii=False,
            )
        )
        sys.stdout.write("\n")
        return 0

    try:
        server = build_server(host=host, port=port)
    except ModuleNotFoundError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    server.run(transport=transport, mount_path=mount_path)
    return 0


def build_claude_code_config(*, config_path: str | None | object = None) -> dict[str, Any]:
    args = ["-m", "mzorbit.interfaces.mcp.server"]
    if config_path:
        args.extend(["--config", str(config_path)])
    return {
        "mcpServers": {
            "mzorbit": {
                "command": sys.executable,
                "args": args,
            }
        }
    }


if __name__ == "__main__":
    raise SystemExit(main())
