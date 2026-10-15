from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from mzorbit.catalog import TOOL_CATALOG, ToolSpec
from mzorbit.config import MassFlowRuntimeConfig, find_runtime_config_path, load_runtime_config
from mzorbit.core.result import make_json_safe
from mzorbit.interfaces.arguments import parse_interface_arguments

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
# Client-side tool-call timeout written into generated configs: finalize_preprocessing,
# run_umap_clustering and export_dataset on a full dataset run for many minutes, far
# beyond the MCP SDK's 60 s default that clients fall back to.
TOOL_TIMEOUT_SECONDS = 1800
CLIENTS = ("opencode", "claude", "codex")


def build_server(config: MassFlowRuntimeConfig | None = None, **kwargs: Any) -> Any:
    """Create the FastMCP server and register catalog-defined mzorbit tools.

    ``config.agent_tools`` (from massflow.toml) replaces the catalog defaults of
    max_threads, batch_size and output_dir.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing optional dependency 'mcp'. Install it from the MassFlow repo root with "
            "`uv sync --all-packages --extra mcp` before starting the mzorbit MCP server."
        ) from exc

    server = FastMCP(
        name="mzorbit",
        instructions=(
            "mzorbit runs MassFlow on imzML mass-spectrometry-imaging data in three stages. "
            "Evaluate (read-only): load_imzml, profile_spatial, profile_mass_axis, "
            "render_tic_image, each returning flags. Preprocess: plan_preprocessing -> "
            "try_step / previews -> finalize_preprocessing with the plan's parameters "
            "(MassFlow's defaults; change one only when a preview or try_step shows a clear "
            "problem: peak picking keeps candidate peaks, noise is screened later at alignment "
            "and by the peak filters); peak-list filters and tissue masking each have a preview tool to "
            "decide on first; export_dataset converts the result. Analyze aligned data: "
            "run_umap_clustering, cluster_marker_ions, score_ion_structure, render_ion_images; "
            "for compounds, search_pubmed -> resolve_compound_mass -> annotate_adducts. "
            "Results carry warnings (automatic repairs) and, on failure, details.recovery with "
            "the next step: apply it once. Inputs are never overwritten; every output's sidecar "
            "carries polarity, biometa and processing history, so start each later stage with "
            "load_imzml on the file at hand. Normalization, baseline, filter and mask choices "
            "belong to the user unless they asked for hands-off processing; then decide and "
            "report each choice. Never compute an m/z by hand; an m/z match is a candidate "
            "annotation, reported with its ppm error. For the full workflows use the "
            "msi-dataset-evaluation, msi-preprocessing and msi-spatial-analysis skills when "
            "the client provides them."
        ),
        **kwargs,
    )
    defaults = config.agent_tools.param_defaults() if config is not None else None
    register_massflow_tools(server, defaults=defaults)
    return server


def register_massflow_tools(server: Any, *, defaults: dict[str, Any] | None = None) -> Any:
    """Register catalog-defined mzorbit tools, with ``defaults`` replacing matching param defaults."""
    for spec in TOOL_CATALOG:
        if defaults:
            spec = spec.with_defaults(defaults)
        server.tool(name=spec.name, description=spec.summary)(_build_mcp_wrapper(spec))
    return server


def _image_contents(payload: dict[str, Any]) -> list[Any]:
    """Return FastMCP Image blocks for image artifacts on disk (empty if none)."""
    try:
        from mcp.server.fastmcp import Image
    except ModuleNotFoundError:
        return []
    artifacts = payload.get("artifacts") or {}
    contents: list[Any] = []
    for value in artifacts.values():
        if isinstance(value, str) and value.lower().endswith(_IMAGE_SUFFIXES):
            path = Path(value)
            if path.is_file():
                contents.append(Image(path=str(path)))
    return contents


def _build_mcp_wrapper(spec: ToolSpec):
    def tool_wrapper(**kwargs: Any) -> Any:
        result = spec.invoke(parse_interface_arguments(spec, kwargs))
        payload = make_json_safe(result.to_dict())
        if spec.returns_images:
            # Inline images for clients that render them, plus the JSON payload
            # (which carries the artifact paths) so unsupported clients can fetch.
            images = _image_contents(payload)
            if images:
                return [*images, json.dumps(payload, ensure_ascii=False)]
        return payload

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
        "--print-config",
        choices=CLIENTS,
        help="Print a ready-to-paste MCP client config for this Python environment and exit "
        "(opencode: opencode.json, claude: .mcp.json, codex: config.toml).",
    )
    parser.add_argument("--print-claude-config", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_runtime_config(args.config)
    transport = args.transport or config.mcp_server.transport
    host = args.host or config.mcp_server.host
    port = args.port or config.mcp_server.port
    mount_path = args.mount_path if args.mount_path is not None else config.mcp_server.mount_path

    client = "claude" if args.print_claude_config else args.print_config
    if client:
        sys.stdout.write(render_client_config(client, config_path=find_runtime_config_path(args.config)) + "\n")
        return 0

    if transport == "stdio":
        # stdout carries the JSON-RPC stream; MassFlow (imported lazily by the tools)
        # must log to stderr instead.
        os.environ.setdefault("MASSFLOW_LOG_STREAM", "stderr")
    try:
        server = build_server(config, host=host, port=port)
    except ModuleNotFoundError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    server.run(transport=transport, mount_path=mount_path)
    return 0


def server_command(*, config_path: str | Path | None = None) -> list[str]:
    """Command that starts this server with the running interpreter (absolute path)."""
    command = [sys.executable, "-m", "mzorbit.interfaces.mcp_server"]
    if config_path:
        command.extend(["--config", str(config_path)])
    return command


def render_client_config(client: str, *, config_path: str | Path | None = None) -> str:
    """Config snippet registering mzorbit with ``client`` (one of :data:`CLIENTS`)."""
    command = server_command(config_path=config_path)
    if client == "opencode":
        entry = {"type": "local", "command": command, "enabled": True, "timeout": TOOL_TIMEOUT_SECONDS * 1000}
        snippet: dict[str, Any] = {"$schema": "https://opencode.ai/config.json", "mcp": {"mzorbit": entry}}
    elif client == "claude":
        snippet = {"mcpServers": {"mzorbit": {"command": command[0], "args": command[1:]}}}
    elif client == "codex":
        return "\n".join((
            "[mcp_servers.mzorbit]",
            f"command = {json.dumps(command[0])}",
            f"args = {json.dumps(command[1:])}",
            f"tool_timeout_sec = {TOOL_TIMEOUT_SECONDS}",
        ))
    else:
        raise ValueError(f"Unknown client {client!r}; choose one of {CLIENTS}.")
    return json.dumps(snippet, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    raise SystemExit(main())
