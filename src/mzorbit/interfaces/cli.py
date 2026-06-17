from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, get_args

from mzorbit.catalog import REQUIRED, TOOL_CATALOG, TOOL_CATALOG_BY_COMMAND, ParamSpec, ToolSpec
from mzorbit.data.artifacts import make_json_safe
from mzorbit.config import load_runtime_config
from mzorbit.interfaces.arguments import parse_interface_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mzorbit",
        description="Local debug entry for MassFlow agent tools.",
    )
    parser.add_argument(
        "--config",
        help="Optional path to massflow.toml. When omitted, the current directory is searched.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for spec in TOOL_CATALOG:
        command_parser = subparsers.add_parser(spec.command, help=spec.summary)
        command_parser.set_defaults(tool_spec=spec)
        for param in spec.params:
            _add_param_argument(command_parser, param)

    doctor_parser = subparsers.add_parser("doctor", help="Run environment and input self-checks.")
    doctor_parser.add_argument("--input", help="Optional path to the target .imzML file.")
    doctor_parser.add_argument("--output-dir", help="Optional writable output directory to probe.")
    doctor_parser.add_argument("--require-mcp", action="store_true", help="Fail when optional MCP dependency is missing.")

    usage_parser = subparsers.add_parser("usage-modes", help="Print the recommended switching method for the two MCP usage modes.")
    usage_parser.add_argument("--json", action="store_true", help="Print usage instructions as JSON.")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = load_runtime_config(args.config)

    try:
        if args.command == "doctor":
            from mzorbit.interfaces.doctor import run_self_check

            result = run_self_check(
                args.input,
                output_dir=args.output_dir or config.agent_tools.default_output_dir,
                config_path=args.config,
                require_mcp=args.require_mcp,
            )
        elif args.command == "usage-modes":
            usage = build_usage_modes_payload(config)
            if args.json:
                sys.stdout.write(json.dumps(usage, indent=2, ensure_ascii=False))
                sys.stdout.write("\n")
            else:
                sys.stdout.write(render_usage_modes_text(usage))
                sys.stdout.write("\n")
            return 0
        else:
            spec = _resolve_spec(args)
            result = spec.invoke(
                parse_interface_arguments(spec, _kwargs_from_args(args, spec, config))
            )
    except ModuleNotFoundError as exc:
        sys.stderr.write(
            "Missing runtime dependency while loading the selected MassFlow tool: "
            f"{exc.name}\n"
        )
        return 2

    sys.stdout.write(json.dumps(make_json_safe(result.to_dict()), indent=2, ensure_ascii=False))
    sys.stdout.write("\n")
    return 0 if result.ok else 1


def _resolve_spec(args: argparse.Namespace) -> ToolSpec:
    spec = getattr(args, "tool_spec", None)
    if spec is not None:
        return spec
    return TOOL_CATALOG_BY_COMMAND[args.command]


def _add_param_argument(parser: argparse.ArgumentParser, param: ParamSpec) -> None:
    if param.negative_cli_flag:
        parser.add_argument(
            param.negative_cli_flag,
            action="store_false",
            default=None,
            dest=param.name,
            help=param.summary,
        )
        return

    kwargs: dict[str, Any] = {
        "help": param.summary or None,
        "required": param.cli_required,
    }
    choices = param.choices
    if choices is not None:
        kwargs["choices"] = choices

    argument_type = _argparse_type(param.annotation)
    if argument_type is not None:
        kwargs["type"] = argument_type

    if param.default is not REQUIRED and param.config_field is None:
        kwargs["default"] = param.default
    else:
        kwargs["default"] = None

    parser.add_argument(*param.flags, dest=param.name, **kwargs)


def _argparse_type(annotation: Any) -> Any:
    if annotation in {str, int, float}:
        return annotation
    for candidate in get_args(annotation):
        if candidate in {str, int, float}:
            return candidate
    return None


def _kwargs_from_args(args: argparse.Namespace, spec: ToolSpec, config: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for param in spec.params:
        value = getattr(args, param.name, REQUIRED)
        if value is REQUIRED or value is None:
            if param.config_field is not None:
                value = getattr(config.agent_tools, param.config_field)
            elif param.default is not REQUIRED:
                value = param.default
            else:
                continue
        kwargs[param.name] = value
    return kwargs


def build_usage_modes_payload(config: Any) -> dict[str, object]:
    project_dir = str(Path.cwd())
    return {
        "formal_mode": {
            "name": "Claude Code automatic MCP mode",
            "description": "Use Claude Code with stdio MCP config. Do not start the server manually.",
            "startup": [
                f'cd "{project_dir}"',
                "claude",
            ],
            "mcp_transport": config.mcp_server.transport,
        },
        "manual_debug_mode": {
            "name": "Manual local debug mode",
            "description": "Start the MCP server yourself only for debugging HTTP transport.",
            "startup": [
                f'cd "{project_dir}"',
                (
                    "mzorbit-mcp-server --transport streamable-http "
                    f"--host {config.mcp_server.host} --port {config.mcp_server.port}"
                ),
            ],
            "mcp_transport": "streamable-http",
        },
        "switch_rule": "Formal use means Claude Code auto-starts MCP. Manual debug means you start the HTTP server yourself.",
    }


def render_usage_modes_text(payload: dict[str, object]) -> str:
    formal_mode = payload["formal_mode"]
    manual_mode = payload["manual_debug_mode"]
    return (
        "Formal use:\n"
        f"- {formal_mode['description']}\n"
        f"- Command 1: {formal_mode['startup'][0]}\n"
        f"- Command 2: {formal_mode['startup'][1]}\n"
        "Manual debug:\n"
        f"- {manual_mode['description']}\n"
        f"- Command 1: {manual_mode['startup'][0]}\n"
        f"- Command 2: {manual_mode['startup'][1]}\n"
        f"Switch rule: {payload['switch_rule']}"
    )
