"""Tests for what MCP clients see: tool schemas, runtime defaults, client configs, stdio hygiene."""

from __future__ import annotations

import asyncio
import json
import sys
import tomllib

import pytest

pytest.importorskip("mcp")

from mzorbit.catalog import TOOL_CATALOG
from mzorbit.config import MassFlowRuntimeConfig, load_runtime_config
from mzorbit.interfaces import mcp_server
from mzorbit.tools.analysis import apply_tissue_mask


def _schemas(config: MassFlowRuntimeConfig | None = None) -> dict[str, dict]:
    server = mcp_server.build_server(config)
    return {tool.name: tool.inputSchema["properties"] for tool in asyncio.run(server.list_tools())}


def _enum(prop: dict) -> list | None:
    for option in [prop, *prop.get("anyOf", [])]:
        if "enum" in option:
            return option["enum"]
    return None


def test_every_param_reaches_the_client_with_its_description_and_choices() -> None:
    schemas = _schemas()
    assert set(schemas) == {spec.name for spec in TOOL_CATALOG}
    for spec in TOOL_CATALOG:
        for param in spec.params:
            prop = schemas[spec.name][param.name]
            assert prop.get("description") == param.summary, f"{spec.name}.{param.name}"
            if param.choices:
                assert _enum(prop) == list(param.choices), f"{spec.name}.{param.name}"


def test_runtime_config_replaces_tool_defaults(tmp_path) -> None:
    (tmp_path / "massflow.toml").write_text(
        '[agent_tools]\nmax_threads = 3\nbatch_size = 64\ndefault_output_dir = "out"\n', encoding="utf-8"
    )
    config = load_runtime_config(str(tmp_path / "massflow.toml"))
    assert config.agent_tools.default_output_dir == str((tmp_path / "out").resolve())

    schemas = _schemas(config)
    assert schemas["load_imzml"]["max_threads"]["default"] == 3
    assert schemas["finalize_preprocessing"]["batch_size"]["default"] == 64
    assert schemas["render_tic_image"]["output_dir"]["default"] == config.agent_tools.default_output_dir
    assert "default" not in schemas["load_imzml"]["imzml_path"]  # required params stay required


def test_client_configs_use_this_interpreter_and_a_long_tool_timeout() -> None:
    opencode = json.loads(mcp_server.render_client_config("opencode"))["mcp"]["mzorbit"]
    assert opencode["type"] == "local"
    assert opencode["command"][0] == sys.executable
    assert opencode["timeout"] == mcp_server.TOOL_TIMEOUT_SECONDS * 1000

    claude = json.loads(mcp_server.render_client_config("claude", config_path="/x/massflow.toml"))
    assert claude["mcpServers"]["mzorbit"]["args"][-2:] == ["--config", "/x/massflow.toml"]

    codex = tomllib.loads(mcp_server.render_client_config("codex"))["mcp_servers"]["mzorbit"]
    assert codex["command"] == sys.executable
    assert codex["tool_timeout_sec"] == mcp_server.TOOL_TIMEOUT_SECONDS


def test_stdio_server_sends_massflow_logs_to_stderr(monkeypatch) -> None:
    monkeypatch.setenv("MASSFLOW_LOG_STREAM", "")  # registered, so main()'s value is undone afterwards
    monkeypatch.delenv("MASSFLOW_LOG_STREAM")
    monkeypatch.setattr(sys, "argv", ["mzorbit-mcp-server", "--transport", "stdio"])
    monkeypatch.setattr(mcp_server, "build_server", lambda *a, **k: type("S", (), {"run": lambda *a, **k: None})())

    assert mcp_server.main() == 0

    from massflow.tools.logger import console_stream

    assert console_stream() is sys.stderr


def test_apply_tissue_mask_never_overwrites_its_input(tmp_path) -> None:
    imzml = tmp_path / "a.imzML"
    imzml.write_text("<mzML/>")
    (tmp_path / "a.ibd").write_bytes(b"\0")

    result = apply_tissue_mask(
        str(imzml), result_path=str(tmp_path / "missing.npz"), output_path=str(imzml), mode="remove_clusters"
    )

    assert result.ok is False and "overwrite the input" in result.message
    assert imzml.read_text() == "<mzML/>"
