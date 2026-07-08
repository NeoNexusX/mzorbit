# mzorbit

The **MassFlow tool-wrapper layer**. mzorbit is a thin MCP server: it wraps
[MassFlow](../) functions as agent-facing tools and exposes them over the
[Model Context Protocol](https://modelcontextprotocol.io/) so MCP clients
(Claude Code, Cursor, …) can drive MassFlow.

mzorbit contains no analysis logic of its own — every tool is a wrapper around a
MassFlow function.

## Relationship to massflow

`mzorbit` **depends on** `massflow`. The core `massflow` package is a pure MSI
framework and is unaware of the agent layer; this package only wraps it.

```
mzorbit  ──wraps──▶  massflow (core MSI framework)
```

Both packages are co-managed as a **uv workspace** rooted at the repo root.

## Available tools

| Tool | Wraps | Description |
|---|---|---|
| `load_imzml` | `MSDataManagerImzML` | Read an imzML dataset and return its parsed metadata grouped by category. |

### `load_imzml`

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `imzml_path` | `str` | — | Path to the target `.imzML` file. |
| `max_threads` | `int` | `8` | Maximum worker threads for MassFlow. |
| `refresh` | `bool` | `False` | Ignore the cached sidecar and re-parse the imzML. |
| `output_dir` | `str \| None` | `None` | When set, the result envelope is also written there as JSON. |

**Metadata sidecar cache** — the first load writes the categorized metadata to a
`<base>.metadata.json` file next to the imzML. Later loads read it back directly
(so the imzML is parsed only once) as long as the source `.imzML`/`.ibd` are
unchanged; `metrics.cache` reports `"hit"` or `"miss"`. Pass `refresh=True` to
force a re-parse.

**Returns** — a `ToolResult` whose `details.metadata` groups the parsed imzML
metadata into categories. MassFlow's own section grouping
(`MetaDataBase.get_section`) does the categorization, so mzorbit stays a thin
wrapper. Example:

```json
{
  "ok": true,
  "tool_name": "load_imzml",
  "message": "Loaded imzML dataset and extracted metadata by category.",
  "details": {
    "metadata": {
      "file_description":       { "processed": true },
      "spectrum_representation": { "profile_spectrum": true, "ms1_spectrum": true },
      "scan_settings": {
        "max_count_of_pixels_x": 238,
        "max_count_of_pixels_y": 372,
        "pixel_size_x": 20.0,
        "pixel_size_y": 20.0,
        "scan_pattern": "flyback",
        "scan_type": "horizontal_line",
        "scan_direction": "top_down",
        "line_scan_direction": "line_left_right"
      },
      "general": { "name": "imzML_data", "contact_name": "MassFlow", "version": 1.0 }
    }
  }
}
```

Categories with no populated fields are omitted, and array-valued fields (such
as the computed pixel mask) are excluded.

---

## Project structure

```
mzorbit/
├── src/mzorbit/
│   ├── catalog.py            # Single source of truth for tool contracts
│   ├── config.py             # massflow.toml loader
│   ├── result.py             # ToolResult envelope + JSON-safe serialization
│   ├── cache.py              # <base>.metadata.json sidecar cache
│   ├── imzml.py              # load_imzml — direct MSDataManagerImzML wrapper
│   └── interfaces/           # MCP server, argument parsing
├── tests/
└── pyproject.toml
```

Adding a new tool means: write a thin MassFlow wrapper module, then register it
in `catalog.py`. The MCP server picks it up automatically.

---

## Development setup

This package lives inside a **uv workspace**. All commands below are run from the
**repo root** (`MassFlow/`).

```bash
# install uv (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# sync the workspace
uv sync
uv sync --extra mcp   # add MCP server support

# run tests
uv run --package mzorbit pytest mzorbit/tests/ -v
```

---

## MCP server

The MCP server exposes the catalog tools over stdio. MCP clients call the tools
autonomously — the agent decides which tool to invoke and with what parameters.

```
Claude Code / Cursor / …
       │  MCP protocol (stdio)
       ▼
mzorbit-mcp-server  (FastMCP)
       │  registers catalog-defined tools
       ▼
   massflow core  (data loading)
```

### Claude Code

Project-level config lives in **`.mcp.json`** at the repo root.

**Step 1** — generate the snippet with the correct Python path:

```bash
uv run mzorbit-mcp-server --print-claude-config
```

**Step 2** — save the output to `.mcp.json` at the repo root:

```json
{
  "mcpServers": {
    "mzorbit": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "mzorbit.interfaces.mcp_server"]
    }
  }
}
```

**Step 3** — open Claude Code from the repo root. It reads `.mcp.json`
automatically, starts the server over stdio, and the tools become available.

> Do **not** start the server manually — Claude Code manages the process
> lifecycle.

### Debug mode (HTTP transport)

For inspecting tool calls without a full MCP client:

```bash
uv run mzorbit-mcp-server --transport streamable-http --host 127.0.0.1 --port 8000
```

### Runtime configuration (optional)

Create `massflow.toml` in the working directory to fix defaults without
command-line flags:

```toml
[agent_tools]
max_threads = 8
default_output_dir = "./output"

[mcp_server]
transport = "stdio"          # stdio | streamable-http | sse
host = "127.0.0.1"
port = 8000
```

Config path is also resolved from the `MASSFLOW_CONFIG` environment variable.
