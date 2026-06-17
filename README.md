# mzorbit

The agent layer for [MassFlow](../). It packages everything an LLM agent needs to drive MassFlow:

- **`ToolResult`** — the standard result envelope returned by every tool.
- **Biological / chemical annotation** — metadata schemas, a local chemical library loader, and an adduct-aware m/z annotation engine.
- **Evidence & conclusion** — aggregate QC, biological, and chemical evidence into an integrated, conservative conclusion.
- **imzML bridge tools** — `load_imzml`, `dataset_qc_summary`, `run_preprocessing`, `build_spatial_preview`, `apply_spatial_png_mask`, the end-to-end `analyze_imzml_end_to_end` workflow, and validation.
- **MCP server** — exposes the stable tools over the Model Context Protocol so MCP clients (Claude Code, Cursor, …) can call them.

## Relationship to massflow

`mzorbit` **depends on** `massflow`. The core `massflow` package is a pure MSI framework and is unaware of the agent layer; this package builds on top of it for data loading and preprocessing.

```
mzorbit  ──depends on──▶  massflow (core MSI framework)
```

Both packages are co-managed as a **uv workspace** rooted at the repo root.

---

## Project structure

```
mzorbit/
├── src/mzorbit/
│   ├── catalog.py           # Single source of truth for tool contracts
│   ├── config.py            # massflow.toml loader
│   ├── models/              # ToolResult and metadata/chemical DTOs
│   ├── core/                # Pure logic; no MassFlow imports or file IO
│   ├── data/                # MassFlow/file/image IO adapters
│   ├── tools/               # Thin atomic tool functions
│   │   ├── load.py          # load_imzml
│   │   ├── qc.py            # dataset_qc_summary
│   │   ├── preprocess.py    # run_preprocessing
│   │   ├── spatial.py       # build_spatial_preview
│   │   ├── mask.py          # apply_spatial_png_mask
│   │   └── recommend.py     # recommend_preprocessing_plan
│   ├── workflows/           # End-to-end pipeline + validation
│   └── interfaces/          # CLI, MCP server, diagnostics
├── tests/
└── pyproject.toml
```

---

## Development setup

This package lives inside a **uv workspace**. All commands below are run from the **repo root** (`MassFlow/`).

### 1. Install uv

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Sync the workspace

```bash
# from MassFlow/ (repo root)
uv sync
uv sync --extra mcp   # add MCP server support
```

### 3. Run tests

```bash
uv run --package mzorbit pytest mzorbit/tests/
uv run --package mzorbit pytest mzorbit/tests/ -v
```

---

## MCP server

The MCP server exposes the stable agent tools over the [Model Context Protocol](https://modelcontextprotocol.io/). MCP clients (Claude Code, OpenCode, Codex, …) call the tools autonomously — the agent decides which tool to invoke and with what parameters.

### How it works

```
Claude Code / OpenCode / Codex
       │  MCP protocol (stdio)
       ▼
mzorbit-mcp-server  (FastMCP)
       │  registers catalog-defined tools
       ▼
 ensure_dataset_metadata → save_dataset_metadata
 → load_imzml → dataset_qc_summary → recommend_preprocessing_plan
 → run_preprocessing → build_spatial_preview → apply_spatial_png_mask
 → analyze_imzml_end_to_end → validate_integrated_conclusion
       │
       ▼
   massflow core  (data loading, preprocessing)
```

The end-to-end tool (`analyze_imzml_end_to_end`) runs all stages in sequence:

```
1. load_imzml              ← read .imzML header + coordinate index
2. dataset_qc_summary      ← sample spectra, compute TIC / SNR / peak counts
3. recommend_preprocess    ← derive preprocessing plan from QC evidence
4. run_preprocessing       ← execute pipeline, write processed .imzML
5. annotate_mz             ← match top m/z values against local chemical library
6. build_integrated_conclusion  ← unify evidence → verdict + confidence
```

Each stage returns a `ToolResult` saved to `--output-dir`.

> All MCP configurations below are **project-level** — the config file lives inside the MassFlow repo root and is committed alongside the code. Do not write these into your global user config.

---

### Claude Code

Project-level config file: **`.mcp.json`** at the repo root.

**Step 1** — generate the snippet with the correct Python path:

```bash
uv run mzorbit-mcp-server --print-claude-config
```

**Step 2** — save the output to `.mcp.json` at the repo root:

```json
{
  "mcpServers": {
    "massflow": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "mzorbit.interfaces.mcp.server"]
    }
  }
}
```

**Step 3** — open Claude Code from the repo root. It reads `.mcp.json` automatically, starts the server over stdio, and all tools become available.

> Do **not** start the server manually — Claude Code manages the process lifecycle.

---

### OpenCode

Project-level config file: **`opencode.json`** at the repo root.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "massflow": {
      "type": "local",
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "mzorbit.interfaces.mcp.server"]
    }
  }
}
```

Open OpenCode from the repo root — it picks up `opencode.json` automatically.

---

### Codex (OpenAI Codex CLI)

Project-level config file: **`codex.json`** at the repo root.

```json
{
  "mcpServers": {
    "massflow": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "mzorbit.interfaces.mcp.server"]
    }
  }
}
```

Run Codex from the repo root — it reads `codex.json` automatically.

---

### Getting the correct Python path

All three configs need the Python interpreter from the uv workspace virtualenv, not the system Python. Run this to get the absolute path:

```bash
uv run which python
```

Paste that path as the `command` value in your config file.

---

### Debug mode (HTTP transport)

For inspecting tool calls without a full MCP client:

```bash
uv run mzorbit-mcp-server --transport streamable-http --host 127.0.0.1 --port 8000
```

---

### Available tools

| Tool | Description |
|---|---|
| `ensure_dataset_metadata` | Inspect sidecar and imzML metadata, report missing user fields |
| `save_dataset_metadata` | Validate and persist biological/user instrument metadata sidecars |
| `load_imzml` | Read .imzML header, coordinate index, and optional biological metadata |
| `dataset_qc_summary` | Sample spectra and return TIC, SNR, peak count QC metrics |
| `recommend_preprocessing_plan` | Derive a preprocessing plan from QC evidence |
| `run_preprocessing` | Execute the preprocessing pipeline, write processed .imzML |
| `build_spatial_preview` | Generate TIC and base-peak spatial PNG images |
| `apply_spatial_png_mask` | Apply a PNG mask to filter imzML pixel coordinates |
| `analyze_imzml_end_to_end` | Full workflow: load → QC → preprocess → annotate → conclude |
| `validate_integrated_conclusion` | Compare integrated conclusion against a statistical baseline |

### Runtime configuration (optional)

Create `massflow.toml` in the working directory to fix defaults without command-line flags:

```toml
[agent_tools]
max_threads = 8
qc_sample_size = 16
preprocess_qc_sample_size = 12
noise_method = "sd"          # sd | mad | quantile | diff
batch_size = 256
default_output_dir = "./output"

[mcp_server]
transport = "stdio"          # stdio | streamable-http | sse
host = "127.0.0.1"
port = 8000
```

Config path is also resolved from the `MASSFLOW_CONFIG` environment variable.

---

## Biological metadata schema

Metadata must use the **grouped JSON schema** (flat/legacy schemas are rejected):

```json
{
  "sample": {
    "sample_id": "Sample-001",
    "organism": "Mus musculus",
    "organism_part": "brain",
    "tissue_region": "cortex",
    "sample_type": "fresh frozen",
    "condition": "control",
    "group_label": "group-a"
  },
  "experiment": {
    "polarity": "POS",
    "ionisation_source": "MALDI",
    "analyzer": "TOF"
  },
  "preparation": {
    "prep_method": "MALDI matrix spray",
    "sample_stabilization": "fresh_frozen"
  },
  "acquisition": {
    "pixel_size_x_um": 50,
    "pixel_size_y_um": 75
  },
  "binding": {
    "imzml_file_name": "sample.imzML"
  }
}
```

Get a blank template:

```python
from mzorbit.core.biology import build_biological_metadata_template
import json
print(json.dumps(build_biological_metadata_template(), indent=2))
```

Keys not recognized by the schema are preserved verbatim in `BiologicalMetadata.additional_fields`.
