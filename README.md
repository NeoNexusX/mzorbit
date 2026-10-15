# mzorbit

The **MassFlow agent layer**. mzorbit is an MCP server that exposes
[MassFlow](../) to agents over the
[Model Context Protocol](https://modelcontextprotocol.io/) so MCP clients
(Claude Code, opencode, Cursor, …) can evaluate, preprocess and analyze mass
spectrometry imaging (MSI) data.

Tools measure, preview and execute; the agent decides. Each tool returns a
`ToolResult` with the numbers needed for a decision (`details`), images
(`artifacts`, inlined over MCP), automatic repairs (`warnings`), and on failure
a concrete next step (`details.recovery`). The judgment layer lives in three
skills in the MassFlow repo (see [Skills](#skills)).

## Relationship to massflow

`mzorbit` **depends on** `massflow` (≥ 0.1.2, the `dev` line with adduct
filtering). The core `massflow` package is a pure MSI framework and is unaware
of the agent layer.

```
mzorbit  ──wraps──▶  massflow (core MSI framework)
```

Both packages are co-managed as a **uv workspace** rooted at the repo root.

## What mzorbit adds on top of MassFlow

- **Data-derived parameters** — the peak sampling (samples per FWHM), bin width
  and analyzer set smoothing/peak-picking windows and isotope/adduct
  tolerances; re-binned profile data (≈ 1 sample per peak) automatically skips
  smoothing and uses bin-sized tolerances.
- **Acquisition facts** — ion polarity from the file's cvParams, the user, the
  processing run that wrote the file, or the file name, in that order of trust.
  MassFlow's writer drops polarity; mzorbit's sidecar (`<base>.metadata.json`)
  carries it, the biometa and the processing history into every output.
- **Robust opening** — tolerant loading of incomplete headers, image size from
  coordinates, dot-free links for dotted names, inferred spectrum type for
  contradictory flags, clear diagnostics for missing/empty `.ibd` files.
- **Safe execution** — MassFlow's step order enforced, unknown or misplaced
  steps rejected before running, no overwriting of inputs, one automatic retry
  with a smaller batch on stalls/out-of-memory, output summary after each run.
- **Previews for every decision** — baseline, smoothing, normalization, peak
  picking, adduct filter, statistical peak filter, and tissue masks.

## Tools

| Group | Tool | Purpose |
|---|---|---|
| Intake | `load_imzml` | Metadata by category, acquisition facts, files, processing history |
| | `set_acquisition` | Record user-confirmed polarity / analyzer / ion source |
| | `get_biometa` / `set_biometa` | Organism, organism part, condition |
| Evaluation | `profile_spatial` | Geometry, occupancy, fill, duplicates, z levels, flags |
| | `profile_mass_axis` | Range, sortedness, empty spectra, peak sampling, derived tolerances, flags |
| | `render_tic_image` | TIC image + striping / edge / dropout / hot-pixel metrics |
| | `render_ion_images` | Ion images with data-derived integration window, hot-spot clipping |
| | `render_spectrum` | One pixel (line or stem), optional overlay of a second dataset at the same x/y |
| Preprocessing | `plan_preprocessing` | Full chain with derived params; auto / verify / user decisions |
| | `try_step` | Sample-based verification of baseline/smoothing; `auto_tune` |
| | `preview_baseline`, `preview_noise_reduction`, `compare_normalization`, `preview_peak_pick` | Visual + numeric evidence for each decision |
| | `preview_adduct_filter`, `preview_peak_filter` | Peak-list filter previews on aligned data |
| | `finalize_preprocessing` | Run accepted steps on the whole dataset; provenance |
| Segmentation | `run_umap_clustering` | UMAP + KMeans with cluster layout and background suggestion |
| | `preview_tissue_mask` / `apply_tissue_mask` | Off-tissue background removal |
| Export | `export_dataset` | Ion-image Zarr/HDF5/binary or spectra Zarr with TIC/RMS/mean spectrum |
| Downstream | `cluster_marker_ions`, `score_ion_structure`, `search_pubmed`, `resolve_compound_mass`, `annotate_adducts` | Interpretation support |

`catalog.py` is the single source of truth for tool names, parameters and
descriptions; the MCP server registers it automatically.

## Skills

The tools stay neutral; three skills in the MassFlow repo (`.claude/skills/`)
decide how to use them. Each covers one user intent, and they hand off through
the dataset's sidecar: a later stage starts with `load_imzml` on the file the
previous stage wrote.

| Skill | Use it for | Writes data |
|---|---|---|
| `msi-dataset-evaluation` | QC of a raw or processed imzML, ending in Proceed / Proceed with caveats / Hold; review of a processed output against its input | No (sidecar facts only) |
| `msi-preprocessing` | Plan, preview and run preprocessing, guided or hands-off; peak-list filters, tissue mask, export | Yes: a new imzML with provenance |
| `msi-spatial-analysis` | Segmentation, marker ions, targeted and literature-driven compound searches on aligned data | No |

Each layer carries one kind of information, so they cannot contradict each
other: the MCP server instructions hold the stage map and the rules every
client needs; each tool result says how to read that result (`guidance`,
`user_question`, `details.recovery`); the skills hold the workflows and
decision policies; their `references/` hold the domain knowledge.

Example prompts (Chinese requests trigger the same skills):

> Evaluate `<dataset>.imzML`: is it fit for lipid imaging?

> Preprocess `<dataset>.imzML` for clustering. Ask only when a decision is
> needed, and report applied and skipped steps, parameters, retries, outputs,
> before/after changes and unresolved issues.

> Find the spatially distinct regions in `<dataset>_aligned.imzML` and the
> ions that mark them.

> Which lipids reported in the literature for PM2.5 exposure are detectable
> in `<dataset>_aligned.imzML`, and where?

## Project structure

```
mzorbit/
├── src/mzorbit/
│   ├── catalog.py               # tool contracts (names, params, descriptions)
│   ├── core/
│   │   ├── dataset.py           # robust open_dataset, spectrum_type_of
│   │   ├── acquisition.py       # polarity/analyzer/source, peak sampling, recommendations
│   │   ├── cache.py             # sidecar: metadata, biometa, acquisition, processing
│   │   ├── recovery.py          # failures with recovery hints
│   │   └── result.py            # ToolResult envelope
│   ├── analysis/                # spatial, mass axis, TIC quality, clusters, annotation
│   ├── preprocessing/
│   │   ├── planning/            # planner, facts, executor, verify, suggest
│   │   ├── *_preview.py         # baseline, noise, normalization, peak pick, adduct, peak filter
│   │   └── tissue_mask.py       # cluster layout, background suggestion, masks
│   ├── tools/                   # agent-facing tool functions
│   └── interfaces/              # MCP server, argument parsing
└── tests/
```

Adding a tool: write the tool function in `tools/`, register it in
`catalog.py`; the MCP server picks it up.

---

## Development setup

This package lives inside a **uv workspace**. All commands below are run from the
**repo root** (`MassFlow/`).

```bash
# install uv (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# sync the workspace: both packages plus MCP support
# (a plain `uv sync` installs only massflow and removes mzorbit from .venv)
uv sync --all-packages --extra mcp

# run tests
uv run --package mzorbit pytest mzorbit/tests/ -v
```

---

## MCP server

The MCP server exposes the catalog tools over stdio. MCP clients call the tools
autonomously — the agent decides which tool to invoke and with what parameters.

```
opencode / Claude Code / Codex / …
       │  MCP protocol (stdio)
       ▼
mzorbit-mcp-server  (FastMCP)
       │  registers catalog-defined tools
       ▼
   massflow core  (data loading)
```

Each parameter's `summary` and `choices` in `catalog.py` reach the client as the
JSON-schema `description` and `enum`. Under stdio, stdout is the protocol
channel, so the server sets `MASSFLOW_LOG_STREAM=stderr` and MassFlow logs to
stderr.

### Client configuration

Generate the snippet for your client from the repo root; it points at this
environment's Python by absolute path and sets a 30-minute tool-call timeout
(clients otherwise cut calls at the MCP SDK's 60 s, which a full-dataset
`finalize_preprocessing` exceeds):

```bash
uv run mzorbit-mcp-server --print-config opencode   # → opencode.json (repo root or ~/.config/opencode/)
uv run mzorbit-mcp-server --print-config claude     # → .mcp.json at the repo root
uv run mzorbit-mcp-server --print-config codex      # → .codex/config.toml
```

The opencode output looks like this:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "mzorbit": {
      "type": "local",
      "command": ["/absolute/path/to/MassFlow/.venv/bin/python", "-m", "mzorbit.interfaces.mcp_server"],
      "enabled": true,
      "timeout": 1800000
    }
  }
}
```

The client starts and stops the server itself; do **not** start it manually.
Step-by-step setup for opencode, including the skills, is in
[docs/en/agent_setup.md](../docs/en/agent_setup.md) ([中文](../docs/zh/agent_setup.md)).

### Debug mode (HTTP transport)

For inspecting tool calls without a full MCP client:

```bash
uv run mzorbit-mcp-server --transport streamable-http --host 127.0.0.1 --port 8000
```

### Runtime configuration (optional)

Create `massflow.toml` in the server's working directory (or pass `--config`,
or set `MASSFLOW_CONFIG`) to change the tool defaults clients see:

```toml
[agent_tools]
max_threads = 8                  # default max_threads of every tool
batch_size = 256                 # default batch_size of finalize / mask / export
default_output_dir = "./output"  # default output_dir; relative to this file

[mcp_server]
transport = "stdio"          # stdio | streamable-http | sse
host = "127.0.0.1"
port = 8000
```

When a `massflow.toml` is found, `--print-config` adds `--config <its path>` to
the generated command, so the client-started server uses the same file.
