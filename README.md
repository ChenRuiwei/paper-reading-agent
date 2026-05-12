# Paper Reading Agent

An AI-powered agent that reads academic papers from arxiv, parses their structure, and produces structured markdown summaries using a multi-agent LLM pipeline.

## Features

- **Multi-format input** — fetches LaTeX source (preferred) or falls back to PDF extraction
- **Multi-provider LLM** — route different pipeline stages to different providers (OpenAI, DeepSeek, Ollama, etc.)
- **Vision support** — describe figures via API (multimodal models), MCP servers, or skip with captions only
- **Structured output** — generates clean markdown with metadata header, per-section summaries, and embedded images
- **Debug mode** — save every prompt/response, cache parsed papers, track per-step timing
- **Configurable** — TOML config file, environment variables, or CLI flags (priority: CLI > env > file > defaults)

## Quick Start

```bash
# Install
pip install -e .

# Interactive setup (guided wizard)
paper-reader config init

# Verify connectivity
paper-reader ping

# Read a paper
paper-reader read 2301.01234

# With debug mode
paper-reader read 2301.01234 --debug
```

## Pipeline

The agent runs a 6-step pipeline:

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐
│  1. Fetch    │───▶│  2. Parse    │───▶│ 3. Summary    │
│  arxiv src  │    │  structure   │    │ overall paper │
└─────────────┘    └──────────────┘    └───────┬───────┘
                                               │
                              ┌────────────────┤
                              ▼                ▼
                    ┌──────────────┐  ┌───────────────┐
                    │ 4. Vision    │  │ 5. Sections   │
                    │ describe figs│  │ per-section   │
                    └──────┬───────┘  └───────┬───────┘
                           └────────┬─────────┘
                                    ▼
                          ┌──────────────┐
                          │  6. Final    │
                          │  assemble md │
                          └──────────────┘
```

| Step | Agent | Description | Model |
|------|-------|-------------|-------|
| 1 | — | Fetch LaTeX source (or PDF) from arxiv | — |
| 2 | — | Parse into `Paper` with sections + figures | — |
| 3 | `SummaryAgent` | Generate overall paper summary | `summary_model` |
| 4 | `VisionAgent` | Describe each figure (parallel) | `vision_model` |
| 5 | `SectionAgent` | Summarize each section (parallel, rate-limited) | `section_model` |
| 6 | `FinalAgent` | Assemble everything into markdown | `final_model` |

Steps 3–6 are LLM-powered and can each use a different provider/model.

## Multi-Provider Configuration

Providers are named endpoints with independent `api_key` and `base_url`. Model references use the format `provider_name/model_name`.

### Config File (`~/.paper_reading_agent/config.toml`)

```toml
[providers.openai]
api_key = "sk-..."
base_url = "https://api.openai.com/v1"

[providers.deepseek]
api_key = "sk-..."
base_url = "https://api.deepseek.com/v1"

[providers.ollama]
api_key = "dummy"
base_url = "http://localhost:11434/v1"

[llm]
default_provider = "openai"
summary_model = "openai/gpt-4o"
section_model = "deepseek/deepseek-chat"
final_model = "openai/gpt-4o"
vision_model = "openai/gpt-4o"
vision_mode = "api"
temperature = 0.3
max_tokens = 4096
max_concurrent_sections = 4

[mcp]
server_url = ""
tool_name = "describe_image"
timeout = 120

[fetcher]
cache_dir = "~/.paper_reading_agent/cache"
timeout = 60
prefer_latex = true

[pipeline]
output_dir = "./output"
include_images = true
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Legacy: creates a "default" provider |
| `PRA_PROVIDER_<NAME>_API_KEY` | API key for provider `<name>` (e.g. `PRA_PROVIDER_DEEPSEEK_API_KEY`) |
| `PRA_PROVIDER_<NAME>_BASE_URL` | Base URL for provider `<name>` |
| `PRA_TEXT_MODEL` | Override summary/section/final model names |
| `PRA_TEXT_BASE_URL` | Override default provider base URL |
| `PRA_VISION_MODEL` | Override vision model |
| `PRA_VISION_MODE` | `api`, `mcp`, or `skip` |
| `PRA_MCP_SERVER_URL` | MCP server URL |
| `PRA_MCP_TOOL_NAME` | MCP tool name (default: `describe_image`) |
| `PRA_MAX_CONCURRENT` | Max concurrent section tasks |
| `PRA_OUTPUT_DIR` | Output directory |
| `PRA_CACHE_DIR` | Cache directory |
| `PRA_DEBUG` | Enable debug mode (`true`/`1`/`yes`) |
| `PRA_DEBUG_DIR` | Debug output directory |

## Vision Mode

Figures can be described in three ways, with automatic fallback:

| Mode | How | Fallback |
|------|-----|----------|
| `api` | Multimodal model via OpenAI-compatible API | → `mcp` if no vision provider → `skip` |
| `mcp` | External MCP server (JSON-RPC `tools/call`) | → `api` if no MCP server → `skip` |
| `skip` | Captions only, no image understanding | — |

When a fallback occurs, a warning is logged.

## CLI Reference

### `paper-reader read ARXIV_ID`

Read and summarize an arxiv paper.

```bash
paper-reader read 2301.01234
paper-reader read 2301.01234 --summary-model openai/gpt-4o --section-model deepseek/deepseek-chat
paper-reader read https://arxiv.org/abs/2301.01234
paper-reader read 2301.01234 --no-latex --no-images
paper-reader read 2301.01234 --debug --debug-dir ./my-debug
paper-reader read 2301.01234 --vision-mode skip
```

| Option | Description |
|--------|-------------|
| `-o, --output-dir` | Output directory |
| `--summary-model` | Model for overall summary |
| `--section-model` | Model for section summaries |
| `--final-model` | Model for final assembly |
| `--vision-model` | Model for image description |
| `--vision-mode` | `api`, `mcp`, or `skip` |
| `--no-latex` | Skip LaTeX, use PDF |
| `--no-images` | Don't include images in output |
| `--max-concurrent` | Max concurrent section tasks |
| `--debug` | Enable debug mode |
| `--debug-dir` | Debug output directory (default: `./debug`) |

### `paper-reader ping`

Test connectivity to all configured providers and MCP server.

```bash
paper-reader ping          # Quick check
paper-reader ping -v       # Show model list per provider
```

### `paper-reader info ARXIV_ID`

Show paper info (title, authors, sections, figures) without running the full pipeline.

```bash
paper-reader info 2301.01234
```

### `paper-reader config`

Manage persistent configuration.

```bash
paper-reader config init                        # Interactive wizard
paper-reader config set provider.openai.api_key=sk-... default_provider=openai
paper-reader config set summary_model=openai/gpt-4o section_model=deepseek/deepseek-chat
paper-reader config get                         # Show all values (keys masked)
paper-reader config get provider.openai.api_key # Show specific value
paper-reader config path                        # Show config file path
```

Supported config keys for `set`/`get`:

| Key | Section | Description |
|-----|---------|-------------|
| `default_provider` | llm | Default provider name |
| `summary_model` | llm | Model for overall summary |
| `section_model` | llm | Model for section summaries |
| `final_model` | llm | Model for final assembly |
| `vision_model` | llm | Model for image description |
| `vision_mode` | llm | `api`, `mcp`, or `skip` |
| `temperature` | llm | Generation temperature |
| `max_tokens` | llm | Max tokens per response |
| `max_concurrent` | llm | Max concurrent section tasks |
| `mcp_server_url` | mcp | MCP server URL |
| `mcp_tool_name` | mcp | MCP tool name |
| `mcp_timeout` | mcp | MCP timeout (seconds) |
| `cache_dir` | fetcher | Paper cache directory |
| `timeout` | fetcher | Fetch timeout (seconds) |
| `prefer_latex` | fetcher | Prefer LaTeX source |
| `output_dir` | pipeline | Output directory |
| `include_images` | pipeline | Include images in output |

Provider-specific keys: `provider.<name>.api_key`, `provider.<name>.base_url`

## Debug Mode

Enable with `--debug` or `PRA_DEBUG=true`. Produces a full trace under `debug_dir/<arxiv_id>/`:

```
2301.01234/
├── 01_fetch.txt                        # Fetch result info
├── 02_parse.json                       # Cached parsed Paper (JSON)
├── 03_summary/
│   ├── prompt.md                       # System + user prompt, model name
│   └── response.md                     # LLM response
├── 04_vision/
│   ├── fig_architecture_prompt.md      # Per-figure prompt
│   └── fig_architecture_response.md    # Per-figure description
├── 05_sections/
│   ├── sec_intro_prompt.md             # Per-section prompt
│   └── sec_intro_response.md           # Per-section summary
├── 06_final/
│   ├── prompt.md                       # Final assembly prompt
│   └── response.md                     # Raw markdown from LLM
├── timing.json                         # Machine-readable timing data
└── timing.txt                          # Human-readable timing report
```

**Cache fast-path**: On re-run, `02_parse.json` is loaded directly, skipping the fetch + parse steps. This speeds up debugging iteration on prompt/engineering changes.

Timing report example:

```
Step                               Duration   Detail
----------------------------------------------------------------------
01_fetch                             2500ms
02_parse                              120ms
03_summary                            850ms   openai/gpt-4o
04_vision                            3200ms   api
05_sections                          5100ms   8 sections
06_final                              920ms   openai/gpt-4o
----------------------------------------------------------------------
TOTAL                               12.69s
```

## Project Structure

```
src/paper_reading_agent/
├── __init__.py
├── cli.py            # CLI interface (click)
├── config.py         # Multi-provider config, VisionMode, TOML I/O
├── models.py         # Data models (Paper, Section, Figure, PipelineResult)
├── llm.py            # LLM client: multi-provider routing, vision (api/mcp), ping
├── agents.py         # Agent definitions: Summary, Section, Vision, Final
├── pipeline.py       # Pipeline orchestration: 6-step workflow
├── fetcher.py        # Arxiv fetcher: LaTeX source + PDF download
├── latex_parser.py   # LaTeX parser: structure, figures, \input resolution
├── pdf_extractor.py  # PDF fallback extractor (PyMuPDF)
├── markdown.py       # Markdown post-processing + image insertion
└── debug.py          # DebugLogger: timing, prompt/response saving, paper cache
```

## Requirements

- Python 3.11+
- [openai](https://pypi.org/project/openai/) >= 1.0
- [httpx](https://pypi.org/project/httpx/) >= 0.25
- [PyMuPDF](https://pypi.org/project/PyMuPDF/) >= 1.23 (PDF fallback)
- [click](https://pypi.org/project/click/) >= 8.0

## License

MIT
