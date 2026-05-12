# AGENTS.md

Repo-specific guidance for OpenCode sessions working on `paper-reading-agent`.

## Runtime & Build

- **Python**: Must use `/home/crw/miniconda3/bin/python3` (3.13). System `python3` is 3.14 (linuxbrew) and will not have the package installed.
- **CLI binary**: `/home/crw/miniconda3/bin/paper-reader`
- **Install**: `/home/crw/miniconda3/bin/pip install -e /home/crw/Code/paper-reading-agent`
- **Build backend**: hatchling with `src/` layout — package is `src/paper_reading_agent`, NOT `paper_reading_agent` at root.
- **pyproject.toml**: Do NOT add `readme = "README.md"` — it caused install failures when the file didn't exist at install time.

## Verify Commands

```bash
/home/crw/miniconda3/bin/python3 -c "from paper_reading_agent.pipeline import Pipeline; print('OK')"
/home/crw/miniconda3/bin/paper-reader --help
```

## Lint & Test

- **Linter**: ruff, line-length 100, target py311, rules `E,F,I,N,W,UP`
- **Test runner**: pytest with `asyncio_mode = auto`, testpaths = `tests/`
- **No tests directory yet** — `tests/` is configured but empty.

## Architecture

Single-package async Python app. All I/O is async (httpx, openai AsyncOpenAI).

```
src/paper_reading_agent/
  cli.py          ← entrypoint (click), commands: read, ping, info, config
  config.py       ← PipelineConfig, ProviderConfig, VisionMode, TOML/env/CLI resolution
  models.py       ← Paper, Section, Figure, PipelineResult (dataclasses)
  llm.py          ← LLMClient: multi-provider routing, vision (api/mcp/skip), ping
  agents.py       ← 4 LLM agents: Summary, Vision, Section, Final
  pipeline.py     ← 6-step orchestration: fetch→parse→summary→vision→sections→final
  fetcher.py      ← arxiv download (LaTeX source preferred, PDF fallback)
  latex_parser.py ← structure + figure extraction from .tex
  pdf_extractor.py← PyMuPDF fallback parser
  markdown.py     ← post-process LLM output: image insertion, header, cleanup
  debug.py        ← DebugLogger: timing, prompt/response save, parsed-paper cache
```

### Key patterns

- **Model references**: `provider_name/model_name` format (e.g. `openai/gpt-4o`, `deepseek/deepseek-chat`). Parsed by `parse_model_ref()` in `config.py`.
- **Provider resolution chain**: explicit in ref → `default_provider` → first configured provider → legacy `OPENAI_API_KEY` env var.
- **Vision fallback chain**: `api` → `mcp` → `skip`, resolved at runtime by `LLMConfig.effective_vision_mode`.
- **Config priority**: CLI args > env vars (`PRA_*`, `OPENAI_API_KEY`) > `~/.paper_reading_agent/config.toml` > defaults.
- **Section skip logic**: sections with `level > 99` (bibliography, acknowledgements) are excluded from summarization.
- **Debug fast-path**: when `--debug` is on, parsed papers are cached as `02_parse.json` in the debug dir; re-runs skip fetch+parse.

### Data flow

```
ArxivFetcher → FetchResult → (LaTeX | PDF parser) → Paper
Paper → SummaryAgent → paper.overall_summary
Paper → VisionAgent (parallel) → figure.description per figure
Paper → SectionAgent (parallel, semaphore=4) → section.summary per section
Paper (with all summaries) → FinalAgent → raw markdown → generate_markdown() → output .md
```

## Known Gotchas

- `config.py` `_apply_env()` had a syntax bug using `]` instead of `)` — if editing this function, be careful with bracket matching.
- `latex_parser.py` resolves `\input{}` and `\include{}` recursively; cycle detection uses a visited set.
- `fetcher.py` normalizes arxiv IDs from URLs (strips `https://arxiv.org/abs/` prefix).
- The `Figure.image_path` can be `None` — always check before file operations.
- `_write_toml()` in `config.py` is a hand-rolled TOML writer (no `tomllib.dump` in stdlib); it handles scalars and nested dicts but not arrays of tables.

## Existing `Agents.md`

The file `Agents.md` (capital A, at repo root) is a design document describing the 4 LLM agents' prompts, inputs, and strategies. It is NOT an OpenCode instruction file. Do not overwrite it with operational guidance.
