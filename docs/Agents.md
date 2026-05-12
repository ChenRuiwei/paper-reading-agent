# Agents

This document describes the four LLM-powered agents in the pipeline, their responsibilities, inputs, outputs, and prompt strategies.

## Overview

All agents share a common interface pattern: they receive an `LLMClient` and a model reference string at construction, and expose an async `run()` method. Each agent call is tracked with a `debug_label` that maps to a step directory when debug mode is on.

```
                 ┌──────────────────────────────────────────┐
                 │              Pipeline                     │
                 │                                          │
  Paper ────────▶│  SummaryAgent ──▶ overall_summary        │
                 │                                          │
                 │  VisionAgent ───▶ figure.descriptions     │──▶ FinalAgent ──▶ markdown
                 │     (parallel)                            │
                 │                                          │
                 │  SectionAgent ──▶ section.summaries       │
                 │     (parallel, rate-limited)              │
                 └──────────────────────────────────────────┘
```

---

## SummaryAgent

**Purpose**: Generate a high-level overview of the entire paper.

**Model**: `summary_model` (configurable, e.g. `openai/gpt-4o`)

**Debug label**: `03_summary`

### Input

| Field | Source | Description |
|-------|--------|-------------|
| `paper.title` | Parser | Paper title |
| `paper.authors` | Parser | Author list |
| `paper.abstract` | Parser | Full abstract text |
| `paper.toc` | Parser | Table of contents (indented text) |
| Content highlights | Derived | First 500 chars of each level ≤ 2 section |

### Output

A 3–5 paragraph structured summary covering:
1. **Problem** — what the paper addresses
2. **Approach** — key idea or methodology
3. **Key Contributions** — main claims
4. **Results** — most important findings

### Prompt Strategy

The system prompt instructs the model to write in a concise, technical style suitable for researchers. The user prompt provides the full abstract, TOC for structural context, and content highlights (truncated section intros) so the model can ground its summary in actual content rather than just the abstract.

The summary is stored as `paper.overall_summary` and used as context by both `SectionAgent` and `FinalAgent`.

---

## VisionAgent

**Purpose**: Generate text descriptions of figures for readers who cannot see the images.

**Model**: `vision_model` (only used in `api` mode; e.g. `openai/gpt-4o`)

**Debug label**: `04_vision/fig_<id>` (one per figure)

### Modes

| Mode | Mechanism | Fallback |
|------|-----------|----------|
| `api` | Sends image (base64) + prompt to a multimodal model via OpenAI-compatible chat completions API | → `mcp` if no vision provider → `skip` |
| `mcp` | Sends JSON-RPC `tools/call` to an MCP server with `image_path`, `prompt`, and `caption` | → `api` if no MCP server → `skip` |
| `skip` | Uses caption-only fallback: `[Image not described (vision_mode=skip)] Caption: ...` | — |

### Input

| Field | Source | Description |
|-------|--------|-------------|
| `figure.image_path` | Parser | Local path to the image file |
| `figure.caption` | Parser | LaTeX caption text |
| `VISION_PROMPT` | Hardcoded | Structured description instructions |

### Output

A detailed description covering:
1. **Type** — architecture diagram, plot, table, schematic, flowchart, etc.
2. **Key Elements** — main visual elements and relationships
3. **Data/Trends** — key data trends and comparisons (for plots)
4. **Labels** — important labels, axes, annotations
5. **Significance** — contribution to the paper's argument

### Prompt Strategy

A single hardcoded `VISION_PROMPT` is used for all figures. In API mode, the image is sent as a base64-encoded `image_url` content block alongside the text prompt. In MCP mode, the prompt and image path are passed as arguments to the MCP tool call.

### Fallback Behavior

When a figure's image file is missing or the description call fails, the agent falls back to a caption-only format:

```
[Image not described (<reason>)]
Caption: <caption text>
```

This ensures the pipeline never crashes due to vision failures — figures always get at least a caption.

---

## SectionAgent

**Purpose**: Generate a focused summary of each section in the context of the overall paper.

**Model**: `section_model` (configurable, typically a cheaper/faster model than summary, e.g. `deepseek/deepseek-chat`)

**Debug label**: `05_sections/sec_<id>` (one per section)

### Input

| Field | Source | Description |
|-------|--------|-------------|
| `paper.title` | Parser | Paper title |
| `paper.overall_summary` | SummaryAgent | Overall summary for context |
| `paper.toc` | Parser | Table of contents |
| `section.number` | Parser | Section number (e.g. "2.1") |
| `section.title` | Parser | Section title |
| `section.content` | Parser | Cleaned section text |
| Section figures | VisionAgent | Inline figure descriptions (caption + description) |

### Output

A 2–4 paragraph summary that:
- Explains key ideas and arguments in this section
- Connects the section to the paper's overall narrative
- Highlights important definitions, theorems, or results
- Notes figures and their significance (descriptions provided inline)

### Prompt Strategy

The system prompt emphasizes contextual summarization — the model sees the overall summary and TOC before the section content. This prevents the common failure mode where a section summary is technically accurate but disconnected from the paper's broader argument.

Figure descriptions are injected inline into the section content using `[Figure: fig:xxx] Caption: ... Description: ...` blocks, so the model can reference visual elements naturally.

### Concurrency

Sections are processed in parallel with a semaphore (`max_concurrent_sections`, default 4) to avoid overwhelming rate limits. Sections with `level > 99` (bibliography, acknowledgements) are skipped.

---

## FinalAgent

**Purpose**: Assemble all intermediate outputs into a single coherent markdown document.

**Model**: `final_model` (configurable, e.g. `openai/gpt-4o`)

**Debug label**: `06_final`

### Input

| Field | Source | Description |
|-------|--------|-------------|
| Paper metadata | Parser | Title, authors, arxiv ID, abstract |
| `paper.overall_summary` | SummaryAgent | Overall paper summary |
| Section summaries | SectionAgent | Per-section summaries with heading levels |
| Figure descriptions | VisionAgent | Per-figure descriptions with captions |

### Output

A complete, self-contained markdown document that:
- Starts with title, authors, and abstract
- Includes the overall summary
- Presents each section's summary with appropriate heading levels
- Inserts figure descriptions at relevant locations
- Adds a "Key Takeaways" section at the end
- Does NOT fabricate content beyond what the intermediate outputs support

### Prompt Strategy

The system prompt acts as an editor — it receives structured input (metadata, summary, section summaries, figure descriptions) and is instructed to produce a well-formatted markdown document. The key constraint is fidelity: the model must not invent content that isn't supported by the provided summaries.

Section summaries are formatted with heading levels matching their original section hierarchy. Figure descriptions are presented as labeled blocks that the post-processor (`markdown.py`) can match against for image insertion.

### Post-Processing

The raw markdown from `FinalAgent` goes through `generate_markdown()` which:
1. Inserts actual `![...](...)` image references where figures are mentioned
2. Adds a metadata header (title, authors, arxiv link)
3. Cleans up formatting artifacts (excess blank lines, trailing whitespace)
