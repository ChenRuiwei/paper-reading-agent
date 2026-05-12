"""Command-line interface for the paper reading agent."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click

from .config import CONFIG_FILE, PipelineConfig, VisionMode
from .pipeline import Pipeline


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the application."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
def main(verbose: bool) -> None:
    """Paper Reading Agent - AI-powered academic paper summarizer."""
    setup_logging(verbose)


# ======================================================================
# read
# ======================================================================

@main.command()
@click.argument("arxiv_id")
@click.option(
    "-o", "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for generated markdown",
)
@click.option(
    "--text-model",
    default=None,
    help="LLM model for text summarization (default: gpt-4o-mini)",
)
@click.option(
    "--vision-model",
    default=None,
    help="LLM model for image description (default: gpt-4o)",
)
@click.option(
    "--text-base-url",
    default=None,
    help="Base URL for text LLM API (OpenAI-compatible)",
)
@click.option(
    "--vision-base-url",
    default=None,
    help="Base URL for vision LLM API (OpenAI-compatible)",
)
@click.option(
    "--vision-mode",
    type=click.Choice(["api", "mcp", "skip"], case_sensitive=False),
    default=None,
    help="How to handle figure description: api (multimodal LLM), mcp (MCP server tool), "
         "or skip (captions only). Default: api, with auto-fallback.",
)
@click.option(
    "--no-latex",
    is_flag=True,
    help="Skip LaTeX source and go directly to PDF",
)
@click.option(
    "--no-images",
    is_flag=True,
    help="Do not include images in the output",
)
@click.option(
    "--max-concurrent",
    type=int,
    default=None,
    help="Max concurrent section summarization tasks",
)
def read(
    arxiv_id: str,
    output_dir: Path | None,
    text_model: str | None,
    vision_model: str | None,
    text_base_url: str | None,
    vision_base_url: str | None,
    vision_mode: str | None,
    no_latex: bool,
    no_images: bool,
    max_concurrent: int | None,
) -> None:
    """Read and summarize an arxiv paper.

    ARXIV_ID can be an arxiv ID (e.g., 2301.01234) or an arxiv URL.
    """
    config = PipelineConfig.from_env()

    # Apply CLI overrides (highest priority)
    if output_dir:
        config.output_dir = output_dir
    if text_model:
        config.llm.text_model = text_model
    if vision_model:
        config.llm.vision_model = vision_model
    if text_base_url:
        config.llm.text_base_url = text_base_url
    if vision_base_url:
        config.llm.vision_base_url = vision_base_url
    if vision_mode:
        config.llm.vision_mode = VisionMode(vision_mode)
    if no_latex:
        config.fetcher.prefer_latex = False
    if no_images:
        config.include_images = False
    if max_concurrent:
        config.llm.max_concurrent_sections = max_concurrent

    # Validate configuration
    if not config.llm.text_api_key and not config.llm.text_base_url:
        click.echo(
            "Error: No API key configured. Run `paper-reader config set` or "
            "set OPENAI_API_KEY / PRA_TEXT_API_KEY environment variable.",
            err=True,
        )
        sys.exit(1)

    # Report effective vision mode before running
    effective = config.llm.effective_vision_mode
    configured = config.llm.vision_mode
    if effective != configured:
        click.echo(
            f"⚠ Vision mode fallback: {configured.value} → {effective.value}",
            err=True,
        )
        if effective == VisionMode.SKIP:
            click.echo(
                "  No vision model available. Figures will only have captions.\n"
                "  To fix: configure vision_api_key/vision_base_url (api mode),\n"
                "  or mcp_server_url (mcp mode).",
                err=True,
            )
        elif effective == VisionMode.MCP:
            click.echo(
                f"  Using MCP server: {config.llm.mcp.server_url}",
                err=True,
            )
        elif effective == VisionMode.API:
            click.echo(
                "  Using vision API as fallback.",
                err=True,
            )
    else:
        if effective == VisionMode.SKIP:
            click.echo(
                "ℹ Vision mode: skip — figures will have captions only.",
                err=True,
            )
        elif effective == VisionMode.MCP:
            click.echo(
                f"ℹ Vision mode: mcp — using server {config.llm.mcp.server_url}",
                err=True,
            )

    # Run the pipeline
    pipeline = Pipeline(config)

    try:
        result = asyncio.run(pipeline.run(arxiv_id))
    except KeyboardInterrupt:
        click.echo("\nInterrupted.", err=True)
        sys.exit(130)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    if result.output_path:
        click.echo(f"\nDone! Output saved to: {result.output_path}")
    else:
        click.echo("\nDone! Output written to stdout.")


# ======================================================================
# info
# ======================================================================

@main.command()
@click.argument("arxiv_id")
def info(arxiv_id: str) -> None:
    """Show paper info without running the full pipeline.

    ARXIV_ID can be an arxiv ID (e.g., 2301.01234) or an arxiv URL.
    """
    from .fetcher import ArxivFetcher

    config = PipelineConfig.from_env()
    fetcher = ArxivFetcher(config.fetcher)

    async def _info() -> None:
        result = await fetcher.fetch(arxiv_id)

        click.echo(f"Arxiv ID: {result.arxiv_id}")
        click.echo(f"Has LaTeX source: {result.has_latex}")
        click.echo(f"Has PDF: {result.has_pdf}")

        if result.has_latex:
            from .latex_parser import parse_latex
            paper = parse_latex(result.source_dir, result.arxiv_id)
            click.echo(f"\nTitle: {paper.title}")
            click.echo(f"Authors: {', '.join(paper.authors)}")
            click.echo(f"Abstract: {paper.abstract[:200]}...")
            click.echo(f"Sections: {len(paper.sections)}")
            click.echo(f"Figures: {len(paper.figures)}")
            click.echo(f"\nTable of Contents:\n{paper.toc}")

    try:
        asyncio.run(_info())
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


# ======================================================================
# config
# ======================================================================

# Mapping of flat key names → (toml section, field name) for convenience
_KEY_MAP: dict[str, tuple[str, str]] = {
    "text_api_key":     ("llm", "text_api_key"),
    "text_model":       ("llm", "text_model"),
    "text_base_url":    ("llm", "text_base_url"),
    "vision_mode":      ("llm", "vision_mode"),
    "vision_api_key":   ("llm", "vision_api_key"),
    "vision_model":     ("llm", "vision_model"),
    "vision_base_url":  ("llm", "vision_base_url"),
    "mcp_server_url":   ("mcp", "server_url"),
    "mcp_tool_name":    ("mcp", "tool_name"),
    "mcp_timeout":      ("mcp", "timeout"),
    "temperature":      ("llm", "temperature"),
    "max_tokens":       ("llm", "max_tokens"),
    "max_concurrent":   ("llm", "max_concurrent_sections"),
    "cache_dir":        ("fetcher", "cache_dir"),
    "timeout":          ("fetcher", "timeout"),
    "prefer_latex":     ("fetcher", "prefer_latex"),
    "output_dir":       ("pipeline", "output_dir"),
    "include_images":   ("pipeline", "include_images"),
}


@main.group()
def config() -> None:
    """Manage persistent configuration (stored in ~/.paper_reading_agent/config.toml)."""


@config.command(name="set")
@click.argument("key_value", nargs=-1, required=True)
def config_set(key_value: tuple[str, ...]) -> None:
    """Set one or more config values.

    Usage: paper-reader config set KEY=VALUE [KEY=VALUE ...]

    Common keys:
      text_api_key      API key for text model
      text_base_url     Base URL for text model API
      text_model        Text model name
      vision_mode       How to handle figures: api | mcp | skip
      vision_api_key    API key for vision model
      vision_base_url   Base URL for vision model API
      vision_model      Vision model name
      mcp_server_url    URL for MCP vision server
      mcp_tool_name     Tool name on MCP server (default: describe_image)
      output_dir        Default output directory

    Example:
      paper-reader config set text_api_key=sk-xxx text_base_url=https://api.openai.com/v1
      paper-reader config set vision_mode=mcp mcp_server_url=http://localhost:3000
      paper-reader config set vision_mode=skip
    """
    updates: dict[str, dict] = {}

    for item in key_value:
        if "=" not in item:
            click.echo(f"Error: Invalid format '{item}'. Use KEY=VALUE.", err=True)
            sys.exit(1)

        raw_key, value = item.split("=", 1)

        if raw_key not in _KEY_MAP:
            click.echo(
                f"Error: Unknown key '{raw_key}'.\n"
                f"Valid keys: {', '.join(sorted(_KEY_MAP))}",
                err=True,
            )
            sys.exit(1)

        section, field_name = _KEY_MAP[raw_key]

        # Type coercion
        if field_name == "vision_mode":
            # Validate it's a legal value
            try:
                VisionMode(value)
            except ValueError:
                click.echo(
                    f"Error: Invalid vision_mode '{value}'. "
                    f"Must be one of: api, mcp, skip",
                    err=True,
                )
                sys.exit(1)
        elif field_name in ("temperature",):
            value = float(value)
        elif field_name in ("max_tokens", "max_concurrent_sections", "timeout"):
            value = int(value)
        elif field_name in ("prefer_latex", "include_images"):
            value = value.lower() in ("true", "1", "yes")

        updates.setdefault(section, {})[field_name] = value

    PipelineConfig.save_to_file(updates)
    click.echo(f"Config saved to {CONFIG_FILE}")

    # Show the updated values
    for item in key_value:
        raw_key = item.split("=", 1)[0]
        click.echo(f"  {raw_key} = {item.split('=', 1)[1]}")


@config.command(name="get")
@click.argument("key", required=False)
def config_get(key: str | None) -> None:
    """Show config values.

    If KEY is given, show that value only.
    Otherwise show all values (API keys will be masked).
    """
    data = PipelineConfig.load_from_file()
    if not data:
        click.echo(f"No config file found at {CONFIG_FILE}")
        click.echo("Run `paper-reader config set` to create one.")
        return

    if key:
        if key not in _KEY_MAP:
            click.echo(f"Unknown key '{key}'. Valid: {', '.join(sorted(_KEY_MAP))}", err=True)
            sys.exit(1)
        section, field_name = _KEY_MAP[key]
        value = data.get(section, {}).get(field_name, "(not set)")
        click.echo(f"{key} = {value}")
    else:
        # Show all values, masking API keys
        for flat_key, (section, field_name) in sorted(_KEY_MAP.items()):
            value = data.get(section, {}).get(field_name)
            if value is None:
                continue
            # Mask sensitive values
            if "api_key" in field_name and isinstance(value, str) and len(value) > 8:
                value = value[:4] + "..." + value[-4:]
            click.echo(f"{flat_key} = {value}")


@config.command(name="init")
@click.option("--text-api-key", prompt=True, hide_input=True, help="API key for text model")
@click.option("--text-base-url", default="", help="Base URL for text model API (leave empty for OpenAI default)")
@click.option("--text-model", default="gpt-4o-mini", help="Text model name")
@click.option(
    "--vision-mode",
    type=click.Choice(["api", "mcp", "skip"], case_sensitive=False),
    default="api",
    help="How to handle figures: api (multimodal LLM), mcp (MCP server), skip (captions only)",
)
@click.option("--vision-api-key", default="", help="API key for vision model (leave empty to reuse text key)")
@click.option("--vision-base-url", default="", help="Base URL for vision model API")
@click.option("--vision-model", default="gpt-4o", help="Vision model name")
@click.option("--mcp-server-url", default="", help="MCP server URL (for vision_mode=mcp)")
def config_init(
    text_api_key: str,
    text_base_url: str,
    text_model: str,
    vision_mode: str,
    vision_api_key: str,
    vision_base_url: str,
    vision_model: str,
    mcp_server_url: str,
) -> None:
    """Interactively initialize the configuration file.

    Creates ~/.paper_reading_agent/config.toml with your API settings.
    """
    updates: dict[str, dict] = {
        "llm": {
            "text_api_key": text_api_key,
            "text_model": text_model,
            "vision_mode": vision_mode,
        },
    }

    if text_base_url:
        updates["llm"]["text_base_url"] = text_base_url

    if vision_mode == "api":
        # If vision keys/URLs not provided, reuse text config
        updates["llm"]["vision_api_key"] = vision_api_key if vision_api_key else text_api_key
        updates["llm"]["vision_model"] = vision_model
        if vision_base_url:
            updates["llm"]["vision_base_url"] = vision_base_url
        elif text_base_url:
            updates["llm"]["vision_base_url"] = text_base_url
    elif vision_mode == "mcp":
        if mcp_server_url:
            updates["mcp"] = {"server_url": mcp_server_url}
        else:
            click.echo(
                "⚠ vision_mode=mcp but no --mcp-server-url provided. "
                "Set it later with: paper-reader config set mcp_server_url=...",
                err=True,
            )
    elif vision_mode == "skip":
        click.echo(
            "ℹ vision_mode=skip: figures will only have captions, no visual understanding.",
            err=True,
        )

    PipelineConfig.save_to_file(updates)
    click.echo(f"\nConfig saved to {CONFIG_FILE}")
    click.echo("You can now run: paper-reader read <arxiv_id>")


@config.command(name="path")
def config_path() -> None:
    """Show the config file path."""
    click.echo(str(CONFIG_FILE))
    if CONFIG_FILE.exists():
        click.echo("(file exists)")
    else:
        click.echo("(file does not exist yet — run `paper-reader config init` or `config set`)")


if __name__ == "__main__":
    main()
