"""Command-line interface for the paper reading agent."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click

from .config import CONFIG_FILE, Language, PipelineConfig, VisionMode
from .llm import LLMClient, PingResult
from .pipeline import Pipeline


def setup_logging(verbose: bool = False) -> None:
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
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Output directory")
@click.option("--summary-model", default=None, help="Model for overall summary (e.g. openai/gpt-4o)")
@click.option("--section-model", default=None, help="Model for section summaries")
@click.option("--final-model", default=None, help="Model for final assembly")
@click.option("--vision-model", default=None, help="Model for image description")
@click.option("--vision-mode", type=click.Choice(["api", "mcp", "skip"], case_sensitive=False),
              default=None, help="Vision mode: api | mcp | skip")
@click.option("--mcp-command", default=None, help="MCP server command (e.g. uvx)")
@click.option("--mcp-args", default=None,
              help="MCP server args, comma-separated (e.g. minimax-coding-plan-mcp,-y)")
@click.option("--mcp-tool", default=None,
              help="MCP tool name for image description (e.g. understand_image)")
@click.option("--mcp-param-image", default=None,
              help="MCP tool param name for image path (default: image_path)")
@click.option("--no-latex", is_flag=True, help="Skip LaTeX, use PDF")
@click.option("--no-images", is_flag=True, help="Don't include images in output")
@click.option("--lang", type=click.Choice(["zh", "en"], case_sensitive=False),
              default=None, help="Output language: zh (Chinese, default) | en (English)")
@click.option("--max-concurrent", type=int, default=None, help="Max concurrent section tasks")
@click.option("--debug", "debug_mode", is_flag=True, help="Enable debug mode: save prompts/responses/timing")
@click.option("--debug-dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Debug output directory (default: ./debug)")
def read(
    arxiv_id: str,
    output_dir: Path | None,
    summary_model: str | None,
    section_model: str | None,
    final_model: str | None,
    vision_model: str | None,
    vision_mode: str | None,
    mcp_command: str | None,
    mcp_args: str | None,
    mcp_tool: str | None,
    mcp_param_image: str | None,
    no_latex: bool,
    no_images: bool,
    lang: str | None,
    max_concurrent: int | None,
    debug_mode: bool,
    debug_dir: Path | None,
) -> None:
    """Read and summarize an arxiv paper."""
    config = PipelineConfig.from_env()

    if output_dir:
        config.output_dir = output_dir
    if summary_model:
        config.llm.summary_model = summary_model
    if section_model:
        config.llm.section_model = section_model
    if final_model:
        config.llm.final_model = final_model
    if vision_model:
        config.llm.vision_model = vision_model
    if vision_mode:
        config.llm.vision_mode = VisionMode(vision_mode)
    if mcp_command:
        config.llm.mcp.transport = "stdio"
        config.llm.mcp.command = mcp_command
    if mcp_args:
        config.llm.mcp.args = mcp_args.split(",")
    if mcp_tool:
        config.llm.mcp.tool_name = mcp_tool
    if mcp_param_image:
        config.llm.mcp.param_image = mcp_param_image
    if no_latex:
        config.fetcher.prefer_latex = False
    if no_images:
        config.include_images = False
    if lang:
        config.language = Language(lang)
    if max_concurrent:
        config.llm.max_concurrent_sections = max_concurrent
    if debug_mode:
        config.debug = True
    if debug_dir:
        config.debug_dir = debug_dir

    # Validate: at least one provider
    if not config.llm.providers:
        click.echo(
            "Error: No providers configured. Run `paper-reader config init` or "
            "set OPENAI_API_KEY environment variable.",
            err=True,
        )
        sys.exit(1)

    # Report effective vision mode
    effective = config.llm.effective_vision_mode
    configured = config.llm.vision_mode
    if effective != configured:
        click.echo(f"⚠ Vision mode fallback: {configured.value} → {effective.value}", err=True)
        if effective == VisionMode.SKIP:
            click.echo(
                "  No vision provider/MCP available. Figures will only have captions.\n"
                "  To fix: define a provider with vision_model, or configure MCP.",
                err=True,
            )
    elif effective == VisionMode.SKIP:
        click.echo("ℹ Vision mode: skip — figures will have captions only.", err=True)

    # Report model assignments
    click.echo(f"  Summary model: {config.llm.summary_model}", err=True)
    click.echo(f"  Section model: {config.llm.section_model}", err=True)
    click.echo(f"  Final model:   {config.llm.final_model}", err=True)
    click.echo(f"  Vision model:  {config.llm.vision_model} ({effective.value})", err=True)
    click.echo(f"  Language:      {config.language.value} ({'中文' if config.language == Language.ZH else 'English'})", err=True)

    if config.debug:
        click.echo(f"  🔧 Debug mode: ON → {config.debug_dir / arxiv_id.replace('/', '_')}", err=True)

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


# ======================================================================
# ping
# ======================================================================

@main.command()
@click.option("--verbose", "-v", is_flag=True, help="Show model list on success")
def ping(verbose: bool) -> None:
    """Test connectivity to all configured model providers.

    Checks each provider by calling the /models endpoint (or a minimal
    completion as fallback) and reports status + latency.
    Also tests the MCP server if configured.
    """
    config = PipelineConfig.from_env()

    if not config.llm.providers:
        click.echo("No providers configured. Run `paper-reader config init` first.", err=True)
        sys.exit(1)

    llm = LLMClient(config.llm)

    async def _run() -> tuple[list[PingResult], PingResult | None]:
        provider_results = await llm.ping_all()
        mcp_result = None
        if config.llm.mcp.server_url:
            mcp_result = await llm.ping_mcp()
        return provider_results, mcp_result

    try:
        provider_results, mcp_result = asyncio.run(_run())
    except Exception as e:
        click.echo(f"Error during ping: {e}", err=True)
        sys.exit(1)

    all_ok = True

    # Provider results
    click.echo("Providers:")
    for r in provider_results:
        if r.ok:
            latency = f"{r.latency_ms:.0f}ms" if r.latency_ms is not None else "?"
            click.echo(f"  ✅ {r.provider_name}: ok ({latency})")
            if verbose and r.model_list:
                for m in r.model_list[:10]:
                    click.echo(f"     - {m}")
                if len(r.model_list) > 10:
                    click.echo(f"     ... and {len(r.model_list) - 10} more")
        else:
            all_ok = False
            click.echo(f"  ❌ {r.provider_name}: {r.error}", err=True)

    # Model resolution check
    click.echo()
    click.echo("Model resolution:")
    for label, model_ref in [
        ("summary_model", config.llm.summary_model),
        ("section_model", config.llm.section_model),
        ("final_model",   config.llm.final_model),
        ("vision_model",  config.llm.vision_model),
    ]:
        try:
            provider, model_name = config.llm.resolve_model(model_ref)
            provider_label = provider.base_url or "default"
            click.echo(f"  ✅ {label}: {model_ref} → {model_name} @ {provider_label}")
        except ValueError as e:
            all_ok = False
            click.echo(f"  ❌ {label}: {model_ref} → {e}", err=True)

    # MCP result
    if mcp_result is not None:
        click.echo()
        click.echo("MCP server:")
        if mcp_result.ok:
            latency = f"{mcp_result.latency_ms:.0f}ms" if mcp_result.latency_ms is not None else "?"
            click.echo(f"  ✅ mcp: ok ({latency})")
        else:
            all_ok = False
            click.echo(f"  ❌ mcp: {mcp_result.error}", err=True)

    click.echo()
    if all_ok:
        click.echo("All checks passed! ✅")
    else:
        click.echo("Some checks failed. ❌", err=True)
        sys.exit(1)


# ======================================================================
# info
# ======================================================================

@main.command()
@click.argument("arxiv_id")
def info(arxiv_id: str) -> None:
    """Show paper info without running the full pipeline."""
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

_KEY_MAP: dict[str, tuple[str, str]] = {
    "default_provider":  ("llm", "default_provider"),
    "summary_model":     ("llm", "summary_model"),
    "section_model":     ("llm", "section_model"),
    "final_model":       ("llm", "final_model"),
    "vision_model":      ("llm", "vision_model"),
    "vision_mode":       ("llm", "vision_mode"),
    "temperature":       ("llm", "temperature"),
    "max_tokens":        ("llm", "max_tokens"),
    "final_max_tokens":  ("llm", "final_max_tokens"),
    "max_concurrent":    ("llm", "max_concurrent_sections"),
    "mcp_server_url":    ("mcp", "server_url"),
    "mcp_tool_name":     ("mcp", "tool_name"),
    "mcp_timeout":       ("mcp", "timeout"),
    "cache_dir":         ("fetcher", "cache_dir"),
    "timeout":           ("fetcher", "timeout"),
    "prefer_latex":      ("fetcher", "prefer_latex"),
    "output_dir":        ("pipeline", "output_dir"),
    "include_images":    ("pipeline", "include_images"),
    "language":          ("pipeline", "language"),
}


@main.group()
def config() -> None:
    """Manage persistent configuration."""


@config.command(name="set")
@click.argument("key_value", nargs=-1, required=True)
def config_set(key_value: tuple[str, ...]) -> None:
    """Set config values.

    \b
    Usage: paper-reader config set KEY=VALUE [KEY=VALUE ...]
    \b
    Provider keys (use provider.<name>.<field>):
      provider.openai.api_key=sk-...
      provider.openai.base_url=https://api.openai.com/v1
      provider.deepseek.api_key=sk-...
      provider.deepseek.base_url=https://api.deepseek.com/v1
    \b
    Model keys:
      summary_model=openai/gpt-4o
      section_model=deepseek/deepseek-chat
      final_model=openai/gpt-4o
      vision_model=openai/gpt-4o
      default_provider=openai
    \b
    Other keys:
      vision_mode=api|mcp|skip
      mcp_server_url=http://localhost:3000
    """
    updates: dict[str, dict] = {}

    for item in key_value:
        if "=" not in item:
            click.echo(f"Error: Invalid format '{item}'. Use KEY=VALUE.", err=True)
            sys.exit(1)

        raw_key, value = item.split("=", 1)

        # Provider keys: provider.<name>.<field>
        if raw_key.startswith("provider."):
            parts = raw_key.split(".", 2)
            if len(parts) != 3 or parts[2] not in ("api_key", "base_url"):
                click.echo(
                    f"Error: Invalid provider key '{raw_key}'. "
                    f"Use provider.<name>.api_key or provider.<name>.base_url",
                    err=True,
                )
                sys.exit(1)
            provider_name = parts[1]
            field_name = parts[2]
            updates.setdefault("providers", {}).setdefault(provider_name, {})[field_name] = value
            continue

        # Regular keys
        if raw_key not in _KEY_MAP:
            click.echo(
                f"Error: Unknown key '{raw_key}'.\n"
                f"Valid keys: {', '.join(sorted(_KEY_MAP))}\n"
                f"Provider keys: provider.<name>.api_key, provider.<name>.base_url",
                err=True,
            )
            sys.exit(1)

        section, field_name = _KEY_MAP[raw_key]

        # Type coercion
        if field_name == "vision_mode":
            try:
                VisionMode(value)
            except ValueError:
                click.echo(f"Error: Invalid vision_mode '{value}'. Must be: api, mcp, skip", err=True)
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
    for item in key_value:
        raw_key = item.split("=", 1)[0]
        click.echo(f"  {raw_key} = {item.split('=', 1)[1]}")


@config.command(name="get")
@click.argument("key", required=False)
def config_get(key: str | None) -> None:
    """Show config values (API keys masked)."""
    data = PipelineConfig.load_from_file()
    if not data:
        click.echo(f"No config file found at {CONFIG_FILE}")
        click.echo("Run `paper-reader config init` to create one.")
        return

    if key:
        # Provider key?
        if key.startswith("provider."):
            parts = key.split(".", 2)
            if len(parts) == 3:
                pname, pfield = parts[1], parts[2]
                value = data.get("providers", {}).get(pname, {}).get(pfield, "(not set)")
                if pfield == "api_key" and isinstance(value, str) and len(value) > 8:
                    value = value[:4] + "..." + value[-4:]
                click.echo(f"{key} = {value}")
                return
        if key not in _KEY_MAP:
            click.echo(f"Unknown key '{key}'. Valid: {', '.join(sorted(_KEY_MAP))}", err=True)
            sys.exit(1)
        section, field_name = _KEY_MAP[key]
        value = data.get(section, {}).get(field_name, "(not set)")
        click.echo(f"{key} = {value}")
    else:
        # Show providers
        providers = data.get("providers", {})
        if providers:
            click.echo("Providers:")
            for pname, pdata in providers.items():
                api_key = pdata.get("api_key", "")
                if api_key and len(api_key) > 8:
                    api_key = api_key[:4] + "..." + api_key[-4:]
                base_url = pdata.get("base_url", "(default)")
                click.echo(f"  {pname}: api_key={api_key}, base_url={base_url}")

        # Show regular keys
        for flat_key, (section, field_name) in sorted(_KEY_MAP.items()):
            value = data.get(section, {}).get(field_name)
            if value is None:
                continue
            if "api_key" in field_name and isinstance(value, str) and len(value) > 8:
                value = value[:4] + "..." + value[-4:]
            click.echo(f"{flat_key} = {value}")


@config.command(name="init")
def config_init() -> None:
    """Interactively initialize the configuration file.

    Guides you through setting up providers and model assignments.
    """
    click.echo("Paper Reading Agent — Configuration Wizard")
    click.echo("=" * 45)
    click.echo()

    providers: dict[str, dict] = {}
    updates: dict[str, dict] = {}

    # --- Providers ---
    click.echo("Step 1: Define model providers")
    click.echo("  Each provider has an API key and base URL.")
    click.echo("  Common base URLs:")
    click.echo("    OpenAI:    https://api.openai.com/v1")
    click.echo("    DeepSeek:  https://api.deepseek.com/v1")
    click.echo("    Ollama:    http://localhost:11434/v1")
    click.echo("    ZhipuAI:   https://open.bigmodel.cn/api/paas/v4")
    click.echo("    Moonshot:  https://api.moonshot.cn/v1")
    click.echo()

    while True:
        name = click.prompt("  Provider name (e.g. openai, deepseek, ollama)", default="")
        if not name:
            break
        api_key = click.prompt(f"  {name} API key", default="", show_default=False)
        base_url = click.prompt(f"  {name} base URL", default="")
        provider_data: dict = {}
        if api_key:
            provider_data["api_key"] = api_key
        if base_url:
            provider_data["base_url"] = base_url
        providers[name] = provider_data
        click.echo(f"  ✅ Added provider: {name}")
        click.echo()

        more = click.prompt("  Add another provider? (y/n)", default="n")
        if more.lower() != "y":
            break
        click.echo()

    if not providers:
        click.echo("  No providers added. Exiting.", err=True)
        sys.exit(1)

    updates["providers"] = providers

    # --- Default provider ---
    first_provider = next(iter(providers))
    default = click.prompt("  Default provider name", default=first_provider)
    updates.setdefault("llm", {})["default_provider"] = default

    # --- Model assignments ---
    click.echo()
    click.echo("Step 2: Assign models to pipeline stages")
    click.echo("  Format: provider_name/model_name (e.g. openai/gpt-4o-mini)")
    click.echo("  Or just model_name to use the default provider")
    click.echo()

    llm_updates = updates.setdefault("llm", {})

    summary_model = click.prompt("  Summary model (overall paper summary)", default="gpt-4o-mini")
    section_model = click.prompt("  Section model (per-section summaries)", default=summary_model)
    final_model = click.prompt("  Final assembly model", default=summary_model)
    vision_model = click.prompt("  Vision model (image description)", default="gpt-4o")

    llm_updates["summary_model"] = summary_model
    llm_updates["section_model"] = section_model
    llm_updates["final_model"] = final_model
    llm_updates["vision_model"] = vision_model

    # --- Vision mode ---
    click.echo()
    click.echo("Step 3: Vision mode")
    click.echo("  api  — Use the vision model above (requires multimodal model)")
    click.echo("  mcp  — Use an MCP server for image understanding")
    click.echo("  skip — Don't describe images (captions only)")
    vision_mode = click.prompt("  Vision mode", default="api",
                                type=click.Choice(["api", "mcp", "skip"], case_sensitive=False))
    llm_updates["vision_mode"] = vision_mode

    if vision_mode == "mcp":
        mcp_url = click.prompt("  MCP server URL", default="")
        if mcp_url:
            updates["mcp"] = {"server_url": mcp_url}

    # --- Save ---
    PipelineConfig.save_to_file(updates)
    click.echo()
    click.echo(f"Config saved to {CONFIG_FILE}")
    click.echo()
    click.echo("Next steps:")
    click.echo("  1. Verify connectivity:  paper-reader ping")
    click.echo("  2. Read a paper:         paper-reader read 2301.01234")


@config.command(name="path")
def config_path() -> None:
    """Show the config file path."""
    click.echo(str(CONFIG_FILE))
    if CONFIG_FILE.exists():
        click.echo("(file exists)")
    else:
        click.echo("(file does not exist yet — run `paper-reader config init`)")


if __name__ == "__main__":
    main()
