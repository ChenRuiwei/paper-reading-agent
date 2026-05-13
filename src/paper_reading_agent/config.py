"""Configuration for the paper reading agent.

Supports three configuration sources with the following priority:
  1. CLI arguments (highest)
  2. Environment variables
  3. Config file (~/.paper_reading_agent/config.toml)
  4. Built-in defaults (lowest)

Multi-provider support
----------------------
Named *providers* (each with their own ``api_key`` + ``base_url``) can be
defined in the ``[providers.<name>]`` section.  Model references use the
format ``provider_name/model_name`` – for example ``openai/gpt-4o-mini`` or
``deepseek/deepseek-chat``.  If the provider name is omitted the
``default_provider`` is used.
"""

from __future__ import annotations

import enum
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".paper_reading_agent"
CONFIG_FILE = CONFIG_DIR / "config.toml"


# ======================================================================
# Vision mode
# ======================================================================

class Language(enum.Enum):
    """Output language for summaries."""

    ZH = "zh"
    EN = "en"

    @classmethod
    def _missing_(cls, value: object) -> Language | None:
        if isinstance(value, str):
            for member in cls:
                if member.value.lower() == value.lower():
                    return member
            # Accept full names
            aliases = {"chinese": cls.ZH, "english": cls.EN}
            return aliases.get(value.lower())
        return None


class VisionMode(enum.Enum):
    """How to handle figure / image description."""

    API = "api"
    MCP = "mcp"
    SKIP = "skip"

    @classmethod
    def _missing_(cls, value: object) -> VisionMode | None:
        if isinstance(value, str):
            for member in cls:
                if member.value.lower() == value.lower():
                    return member
        return None


# ======================================================================
# Provider
# ======================================================================

@dataclass
class ProviderConfig:
    """Credentials and endpoint for a single OpenAI-compatible API provider."""

    api_key: str = ""
    base_url: str | None = None  # None → use the library default (https://api.openai.com/v1)

    @property
    def is_configured(self) -> bool:
        """Whether this provider has enough info to make API calls."""
        return bool(self.api_key) or bool(self.base_url)


# ======================================================================
# MCP config
# ======================================================================

@dataclass
class MCPConfig:
    """Configuration for the MCP vision fallback.

    Supports two transports:
      - **http**: JSON-RPC over HTTP to ``server_url`` (legacy)
      - **stdio**: Launch MCP server as subprocess via ``command`` + ``args``

    For stdio, the MiniMax ``understand_image`` tool is a common choice::

        [mcp]
        transport = "stdio"
        command = "uvx"
        args = ["minimax-coding-plan-mcp", "-y"]
        tool_name = "understand_image"
        param_image = "image_source"

        [mcp.env]
        MINIMAX_API_KEY = "your-key"
        MINIMAX_API_HOST = "https://api.minimaxi.com"
    """

    # --- Transport selection ---
    transport: str = "http"  # "http" or "stdio"

    # --- HTTP transport ---
    server_url: str = ""

    # --- Stdio transport ---
    command: str = ""  # e.g. "uvx" or "python"
    args: list[str] = field(default_factory=list)  # e.g. ["minimax-coding-plan-mcp", "-y"]
    env: dict[str, str] = field(default_factory=dict)  # extra env vars for the subprocess

    # --- Tool invocation ---
    tool_name: str = "describe_image"
    timeout: int = 120

    # --- Parameter mapping ---
    # Maps logical param names to the MCP tool's actual param names.
    # For MiniMax ``understand_image``, set param_image="image_source".
    param_image: str = "image_path"
    param_prompt: str = "prompt"


# ======================================================================
# Model reference helpers
# ======================================================================

def parse_model_ref(ref: str) -> tuple[str | None, str]:
    """Parse a model reference into ``(provider_name, model_name)``.

    Supported formats:
      - ``provider/model``  →  ("provider", "model")
      - ``model``           →  (None, "model")  – use default provider
    """
    if "/" in ref:
        provider, model = ref.split("/", 1)
        if not provider or not model:
            raise ValueError(f"Invalid model reference: '{ref}'. Expected 'provider/model' or 'model'.")
        return provider, model
    return None, ref


# ======================================================================
# LLM config
# ======================================================================

@dataclass
class LLMConfig:
    """Configuration for LLM API calls.

    Model references use ``provider_name/model_name`` format.
    If no provider is specified, the ``default_provider`` is used.

    Example TOML::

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
    """

    # Named providers
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    default_provider: str = ""  # which provider to use when model ref omits provider name

    # Model references (provider_name/model_name or just model_name)
    summary_model: str = "gpt-4o-mini"   # for SummaryAgent
    section_model: str = "gpt-4o-mini"   # for SectionAgent
    final_model: str = "gpt-4o-mini"     # for FinalAgent
    vision_model: str = "gpt-4o"         # for VisionAgent (api mode only)

    # Vision mode
    vision_mode: VisionMode = VisionMode.API

    # MCP config (vision_mode == "mcp")
    mcp: MCPConfig = field(default_factory=MCPConfig)

    # Generation parameters
    temperature: float = 0.3
    max_tokens: int = 4096              # default for summary / section / vision
    final_max_tokens: int = 16384       # FinalAgent outputs a full multi-chapter document

    # Concurrency
    max_concurrent_sections: int = 4

    # ------------------------------------------------------------------
    # Provider resolution
    # ------------------------------------------------------------------

    def resolve_model(self, model_ref: str) -> tuple[ProviderConfig, str]:
        """Resolve a model reference to a (provider, model_name) pair.

        Falls back through:
          1. Explicit provider in the ref (e.g. ``openai/gpt-4o``)
          2. ``default_provider`` if set
          3. First provider in ``providers`` dict that is configured
          4. A synthetic ProviderConfig from legacy env vars (backward compat)

        Raises ``ValueError`` if no usable provider can be found.
        """
        provider_name, model_name = parse_model_ref(model_ref)

        if provider_name is not None:
            # Explicit provider in ref
            if provider_name in self.providers and self.providers[provider_name].is_configured:
                return self.providers[provider_name], model_name
            raise ValueError(
                f"Provider '{provider_name}' not configured or missing api_key/base_url. "
                f"Available: {list(self.providers)}"
            )

        # No provider in ref — try default_provider
        if self.default_provider and self.default_provider in self.providers:
            provider = self.providers[self.default_provider]
            if provider.is_configured:
                return provider, model_name

        # Try first configured provider
        for name, provider in self.providers.items():
            if provider.is_configured:
                return provider, model_name

        # Last resort: legacy env vars (backward compat)
        legacy = ProviderConfig(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=None,
        )
        if legacy.is_configured:
            return legacy, model_name

        raise ValueError(
            f"No provider available for model '{model_ref}'. "
            f"Define providers in config or set OPENAI_API_KEY."
        )

    @property
    def has_vision_provider(self) -> bool:
        """Whether a vision-capable provider is available (api mode)."""
        try:
            provider, _ = self.resolve_model(self.vision_model)
            return provider.is_configured
        except ValueError:
            return False

    @property
    def has_mcp(self) -> bool:
        if self.mcp.transport == "stdio":
            return bool(self.mcp.command)
        return bool(self.mcp.server_url)

    @property
    def effective_vision_mode(self) -> VisionMode:
        """Resolve the actual vision mode after checking availability."""
        if self.vision_mode == VisionMode.API:
            if self.has_vision_provider:
                return VisionMode.API
            if self.has_mcp:
                return VisionMode.MCP
            return VisionMode.SKIP

        if self.vision_mode == VisionMode.MCP:
            if self.has_mcp:
                return VisionMode.MCP
            if self.has_vision_provider:
                return VisionMode.API
            return VisionMode.SKIP

        return VisionMode.SKIP


# ======================================================================
# Fetcher config
# ======================================================================

@dataclass
class FetcherConfig:
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".paper_reading_agent" / "cache")
    timeout: int = 60
    prefer_latex: bool = True


# ======================================================================
# Pipeline config
# ======================================================================

@dataclass
class PipelineConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    fetcher: FetcherConfig = field(default_factory=FetcherConfig)
    output_dir: Path = field(default_factory=lambda: Path.cwd() / "output")
    include_images: bool = True
    language: Language = Language.ZH

    # Debug mode
    debug: bool = False
    debug_dir: Path = field(default_factory=lambda: Path.cwd() / "debug")

    # ------------------------------------------------------------------
    # Config file I/O
    # ------------------------------------------------------------------

    @staticmethod
    def config_file_path() -> Path:
        return CONFIG_FILE

    @classmethod
    def load_from_file(cls, path: Path | None = None) -> dict:
        path = path or CONFIG_FILE
        if not path.exists():
            return {}
        with open(path, "rb") as f:
            return tomllib.load(f)

    @classmethod
    def save_to_file(cls, updates: dict, path: Path | None = None) -> None:
        path = path or CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = cls.load_from_file(path) if path.exists() else {}
        _deep_merge(existing, updates)
        _write_toml(path, existing)

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> PipelineConfig:
        config = cls()
        file_data = cls.load_from_file()
        cls._apply_file_data(config, file_data)
        cls._apply_env(config)
        return config

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _apply_file_data(cls, config: PipelineConfig, data: dict) -> None:
        # Providers
        providers = data.get("providers", {})
        for name, pdata in providers.items():
            config.llm.providers[name] = ProviderConfig(
                api_key=pdata.get("api_key", ""),
                base_url=pdata.get("base_url"),
            )

        # LLM settings
        llm = data.get("llm", {})
        if llm:
            for key in (
                "default_provider", "summary_model", "section_model",
                "final_model", "vision_model",
                "temperature", "max_tokens", "final_max_tokens", "max_concurrent_sections",
            ):
                if key in llm:
                    setattr(config.llm, key, llm[key])
            if "vision_mode" in llm:
                config.llm.vision_mode = VisionMode(llm["vision_mode"])

        # MCP
        mcp = llm.get("mcp", {}) if llm else data.get("mcp", {})
        if mcp:
            for key in ("transport", "server_url", "command", "tool_name", "timeout",
                        "param_image", "param_prompt"):
                if key in mcp:
                    setattr(config.llm.mcp, key, mcp[key])
            if "args" in mcp:
                config.llm.mcp.args = list(mcp["args"])
            if "env" in mcp:
                config.llm.mcp.env = dict(mcp["env"])

        # Fetcher
        fetcher = data.get("fetcher", {})
        if fetcher:
            if "cache_dir" in fetcher:
                config.fetcher.cache_dir = Path(fetcher["cache_dir"]).expanduser()
            if "timeout" in fetcher:
                config.fetcher.timeout = int(fetcher["timeout"])
            if "prefer_latex" in fetcher:
                config.fetcher.prefer_latex = bool(fetcher["prefer_latex"])

        # Pipeline
        pipeline = data.get("pipeline", {})
        if pipeline:
            if "output_dir" in pipeline:
                config.output_dir = Path(pipeline["output_dir"]).expanduser()
            if "include_images" in pipeline:
                config.include_images = bool(pipeline["include_images"])
            if "language" in pipeline:
                config.language = Language(pipeline["language"])
            if "debug" in pipeline:
                config.debug = bool(pipeline["debug"])
            if "debug_dir" in pipeline:
                config.debug_dir = Path(pipeline["debug_dir"]).expanduser()

    @classmethod
    def _apply_env(cls, config: PipelineConfig) -> None:
        """Override from environment variables. Supports legacy per-model env vars."""
        env = os.getenv

        # Legacy: OPENAI_API_KEY creates/overrides a "default" provider
        openai_key = env("OPENAI_API_KEY")
        if openai_key:
            if "default" not in config.llm.providers:
                config.llm.providers["default"] = ProviderConfig()
            config.llm.providers["default"].api_key = openai_key
            if not config.llm.default_provider:
                config.llm.default_provider = "default"

        # Per-provider env vars: PRA_PROVIDER_<NAME>_API_KEY / _BASE_URL
        prefix = "PRA_PROVIDER_"
        for key, value in os.environ.items():
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            if rest.endswith("_API_KEY"):
                name = rest[:-8].lower()
                if name not in config.llm.providers:
                    config.llm.providers[name] = ProviderConfig()
                config.llm.providers[name].api_key = value
            elif rest.endswith("_BASE_URL"):
                name = rest[:-9].lower()
                if name not in config.llm.providers:
                    config.llm.providers[name] = ProviderConfig()
                config.llm.providers[name].base_url = value

        # Legacy per-model env vars (override model names)
        if env("PRA_TEXT_MODEL"):
            config.llm.summary_model = env("PRA_TEXT_MODEL")
            config.llm.section_model = env("PRA_TEXT_MODEL")
            config.llm.final_model = env("PRA_TEXT_MODEL")
        if env("PRA_TEXT_BASE_URL"):
            # Apply to default provider
            if "default" not in config.llm.providers:
                config.llm.providers["default"] = ProviderConfig()
            config.llm.providers["default"].base_url = env("PRA_TEXT_BASE_URL")

        if env("PRA_VISION_MODEL"):
            config.llm.vision_model = env("PRA_VISION_MODEL")
        if env("PRA_VISION_MODE"):
            config.llm.vision_mode = VisionMode(env("PRA_VISION_MODE"))

        if env("PRA_MCP_SERVER_URL"):
            config.llm.mcp.server_url = env("PRA_MCP_SERVER_URL")
        if env("PRA_MCP_TOOL_NAME"):
            config.llm.mcp.tool_name = env("PRA_MCP_TOOL_NAME")
        if env("PRA_MCP_TRANSPORT"):
            config.llm.mcp.transport = env("PRA_MCP_TRANSPORT")
        if env("PRA_MCP_COMMAND"):
            config.llm.mcp.command = env("PRA_MCP_COMMAND")
        if env("PRA_MCP_ARGS"):
            config.llm.mcp.args = env("PRA_MCP_ARGS").split(",")
        if env("PRA_MCP_PARAM_IMAGE"):
            config.llm.mcp.param_image = env("PRA_MCP_PARAM_IMAGE")
        if env("PRA_MCP_PARAM_PROMPT"):
            config.llm.mcp.param_prompt = env("PRA_MCP_PARAM_PROMPT")
        if env("PRA_MAX_CONCURRENT"):
            config.llm.max_concurrent_sections = int(env("PRA_MAX_CONCURRENT"))
        if env("PRA_FINAL_MAX_TOKENS"):
            config.llm.final_max_tokens = int(env("PRA_FINAL_MAX_TOKENS"))
        if env("PRA_CACHE_DIR"):
            config.fetcher.cache_dir = Path(env("PRA_CACHE_DIR"))
        if env("PRA_OUTPUT_DIR"):
            config.output_dir = Path(env("PRA_OUTPUT_DIR"))
        if env("PRA_LANGUAGE"):
            config.language = Language(env("PRA_LANGUAGE"))
        if env("PRA_DEBUG"):
            config.debug = env("PRA_DEBUG").lower() in ("true", "1", "yes")
        if env("PRA_DEBUG_DIR"):
            config.debug_dir = Path(env("PRA_DEBUG_DIR"))


# ======================================================================
# TOML utilities
# ======================================================================

def _deep_merge(base: dict, override: dict) -> None:
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def _write_toml(path: Path, data: dict) -> None:
    lines: list[str] = []

    def _fmt(v: object) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return str(v)
        if isinstance(v, str):
            escaped = v.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        if isinstance(v, Path):
            return _fmt(str(v))
        if isinstance(v, VisionMode):
            return _fmt(v.value)
        if isinstance(v, Language):
            return _fmt(v.value)
        return _fmt(str(v))

    def _section(prefix: str, d: dict) -> None:
        scalars: dict[str, object] = {}
        subdicts: dict[str, dict] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                subdicts[k] = v
            elif isinstance(v, list):
                # Inline arrays: ["a", "b"]
                items = ", ".join(_fmt(item) for item in v)
                scalars[k] = f"[{items}]"
            else:
                scalars[k] = v

        if scalars:
            if prefix:
                lines.append(f"[{prefix}]")
            for k, v in scalars.items():
                lines.append(f"{k} = {_fmt(v)}")
            lines.append("")

        for k, v in subdicts.items():
            full_key = f"{prefix}.{k}" if prefix else k
            _section(full_key, v)

    _section("", data)
    path.write_text("\n".join(lines), encoding="utf-8")
