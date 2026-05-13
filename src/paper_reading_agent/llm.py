"""LLM client - multi-provider routing, vision (api / mcp / skip), ping, and debug logging."""

from __future__ import annotations

import base64
import logging
import re
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from .config import LLMConfig, MCPConfig, ProviderConfig, VisionMode
from .debug import DebugLogger

logger = logging.getLogger(__name__)

# Characters used by DeepSeek / MiniMax to delimit chain-of-thought blocks
_THINK_OPEN = "\u0606"
_THINK_CLOSE = "\u0606"


def _strip_thinking(text: str) -> str:
    """Remove LLM chain-of-thought / thinking blocks from a response.

    Handles:
      - ``\u0606...\u0606`` (Arabic-mark thinking tags — DeepSeek / MiniMax)
      - ``<think>...</think>`` (XML-style thinking tags)
    """
    # Arabic-mark thinking tags (\u0606...\u0606) — used by DeepSeek / MiniMax
    if _THINK_OPEN in text:
        pattern = re.escape(_THINK_OPEN) + r"[\s\S]*?" + re.escape(_THINK_CLOSE)
        text = re.sub(pattern, "", text)
    # <think>...</think> tags
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    # Clean up blank lines left behind
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@dataclass
class PingResult:
    provider_name: str
    ok: bool
    latency_ms: float | None = None
    model_list: list[str] | None = None
    error: str | None = None


# ======================================================================
# MCP Vision Client — manages MCP session lifecycle
# ======================================================================


class MCPVisionClient:
    """Async context manager that maintains an MCP session for image description.

    Supports two transports:

    - **stdio**: Launches the MCP server as a subprocess via the ``mcp`` SDK.
      The session is kept alive across multiple ``describe_image()`` calls.
    - **http**: Sends JSON-RPC over HTTP (legacy).

    Usage::

        async with MCPVisionClient(config, debug) as client:
            desc = await client.describe_image(path, "Describe this figure")
    """

    def __init__(self, config: MCPConfig, debug: DebugLogger | None = None) -> None:
        self.config = config
        self.debug = debug
        self._session = None  # mcp.ClientSession for stdio
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> MCPVisionClient:
        if self.config.transport == "stdio":
            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client

            server_params = StdioServerParameters(
                command=self.config.command,
                args=self.config.args,
                env=self.config.env or None,
            )

            self._stack = AsyncExitStack()
            read, write = await self._stack.enter_async_context(stdio_client(server_params))
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
            logger.info(
                "MCP stdio session initialized (command=%s %s)",
                self.config.command,
                " ".join(self.config.args),
            )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None
            logger.info("MCP session closed")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def describe_image(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        debug_label: str = "",
    ) -> str:
        """Call the configured MCP tool to describe an image."""
        mcp = self.config

        # Debug: save prompt (text representation)
        if self.debug and debug_label:
            user_text = f"{prompt}\n\n[Image: {image_path.name}]"
            if caption:
                user_text += f"\nCaption: {caption}"
            self.debug.save_prompt(debug_label, f"MCP {mcp.tool_name}", user_text, "mcp")

        if mcp.transport == "stdio":
            description = await self._call_stdio(image_path, prompt, caption)
        else:
            description = await self._call_http(image_path, prompt, caption)

        if not description:
            description = f"[MCP empty] Caption: {caption}" if caption else "[MCP empty]"

        if self.debug and debug_label:
            self.debug.save_response(debug_label, description)

        return description

    # ------------------------------------------------------------------
    # Stdio transport
    # ------------------------------------------------------------------

    async def _call_stdio(self, image_path: Path, prompt: str, caption: str) -> str:
        from mcp import types

        assert (
            self._session is not None
        ), "MCP session not initialized (not inside context manager?)"

        # Build arguments using configured parameter mapping
        effective_prompt = prompt
        if caption:
            effective_prompt += f"\n\nFigure caption: {caption}"

        arguments: dict[str, str] = {
            self.config.param_image: str(image_path.resolve()),
            self.config.param_prompt: effective_prompt,
        }

        result = await self._session.call_tool(self.config.tool_name, arguments)

        if result.isError:
            error_text = ""
            for c in result.content:
                if isinstance(c, types.TextContent):
                    error_text += c.text
            raise RuntimeError(f"MCP tool {self.config.tool_name} returned error: {error_text}")

        for c in result.content:
            if isinstance(c, types.TextContent):
                return c.text

        return ""

    # ------------------------------------------------------------------
    # HTTP transport (legacy)
    # ------------------------------------------------------------------

    async def _call_http(self, image_path: Path, prompt: str, caption: str) -> str:
        mcp = self.config
        if not mcp.server_url:
            raise RuntimeError("MCP server URL not configured for HTTP transport")

        arguments: dict[str, str] = {
            mcp.param_image: str(image_path.resolve()),
            mcp.param_prompt: prompt,
        }
        if caption:
            # HTTP legacy: send caption as a separate param if the tool expects it
            arguments["caption"] = caption

        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": mcp.tool_name,
                "arguments": arguments,
            },
        }

        async with httpx.AsyncClient(timeout=mcp.timeout) as client:
            response = await client.post(
                mcp.server_url, json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()

        try:
            content_list = result.get("result", {}).get("content", [])
            if content_list and isinstance(content_list, list):
                return content_list[0].get("text", "")
            return str(result.get("result", ""))
        except (KeyError, IndexError, TypeError):
            return str(result.get("result", ""))


# ======================================================================
# LLM Client
# ======================================================================


class LLMClient:
    """Unified async client for LLM text and vision calls.

    When a :class:`DebugLogger` is attached, every ``complete()`` and
    ``describe_image()`` call will automatically save its prompt and
    response to disk.
    """

    def __init__(self, config: LLMConfig, debug: DebugLogger | None = None) -> None:
        self.config = config
        self.debug = debug
        self._client_cache: dict[str, AsyncOpenAI] = {}
        self._mcp_client: MCPVisionClient | None = None

    def _get_client(self, provider: ProviderConfig) -> AsyncOpenAI:
        cache_key = (provider.api_key or "", provider.base_url or "")
        if cache_key not in self._client_cache:
            self._client_cache[cache_key] = AsyncOpenAI(
                api_key=provider.api_key or "dummy",
                base_url=provider.base_url,
            )
        return self._client_cache[cache_key]

    # ------------------------------------------------------------------
    # Text completion
    # ------------------------------------------------------------------

    async def complete(self, system: str, user: str, model_ref: str,
                       debug_label: str = "", max_tokens: int | None = None) -> str:
        """Send a text completion request.

        Args:
            system: System prompt.
            user: User message content.
            model_ref: Model reference (e.g. ``openai/gpt-4o-mini``).
            debug_label: Step directory name for debug logging (e.g. ``03_summary``).
            max_tokens: Override ``config.max_tokens`` for this call.
        """
        provider, model_name = self.config.resolve_model(model_ref)
        client = self._get_client(provider)

        logger.debug("LLM complete: provider=%s, model=%s, user_len=%d",
                     provider.base_url or "default", model_name, len(user))

        # Save prompt
        if self.debug and debug_label:
            self.debug.save_prompt(debug_label, system, user, model_ref)

        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.debug("LLM complete response: len=%d", len(content))

        # Save raw response (includes thinking) for debugging
        if self.debug and debug_label:
            self.debug.save_response(debug_label, content)

        # Strip thinking tags before returning to downstream agents
        content = _strip_thinking(content)
        return content

    # ------------------------------------------------------------------
    # Image description - API
    # ------------------------------------------------------------------

    async def describe_image_api(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        debug_label: str = "",
    ) -> str:
        provider, model_name = self.config.resolve_model(self.config.vision_model)
        client = self._get_client(provider)

        logger.info("Describing image via API: %s (model=%s)", image_path.name, model_name)

        system_prompt = (
            "You are an expert at describing figures from academic papers. "
            "Provide a detailed, structured description that captures all key "
            "visual elements, data trends, and relationships."
        )

        image_data = image_path.read_bytes()
        image_b64 = base64.b64encode(image_data).decode("utf-8")

        ext = image_path.suffix.lower()
        mime_map = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".gif": "image/gif", ".webp": "image/webp", ".pdf": "application/pdf",
        }
        mime_type = mime_map.get(ext, "image/png")

        user_content: list[dict] = [{"type": "text", "text": prompt}]

        if mime_type != "application/pdf":
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_b64}", "detail": "high"},
            })
        else:
            user_content.append({
                "type": "text",
                "text": f"[Note: Figure is PDF at {image_path.name}. Describe from caption/context.]",
            })

        if caption:
            user_content.append({"type": "text", "text": f"Figure caption: {caption}"})

        # Debug: save prompt (text-only representation)
        if self.debug and debug_label:
            user_text = f"{prompt}\n\n[Image: {image_path.name} ({mime_type})]"
            if caption:
                user_text += f"\nCaption: {caption}"
            self.debug.save_prompt(debug_label, system_prompt, user_text, self.config.vision_model)

        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.info("API image description: len=%d", len(content))

        if self.debug and debug_label:
            self.debug.save_response(debug_label, content)

        content = _strip_thinking(content)
        return content

    # ------------------------------------------------------------------
    # Image description - MCP
    # ------------------------------------------------------------------

    def set_mcp_client(self, client: MCPVisionClient | None) -> None:
        """Attach or detach an :class:`MCPVisionClient` for MCP vision calls.

        Called by :class:`Pipeline` to manage the MCP session lifecycle.
        """
        self._mcp_client = client

    async def describe_image_mcp(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        debug_label: str = "",
    ) -> str:
        if self._mcp_client is None:
            raise RuntimeError(
                "MCP client not attached — the Pipeline must open an "
                "MCPVisionClient session before calling describe_image_mcp()"
            )
        logger.info(
            "Describing image via MCP: %s (transport=%s, tool=%s)",
            image_path.name,
            self.config.mcp.transport,
            self.config.mcp.tool_name,
        )
        return await self._mcp_client.describe_image(image_path, prompt, caption, debug_label)

    # ------------------------------------------------------------------
    # Unified describe_image
    # ------------------------------------------------------------------

    async def describe_image(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        debug_label: str = "",
    ) -> str:
        mode = self.config.effective_vision_mode
        if mode == VisionMode.API:
            return await self.describe_image_api(image_path, prompt, caption, debug_label)
        elif mode == VisionMode.MCP:
            return await self.describe_image_mcp(image_path, prompt, caption, debug_label)
        else:
            raise RuntimeError("describe_image() called with vision_mode=skip")

    # ------------------------------------------------------------------
    # Ping
    # ------------------------------------------------------------------

    async def ping_provider(self, provider_name: str, provider: ProviderConfig) -> PingResult:
        if not provider.is_configured:
            return PingResult(provider_name=provider_name, ok=False,
                              error="Not configured (missing api_key / base_url)")

        client = self._get_client(provider)

        try:
            t0 = time.monotonic()
            models_page = await client.models.list()
            latency = (time.monotonic() - t0) * 1000
            model_ids = [m.id for m in models_page.data[:20]]
            return PingResult(provider_name=provider_name, ok=True,
                              latency_ms=round(latency, 0), model_list=model_ids)
        except Exception as e:
            logger.debug("models.list() failed for %s: %s", provider_name, e)

        try:
            t0 = time.monotonic()
            await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
            latency = (time.monotonic() - t0) * 1000
            return PingResult(provider_name=provider_name, ok=True,
                              latency_ms=round(latency, 0))
        except Exception as e:
            return PingResult(provider_name=provider_name, ok=False, error=str(e))

    async def ping_all(self) -> list[PingResult]:
        import asyncio
        if not self.config.providers:
            try:
                provider, _ = self.config.resolve_model("gpt-4o-mini")
                return [await self.ping_provider("(env)", provider)]
            except ValueError:
                return []
        tasks = [self.ping_provider(n, p) for n, p in self.config.providers.items()]
        return list(await asyncio.gather(*tasks))

    async def ping_mcp(self) -> PingResult:
        mcp = self.config.mcp
        if mcp.transport == "stdio":
            if not mcp.command:
                return PingResult(provider_name="mcp", ok=False,
                                  error="MCP command not configured for stdio transport")
            # For stdio, launch a temporary session to verify connectivity
            try:
                t0 = time.monotonic()
                async with MCPVisionClient(mcp) as client:
                    pass  # initialization succeeds → server is reachable
                latency = (time.monotonic() - t0) * 1000
                return PingResult(provider_name="mcp", ok=True, latency_ms=round(latency, 0))
            except Exception as e:
                return PingResult(provider_name="mcp", ok=False, error=str(e))
        else:
            if not mcp.server_url:
                return PingResult(provider_name="mcp", ok=False,
                                  error="MCP server URL not configured")
            try:
                t0 = time.monotonic()
                async with httpx.AsyncClient(timeout=10) as client:
                    payload = {
                        "jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05", "capabilities": {},
                            "clientInfo": {"name": "paper-reading-agent", "version": "0.1.0"},
                        },
                    }
                    resp = await client.post(mcp.server_url, json=payload,
                                             headers={"Content-Type": "application/json"})
                    resp.raise_for_status()
                latency = (time.monotonic() - t0) * 1000
                return PingResult(provider_name="mcp", ok=True, latency_ms=round(latency, 0))
            except Exception as e:
                return PingResult(provider_name="mcp", ok=False, error=str(e))
