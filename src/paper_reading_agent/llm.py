"""LLM client - multi-provider routing, vision (api / mcp / skip), ping, and debug logging."""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from .config import LLMConfig, ProviderConfig, VisionMode
from .debug import DebugLogger

logger = logging.getLogger(__name__)


@dataclass
class PingResult:
    provider_name: str
    ok: bool
    latency_ms: float | None = None
    model_list: list[str] | None = None
    error: str | None = None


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
                       debug_label: str = "") -> str:
        """Send a text completion request.

        Args:
            system: System prompt.
            user: User message content.
            model_ref: Model reference (e.g. ``openai/gpt-4o-mini``).
            debug_label: Step directory name for debug logging (e.g. ``03_summary``).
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
            max_tokens=self.config.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.debug("LLM complete response: len=%d", len(content))

        # Save response
        if self.debug and debug_label:
            self.debug.save_response(debug_label, content)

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

        return content

    # ------------------------------------------------------------------
    # Image description - MCP
    # ------------------------------------------------------------------

    async def describe_image_mcp(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        debug_label: str = "",
    ) -> str:
        mcp = self.config.mcp
        if not mcp.server_url:
            raise RuntimeError("MCP server URL not configured")

        logger.info("Describing image via MCP: %s (server=%s)", image_path.name, mcp.server_url)

        if self.debug and debug_label:
            user_text = f"{prompt}\n\n[Image: {image_path.name}]"
            if caption:
                user_text += f"\nCaption: {caption}"
            self.debug.save_prompt(debug_label, "MCP describe_image", user_text, "mcp")

        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": mcp.tool_name,
                "arguments": {
                    "image_path": str(image_path.resolve()),
                    "prompt": prompt,
                    "caption": caption or "",
                },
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
                description = content_list[0].get("text", "")
            else:
                description = str(result.get("result", ""))
        except (KeyError, IndexError, TypeError):
            description = str(result.get("result", ""))

        if not description:
            description = f"[MCP empty] Caption: {caption}" if caption else "[MCP empty]"

        if self.debug and debug_label:
            self.debug.save_response(debug_label, description)

        return description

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
        if not mcp.server_url:
            return PingResult(provider_name="mcp", ok=False, error="MCP server URL not configured")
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
