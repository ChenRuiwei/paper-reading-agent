"""LLM client for making API calls to OpenAI-compatible endpoints and MCP servers."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from .config import LLMConfig, VisionMode

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified async client for LLM text and vision calls.

    Vision calls are routed based on ``config.vision_mode``:
      - ``api``  → OpenAI-compatible chat completions with image content
      - ``mcp``  → HTTP call to an MCP server's ``describe_image`` tool
      - ``skip`` → not reached (VisionAgent short-circuits before calling)
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._text_client = AsyncOpenAI(
            api_key=config.text_api_key or "dummy",
            base_url=config.text_base_url,
        )
        # Vision client is only needed for the API path
        self._vision_client: AsyncOpenAI | None = None
        if config.vision_mode == VisionMode.API:
            self._vision_client = AsyncOpenAI(
                api_key=config.vision_api_key or "dummy",
                base_url=config.vision_base_url,
            )

    # ------------------------------------------------------------------
    # Text completion
    # ------------------------------------------------------------------

    async def complete(self, system: str, user: str, model: str | None = None) -> str:
        """Send a text completion request.

        Args:
            system: System prompt.
            user: User message content.
            model: Override model name. Defaults to config.text_model.

        Returns:
            The assistant's response text.
        """
        model = model or self.config.text_model
        logger.debug("LLM complete request: model=%s, user_len=%d", model, len(user))

        response = await self._text_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.debug("LLM complete response: len=%d", len(content))
        return content

    # ------------------------------------------------------------------
    # Image description – API path
    # ------------------------------------------------------------------

    async def describe_image_api(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        model: str | None = None,
    ) -> str:
        """Describe an image using an OpenAI-compatible vision API."""
        if self._vision_client is None:
            raise RuntimeError("Vision API client not initialised (no vision_api_key / vision_base_url)")

        model = model or self.config.vision_model
        logger.info("Describing image via API: %s (model=%s)", image_path.name, model)

        # Read and encode image
        image_data = image_path.read_bytes()
        image_b64 = base64.b64encode(image_data).decode("utf-8")

        # Determine mime type from extension
        ext = image_path.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".pdf": "application/pdf",
        }
        mime_type = mime_map.get(ext, "image/png")

        user_content: list[dict] = [
            {"type": "text", "text": prompt},
        ]

        # For PDF images, we skip inline embedding (most vision models don't support it)
        if mime_type != "application/pdf":
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{image_b64}",
                        "detail": "high",
                    },
                }
            )
        else:
            user_content.append(
                {
                    "type": "text",
                    "text": f"[Note: The figure is in PDF format at {image_path.name}. "
                    "Please describe based on the caption and context.]",
                }
            )

        if caption:
            user_content.append(
                {"type": "text", "text": f"Figure caption: {caption}"}
            )

        response = await self._vision_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert at describing figures from academic papers. "
                        "Provide a detailed, structured description of the figure that "
                        "captures all key visual elements, data trends, and relationships. "
                        "Your description should allow a reader to understand the figure "
                        "without seeing it."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        content = response.choices[0].message.content or ""
        logger.info("API image description generated: len=%d", len(content))
        return content

    # ------------------------------------------------------------------
    # Image description – MCP path
    # ------------------------------------------------------------------

    async def describe_image_mcp(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
    ) -> str:
        """Describe an image by calling an MCP server tool.

        The MCP server must expose a tool (by default ``describe_image``)
        that accepts the following JSON arguments::

            {
                "image_path": "/absolute/path/to/image.png",
                "prompt": "...",
                "caption": "..."
            }

        and returns a plain-text description as the tool result.

        Communication uses the MCP HTTP transport (POST to the server URL
        with a JSON-RPC style ``tools/call`` payload).
        """
        mcp = self.config.mcp
        if not mcp.server_url:
            raise RuntimeError("MCP server URL not configured (set mcp_server_url)")

        logger.info(
            "Describing image via MCP: %s (server=%s, tool=%s)",
            image_path.name,
            mcp.server_url,
            mcp.tool_name,
        )

        # Build the MCP tools/call request payload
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
                mcp.server_url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()

        # Parse MCP response – the tool result is in result.result.content[0].text
        # (standard MCP HTTP transport response shape)
        try:
            content_list = result.get("result", {}).get("content", [])
            if content_list and isinstance(content_list, list):
                description = content_list[0].get("text", "")
            else:
                # Fallback: some MCP implementations return the result directly
                description = str(result.get("result", ""))
        except (KeyError, IndexError, TypeError):
            logger.warning("Unexpected MCP response shape: %s", result)
            description = str(result.get("result", ""))

        if not description:
            logger.warning("MCP returned empty description for %s", image_path.name)
            description = f"[MCP returned empty description] Caption: {caption}" if caption else "[MCP returned empty description]"

        logger.info("MCP image description generated: len=%d", len(description))
        return description

    # ------------------------------------------------------------------
    # Unified describe_image entry point
    # ------------------------------------------------------------------

    async def describe_image(
        self,
        image_path: Path,
        prompt: str,
        caption: str = "",
        model: str | None = None,
    ) -> str:
        """Describe an image using the configured vision mode.

        Routes to the appropriate backend based on ``config.effective_vision_mode``.
        """
        mode = self.config.effective_vision_mode

        if mode == VisionMode.API:
            return await self.describe_image_api(image_path, prompt, caption, model)
        elif mode == VisionMode.MCP:
            return await self.describe_image_mcp(image_path, prompt, caption)
        else:
            raise RuntimeError(
                "describe_image() called with vision_mode=skip. "
                "The caller should have short-circuited before reaching here."
            )
