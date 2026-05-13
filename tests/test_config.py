"""Tests for config module — MCPConfig, has_mcp, effective_vision_mode, parse_model_ref."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from paper_reading_agent.config import (
    LLMConfig,
    MCPConfig,
    PipelineConfig,
    ProviderConfig,
    VisionMode,
    parse_model_ref,
)


# ---------------------------------------------------------------------------
# parse_model_ref
# ---------------------------------------------------------------------------


class TestParseModelRef:
    def test_provider_model(self) -> None:
        provider, model = parse_model_ref("openai/gpt-4o")
        assert provider == "openai"
        assert model == "gpt-4o"

    def test_model_only(self) -> None:
        provider, model = parse_model_ref("gpt-4o-mini")
        assert provider is None
        assert model == "gpt-4o-mini"

    def test_deepseek(self) -> None:
        provider, model = parse_model_ref("deepseek/deepseek-chat")
        assert provider == "deepseek"
        assert model == "deepseek-chat"

    def test_invalid_empty_provider(self) -> None:
        with pytest.raises(ValueError, match="Invalid model reference"):
            parse_model_ref("/model")

    def test_invalid_empty_model(self) -> None:
        with pytest.raises(ValueError, match="Invalid model reference"):
            parse_model_ref("provider/")


# ---------------------------------------------------------------------------
# MCPConfig
# ---------------------------------------------------------------------------


class TestMCPConfigDefaults:
    def test_default_transport(self) -> None:
        mcp = MCPConfig()
        assert mcp.transport == "http"
        assert mcp.command == ""
        assert mcp.args == []
        assert mcp.env == {}
        assert mcp.tool_name == "describe_image"
        assert mcp.param_image == "image_path"
        assert mcp.param_prompt == "prompt"


class TestMCPConfigStdio:
    def test_stdio_config(self) -> None:
        mcp = MCPConfig(
            transport="stdio",
            command="uvx",
            args=["minimax-coding-plan-mcp", "-y"],
            tool_name="understand_image",
            param_image="image_source",
            env={"MINIMAX_API_KEY": "test"},
        )
        assert mcp.transport == "stdio"
        assert mcp.command == "uvx"
        assert mcp.args == ["minimax-coding-plan-mcp", "-y"]
        assert mcp.param_image == "image_source"


# ---------------------------------------------------------------------------
# has_mcp
# ---------------------------------------------------------------------------


class TestHasMcp:
    def test_http_with_url(self) -> None:
        config = LLMConfig(mcp=MCPConfig(server_url="http://localhost:8080"))
        assert config.has_mcp is True

    def test_http_without_url(self) -> None:
        config = LLMConfig(mcp=MCPConfig())
        assert config.has_mcp is False

    def test_stdio_with_command(self) -> None:
        config = LLMConfig(mcp=MCPConfig(transport="stdio", command="uvx"))
        assert config.has_mcp is True

    def test_stdio_without_command(self) -> None:
        config = LLMConfig(mcp=MCPConfig(transport="stdio"))
        assert config.has_mcp is False


# ---------------------------------------------------------------------------
# effective_vision_mode
# ---------------------------------------------------------------------------


class TestEffectiveVisionMode:
    def test_api_with_vision_provider(self) -> None:
        config = LLMConfig(
            vision_mode=VisionMode.API,
            providers={"openai": ProviderConfig(api_key="sk-test")},
        )
        assert config.effective_vision_mode == VisionMode.API

    def test_api_falls_back_to_mcp(self) -> None:
        config = LLMConfig(
            vision_mode=VisionMode.API,
            mcp=MCPConfig(transport="stdio", command="uvx"),
        )
        assert config.effective_vision_mode == VisionMode.MCP

    def test_api_no_provider_no_mcp(self) -> None:
        config = LLMConfig(vision_mode=VisionMode.API)
        assert config.effective_vision_mode == VisionMode.SKIP

    def test_mcp_with_stdio(self) -> None:
        config = LLMConfig(
            vision_mode=VisionMode.MCP,
            mcp=MCPConfig(transport="stdio", command="uvx"),
        )
        assert config.effective_vision_mode == VisionMode.MCP

    def test_mcp_falls_back_to_api(self) -> None:
        config = LLMConfig(
            vision_mode=VisionMode.MCP,
            providers={"openai": ProviderConfig(api_key="sk-test")},
        )
        assert config.effective_vision_mode == VisionMode.API

    def test_skip_stays_skip(self) -> None:
        config = LLMConfig(vision_mode=VisionMode.SKIP)
        assert config.effective_vision_mode == VisionMode.SKIP


# ---------------------------------------------------------------------------
# TOML loading
# ---------------------------------------------------------------------------


class TestTomlLoading:
    def test_mcp_stdio_from_toml(self) -> None:
        toml_content = b"""
[llm]
vision_mode = "mcp"

[llm.mcp]
transport = "stdio"
command = "uvx"
args = ["minimax-coding-plan-mcp", "-y"]
tool_name = "understand_image"
param_image = "image_source"

[llm.mcp.env]
MINIMAX_API_KEY = "test-key"
"""
        with tempfile.NamedTemporaryFile(suffix=".toml", delete=False) as f:
            f.write(toml_content)
            tmp = f.name

        try:
            # Patch CONFIG_FILE by loading manually
            from paper_reading_agent.config import PipelineConfig

            data = PipelineConfig.load_from_file(Path(tmp))
            config = PipelineConfig()
            PipelineConfig._apply_file_data(config, data)

            mcp = config.llm.mcp
            assert mcp.transport == "stdio"
            assert mcp.command == "uvx"
            assert mcp.args == ["minimax-coding-plan-mcp", "-y"]
            assert mcp.tool_name == "understand_image"
            assert mcp.param_image == "image_source"
            assert mcp.env["MINIMAX_API_KEY"] == "test-key"
        finally:
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# final_max_tokens
# ---------------------------------------------------------------------------


class TestFinalMaxTokens:
    def test_default(self) -> None:
        config = LLMConfig()
        assert config.max_tokens == 4096
        assert config.final_max_tokens == 16384

    def test_custom(self) -> None:
        config = LLMConfig(max_tokens=2048, final_max_tokens=8192)
        assert config.max_tokens == 2048
        assert config.final_max_tokens == 8192
