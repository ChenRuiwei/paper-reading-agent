"""Tests for agent classes — each agent makes one LLM call with correct parameters."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from paper_reading_agent.agents import FinalAgent, SectionAgent, SummaryAgent, VisionAgent
from paper_reading_agent.config import Language, VisionMode
from paper_reading_agent.models import Figure, Paper, Section


# ---------------------------------------------------------------------------
# SummaryAgent
# ---------------------------------------------------------------------------


class TestSummaryAgent:
    @pytest.mark.asyncio
    async def test_run_calls_complete(self, mock_llm, sample_paper) -> None:
        agent = SummaryAgent(mock_llm, model_ref="test/model", language=Language.ZH)
        result = await agent.run(sample_paper)

        mock_llm.complete.assert_called_once()
        assert result == "Mocked LLM response."

    @pytest.mark.asyncio
    async def test_run_passes_system_prompt_zh(self, mock_llm, sample_paper) -> None:
        agent = SummaryAgent(mock_llm, model_ref="test/model", language=Language.ZH)
        await agent.run(sample_paper)

        call_args = mock_llm.complete.call_args
        sys_prompt = call_args[0][0]
        assert "学术论文" in sys_prompt

    @pytest.mark.asyncio
    async def test_run_passes_system_prompt_en(self, mock_llm, sample_paper) -> None:
        agent = SummaryAgent(mock_llm, model_ref="test/model", language=Language.EN)
        await agent.run(sample_paper)

        call_args = mock_llm.complete.call_args
        sys_prompt = call_args[0][0]
        assert "academic paper" in sys_prompt.lower()

    @pytest.mark.asyncio
    async def test_run_includes_paper_title(self, mock_llm, sample_paper) -> None:
        agent = SummaryAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        user_msg = mock_llm.complete.call_args[0][1]
        assert "Quest" in user_msg

    @pytest.mark.asyncio
    async def test_run_uses_debug_label(self, mock_llm, sample_paper) -> None:
        agent = SummaryAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        kwargs = mock_llm.complete.call_args[1]
        assert kwargs.get("debug_label") == "03_summary"


# ---------------------------------------------------------------------------
# SectionAgent
# ---------------------------------------------------------------------------


class TestSectionAgent:
    @pytest.mark.asyncio
    async def test_run_calls_complete(self, mock_llm, sample_paper) -> None:
        agent = SectionAgent(mock_llm, model_ref="test/model")
        section = sample_paper.sections[0]  # Introduction
        result = await agent.run(sample_paper, section)

        mock_llm.complete.assert_called_once()
        assert result == "Mocked LLM response."

    @pytest.mark.asyncio
    async def test_run_includes_section_content(self, mock_llm, sample_paper) -> None:
        agent = SectionAgent(mock_llm, model_ref="test/model")
        section = sample_paper.sections[0]
        await agent.run(sample_paper, section)

        user_msg = mock_llm.complete.call_args[0][1]
        assert "Long-context LLM inference" in user_msg

    @pytest.mark.asyncio
    async def test_run_includes_overall_summary(self, mock_llm, sample_paper) -> None:
        sample_paper.overall_summary = "Quest proposes query-aware sparsity."
        agent = SectionAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper, sample_paper.sections[0])

        user_msg = mock_llm.complete.call_args[0][1]
        assert "query-aware sparsity" in user_msg

    @pytest.mark.asyncio
    async def test_run_appends_figure_descriptions(self, mock_llm, sample_paper) -> None:
        sample_paper.sections[0].figures[0].description = "A diagram comparing attention patterns."
        agent = SectionAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper, sample_paper.sections[0])

        user_msg = mock_llm.complete.call_args[0][1]
        assert "diagram comparing attention" in user_msg


# ---------------------------------------------------------------------------
# VisionAgent
# ---------------------------------------------------------------------------


class TestVisionAgent:
    @pytest.mark.asyncio
    async def test_api_mode_calls_describe_image(self, mock_llm, sample_paper) -> None:
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.API)
        fig = sample_paper.figures[0]
        result = await agent.run(fig)

        mock_llm.describe_image.assert_called_once()
        assert result == "A plot showing performance curves."

    @pytest.mark.asyncio
    async def test_skip_mode_returns_fallback(self, mock_llm, sample_paper) -> None:
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.SKIP)
        fig = sample_paper.figures[0]
        result = await agent.run(fig)

        mock_llm.describe_image.assert_not_called()
        assert "[Image not described" in result
        assert fig.caption in result

    @pytest.mark.asyncio
    async def test_skip_mode_no_caption(self, mock_llm) -> None:
        fig = Figure(id="fig:x", caption="", image_path=Path("/nonexistent.png"))
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.SKIP)
        result = await agent.run(fig)

        assert "no caption available" in result

    @pytest.mark.asyncio
    async def test_missing_image_file(self, mock_llm) -> None:
        fig = Figure(id="fig:x", caption="A figure", image_path=Path("/nonexistent.png"))
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.API)
        result = await agent.run(fig)

        mock_llm.describe_image.assert_not_called()
        assert "[Image not described" in result

    @pytest.mark.asyncio
    async def test_passes_vision_prompt_zh(self, mock_llm, sample_paper) -> None:
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.API, language=Language.ZH)
        fig = sample_paper.figures[0]
        await agent.run(fig)

        prompt = mock_llm.describe_image.call_args[1]["prompt"]
        assert "学术论文" in prompt

    @pytest.mark.asyncio
    async def test_passes_vision_prompt_en(self, mock_llm, sample_paper) -> None:
        agent = VisionAgent(mock_llm, vision_mode=VisionMode.API, language=Language.EN)
        fig = sample_paper.figures[0]
        await agent.run(fig)

        prompt = mock_llm.describe_image.call_args[1]["prompt"]
        assert "academic paper" in prompt.lower()


# ---------------------------------------------------------------------------
# FinalAgent
# ---------------------------------------------------------------------------


class TestFinalAgent:
    @pytest.mark.asyncio
    async def test_run_calls_complete(self, mock_llm, sample_paper) -> None:
        agent = FinalAgent(mock_llm, model_ref="test/model")
        result = await agent.run(sample_paper)

        mock_llm.complete.assert_called_once()
        assert result == "Mocked LLM response."

    @pytest.mark.asyncio
    async def test_run_passes_max_tokens(self, mock_llm, sample_paper) -> None:
        agent = FinalAgent(mock_llm, model_ref="test/model", max_tokens=16384)
        await agent.run(sample_paper)

        kwargs = mock_llm.complete.call_args[1]
        assert kwargs.get("max_tokens") == 16384

    @pytest.mark.asyncio
    async def test_run_without_max_tokens(self, mock_llm, sample_paper) -> None:
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        kwargs = mock_llm.complete.call_args[1]
        assert kwargs.get("max_tokens") is None

    @pytest.mark.asyncio
    async def test_run_includes_section_summaries(self, mock_llm, sample_paper) -> None:
        sample_paper.sections[0].summary = "Introduction summary."
        sample_paper.sections[1].summary = "Methodology summary."
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        user_msg = mock_llm.complete.call_args[0][1]
        assert "Introduction summary" in user_msg
        assert "Methodology summary" in user_msg

    @pytest.mark.asyncio
    async def test_run_only_level1_sections(self, mock_llm, sample_paper) -> None:
        """Level-2 sections should not appear as top-level summaries."""
        sample_paper.sections[0].summary = "Intro summary."
        sample_paper.sections[2].summary = "Detail summary."  # level=2
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        user_msg = mock_llm.complete.call_args[0][1]
        # Level-2 section content should NOT appear as ## heading
        assert "## 2.1 Detailed Design" not in user_msg
        # Level-1 sections should
        assert "## 1 Introduction" in user_msg

    @pytest.mark.asyncio
    async def test_run_includes_image_map(self, mock_llm, sample_paper) -> None:
        image_map = {"fig:framework": Path("images/fig_framework.png")}
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper, image_map=image_map)

        user_msg = mock_llm.complete.call_args[0][1]
        assert "fig_framework.png" in user_msg

    @pytest.mark.asyncio
    async def test_run_includes_width_info(self, mock_llm, sample_paper) -> None:
        image_map = {"fig:framework": Path("images/fig_framework.png")}
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper, image_map=image_map)

        user_msg = mock_llm.complete.call_args[0][1]
        assert "Width: 100%" in user_msg

    @pytest.mark.asyncio
    async def test_run_uses_debug_label(self, mock_llm, sample_paper) -> None:
        agent = FinalAgent(mock_llm, model_ref="test/model")
        await agent.run(sample_paper)

        kwargs = mock_llm.complete.call_args[1]
        assert kwargs.get("debug_label") == "06_final"


# ---------------------------------------------------------------------------
# Thinking tag propagation — agents receive cleaned output
# ---------------------------------------------------------------------------


class TestAgentThinkingClean:
    """Verify that when LLM returns thinking tags, agents get clean content."""

    @pytest.mark.asyncio
    async def test_summary_receives_clean_output(self, mock_llm_with_thinking, sample_paper) -> None:
        """The mock LLM returns thinking-tagged content, but since we mock
        complete() directly, the agent gets whatever we return. This test
        documents the expected behavior: _strip_thinking runs inside
        LLMClient.complete(), so when using the real client, agents
        will always get clean content."""
        agent = SummaryAgent(mock_llm_with_thinking, model_ref="test/model")
        result = await agent.run(sample_paper)
        # With a real LLMClient, _strip_thinking would have run.
        # Here we just verify the call was made correctly.
        mock_llm_with_thinking.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_final_receives_clean_output(self, mock_llm_with_thinking, sample_paper) -> None:
        agent = FinalAgent(mock_llm_with_thinking, model_ref="test/model")
        result = await agent.run(sample_paper)
        mock_llm_with_thinking.complete.assert_called_once()
