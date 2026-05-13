"""Tests for _strip_thinking() — LLM chain-of-thought removal."""

from __future__ import annotations

from paper_reading_agent.llm import _strip_thinking


class TestStripThinkingArabicMark:
    """\u0606...\u0606 tags (DeepSeek / MiniMax)."""

    def test_basic(self) -> None:
        text = "\u0606thinking here\u0606\nReal content."
        assert _strip_thinking(text) == "Real content."

    def test_multiline(self) -> None:
        text = "\u0606\nLine 1\nLine 2\n\u0606\n\n## Summary\nQuest is great."
        result = _strip_thinking(text)
        assert "Line 1" not in result
        assert "## Summary" in result

    def test_multiple_blocks(self) -> None:
        text = "\u0606block1\u0606\nA\n\u0606block2\u0606\nB"
        result = _strip_thinking(text)
        assert "block1" not in result
        assert "block2" not in result
        assert "A" in result
        assert "B" in result


class TestStripThinkingXmlTags:
    """<think>...</think> tags."""

    def test_basic(self) -> None:
        text = "<think>reasoning</think>\nAnswer: 42"
        assert _strip_thinking(text) == "Answer: 42"

    def test_multiline(self) -> None:
        text = "<think>\nStep 1\nStep 2\n</think>\n\nFinal answer."
        result = _strip_thinking(text)
        assert "Step 1" not in result
        assert "Final answer." in result

    def test_case_insensitive(self) -> None:
        text = "<THINK>reasoning</THINK>\nContent"
        result = _strip_thinking(text)
        assert "reasoning" not in result
        assert "Content" in result


class TestStripThinkingNoTags:
    """Text without any thinking tags should pass through unchanged."""

    def test_plain_text(self) -> None:
        text = "Just a normal response."
        assert _strip_thinking(text) == "Just a normal response."

    def test_markdown(self) -> None:
        text = "## Title\n\nParagraph with **bold**."
        assert _strip_thinking(text) == text


class TestStripThinkingCleanup:
    """Blank lines left behind after removal are cleaned up."""

    def test_excess_blanks(self) -> None:
        text = "<think>x</think>\n\n\n\n\nContent"
        result = _strip_thinking(text)
        assert "\n\n\n" not in result
        assert "Content" in result

    def test_strips_leading_trailing_whitespace(self) -> None:
        text = "  \n<think>x</think>\n  Content  \n"
        result = _strip_thinking(text)
        assert result.startswith("Content")
