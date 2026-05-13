"""Shared fixtures for paper-reading-agent tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from paper_reading_agent.config import LLMConfig, Language, VisionMode
from paper_reading_agent.llm import LLMClient
from paper_reading_agent.models import Figure, Paper, Section


# ---------------------------------------------------------------------------
# Sample paper fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_paper(tmp_path: Path) -> Paper:
    """Return a minimal but realistic Paper object.

    Creates two PNG image files so that VisionAgent / Pipeline can resolve paths.
    """
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    fig1_path = img_dir / "fig_framework.png"
    fig1_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)  # minimal PNG header

    fig2_path = img_dir / "fig_query.png"
    fig2_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    figures = [
        Figure(
            id="fig:framework",
            caption="Comparison between Dense Attention and Quest.",
            image_path=fig1_path,
            section_id="sec:intro",
            description=None,
            width_percent=100.0,
        ),
        Figure(
            id="fig:query",
            caption="Attention map showing query-aware criticality.",
            image_path=fig2_path,
            section_id="sec:method",
            description=None,
            width_percent=45.0,
        ),
    ]

    sections = [
        Section(
            id="sec:intro",
            title="Introduction",
            level=1,
            content="Long-context LLM inference is challenging...",
            figures=[figures[0]],
            summary=None,
            number="1",
        ),
        Section(
            id="sec:method",
            title="Methodology",
            level=1,
            content="We propose Quest, a query-aware KV cache selection algorithm...",
            figures=[figures[1]],
            summary=None,
            number="2",
        ),
        Section(
            id="sec:method:detail",
            title="Detailed Design",
            level=2,
            content="Quest uses per-page min/max Key vectors...",
            figures=[],
            summary=None,
            number="2.1",
        ),
    ]

    return Paper(
        arxiv_id="2406.10774",
        title="Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference",
        abstract="As the demand for long-context LLMs increases...",
        authors=["Alice Smith", "Bob Jones"],
        sections=sections,
        figures=figures,
        toc="1 Introduction\n2 Methodology\n  2.1 Detailed Design\n3 Experiments",
        source_dir=tmp_path,
    )


# ---------------------------------------------------------------------------
# Mock LLMClient fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm() -> LLMClient:
    """Return an LLMClient with ``complete()`` and ``describe_image()`` mocked.

    - ``complete()`` returns a fixed string by default.
    - ``describe_image()`` returns a fixed description.
    Both are ``AsyncMock`` instances so callers can ``assert_called_once()``
    etc.
    """
    config = LLMConfig()
    client = LLMClient(config)

    client.complete = AsyncMock(return_value="Mocked LLM response.")
    client.describe_image = AsyncMock(return_value="A plot showing performance curves.")
    return client


@pytest.fixture
def mock_llm_with_thinking() -> LLMClient:
    """LLMClient whose ``complete()`` returns thinking-tagged content.

    Used to verify that agents receive cleaned output.
    """
    config = LLMConfig()
    client = LLMClient(config)

    think_block = "\u0606\nI need to analyze this paper carefully.\nLet me organize key points.\n\u0606\n"
    client.complete = AsyncMock(return_value=think_block + "The paper proposes Quest for efficient inference.")
    client.describe_image = AsyncMock(return_value="A bar chart comparing methods.")
    return client
