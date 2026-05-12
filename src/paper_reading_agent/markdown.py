"""Markdown output generation - post-processes the LLM output."""

from __future__ import annotations

import re

from .models import Paper


_THINK_OPEN = "\u0606"
_THINK_CLOSE = "\u0606"


def generate_markdown(paper: Paper, raw_markdown: str) -> str:
    """Post-process the LLM-generated markdown.

    The FinalAgent already inserts image references directly in its output,
    so this function only adds the metadata header and cleans up formatting.

    Args:
        paper: The parsed paper with figure information.
        raw_markdown: The raw markdown from the final agent.

    Returns:
        Processed markdown.
    """
    markdown = raw_markdown

    # Add metadata header
    header = _build_header(paper)
    markdown = header + markdown

    # Clean up formatting artifacts
    markdown = _clean_markdown(markdown)

    return markdown


def _build_header(paper: Paper) -> str:
    """Build a markdown metadata header for the paper."""
    lines = [
        f"# {paper.title}\n",
        f"**Authors**: {', '.join(paper.authors)}\n",
        f"**Arxiv ID**: [{paper.arxiv_id}](https://arxiv.org/abs/{paper.arxiv_id})\n",
        "\n---\n\n",
    ]
    return "".join(lines)


def _clean_markdown(markdown: str) -> str:
    """Clean up common artifacts in the generated markdown."""
    # Strip LLM chain-of-thought tags (e.g. DeepSeek thinking tokens)
    if _THINK_OPEN in markdown:
        pattern = re.escape(_THINK_OPEN) + r"[\s\S]*?" + re.escape(_THINK_CLOSE)
        markdown = re.sub(pattern, "", markdown)

    # Remove duplicate blank lines (more than 2 consecutive)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    # Remove trailing whitespace on lines
    markdown = re.sub(r" +$", "", markdown, flags=re.MULTILINE)

    # Ensure file ends with a newline
    if not markdown.endswith("\n"):
        markdown += "\n"

    return markdown
