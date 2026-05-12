"""Agent definitions - summary, section, vision, and final assembly agents."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import VisionMode
from .llm import LLMClient
from .models import Figure, Paper, Section

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM_PROMPT = """\
You are an expert academic paper analyst. Your task is to provide a clear, \
structured summary of a research paper. Focus on:

1. **Problem**: What problem does the paper address?
2. **Approach**: What is the key idea or methodology?
3. **Key Contributions**: What are the main contributions claimed?
4. **Results**: What are the most important results?

Write in a concise, technical style suitable for researchers in the field. \
The summary should be 3-5 paragraphs and capture the essence of the paper.
"""

SUMMARY_USER_TEMPLATE = """\
## Paper: {title}

### Authors
{authors}

### Abstract
{abstract}

### Paper Structure (Table of Contents)
{toc}

### Key Content Highlights
{content_highlights}

Please provide a comprehensive summary of this paper.
"""

SECTION_SYSTEM_PROMPT = """\
You are an expert academic paper analyst. Your task is to summarize a \
specific section of a research paper. You will be given:

1. The overall paper summary for context
2. The paper's table of contents for structural understanding
3. The section content to summarize

Provide a clear, detailed summary that:
- Explains the key ideas and arguments in this section
- Connects this section to the paper's overall narrative
- Highlights important definitions, theorems, or results
- Notes any figures and their significance (figure descriptions are provided inline)

Write in a concise, technical style. Aim for 2-4 paragraphs unless the section \
is very brief or very long.
"""

SECTION_USER_TEMPLATE = """\
## Paper: {title}

### Overall Summary
{overall_summary}

### Table of Contents
{toc}

---

## Section: {section_number} {section_title}

### Section Content
{section_content}

Please summarize this section in the context of the paper above.
"""

VISION_PROMPT = """\
This is a figure from an academic paper. Please provide a detailed description \
that covers:

1. **Type**: What type of figure is this (e.g., architecture diagram, plot, table, \
schematic, flowchart)?
2. **Key Elements**: What are the main visual elements and their relationships?
3. **Data/Trends**: If it's a plot, what are the key data trends and comparisons shown?
4. **Labels**: What are the important labels, axes, or annotations?
5. **Significance**: What does this figure contribute to the paper's argument?

Be specific and thorough so that a reader can understand the figure without seeing it.
"""

FINAL_SYSTEM_PROMPT = """\
You are an expert academic paper summarizer and editor. Your task is to \
assemble a coherent, well-structured markdown document from:

1. An overall paper summary
2. Individual section summaries
3. Figure descriptions

Your output should be a complete, self-contained markdown document that \
presents the paper's content in a clear, readable format. Requirements:

- Start with a title, authors, and abstract section
- Include the overall summary
- Present each section's summary with appropriate heading levels
- Insert figure descriptions in the appropriate locations
- Use proper markdown formatting (headers, lists, emphasis, etc.)
- Add a brief "Key Takeaways" section at the end
- Do NOT fabricate content that is not supported by the provided summaries
- Keep the document focused and avoid redundancy
"""

FINAL_USER_TEMPLATE = """\
## Paper Metadata
- **Title**: {title}
- **Authors**: {authors}
- **Arxiv ID**: {arxiv_id}

## Abstract
{abstract}

## Overall Summary
{overall_summary}

## Section Summaries
{section_summaries}

## Figure Descriptions
{figure_descriptions}

Please assemble these components into a well-structured markdown document.
"""


# ---------------------------------------------------------------------------
# Agent classes
# ---------------------------------------------------------------------------

class SummaryAgent:
    """Generates the overall paper summary."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def run(self, paper: Paper) -> str:
        """Generate an overall summary of the paper."""
        # Build content highlights from first few paragraphs of each section
        highlights_parts = []
        for section in paper.sections:
            if section.level > 2:  # skip very deep subsections for overview
                continue
            # Take first 500 chars of each section as a highlight
            snippet = section.content[:500]
            if snippet.strip():
                highlights_parts.append(f"**{section.title}**: {snippet}...")

        content_highlights = "\n\n".join(highlights_parts)
        authors_text = ", ".join(paper.authors)

        user_msg = SUMMARY_USER_TEMPLATE.format(
            title=paper.title,
            authors=authors_text,
            abstract=paper.abstract,
            toc=paper.toc,
            content_highlights=content_highlights,
        )

        logger.info("Generating overall summary for '%s'", paper.title)
        summary = await self.llm.complete(SUMMARY_SYSTEM_PROMPT, user_msg)
        logger.info("Overall summary generated: %d chars", len(summary))
        return summary


class SectionAgent:
    """Generates summaries for individual paper sections."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def run(self, paper: Paper, section: Section) -> str:
        """Generate a summary of a specific section."""
        # Build section content with inline figure descriptions
        section_content = section.content
        for fig in section.figures:
            if fig.description:
                section_content += (
                    f"\n\n[Figure: {fig.id}]\n"
                    f"Caption: {fig.caption}\n"
                    f"Description: {fig.description}\n"
                )

        section_number = f"{section.number} " if section.number else ""
        authors_text = ", ".join(paper.authors)

        user_msg = SECTION_USER_TEMPLATE.format(
            title=paper.title,
            overall_summary=paper.overall_summary or "Not yet available.",
            toc=paper.toc,
            section_number=section_number,
            section_title=section.title,
            section_content=section_content,
        )

        logger.info(
            "Summarizing section '%s %s' (%d chars)",
            section_number,
            section.title,
            len(section.content),
        )
        summary = await self.llm.complete(SECTION_SYSTEM_PROMPT, user_msg)
        logger.info("Section summary generated: %d chars", len(summary))
        return summary


class VisionAgent:
    """Generates text descriptions of figures.

    Supports three modes (controlled by ``vision_mode``):
      - **api**  – call a multimodal LLM API
      - **mcp**  – call an MCP server tool for image understanding
      - **skip** – generate a caption-only placeholder (no model needed)
    """

    def __init__(self, llm: LLMClient, vision_mode: VisionMode) -> None:
        self.llm = llm
        self.vision_mode = vision_mode

    async def run(self, figure: Figure) -> str:
        """Generate a text description of a figure."""
        # --- skip mode: caption-only placeholder ---
        if self.vision_mode == VisionMode.SKIP:
            return self._caption_fallback(figure, reason="vision_mode=skip")

        # --- no image file available ---
        if not figure.image_path or not figure.image_path.exists():
            logger.warning(
                "Figure %s has no accessible image file, using caption only",
                figure.id,
            )
            return self._caption_fallback(figure, reason="image file not found")

        # --- api / mcp mode ---
        logger.info(
            "Describing figure: %s (%s) via %s",
            figure.id,
            figure.image_path.name,
            self.vision_mode.value,
        )
        description = await self.llm.describe_image(
            image_path=figure.image_path,
            prompt=VISION_PROMPT,
            caption=figure.caption,
        )
        return description

    @staticmethod
    def _caption_fallback(figure: Figure, reason: str = "") -> str:
        """Build a caption-only placeholder when vision is unavailable."""
        parts: list[str] = []

        if figure.caption:
            parts.append(f"[Image not described ({reason})]")
            parts.append(f"Caption: {figure.caption}")
        else:
            parts.append(f"[Image not described ({reason}), no caption available]")

        return "\n".join(parts)


class FinalAgent:
    """Assembles the final markdown document from all components."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def run(self, paper: Paper) -> str:
        """Assemble the final markdown document."""
        # Build section summaries text
        summaries_parts = []
        for section in paper.sections:
            if section.level > 99:  # skip marked sections like bibliography
                continue
            heading = "#" * min(section.level + 1, 4)  # ## for sections, ### for subsections
            section_number = f"{section.number} " if section.number else ""
            summary = section.summary or "[No summary available]"
            summaries_parts.append(
                f"{heading} {section_number}{section.title}\n\n{summary}"
            )

        section_summaries = "\n\n".join(summaries_parts)

        # Build figure descriptions text
        fig_parts = []
        for fig in paper.figures:
            desc = fig.description or "[No description available]"
            caption = fig.caption or "No caption"
            fig_parts.append(f"**Figure {fig.id}**\n- Caption: {caption}\n- Description: {desc}")

        figure_descriptions = "\n\n".join(fig_parts)
        authors_text = ", ".join(paper.authors)

        user_msg = FINAL_USER_TEMPLATE.format(
            title=paper.title,
            authors=authors_text,
            arxiv_id=paper.arxiv_id,
            abstract=paper.abstract,
            overall_summary=paper.overall_summary or "Not available.",
            section_summaries=section_summaries,
            figure_descriptions=figure_descriptions,
        )

        logger.info("Assembling final document for '%s'", paper.title)
        markdown = await self.llm.complete(FINAL_SYSTEM_PROMPT, user_msg)
        logger.info("Final document assembled: %d chars", len(markdown))
        return markdown
