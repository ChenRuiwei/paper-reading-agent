"""Markdown output generation - post-processes the LLM output with image insertion."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .config import PipelineConfig
from .models import Figure, Paper

logger = logging.getLogger(__name__)


def generate_markdown(paper: Paper, raw_markdown: str, config: PipelineConfig) -> str:
    """Post-process the LLM-generated markdown to insert images and polish formatting.

    Args:
        paper: The parsed paper with figure information.
        raw_markdown: The raw markdown from the final agent.
        config: Pipeline configuration.

    Returns:
        Processed markdown with images properly inserted.
    """
    markdown = raw_markdown

    # Build image mapping: figure id -> relative path in output
    safe_id = paper.arxiv_id.replace("/", "_")
    image_map: dict[str, Path] = {}

    if config.include_images:
        for fig in paper.figures:
            if fig.image_path and fig.image_path.exists():
                # Use relative path from the markdown file to the image
                rel_path = Path(f"{safe_id}_images") / fig.image_path.name
                image_map[fig.id] = rel_path

    # Insert images where figure descriptions appear
    markdown = _insert_images(markdown, paper, image_map)

    # Add metadata header
    header = _build_header(paper)
    markdown = header + markdown

    # Clean up any remaining raw LaTeX artifacts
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


def _insert_images(
    markdown: str,
    paper: Paper,
    image_map: dict[str, Path],
) -> str:
    """Insert image references into the markdown where figures are mentioned.

    The LLM output may reference figures by their labels (e.g., "Figure fig:architecture").
    We replace these references with actual markdown image syntax or figure blocks.
    """
    for fig in paper.figures:
        if fig.id not in image_map:
            continue

        img_path = image_map[fig.id]

        # Build the image block
        caption = fig.caption or fig.id
        img_block = (
            f"\n> **Figure: {caption}**\n>\n"
            f"> ![{caption}]({img_path})\n"
        )

        # Strategy 1: Look for explicit figure references like "Figure fig:xxx" or "[Figure: fig:xxx]"
        # Replace the figure description block with image + description
        patterns = [
            # Match "[Figure: fig:xxx]" blocks (from our section agent injection)
            re.compile(
                rf"\[Figure:\s*{re.escape(fig.id)}\][^\[]*?(?:\n\n|\Z)",
                re.DOTALL,
            ),
            # Match "Figure fig:xxx" inline references
            re.compile(rf"Figure\s+{re.escape(fig.id)}"),
            # Match "Figure X" where X matches the figure label without "fig:" prefix
            re.compile(rf"Figure\s+{re.escape(fig.id.replace('fig:', ''))}"),
        ]

        inserted = False
        for pattern in patterns:
            if pattern.search(markdown):
                # Insert the image block before the first match
                match = pattern.search(markdown)
                insert_pos = match.start()
                markdown = markdown[:insert_pos] + img_block + markdown[insert_pos:]
                inserted = True
                break

        if not inserted and fig.description:
            # Strategy 2: Look for the figure description text in the markdown
            # and insert the image before it
            desc_snippet = fig.description[:100]  # first 100 chars of description
            if desc_snippet and desc_snippet in markdown:
                pos = markdown.find(desc_snippet)
                # Find the start of the line
                line_start = markdown.rfind("\n", 0, pos)
                if line_start == -1:
                    line_start = 0
                else:
                    line_start += 1
                markdown = markdown[:line_start] + img_block + markdown[line_start:]
            else:
                # Strategy 3: Append to the end of the section where this figure belongs
                # Find the section that contains this figure
                for section in paper.sections:
                    if any(f.id == fig.id for f in section.figures):
                        # Find the section heading in markdown
                        heading = section.title
                        heading_pattern = re.compile(
                            rf"^#+\s+{re.escape(heading)}", re.MULTILINE
                        )
                        match = heading_pattern.search(markdown)
                        if match:
                            # Find the next heading or end of section
                            next_heading = heading_pattern.search(markdown, match.end())
                            if next_heading:
                                insert_pos = next_heading.start()
                            else:
                                insert_pos = len(markdown)
                            markdown = (
                                markdown[:insert_pos]
                                + img_block
                                + "\n"
                                + markdown[insert_pos:]
                            )
                        break

    return markdown


def _clean_markdown(markdown: str) -> str:
    """Clean up common artifacts in the generated markdown."""
    # Remove duplicate blank lines (more than 2 consecutive)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    # Remove trailing whitespace on lines
    markdown = re.sub(r" +$", "", markdown, flags=re.MULTILINE)

    # Ensure file ends with a newline
    if not markdown.endswith("\n"):
        markdown += "\n"

    return markdown
