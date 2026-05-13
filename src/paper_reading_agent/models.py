"""Data models for the paper reading agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Figure:
    """A figure extracted from the paper."""

    id: str  # label from \label{}, e.g. "fig:architecture"
    caption: str  # caption text
    image_path: Path | None  # local path to the image file (None if not extractable)
    section_id: str = ""  # ID of the section containing this figure
    description: str | None = None  # filled by vision model
    width_percent: float | None = None  # display width as % of container, from \includegraphics[width=...]


@dataclass
class Section:
    """A section of the paper."""

    id: str  # unique identifier, e.g. "sec:intro", "1", etc.
    title: str  # section title
    level: int  # 1 for \section, 2 for \subsection, 3 for \subsubsection
    content: str  # raw/semi-cleaned LaTeX text of this section
    figures: list[Figure] = field(default_factory=list)
    summary: str | None = None  # filled by section agent
    number: str = ""  # section number if available, e.g. "1", "2.1"


@dataclass
class Paper:
    """Structured representation of an academic paper."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    sections: list[Section]
    figures: list[Figure]  # all figures in the paper (also referenced from sections)
    toc: str  # table of contents as text
    source_dir: Path | None = None  # directory with extracted LaTeX source
    overall_summary: str | None = None  # filled by summary agent


@dataclass
class PipelineResult:
    """Final output of the pipeline."""

    paper: Paper
    markdown: str  # the final assembled markdown document
    output_path: Path | None = None  # where the markdown was saved
