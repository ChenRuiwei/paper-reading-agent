"""Pipeline orchestration - coordinates the full paper reading workflow."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from .agents import FinalAgent, SectionAgent, SummaryAgent, VisionAgent
from .config import PipelineConfig, VisionMode
from .fetcher import ArxivFetcher, FetchResult
from .latex_parser import parse_latex
from .llm import LLMClient
from .markdown import generate_markdown
from .models import Paper, PipelineResult
from .pdf_extractor import extract_from_pdf

logger = logging.getLogger(__name__)


class Pipeline:
    """Main orchestration pipeline for reading and summarizing papers.

    Workflow:
    1. Fetch paper source from arxiv (LaTeX preferred, PDF fallback)
    2. Parse the paper into structured sections and figures
    3. Generate overall paper summary
    4. Describe figures using vision model (parallel) — with fallback chain
    5. Summarize each section using text model (parallel, with context)
    6. Assemble final markdown document
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_env()
        self.llm = LLMClient(self.config.llm)
        self.fetcher = ArxivFetcher(self.config.fetcher)

        # Resolve effective vision mode (with fallback chain)
        self.effective_vision_mode = self.config.llm.effective_vision_mode

        # Initialize agents
        self.summary_agent = SummaryAgent(self.llm)
        self.section_agent = SectionAgent(self.llm)
        self.vision_agent = VisionAgent(self.llm, vision_mode=self.effective_vision_mode)
        self.final_agent = FinalAgent(self.llm)

    async def run(self, arxiv_id: str) -> PipelineResult:
        """Run the full pipeline on an arxiv paper.

        Args:
            arxiv_id: Arxiv paper ID (e.g., "2301.01234" or full URL).

        Returns:
            PipelineResult with the paper data and generated markdown.
        """
        logger.info("=" * 60)
        logger.info("Starting pipeline for arxiv paper: %s", arxiv_id)
        logger.info("=" * 60)

        # Print effective vision mode (with fallback warning if different from configured)
        self._report_vision_mode()

        # Step 1: Fetch the paper
        logger.info("[Step 1/6] Fetching paper from arxiv...")
        fetch_result = await self.fetcher.fetch(arxiv_id)

        # Step 2: Parse the paper
        logger.info("[Step 2/6] Parsing paper structure...")
        paper = self._parse_paper(fetch_result)

        # Step 3: Generate overall summary
        logger.info("[Step 3/6] Generating overall paper summary...")
        paper.overall_summary = await self.summary_agent.run(paper)

        # Step 4: Describe figures with vision model (parallel)
        vision_label = self.effective_vision_mode.value
        logger.info(
            "[Step 4/6] Describing %d figures (vision mode: %s)...",
            len(paper.figures),
            vision_label,
        )
        await self._describe_figures(paper)

        # Step 5: Summarize each section (parallel, with context)
        main_sections = [s for s in paper.sections if s.level <= 99]
        logger.info("[Step 5/6] Summarizing %d sections...", len(main_sections))
        await self._summarize_sections(paper)

        # Step 6: Assemble final document
        logger.info("[Step 6/6] Assembling final markdown document...")
        raw_markdown = await self.final_agent.run(paper)

        # Post-process: insert actual images into the markdown
        markdown = generate_markdown(paper, raw_markdown, self.config)

        # Save output
        output_path = self._save_output(paper, markdown)

        logger.info("=" * 60)
        logger.info("Pipeline complete! Output: %s", output_path)
        logger.info("=" * 60)

        return PipelineResult(
            paper=paper,
            markdown=markdown,
            output_path=output_path,
        )

    # ------------------------------------------------------------------
    # Vision mode reporting
    # ------------------------------------------------------------------

    def _report_vision_mode(self) -> None:
        """Print the effective vision mode and warn on fallbacks."""
        configured = self.config.llm.vision_mode
        effective = self.effective_vision_mode

        if effective == VisionMode.SKIP:
            if configured == VisionMode.API:
                logger.warning(
                    "⚠ No vision API key/base_url configured (vision_mode=api). "
                    "Fell back to vision_mode=skip. "
                    "Figures will only have captions — no visual understanding.\n"
                    "To fix: set vision_api_key / vision_base_url, or configure an "
                    "MCP server (vision_mode=mcp + mcp_server_url)."
                )
            elif configured == VisionMode.MCP:
                logger.warning(
                    "⚠ No MCP server URL configured (vision_mode=mcp). "
                    "Fell back to vision_mode=skip. "
                    "Figures will only have captions — no visual understanding.\n"
                    "To fix: set mcp_server_url, or configure a vision API "
                    "(vision_mode=api + vision_api_key)."
                )
            else:
                logger.info(
                    "Vision mode: skip — figures will have captions only. "
                    "No vision model will be used."
                )
        elif effective == VisionMode.MCP and configured == VisionMode.API:
            logger.warning(
                "⚠ No vision API key/base_url configured (vision_mode=api). "
                "Fell back to MCP server at %s. "
                "To use a vision API directly, set vision_api_key / vision_base_url.",
                self.config.llm.mcp.server_url,
            )
        elif effective == VisionMode.API and configured == VisionMode.MCP:
            logger.warning(
                "⚠ No MCP server URL configured (vision_mode=mcp). "
                "Fell back to vision API. "
                "To use MCP, set mcp_server_url.",
            )
        else:
            logger.info("Vision mode: %s", effective.value)

    # ------------------------------------------------------------------
    # Paper parsing
    # ------------------------------------------------------------------

    def _parse_paper(self, fetch_result: FetchResult) -> Paper:
        """Parse the paper from fetch result, choosing the appropriate parser."""
        if fetch_result.has_latex:
            logger.info("Using LaTeX parser")
            return parse_latex(fetch_result.source_dir, fetch_result.arxiv_id)
        elif fetch_result.has_pdf:
            logger.info("Using PDF extractor (fallback)")
            return extract_from_pdf(fetch_result.pdf_path, fetch_result.arxiv_id)
        else:
            raise RuntimeError("No parseable content available from fetch result")

    # ------------------------------------------------------------------
    # Figure description
    # ------------------------------------------------------------------

    async def _describe_figures(self, paper: Paper) -> None:
        """Describe all figures in parallel using the configured vision mode."""
        if not paper.figures:
            logger.info("No figures found in paper")
            return

        if self.effective_vision_mode == VisionMode.SKIP:
            # Fast path: assign caption-only placeholders without any API calls
            for fig in paper.figures:
                fig.description = VisionAgent._caption_fallback(
                    fig, reason="vision_mode=skip"
                )
            logger.info(
                "Skipped image description (%d figures, captions only)",
                len(paper.figures),
            )
            return

        # Create tasks for all figures with images
        tasks = []
        task_figures: list[Figure] = []  # parallel list to map results back

        for fig in paper.figures:
            if fig.image_path and fig.image_path.exists():
                tasks.append(self.vision_agent.run(fig))
                task_figures.append(fig)
            else:
                # No image file - use caption as fallback description
                fig.description = VisionAgent._caption_fallback(
                    fig, reason="image file not found"
                )

        if tasks:
            descriptions = await asyncio.gather(*tasks, return_exceptions=True)
            for fig, result in zip(task_figures, descriptions):
                if isinstance(result, Exception):
                    logger.error(
                        "Failed to describe figure %s: %s", fig.id, result
                    )
                    fig.description = VisionAgent._caption_fallback(
                        fig, reason=f"description failed: {result}"
                    )
                else:
                    fig.description = result

    # ------------------------------------------------------------------
    # Section summarization
    # ------------------------------------------------------------------

    async def _summarize_sections(self, paper: Paper) -> None:
        """Summarize all main sections in parallel with bounded concurrency."""
        main_sections = [s for s in paper.sections if s.level <= 99]
        if not main_sections:
            return

        semaphore = asyncio.Semaphore(self.config.llm.max_concurrent_sections)

        async def _summarize_with_limit(section: Section) -> None:
            async with semaphore:
                section.summary = await self.section_agent.run(paper, section)

        tasks = [_summarize_with_limit(s) for s in main_sections]
        await asyncio.gather(*tasks, return_exceptions=True)

        # Check for failures
        for section in main_sections:
            if section.summary is None:
                section.summary = f"[Summary generation failed for: {section.title}]"

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _save_output(self, paper: Paper, markdown: str) -> Path:
        """Save the markdown output to a file."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        # Create a filename-safe version of the arxiv ID
        safe_id = paper.arxiv_id.replace("/", "_")
        output_path = self.config.output_dir / f"{safe_id}_summary.md"

        output_path.write_text(markdown, encoding="utf-8")
        logger.info("Saved output to: %s", output_path)

        # Also copy images to the output directory if configured
        if self.config.include_images:
            img_dir = self.config.output_dir / f"{safe_id}_images"
            img_dir.mkdir(parents=True, exist_ok=True)
            for fig in paper.figures:
                if fig.image_path and fig.image_path.exists():
                    dest = img_dir / fig.image_path.name
                    if not dest.exists():
                        dest.write_bytes(fig.image_path.read_bytes())
                        logger.debug("Copied image: %s", fig.image_path.name)

        return output_path
