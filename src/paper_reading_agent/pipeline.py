"""Pipeline orchestration - coordinates the full paper reading workflow."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from .agents import FinalAgent, SectionAgent, SummaryAgent, VisionAgent
from .config import PipelineConfig, VisionMode
from .debug import DebugLogger
from .fetcher import ArxivFetcher, FetchResult
from .latex_parser import parse_latex
from .llm import LLMClient, MCPVisionClient
from .markdown import generate_markdown
from .models import Paper, PipelineResult
from .pdf_extractor import extract_from_pdf

logger = logging.getLogger(__name__)


class Pipeline:
    """Main orchestration pipeline for reading and summarizing papers.

    Workflow:
    1. Fetch paper source from arxiv (LaTeX preferred, PDF fallback)
    2. Parse the paper into structured sections and figures
    3. Generate overall paper summary (summary_model)
    4. Describe figures using vision model (parallel)
    5. Summarize each section using text model (parallel, section_model)
    6. Assemble final markdown document (final_model)
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_env()

        # Debug logger (None when debug mode is off)
        self.debug: DebugLogger | None = None

        self.effective_vision_mode = self.config.llm.effective_vision_mode

        # LLM client created lazily in run() once we know arxiv_id for debug dir
        self._llm: LLMClient | None = None
        self._fetcher = ArxivFetcher(self.config.fetcher)

        # Agents created lazily alongside LLM client
        self._summary_agent: SummaryAgent | None = None
        self._section_agent: SectionAgent | None = None
        self._vision_agent: VisionAgent | None = None
        self._final_agent: FinalAgent | None = None

    def _init_agents(self, arxiv_id: str) -> None:
        """Initialise LLM client + agents. Creates DebugLogger if debug mode is on."""
        if self.config.debug:
            self.debug = DebugLogger(self.config.debug_dir, arxiv_id)
            logger.info("Debug mode ON — artefacts saved to %s", self.debug.base_dir)

        self._llm = LLMClient(self.config.llm, debug=self.debug)

        llm_cfg = self.config.llm
        self._summary_agent = SummaryAgent(self._llm, model_ref=llm_cfg.summary_model, language=self.config.language)
        self._section_agent = SectionAgent(self._llm, model_ref=llm_cfg.section_model, language=self.config.language)
        self._vision_agent = VisionAgent(self._llm, vision_mode=self.effective_vision_mode, language=self.config.language)
        self._final_agent = FinalAgent(
            self._llm, model_ref=llm_cfg.final_model,
            language=self.config.language,
            max_tokens=llm_cfg.final_max_tokens,
        )

    async def run(self, arxiv_id: str) -> PipelineResult:
        pipeline_start = time.monotonic()

        logger.info("=" * 60)
        logger.info("Starting pipeline for arxiv paper: %s", arxiv_id)
        logger.info("=" * 60)

        self._init_agents(arxiv_id)
        dbg = self.debug

        self._report_vision_mode()

        # Step 1: Fetch
        dbg.tick("01_fetch") if dbg else None
        logger.info("[Step 1/5] Fetching paper from arxiv...")
        fetch_result = await self._fetcher.fetch(arxiv_id)
        dbg.tock("01_fetch") if dbg else 0

        if dbg:
            dbg.save_fetch_info(
                fetch_result.arxiv_id,
                fetch_result.has_latex,
                fetch_result.has_pdf,
                str(fetch_result.source_dir) if fetch_result.source_dir else None,
                str(fetch_result.pdf_path) if fetch_result.pdf_path else None,
            )

        # Step 2: Parse (use cached parsed paper in debug mode if available)
        dbg.tick("02_parse") if dbg else None
        logger.info("[Step 2/5] Parsing paper structure...")
        paper = self._parse_paper(fetch_result)
        dbg.tock("02_parse") if dbg else 0

        if dbg:
            dbg.save_parsed_paper(paper)

        # Step 3: Summary
        dbg.tick("03_summary") if dbg else None
        logger.info("[Step 3/6] Generating overall paper summary...")
        paper.overall_summary = await self._summary_agent.run(paper)
        dbg.tock("03_summary", detail=self.config.llm.summary_model) if dbg else 0

        # Step 4: Vision
        vision_label = self.effective_vision_mode.value
        dbg.tick("04_vision") if dbg else None
        logger.info("[Step 4/6] Describing %d figures (vision mode: %s)...",
                     len(paper.figures), vision_label)
        await self._describe_figures(paper)
        dbg.tock("04_vision", detail=vision_label) if dbg else 0

        # Step 5: Sections (chapter-level only, parallel with semaphore)
        chapter_sections = [s for s in paper.sections if s.level == 1]
        dbg.tick("05_sections") if dbg else None
        logger.info("[Step 5/6] Summarizing %d chapters...", len(chapter_sections))
        await self._summarize_sections(paper)
        dbg.tock("05_sections", detail=f"{len(chapter_sections)} chapters") if dbg else 0

        # Step 6: Final — build image_map first so LLM can insert ![caption](path)
        image_map = self._build_image_map(paper) if self.config.include_images else {}
        dbg.tick("06_final") if dbg else None
        logger.info("[Step 6/6] Assembling final markdown document...")
        raw_markdown = await self._final_agent.run(paper, image_map=image_map)
        dbg.tock("05_final", detail=self.config.llm.final_model) if dbg else 0

        markdown = generate_markdown(paper, raw_markdown)
        output_path = self._save_output(paper, markdown)

        # In debug mode, also copy output into the debug directory
        if dbg:
            self._copy_output_to_debug(paper, markdown, output_path)

        # Timing report
        total_ms = (time.monotonic() - pipeline_start) * 1000
        if dbg:
            dbg.write_timing_report()
            logger.info("Debug artefacts saved to: %s", dbg.base_dir)

        logger.info("=" * 60)
        logger.info("Pipeline complete! Output: %s", output_path)
        if dbg:
            total = dbg.total_ms
            total_str = f"{total:.0f}ms" if total < 1000 else f"{total/1000:.2f}s"
            logger.info("Total time: %s", total_str)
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
        configured = self.config.llm.vision_mode
        effective = self.effective_vision_mode

        if effective == VisionMode.SKIP:
            if configured != VisionMode.SKIP:
                logger.warning(
                    "⚠ No vision provider/MCP configured (vision_mode=%s). "
                    "Fell back to skip. Figures will only have captions.",
                    configured.value,
                )
            else:
                logger.info("Vision mode: skip — captions only.")
        elif effective == VisionMode.MCP and configured == VisionMode.API:
            mcp = self.config.llm.mcp
            transport_info = (f"stdio: {mcp.command} {' '.join(mcp.args)}"
                              if mcp.transport == "stdio" else mcp.server_url)
            logger.warning(
                "⚠ No vision provider configured. Fell back to MCP (%s).",
                transport_info,
            )
        elif effective == VisionMode.API and configured == VisionMode.MCP:
            logger.warning("⚠ No MCP server configured. Fell back to vision API.")
        else:
            mcp = self.config.llm.mcp
            if effective == VisionMode.MCP and mcp.transport == "stdio":
                logger.info("Vision mode: MCP (stdio: %s %s, tool=%s)",
                            mcp.command, " ".join(mcp.args), mcp.tool_name)
            else:
                logger.info("Vision mode: %s", effective.value)

    # ------------------------------------------------------------------
    # Paper parsing (with debug cache fast-path)
    # ------------------------------------------------------------------

    def _parse_paper(self, fetch_result: FetchResult) -> Paper:
        # Debug fast-path: try loading cached parsed paper
        if self.debug:
            cached = self.debug.load_parsed_paper()
            if cached is not None:
                logger.info("Using cached parsed paper from debug dir (fast-path)")
                return cached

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
        if not paper.figures:
            logger.info("No figures found in paper")
            return

        if self.effective_vision_mode == VisionMode.SKIP:
            for fig in paper.figures:
                fig.description = VisionAgent._caption_fallback(fig, reason="vision_mode=skip")
            logger.info("Skipped image description (%d figures, captions only)", len(paper.figures))
            return

        # If MCP mode, open an MCPVisionClient session for the duration of
        # figure description (keeps the subprocess alive across all calls).
        if self.effective_vision_mode == VisionMode.MCP:
            async with MCPVisionClient(self.config.llm.mcp, debug=self.debug) as mcp_client:
                assert self._llm is not None
                self._llm.set_mcp_client(mcp_client)
                try:
                    await self._run_vision_tasks(paper)
                finally:
                    self._llm.set_mcp_client(None)
        else:
            await self._run_vision_tasks(paper)

    async def _run_vision_tasks(self, paper: Paper) -> None:
        """Launch vision description tasks for all figures with accessible images."""
        self._convert_pdf_figures(paper)

        tasks = []
        task_figures = []

        for fig in paper.figures:
            if fig.image_path and fig.image_path.exists():
                tasks.append(self._vision_agent.run(fig))
                task_figures.append(fig)
            else:
                fig.description = VisionAgent._caption_fallback(fig, reason="image file not found")

        if tasks:
            descriptions = await asyncio.gather(*tasks, return_exceptions=True)
            for fig, result in zip(task_figures, descriptions):
                if isinstance(result, Exception):
                    logger.error("Failed to describe figure %s: %s", fig.id, result)
                    fig.description = VisionAgent._caption_fallback(
                        fig, reason=f"description failed: {result}"
                    )
                else:
                    fig.description = result

    # ------------------------------------------------------------------
    # Section summarization
    # ------------------------------------------------------------------

    async def _summarize_sections(self, paper: Paper) -> None:
        # Only summarize top-level chapters (level == 1).
        # Level 1 sections already contain all subsection content from the parser.
        chapter_sections = [s for s in paper.sections if s.level == 1]
        if not chapter_sections:
            return

        semaphore = asyncio.Semaphore(self.config.llm.max_concurrent_sections)

        async def _summarize_with_limit(section: Section) -> None:
            async with semaphore:
                section.summary = await self._section_agent.run(paper, section)

        tasks = [_summarize_with_limit(s) for s in chapter_sections]
        await asyncio.gather(*tasks, return_exceptions=True)

        for section in chapter_sections:
            if section.summary is None:
                section.summary = f"[Summary generation failed for: {section.title}]"

    # ------------------------------------------------------------------
    # Image map (computed before FinalAgent so LLM can reference images)
    # ------------------------------------------------------------------

    def _build_image_map(self, paper: Paper) -> dict[str, Path]:
        """Build figure_id -> relative output path mapping."""
        safe_id = paper.arxiv_id.replace("/", "_")
        image_map: dict[str, Path] = {}
        for fig in paper.figures:
            if fig.image_path and fig.image_path.exists():
                img_name = fig.image_path.name
                # PDF images are already converted to PNG by _convert_pdf_figures()
                if fig.image_path.suffix.lower() == ".pdf":
                    img_name = fig.image_path.stem + ".png"
                rel_path = Path(f"{safe_id}_images") / img_name
                image_map[fig.id] = rel_path
        return image_map

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _save_output(self, paper: Paper, markdown: str) -> Path:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        safe_id = paper.arxiv_id.replace("/", "_")
        output_path = self.config.output_dir / f"{safe_id}_summary.md"

        output_path.write_text(markdown, encoding="utf-8")
        logger.info("Saved output to: %s", output_path)

        if self.config.include_images:
            img_dir = self.config.output_dir / f"{safe_id}_images"
            img_dir.mkdir(parents=True, exist_ok=True)
            for fig in paper.figures:
                if fig.image_path and fig.image_path.exists():
                    src = fig.image_path
                    # Convert PDF images to PNG (Markdown can't render PDF)
                    if src.suffix.lower() == ".pdf":
                        dest = img_dir / (src.stem + ".png")
                        if not dest.exists():
                            self._convert_pdf_to_png(src, dest)
                    else:
                        dest = img_dir / src.name
                        if not dest.exists():
                            dest.write_bytes(src.read_bytes())
                            logger.debug("Copied image: %s", src.name)

        return output_path

    @staticmethod
    def _convert_pdf_figures(paper: Paper) -> None:
        """Convert any PDF figure images to PNG in-place (next to the original).

        Many vision tools (MCP or API) cannot render PDF images, so we convert
        them before the vision step.  The converted PNG is placed alongside the
        original PDF and ``fig.image_path`` is updated to point at the PNG.
        This also benefits the final output step which already prefers PNG.
        """
        for fig in paper.figures:
            if fig.image_path and fig.image_path.exists() and fig.image_path.suffix.lower() == ".pdf":
                png_path = fig.image_path.with_suffix(".png")
                if not png_path.exists():
                    Pipeline._convert_pdf_to_png(fig.image_path, png_path)
                if png_path.exists():
                    fig.image_path = png_path
                    logger.debug("Converted figure %s: PDF → PNG (%s)", fig.id, png_path.name)
                else:
                    logger.warning("Failed to convert figure %s from PDF; vision may fail", fig.id)

    @staticmethod
    def _convert_pdf_to_png(src: Path, dest: Path) -> None:
        """Convert a PDF image to PNG using PyMuPDF."""
        try:
            import fitz

            doc = fitz.open(str(src))
            page = doc.load_page(0)  # first page only
            # Use a reasonable DPI for quality (2x = ~144 DPI)
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            pix.save(str(dest))
            doc.close()
            logger.debug("Converted PDF→PNG: %s → %s", src.name, dest.name)
        except Exception as e:
            logger.warning("Failed to convert %s to PNG: %s", src.name, e)
            # Fallback: copy the PDF as-is (won't render in most MD viewers)
            dest.with_suffix(".pdf").write_bytes(src.read_bytes())

    def _copy_output_to_debug(self, paper: Paper, markdown: str, output_path: Path) -> None:
        """Copy the final output (markdown + images) into the debug directory."""
        if not self.debug:
            return

        dbg_dir = self.debug.base_dir
        safe_id = paper.arxiv_id.replace("/", "_")

        # Copy markdown
        debug_md = dbg_dir / f"{safe_id}_summary.md"
        debug_md.write_text(markdown, encoding="utf-8")

        # Copy images directory if it exists
        src_img_dir = self.config.output_dir / f"{safe_id}_images"
        if src_img_dir.exists():
            dst_img_dir = dbg_dir / f"{safe_id}_images"
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            for img_file in src_img_dir.iterdir():
                dst = dst_img_dir / img_file.name
                if not dst.exists():
                    dst.write_bytes(img_file.read_bytes())

        logger.info("Output copied to debug dir: %s", dbg_dir)
