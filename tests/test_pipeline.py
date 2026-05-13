"""Tests for Pipeline helper methods — PDF conversion, image map, figure description."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from paper_reading_agent.config import PipelineConfig, VisionMode
from paper_reading_agent.models import Figure, Paper, Section
from paper_reading_agent.pipeline import Pipeline


# ---------------------------------------------------------------------------
# _convert_pdf_figures
# ---------------------------------------------------------------------------


class TestConvertPdfFigures:
    def test_converts_pdf_to_png(self, tmp_path: Path) -> None:
        """PDF figure paths should be updated to PNG after conversion."""
        # Create a minimal PDF (PyMuPDF can open it)
        import fitz

        doc = fitz.open()
        doc.new_page(width=100, height=100)
        pdf_path = tmp_path / "fig_test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        paper = Paper(
            arxiv_id="test",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(
                    id="fig:test",
                    caption="Test figure",
                    image_path=pdf_path,
                    width_percent=100.0,
                )
            ],
            toc="",
        )

        Pipeline._convert_pdf_figures(paper)

        assert paper.figures[0].image_path.suffix == ".png"
        assert paper.figures[0].image_path.exists()

    def test_skips_non_pdf(self, tmp_path: Path) -> None:
        """Non-PDF figures should be left unchanged."""
        png_path = tmp_path / "fig_test.png"
        png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)

        paper = Paper(
            arxiv_id="test",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:test", caption="Test", image_path=png_path)
            ],
            toc="",
        )

        Pipeline._convert_pdf_figures(paper)
        assert paper.figures[0].image_path == png_path

    def test_skips_missing_image(self) -> None:
        """Figures with no image_path should not crash."""
        paper = Paper(
            arxiv_id="test",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:test", caption="Test", image_path=None)
            ],
            toc="",
        )

        Pipeline._convert_pdf_figures(paper)
        assert paper.figures[0].image_path is None

    def test_already_converted_skips(self, tmp_path: Path) -> None:
        """If PNG already exists next to the PDF, no re-conversion."""
        import fitz

        doc = fitz.open()
        doc.new_page(width=100, height=100)
        pdf_path = tmp_path / "fig_test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        # Pre-create the PNG
        png_path = tmp_path / "fig_test.png"
        png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)

        paper = Paper(
            arxiv_id="test",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:test", caption="Test", image_path=pdf_path)
            ],
            toc="",
        )

        Pipeline._convert_pdf_figures(paper)
        # PNG already existed, so it should be used
        assert paper.figures[0].image_path.suffix == ".png"
        # Verify the pre-existing PNG wasn't overwritten (still our tiny data)
        assert paper.figures[0].image_path.stat().st_size < 200


# ---------------------------------------------------------------------------
# _build_image_map
# ---------------------------------------------------------------------------


class TestBuildImageMap:
    def test_png_figure(self, tmp_path: Path) -> None:
        png_path = tmp_path / "fig_arch.png"
        png_path.write_bytes(b"\x89PNG" + b"\x00" * 50)

        paper = Paper(
            arxiv_id="2406.12345",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:arch", caption="Architecture", image_path=png_path)
            ],
            toc="",
        )

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.config = PipelineConfig()
        image_map = pipeline._build_image_map(paper)

        assert "fig:arch" in image_map
        assert image_map["fig:arch"] == Path("2406.12345_images/fig_arch.png")

    def test_pdf_figure_after_conversion(self, tmp_path: Path) -> None:
        """After _convert_pdf_figures, image_path is PNG, so map uses .png."""
        import fitz

        doc = fitz.open()
        doc.new_page(width=100, height=100)
        pdf_path = tmp_path / "fig_test.pdf"
        doc.save(str(pdf_path))
        doc.close()

        paper = Paper(
            arxiv_id="2406.12345",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:test", caption="Test", image_path=pdf_path)
            ],
            toc="",
        )

        Pipeline._convert_pdf_figures(paper)

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.config = PipelineConfig()
        image_map = pipeline._build_image_map(paper)

        assert "fig:test" in image_map
        assert image_map["fig:test"].suffix == ".png"

    def test_missing_image_excluded(self, tmp_path: Path) -> None:
        paper = Paper(
            arxiv_id="test",
            title="Test",
            abstract="",
            authors=[],
            sections=[],
            figures=[
                Figure(id="fig:x", caption="X", image_path=None),
                Figure(id="fig:y", caption="Y", image_path=Path("/nonexistent.png")),
            ],
            toc="",
        )

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.config = PipelineConfig()
        image_map = pipeline._build_image_map(paper)

        assert len(image_map) == 0


# ---------------------------------------------------------------------------
# _describe_figures (with mocked vision agent)
# ---------------------------------------------------------------------------


class TestDescribeFigures:
    @pytest.mark.asyncio
    async def test_skip_mode(self, sample_paper) -> None:
        """SKIP mode should set caption fallback for all figures."""
        config = PipelineConfig()
        config.llm.vision_mode = VisionMode.SKIP
        pipeline = Pipeline(config)
        pipeline.effective_vision_mode = VisionMode.SKIP

        await pipeline._describe_figures(sample_paper)

        for fig in sample_paper.figures:
            assert fig.description is not None
            assert "[Image not described" in fig.description

    @pytest.mark.asyncio
    async def test_api_mode_describes_figures(self, sample_paper) -> None:
        """API mode should call vision agent for each figure with an image."""
        config = PipelineConfig()
        config.llm.vision_mode = VisionMode.API
        config.llm.providers = {"test": ProviderConfig(api_key="sk-test")}
        pipeline = Pipeline(config)
        pipeline.effective_vision_mode = VisionMode.API
        pipeline._init_agents("test")

        # Mock the vision agent's run method
        pipeline._vision_agent.run = AsyncMock(return_value="A bar chart.")

        await pipeline._describe_figures(sample_paper)

        # Both figures have existing image files
        assert pipeline._vision_agent.run.call_count == 2
        for fig in sample_paper.figures:
            assert fig.description == "A bar chart."


from paper_reading_agent.config import ProviderConfig
