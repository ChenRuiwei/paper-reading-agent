"""PDF fallback extractor - extracts text and images from PDF files."""

from __future__ import annotations

import logging
from pathlib import Path

from .models import Figure, Paper, Section

logger = logging.getLogger(__name__)


def extract_from_pdf(pdf_path: Path, arxiv_id: str = "") -> Paper:
    """Extract paper structure from a PDF file.

    This is the fallback path when LaTeX source is not available.
    The extraction quality is lower than from LaTeX source.

    Args:
        pdf_path: Path to the PDF file.
        arxiv_id: The arxiv ID for reference.

    Returns:
        A Paper object with extracted content.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF extraction. "
            "Install it with: pip install pymupdf"
        )

    logger.info("Extracting content from PDF: %s", pdf_path)

    doc = fitz.open(str(pdf_path))

    # Extract title from first page
    title = "Untitled Paper"
    if doc.page_count > 0:
        first_page = doc[0]
        # Try to get the largest text on the first page as the title
        blocks = first_page.get_text("dict")["blocks"]
        max_font_size = 0
        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        if span["size"] > max_font_size and span["text"].strip():
                            max_font_size = span["size"]
                            title = span["text"].strip()

    # Extract all text, grouped by page
    sections = []
    figures = []
    all_text_parts = []
    current_section_text = ""

    for page_num in range(doc.page_count):
        page = doc[page_num]
        text = page.get_text("text")
        all_text_parts.append(text)

        # Extract images from this page
        image_list = page.get_images(full=True)
        for img_idx, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                if base_image:
                    image_bytes = base_image["image"]
                    image_ext = base_image.get("ext", "png")

                    # Save image
                    img_dir = pdf_path.parent / "images"
                    img_dir.mkdir(parents=True, exist_ok=True)
                    img_path = img_dir / f"page{page_num + 1}_fig{img_idx + 1}.{image_ext}"
                    img_path.write_bytes(image_bytes)

                    figures.append(
                        Figure(
                            id=f"fig:page{page_num + 1}_{img_idx + 1}",
                            caption=f"Figure from page {page_num + 1}",
                            image_path=img_path,
                            section_id=f"sec:page{page_num + 1}",
                        )
                    )
            except Exception as e:
                logger.warning("Failed to extract image xref=%d: %s", xref, e)

        # Try to detect section headers on this page
        # Simple heuristic: lines that are short and don't start with lowercase
        lines = text.split("\n")
        for line in lines:
            stripped = line.strip()
            if (
                stripped
                and len(stripped) < 80
                and not stripped[0].islower()
                and not stripped[0].isdigit()
                and not stripped.startswith("Figure")
                and not stripped.startswith("Table")
            ):
                # Potential section header - check if it matches common patterns
                if _is_likely_heading(stripped):
                    if current_section_text.strip():
                        # Save previous section
                        sections.append(
                            Section(
                                id=f"sec:{len(sections) + 1}",
                                title=sections[-1].title if sections else "Introduction",
                                level=1,
                                content=current_section_text.strip(),
                                number=str(len(sections)),
                            )
                        )
                    current_section_text = ""
                else:
                    current_section_text += stripped + "\n"
            else:
                current_section_text += stripped + "\n"

    # Add last section
    if current_section_text.strip():
        sections.append(
            Section(
                id=f"sec:{len(sections) + 1}",
                title="Conclusion",
                level=1,
                content=current_section_text.strip(),
                number=str(len(sections)),
            )
        )

    # If no sections detected, treat entire PDF as one section
    if not sections:
        full_text = "\n\n".join(all_text_parts)
        sections = [
            Section(
                id="sec:full",
                title="Full Paper",
                level=1,
                content=full_text.strip(),
                number="",
            )
        ]

    # Try to extract abstract from the beginning
    abstract = ""
    full_text = "\n\n".join(all_text_parts)
    abs_marker = "Abstract"
    abs_pos = full_text.find(abs_marker)
    if abs_pos != -1:
        # Take text after "Abstract" until we hit a section header or 2000 chars
        abs_text = full_text[abs_pos + len(abs_marker): abs_pos + len(abs_marker) + 2000]
        # Try to find the end of the abstract
        for end_marker in ["\n1 ", "\n1.", "\nIntroduction", "\n\n1 "]:
            end_pos = abs_text.find(end_marker)
            if end_pos != -1:
                abs_text = abs_text[:end_pos]
                break
        abstract = abs_text.strip()[:1500]  # cap length

    # Generate TOC
    toc = "\n".join(
        f"{s.number} {s.title}" if s.number else f"  {s.title}"
        for s in sections
    )

    # Assign figures to sections by page proximity
    for fig in figures:
        for sec in sections:
            if fig.section_id.startswith("sec:page") and sec.id == fig.section_id:
                sec.figures.append(fig)
                break

    doc.close()

    logger.info(
        "Extracted from PDF: '%s' with %d sections and %d figures",
        title,
        len(sections),
        len(figures),
    )

    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=["Unknown"],  # PDF extraction of authors is unreliable
        sections=sections,
        figures=figures,
        toc=toc,
    )


def _is_likely_heading(text: str) -> bool:
    """Simple heuristic to detect section headings in PDF text."""
    # Common section heading patterns
    heading_patterns = [
        "Introduction", "Background", "Related Work", "Method", "Methodology",
        "Approach", "Model", "Framework", "Architecture", "Experiment",
        "Experiments", "Results", "Evaluation", "Discussion", "Conclusion",
        "Conclusions", "Future Work", "Acknowledgement", "Acknowledgments",
        "References", "Bibliography", "Abstract", "Overview", "Summary",
        "Problem", "Analysis", "Design", "Implementation",
    ]
    text_lower = text.lower().rstrip(".")
    for h in heading_patterns:
        if text_lower == h.lower() or text_lower.startswith(h.lower()):
            return True

    # Numbered section patterns: "1 Introduction", "2.1 Method", etc.
    import re
    if re.match(r"^\d+(\.\d+)*\s+\w", text):
        return True

    return False
