"""Arxiv paper fetcher - downloads LaTeX source or PDF from arxiv."""

from __future__ import annotations

import io
import logging
import re
import tarfile
from pathlib import Path

import httpx

from .config import FetcherConfig

logger = logging.getLogger(__name__)

# Arxiv ID patterns
ARXIV_ID_RE = re.compile(
    r"^(?:(?:https?://)?arxiv\.org/(?:abs|pdf|e-print)/)?"
    r"((?:\d{4}\.\d{4,5}(?:v\d+)?|(?:[a-z-]+\/)?\d{7}(?:v\d+)?))$",
    re.IGNORECASE,
)


class FetchResult:
    """Result of fetching a paper from arxiv."""

    def __init__(
        self,
        arxiv_id: str,
        source_dir: Path | None = None,
        pdf_path: Path | None = None,
        is_latex: bool = False,
    ) -> None:
        self.arxiv_id = arxiv_id
        self.source_dir = source_dir  # directory with extracted LaTeX source
        self.pdf_path = pdf_path  # path to downloaded PDF
        self.is_latex = is_latex  # whether we have LaTeX source

    @property
    def has_latex(self) -> bool:
        return self.is_latex and self.source_dir is not None

    @property
    def has_pdf(self) -> bool:
        return self.pdf_path is not None


def normalize_arxiv_id(raw_id: str) -> str:
    """Normalize an arxiv ID, stripping URL prefix and extracting the ID."""
    raw_id = raw_id.strip()
    match = ARXIV_ID_RE.match(raw_id)
    if match:
        return match.group(1)
    # Fallback: just strip common prefixes
    for prefix in ["https://arxiv.org/abs/", "http://arxiv.org/abs/",
                    "https://arxiv.org/pdf/", "http://arxiv.org/pdf/"]:
        if raw_id.startswith(prefix):
            return raw_id[len(prefix):]
    return raw_id


class ArxivFetcher:
    """Fetches paper sources from arxiv."""

    def __init__(self, config: FetcherConfig) -> None:
        self.config = config
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    def _paper_dir(self, arxiv_id: str) -> Path:
        """Get the cache directory for a specific paper."""
        d = self.config.cache_dir / arxiv_id.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        return d

    async def fetch(self, arxiv_id: str) -> FetchResult:
        """Fetch a paper from arxiv, preferring LaTeX source over PDF.

        Args:
            arxiv_id: Arxiv paper ID (e.g., "2301.01234" or URL).

        Returns:
            FetchResult with paths to the downloaded content.
        """
        arxiv_id = normalize_arxiv_id(arxiv_id)
        paper_dir = self._paper_dir(arxiv_id)
        logger.info("Fetching paper: %s", arxiv_id)

        # Try LaTeX source first (if configured)
        if self.config.prefer_latex:
            try:
                result = await self._fetch_latex_source(arxiv_id, paper_dir)
                if result:
                    logger.info("Successfully fetched LaTeX source for %s", arxiv_id)
                    return result
            except Exception as e:
                logger.warning("Failed to fetch LaTeX source: %s", e)

        # Fallback to PDF
        pdf_path = await self._fetch_pdf(arxiv_id, paper_dir)
        if pdf_path:
            logger.info("Fetched PDF for %s", arxiv_id)
            return FetchResult(arxiv_id=arxiv_id, pdf_path=pdf_path, is_latex=False)

        raise RuntimeError(f"Failed to fetch paper {arxiv_id} in any format")

    async def _fetch_latex_source(
        self, arxiv_id: str, paper_dir: Path
    ) -> FetchResult | None:
        """Download and extract the LaTeX source tarball from arxiv."""
        source_url = f"https://arxiv.org/e-print/{arxiv_id}"
        source_dir = paper_dir / "source"

        # Check cache
        if source_dir.exists() and any(source_dir.glob("*.tex")):
            logger.info("Using cached LaTeX source for %s", arxiv_id)
            return FetchResult(arxiv_id=arxiv_id, source_dir=source_dir, is_latex=True)

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            response = await client.get(source_url, follow_redirects=True)
            if response.status_code != 200:
                logger.warning(
                    "Source download failed with status %d", response.status_code
                )
                return None

            content = response.content

        # Try to extract as tar.gz
        try:
            source_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(content), mode="r:*") as tar:
                # Security: filter out absolute paths and .. components
                safe_members = [
                    m for m in tar.getmembers()
                    if not m.name.startswith("/") and ".." not in m.name
                ]
                tar.extractall(path=source_dir, members=safe_members)

            # Verify we actually got .tex files
            if not any(source_dir.rglob("*.tex")):
                # Sometimes arxiv returns a single .tex file without tar
                # Check if the content itself is a tex file
                if b"\\begin{document}" in content or b"\\documentclass" in content:
                    (source_dir / "main.tex").write_bytes(content)
                else:
                    logger.warning("No .tex files found in source for %s", arxiv_id)
                    # Clean up and return None
                    return None

            return FetchResult(arxiv_id=arxiv_id, source_dir=source_dir, is_latex=True)

        except tarfile.TarError:
            # Not a tar file - might be a single .tex file
            if b"\\begin{document}" in content or b"\\documentclass" in content:
                source_dir.mkdir(parents=True, exist_ok=True)
                (source_dir / "main.tex").write_bytes(content)
                return FetchResult(arxiv_id=arxiv_id, source_dir=source_dir, is_latex=True)

            logger.warning("Source is not a valid tar or tex file for %s", arxiv_id)
            return None

    async def _fetch_pdf(self, arxiv_id: str, paper_dir: Path) -> Path | None:
        """Download the PDF from arxiv."""
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        pdf_path = paper_dir / f"{arxiv_id.replace('/', '_')}.pdf"

        # Check cache
        if pdf_path.exists():
            logger.info("Using cached PDF for %s", arxiv_id)
            return pdf_path

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            response = await client.get(pdf_url, follow_redirects=True)
            if response.status_code != 200:
                logger.warning("PDF download failed with status %d", response.status_code)
                return None

            pdf_path.write_bytes(response.content)
            return pdf_path
