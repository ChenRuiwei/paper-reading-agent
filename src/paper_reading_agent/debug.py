"""Debug logger – saves prompts, responses, timing, and cached parsed papers.

Directory layout (under ``debug_dir/<arxiv_id>/``)::

    01_fetch.txt          – fetch result info
    02_parse.json         – cached parsed Paper (JSON)
    03_summary/
      prompt.md           – system + user prompt sent to LLM
      response.md         – LLM response
    04_vision/
      fig_<id>_prompt.md  – prompt for each figure
      fig_<id>_response.md
    05_sections/
      sec_<id>_prompt.md  – prompt for each section
      sec_<id>_response.md
    06_final/
      prompt.md
      response.md
    timing.json           – per-step timing data
    timing.txt            – human-readable timing summary
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .models import Paper

logger = logging.getLogger(__name__)


# ======================================================================
# Timing record
# ======================================================================

@dataclass
class TimingRecord:
    """A single timed step."""

    label: str
    start_ms: float  # epoch monotonic ms
    duration_ms: float
    detail: str = ""  # optional extra info (model name, figure id, etc.)


# ======================================================================
# Debug logger
# ======================================================================

class DebugLogger:
    """Collects and persists debug information for a single pipeline run.

    Usage::

        dbg = DebugLogger(debug_dir, arxiv_id)
        dbg.save_prompt("03_summary", system, user, model_ref)
        dbg.save_response("03_summary", response)
        dbg.tick("fetch")       # start timer
        ...
        dbg.tock("fetch")      # stop timer
        dbg.write_timing_report()
    """

    def __init__(self, debug_dir: Path, arxiv_id: str) -> None:
        self.arxiv_id = arxiv_id
        safe_id = arxiv_id.replace("/", "_")
        commit = _get_commit_hash()
        if commit:
            dir_name = f"{safe_id}.{commit}"
        else:
            dir_name = safe_id
        self.base_dir = debug_dir / dir_name
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self._timings: list[TimingRecord] = []
        self._active_timers: dict[str, float] = {}  # label → monotonic start

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------

    def tick(self, label: str) -> None:
        """Start a timer for *label*."""
        self._active_timers[label] = time.monotonic()

    def tock(self, label: str, detail: str = "") -> float:
        """Stop a timer and return duration in ms."""
        start = self._active_timers.pop(label, None)
        if start is None:
            logger.warning("tock() without tick() for '%s'", label)
            return 0.0
        duration = (time.monotonic() - start) * 1000
        self._timings.append(
            TimingRecord(
                label=label,
                start_ms=start * 1000,
                duration_ms=round(duration, 1),
                detail=detail,
            )
        )
        return duration

    def write_timing_report(self) -> None:
        """Write timing.json and timing.txt."""
        if not self._timings:
            return

        # JSON
        json_data = [
            {"label": t.label, "duration_ms": t.duration_ms, "detail": t.detail}
            for t in self._timings
        ]
        (self.base_dir / "timing.json").write_text(
            json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Human-readable
        total = sum(t.duration_ms for t in self._timings)
        lines: list[str] = []
        lines.append(f"{'Step':<30} {'Duration':>12}   Detail")
        lines.append("-" * 70)
        for t in self._timings:
            dur = f"{t.duration_ms:.0f}ms" if t.duration_ms < 1000 else f"{t.duration_ms/1000:.2f}s"
            lines.append(f"{t.label:<30} {dur:>12}   {t.detail}")
        lines.append("-" * 70)
        total_str = f"{total:.0f}ms" if total < 1000 else f"{total/1000:.2f}s"
        lines.append(f"{'TOTAL':<30} {total_str:>12}")
        lines.append("")

        (self.base_dir / "timing.txt").write_text("\n".join(lines), encoding="utf-8")
        logger.info("Timing report written to %s", self.base_dir / "timing.txt")

    @property
    def total_ms(self) -> float:
        return sum(t.duration_ms for t in self._timings)

    # ------------------------------------------------------------------
    # Prompt / response saving
    # ------------------------------------------------------------------

    def save_prompt(self, step_dir: str, system: str, user: str, model_ref: str = "") -> None:
        """Save a prompt to ``<step_dir>/prompt.md``."""
        d = self.base_dir / step_dir
        d.mkdir(parents=True, exist_ok=True)
        content = f"# Prompt — {step_dir}\n\n"
        if model_ref:
            content += f"**Model**: `{model_ref}`\n\n"
        content += f"## System\n\n{system}\n\n"
        content += f"## User\n\n{user}\n"
        (d / "prompt.md").write_text(content, encoding="utf-8")

    def save_response(self, step_dir: str, response: str) -> None:
        """Save a response to ``<step_dir>/response.md``."""
        d = self.base_dir / step_dir
        d.mkdir(parents=True, exist_ok=True)
        content = f"# Response — {step_dir}\n\n{response}\n"
        (d / "response.md").write_text(content, encoding="utf-8")

    # ------------------------------------------------------------------
    # Parsed paper cache
    # ------------------------------------------------------------------

    def save_parsed_paper(self, paper: Paper) -> None:
        """Cache the parsed Paper object as JSON for fast re-runs."""
        data = _paper_to_dict(paper)
        path = self.base_dir / "02_parse.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Cached parsed paper to %s", path)

    def load_parsed_paper(self) -> Paper | None:
        """Load a cached parsed Paper. Returns None if not found."""
        path = self.base_dir / "02_parse.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            paper = _dict_to_paper(data)
            logger.info("Loaded cached parsed paper from %s", path)
            return paper
        except Exception as e:
            logger.warning("Failed to load cached paper: %s", e)
            return None

    # ------------------------------------------------------------------
    # Fetch result
    # ------------------------------------------------------------------

    def save_fetch_info(self, arxiv_id: str, has_latex: bool, has_pdf: bool,
                        source_dir: str | None = None, pdf_path: str | None = None) -> None:
        """Save fetch result for reference."""
        lines = [
            f"Arxiv ID: {arxiv_id}",
            f"Has LaTeX: {has_latex}",
            f"Has PDF: {has_pdf}",
        ]
        if source_dir:
            lines.append(f"Source dir: {source_dir}")
        if pdf_path:
            lines.append(f"PDF path: {pdf_path}")
        (self.base_dir / "01_fetch.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _get_commit_hash() -> str:
    """Return short git commit hash, or empty string if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


# ======================================================================
# Paper ↔ dict serialization
# ======================================================================

def _paper_to_dict(paper: Paper) -> dict:
    return {
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "authors": paper.authors,
        "toc": paper.toc,
        "source_dir": str(paper.source_dir) if paper.source_dir else None,
        "overall_summary": paper.overall_summary,
        "sections": [
            {
                "id": s.id,
                "title": s.title,
                "level": s.level,
                "content": s.content,
                "number": s.number,
                "summary": s.summary,
                "figures": [
                    {
                        "id": f.id,
                        "caption": f.caption,
                        "image_path": str(f.image_path) if f.image_path else None,
                        "section_id": f.section_id,
                        "description": f.description,
                        "width_percent": f.width_percent,
                    }
                    for f in s.figures
                ],
            }
            for s in paper.sections
        ],
        "figures": [
            {
                "id": f.id,
                "caption": f.caption,
                "image_path": str(f.image_path) if f.image_path else None,
                "section_id": f.section_id,
                "width_percent": f.width_percent,
                "description": f.description,
            }
            for f in paper.figures
        ],
    }


def _dict_to_paper(data: dict) -> Paper:
    from .models import Figure, Section

    def _make_figure(f: dict) -> Figure:
        return Figure(
            id=f["id"],
            caption=f["caption"],
            image_path=Path(f["image_path"]) if f.get("image_path") else None,
            section_id=f.get("section_id", ""),
            description=f.get("description"),
            width_percent=f.get("width_percent"),
        )

    sections = [
        Section(
            id=s["id"],
            title=s["title"],
            level=s["level"],
            content=s["content"],
            number=s.get("number", ""),
            summary=s.get("summary"),
            figures=[_make_figure(f) for f in s.get("figures", [])],
        )
        for s in data["sections"]
    ]

    return Paper(
        arxiv_id=data["arxiv_id"],
        title=data["title"],
        abstract=data["abstract"],
        authors=data["authors"],
        sections=sections,
        figures=[_make_figure(f) for f in data.get("figures", [])],
        toc=data["toc"],
        source_dir=Path(data["source_dir"]) if data.get("source_dir") else None,
        overall_summary=data.get("overall_summary"),
    )
