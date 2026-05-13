"""Tests for _parse_latex_width() — LaTeX width spec → percentage."""

from __future__ import annotations

from paper_reading_agent.latex_parser import _parse_latex_width


class TestLinewidth:
    def test_fraction(self) -> None:
        assert _parse_latex_width(r"0.9\linewidth") == 90.0
        assert _parse_latex_width(r"0.45\linewidth") == 45.0
        assert _parse_latex_width(r"0.31\linewidth") == 31.0
        assert _parse_latex_width(r"0.47\linewidth") == 47.0
        assert _parse_latex_width(r"0.956\linewidth") == 95.6

    def test_bare(self) -> None:
        assert _parse_latex_width(r"\linewidth") == 100.0

    def test_capped_at_100(self) -> None:
        assert _parse_latex_width(r"1.5\linewidth") == 100.0


class TestTextwidth:
    def test_fraction(self) -> None:
        assert _parse_latex_width(r"0.45\textwidth") == 45.0
        assert _parse_latex_width(r"0.97\textwidth") == 97.0
        assert _parse_latex_width(r"0.99\textwidth") == 99.0

    def test_bare(self) -> None:
        assert _parse_latex_width(r"\textwidth") == 100.0


class TestColumnwidth:
    def test_bare(self) -> None:
        assert _parse_latex_width(r"\columnwidth") == 100.0

    def test_fraction(self) -> None:
        assert _parse_latex_width(r"0.5\columnwidth") == 50.0


class TestAbsoluteUnits:
    def test_cm(self) -> None:
        assert _parse_latex_width(r"8cm") is None

    def test_pt(self) -> None:
        assert _parse_latex_width(r"300pt") is None

    def test_in(self) -> None:
        assert _parse_latex_width(r"3in") is None


class TestEdgeCases:
    def test_whitespace(self) -> None:
        assert _parse_latex_width(r"  0.9\linewidth  ") == 90.0

    def test_empty(self) -> None:
        assert _parse_latex_width("") is None

    def test_garbled(self) -> None:
        # Encoding corruption, as seen in real LaTeX sources
        assert _parse_latex_width(r"0.9\新闻中心") is None
