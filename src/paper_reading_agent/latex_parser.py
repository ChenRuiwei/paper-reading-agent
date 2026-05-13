"""LaTeX source parser - extracts structure, content, and figures from LaTeX source."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .models import Figure, Paper, Section

logger = logging.getLogger(__name__)

# LaTeX command patterns
SECTION_RE = re.compile(
    r"\\(section|subsection|subsubsection)\*?\s*\{", re.MULTILINE
)
TITLE_RE = re.compile(r"\\title\*?\s*(?:\[[^\]]*\])?\s*\{")
AUTHOR_RE = re.compile(r"\\author\*?\s*(?:\[[^\]]*\])?\s*\{")
# Conference-specific title commands (ICML, NeurIPS, ICLR, etc.)
CONF_TITLE_RE = re.compile(
    r"\\(?:icmltitle|neuripstitle|NeurIPSTitle|iclrtitle|aaaititle"
    r"|cvprPaperTitle|acltitle|emnlptitle)\s*\{"
)
# Conference-specific author commands: \icmlauthor{Name}{affil}, \neuripsauthor{Name}{affil}, ...
CONF_AUTHOR_RE = re.compile(
    r"\\(?:icmlauthor|neuripsauthor|NeurIPSauthor|iclrauthor|aaaiuthor"
    r"|cvprauthor|aclauthor|emnlpauthor)\s*\{"
)
ABSTRACT_RE = re.compile(r"\\begin\{abstract\}")
FIGURE_BEGIN_RE = re.compile(r"\\begin\{figure\*?\}")
FIGURE_END_RE = re.compile(r"\\end\{figure\*?\}")
INCLUDEGRAPHICS_RE = re.compile(
    r"\\includegraphics\s*(?:\[([^\]]*)\])?\s*\{([^}]+)\}"
)
CAPTION_RE = re.compile(r"\\caption\s*(?:\[[^\]]*\])?\s*\{")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
INCLUDE_RE = re.compile(r"\\include\{([^}]+)\}")
BIBLIOGRAPHY_RE = re.compile(r"\\bibliography|\\begin\{thebibliography\}")
COMMENT_RE = re.compile(r"(?<!\\)%.*$", re.MULTILINE)


def _find_matching_brace(text: str, start: int) -> int:
    """Find the position of the matching closing brace for an opening brace at `start`.

    Handles nested braces.
    """
    if start >= len(text) or text[start] != "{":
        return -1
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        elif text[i] == "\\" and i + 1 < len(text):
            i += 1  # skip escaped character
        i += 1
    return -1


def _extract_brace_content(text: str, start: int) -> tuple[str, int]:
    """Extract content within braces starting from position `start`.

    Returns (content, end_position) where end_position is after the closing brace.
    """
    brace_start = text.find("{", start)
    if brace_start == -1:
        return "", start
    brace_end = _find_matching_brace(text, brace_start)
    if brace_end == -1:
        return text[brace_start + 1 :], len(text)
    return text[brace_start + 1 : brace_end], brace_end + 1


def _strip_comments(text: str) -> str:
    """Remove LaTeX comments (lines starting with %, but not \\%)."""
    return COMMENT_RE.sub("", text)


def _strip_commands(text: str, commands: set[str]) -> str:
    """Remove specific LaTeX commands and their arguments from text."""
    for cmd in commands:
        pattern = re.compile(r"\\" + re.escape(cmd) + r"\s*(?:\[[^\]]*\])?\s*\{[^}]*\}")
        text = pattern.sub("", text)
    return text


# Patterns for simple macro definitions that expand to plain text:
#   \def\macroname{replacement}        — note: no args (#1 etc.)
#   \newcommand{\macroname}{replacement}
#   \newcommand{\macroname}[n]{replacement}  — only handled when n==0
_DEF_RE = re.compile(r"\\def\s*\\([a-zA-Z]+)\s*\{([^}]*)\}")
_NEWCMD_RE = re.compile(
    r"\\(?:re)?newcommand\s*\{\\([a-zA-Z]+)\}"
    r"(?:\s*\[(\d+)\])?\s*\{([^}]*)\}"
)


def _expand_simple_macros(text: str) -> str:
    """Expand simple parameterless macros defined with \\def or \\newcommand.

    Only expands macros whose replacement text contains no ``#n`` parameters.
    Strips trailing ``\\xspace`` from replacements.
    """
    macros: dict[str, str] = {}

    for match in _DEF_RE.finditer(text):
        name, replacement = match.group(1), match.group(2)
        if "#" not in replacement:
            macros[name] = replacement.replace("\\xspace", "").strip()

    for match in _NEWCMD_RE.finditer(text):
        name, nargs, replacement = match.group(1), match.group(2), match.group(3)
        if (nargs is None or nargs == "0") and "#" not in replacement:
            macros[name] = replacement.replace("\\xspace", "").strip()

    if not macros:
        return text

    # Replace usage: \macroname{} or \macroname followed by space/punct/end
    for name, value in macros.items():
        if not value:
            continue
        # Use lambda repl to avoid regex backreference interpretation of value
        # \macroname{} → value
        text = re.sub(r"\\" + re.escape(name) + r"\s*\{\}", lambda _m: value, text)
        # \macroname followed by non-alpha → value (preserve the following char)
        text = re.sub(r"\\" + re.escape(name) + r"(?=[^a-zA-Z])", lambda _m: value, text)

    return text


def _parse_latex_width(width_str: str) -> float | None:
    """Parse a LaTeX width specification into a percentage (0-100).

    Handles patterns like:
      - ``0.9\\linewidth``  → 90
      - ``\\linewidth``      → 100
      - ``0.45\\textwidth``  → 45
      - ``\\textwidth``      → 100
      - ``8cm`` / ``300pt``  → None (absolute units, can't convert reliably)
    """
    width_str = width_str.strip()
    # Match: <number>\linewidth or <number>\textwidth
    m = re.match(r"^([\d.]+)\s*\\(?:line|text)width$", width_str)
    if m:
        return min(float(m.group(1)) * 100, 100)
    # Match: bare \linewidth or \textwidth (means 100%)
    if width_str in (r"\linewidth", r"\textwidth", "\\columnwidth", "\\colwidth"):
        return 100.0
    # Match: \columnwidth etc. with number
    m2 = re.match(r"^([\d.]+)\s*\\(?:column|col)width$", width_str)
    if m2:
        return min(float(m2.group(1)) * 100, 100)
    return None


def _clean_latex_text(text: str) -> str:
    """Clean LaTeX markup from text to produce readable plain text.

    This is a best-effort cleaning - it won't handle all LaTeX perfectly,
    but produces text that's readable enough for LLM summarization.
    """
    # Remove common formatting commands but keep their content
    keep_content_cmds = [
        "textbf", "textit", "emph", "underline", "texttt",
        "mathrm", "mathit", "mathbf", "mathcal",
    ]
    for cmd in keep_content_cmds:
        pattern = re.compile(r"\\" + cmd + r"\s*\{([^}]*)\}")
        text = pattern.sub(r"\1", text)

    # Remove commands that should be completely stripped
    strip_cmds = [
        "label", "ref", "cite", "eqref", "pageref",
        "centering", "raggedright", "raggedleft",
        "noindent", "bigskip", "medskip", "smallskip",
        "newpage", "clearpage", "pagebreak",
        "hfill", "vfill", "hspace", "vspace",
        "small", "footnotesize", "scriptsize", "tiny",
        "normalsize", "large", "Large", "LARGE", "huge", "Huge",
    ]
    for cmd in strip_cmds:
        # Commands with optional args and required args
        pattern = re.compile(r"\\" + cmd + r"\s*(?:\[[^\]]*\])?\s*(?:\{[^}]*\})?")
        text = pattern.sub("", text)

    # Remove \begin{...} and \end{...} for non-essential environments
    text = re.sub(r"\\begin\{(itemize|enumerate|description)\}", "", text)
    text = re.sub(r"\\end\{(itemize|enumerate|description)\}", "", text)
    text = re.sub(r"\\item\s*", "- ", text)

    # Simplify math: replace display math with [formula] marker
    text = re.sub(r"\\\[[\s\S]*?\\\]", "[formula]", text)
    text = re.sub(r"\\\([\s\S]*?\\\)", "[formula]", text)
    text = re.sub(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}[\s\S]*?\\end\{\1\*?\}", "[formula]", text)
    text = re.sub(r"\$\$[\s\S]*?\$\$", "[formula]", text)
    text = re.sub(r"\$[^$]+\$", "[formula]", text)

    # Remove remaining \command but keep text in braces for unknown commands
    text = re.sub(r"\\[a-zA-Z]+\*?\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", r"\1", text)
    # Remove standalone commands with no braces
    text = re.sub(r"\\[a-zA-Z]+\*?(?=\s|$|[,.:;])", "", text)

    # Clean up whitespace
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def _find_main_tex(source_dir: Path) -> Path:
    """Find the main .tex file in the source directory.

    Heuristics:
    1. main.tex
    2. Any .tex file containing \\begin{document}
    3. The largest .tex file
    """
    tex_files = list(source_dir.rglob("*.tex"))
    if not tex_files:
        raise FileNotFoundError(f"No .tex files found in {source_dir}")

    # Check for main.tex
    main_candidates = [f for f in tex_files if f.name == "main.tex"]
    if len(main_candidates) == 1:
        return main_candidates[0]

    # Check for files containing \begin{document}
    for f in tex_files:
        content = f.read_text(errors="ignore")
        if r"\begin{document}" in content:
            return f

    # Fallback: largest .tex file
    return max(tex_files, key=lambda f: f.stat().st_size)


def _resolve_inputs(text: str, source_dir: Path, visited: set[str] | None = None) -> str:
    """Resolve \\input{} and \\include{} directives by inlining file contents.

    Args:
        text: The LaTeX text to process.
        source_dir: Base directory for resolving relative paths.
        visited: Set of already-visited files to prevent cycles.
    """
    if visited is None:
        visited = set()

    def replace_input(match: re.Match) -> str:
        filename = match.group(1)
        # .tex extension is optional in \input
        if not filename.endswith(".tex"):
            filename += ".tex"

        filepath = source_dir / filename
        if not filepath.exists():
            # Try looking in subdirectories
            candidates = list(source_dir.rglob(filename))
            if candidates:
                filepath = candidates[0]
            else:
                logger.warning("Could not resolve input: %s", match.group(1))
                return ""

        resolved = str(filepath.resolve())
        if resolved in visited:
            return ""
        visited.add(resolved)

        content = filepath.read_text(errors="ignore")
        # Recursively resolve inputs — always use the original source_dir as
        # base, because \input paths are relative to the project root, not the
        # including file's directory.
        content = _resolve_inputs(content, source_dir, visited)
        return content

    text = INPUT_RE.sub(replace_input, text)
    text = INCLUDE_RE.sub(replace_input, text)
    return text


def _extract_title(text: str) -> str:
    """Extract the paper title.

    Tries in order:
      1. Standard ``\\title{...}``
      2. Conference-specific (``\\icmltitle``, ``\\neuripstitle``, etc.)
    """
    # 1. Standard \title{...}
    match = TITLE_RE.search(text)
    if match:
        content, _ = _extract_brace_content(text, match.end() - 1)
        return _clean_latex_text(content)

    # 2. Conference-specific title commands
    match = CONF_TITLE_RE.search(text)
    if match:
        content, _ = _extract_brace_content(text, match.end() - 1)
        return _clean_latex_text(content)

    return "Untitled Paper"


def _strip_author_markup(text: str) -> str:
    """Remove author-specific LaTeX markup before name extraction.

    Strips: \\textsuperscript{...}, \\normalsize, \\large, \\footnotesize,
    \\thanks{...}, \\inst{...}, \\(foot)?notemark, \\quad/\\qquad as delimiters.
    """
    # Remove \textsuperscript{...} entirely (affiliation superscripts)
    text = re.sub(r"\\textsuperscript\s*\{[^}]*\}", "", text)
    # Remove \thanks{...} (acknowledgement footnotes)
    text = re.sub(r"\\thanks\s*\{[^}]*\}", "", text)
    # Remove \inst{...} (institution numbers)
    text = re.sub(r"\\inst\s*\{[^}]*\}", "", text)
    # Remove \notemark, \footnotemark, \footnotetext{...}
    text = re.sub(r"\\(?:foot)?notemark", "", text)
    text = re.sub(r"\\footnotetext\s*\{[^}]*\}", "", text)
    # Remove font-size commands that wrap the whole author block
    for cmd in ("normalsize", "large", "Large", "LARGE", "small", "footnotesize", "tiny"):
        text = re.sub(r"\\" + cmd + r"\b", "", text)
    # Treat \quad and \qquad as author delimiters (replace with ANDSEP)
    text = re.sub(r"\\q?quad\b", lambda _m: " ANDSEP ", text)
    return text


def _extract_authors(text: str) -> list[str]:
    """Extract author names.

    Tries in order:
      1. Standard ``\\author{...}``
      2. Conference-specific per-author commands (``\\icmlauthor``, ``\\neuripsauthor``, etc.)
    """
    # 1. Standard \author{...}
    match = AUTHOR_RE.search(text)
    if match:
        content, _ = _extract_brace_content(text, match.end() - 1)
        content = _strip_author_markup(content)
        authors = re.split(r"\\and|ANDSEP", content)
        result = []
        for a in authors:
            a = _clean_latex_text(a).strip()
            if a:
                result.append(a)
        return result if result else ["Unknown"]

    # 2. Conference-specific per-author commands: \icmlauthor{Name}{affil}, etc.
    authors: list[str] = []
    for match in CONF_AUTHOR_RE.finditer(text):
        # First brace group is the author name
        name, _ = _extract_brace_content(text, match.end() - 1)
        name = _clean_latex_text(name).strip()
        if name:
            authors.append(name)

    return authors if authors else ["Unknown"]


def _extract_abstract(text: str) -> str:
    """Extract the abstract content."""
    match = ABSTRACT_RE.search(text)
    if not match:
        return ""

    start = match.end()
    end = text.find(r"\end{abstract}", start)
    if end == -1:
        end = len(text)

    abstract_text = text[start:end]
    return _clean_latex_text(_strip_comments(abstract_text))


def _extract_figures(text: str, source_dir: Path, section_id: str = "") -> list[Figure]:
    """Extract all figures from the text."""
    figures = []
    pos = 0

    while True:
        match = FIGURE_BEGIN_RE.search(text, pos)
        if not match:
            break

        fig_start = match.end()
        fig_end_match = FIGURE_END_RE.search(text, fig_start)
        if not fig_end_match:
            break

        fig_content = text[fig_start:fig_end_match.start()]
        pos = fig_end_match.end()

        # Extract image path and width
        img_match = INCLUDEGRAPHICS_RE.search(fig_content)
        image_path = None
        width_percent = None
        if img_match:
            img_opts = img_match.group(1) or ""  # options inside [...]
            img_filename = img_match.group(2)

            # Parse width from options, e.g. width=0.9\linewidth, width=\textwidth
            width_match = re.search(r"width\s*=\s*([^\s,\]]+)", img_opts)
            if width_match:
                width_percent = _parse_latex_width(width_match.group(1))

            # Add extension if missing
            if not Path(img_filename).suffix:
                # Try common image extensions
                for ext in [".png", ".jpg", ".jpeg", ".pdf", ".eps"]:
                    candidate = source_dir / f"{img_filename}{ext}"
                    if candidate.exists():
                        image_path = candidate
                        break
                    # Also search recursively
                    candidates = list(source_dir.rglob(f"{Path(img_filename).name}{ext}"))
                    if candidates:
                        image_path = candidates[0]
                        break
            else:
                candidate = source_dir / img_filename
                if candidate.exists():
                    image_path = candidate
                else:
                    candidates = list(source_dir.rglob(Path(img_filename).name))
                    if candidates:
                        image_path = candidates[0]

        # Extract caption
        caption = ""
        cap_match = CAPTION_RE.search(fig_content)
        if cap_match:
            caption, _ = _extract_brace_content(fig_content, cap_match.end() - 1)
            caption = _clean_latex_text(caption)

        # Extract label
        label = ""
        label_match = LABEL_RE.search(fig_content)
        if label_match:
            label = label_match.group(1)
        else:
            # Generate a label based on position
            label = f"fig:{len(figures) + 1}"

        figures.append(
            Figure(
                id=label,
                caption=caption,
                image_path=image_path,
                section_id=section_id,
                width_percent=width_percent,
            )
        )

    return figures


def _extract_sections(text: str, source_dir: Path) -> tuple[list[Section], list[Figure]]:
    """Extract sections and figures from the document body.

    Returns (sections, all_figures).
    """
    # Find document body
    doc_start = text.find(r"\begin{document}")
    if doc_start != -1:
        doc_end = text.find(r"\end{document}", doc_start)
        if doc_end == -1:
            doc_end = len(text)
        body = text[doc_start:doc_end]
    else:
        body = text

    # Find all section headings
    section_positions = []
    for match in SECTION_RE.finditer(body):
        cmd = match.group(1)  # section, subsection, or subsubsection
        level = {"section": 1, "subsection": 2, "subsubsection": 3}[cmd]
        title, end_pos = _extract_brace_content(body, match.end() - 1)
        title = _clean_latex_text(title)
        section_positions.append((match.start(), end_pos, level, title))

    if not section_positions:
        # No sections found - treat entire body as one section
        cleaned = _clean_latex_text(_strip_comments(body))
        all_figs = _extract_figures(body, source_dir, "sec:full")
        return [
            Section(
                id="sec:full",
                title="Full Paper",
                level=1,
                content=cleaned,
                figures=all_figs,
                number="",
            )
        ], all_figs

    # Split content by sections
    sections = []
    all_figures = []
    section_counter = [0, 0, 0]  # counters for section, subsection, subsubsection

    for i, (start, title_end, level, title) in enumerate(section_positions):
        # Determine section end (start of next section at same or higher level)
        content_end = len(body)
        for j in range(i + 1, len(section_positions)):
            if section_positions[j][2] <= level:
                content_end = section_positions[j][0]
                break

        # Update counters
        if level == 1:
            section_counter[0] += 1
            section_counter[1] = 0
            section_counter[2] = 0
        elif level == 2:
            section_counter[1] += 1
            section_counter[2] = 0
        else:
            section_counter[2] += 1

        # Generate section number
        if level == 1:
            number = str(section_counter[0])
        elif level == 2:
            number = f"{section_counter[0]}.{section_counter[1]}"
        else:
            number = f"{section_counter[0]}.{section_counter[1]}.{section_counter[2]}"

        # Generate section ID
        # Try to find a \label right after the section command
        section_text = body[start:content_end]
        label_match = LABEL_RE.search(section_text[:200])  # look near the heading
        if label_match:
            sec_id = label_match.group(1)
        else:
            sec_id = f"sec:{number}"

        # Extract content (skip the section command itself)
        content_text = body[title_end:content_end]
        content_text = _strip_comments(content_text)

        # Extract figures from this section
        figs = _extract_figures(content_text, source_dir, sec_id)
        all_figures.extend(figs)

        # Clean content for LLM consumption (but keep some structure)
        cleaned_content = _clean_latex_text(content_text)

        sections.append(
            Section(
                id=sec_id,
                title=title,
                level=level,
                content=cleaned_content,
                figures=figs,
                number=number,
            )
        )

    return sections, all_figures


def _generate_toc(sections: list[Section]) -> str:
    """Generate a text table of contents from sections."""
    lines = []
    for s in sections:
        indent = "  " * (s.level - 1)
        number_prefix = f"{s.number} " if s.number else ""
        lines.append(f"{indent}{number_prefix}{s.title}")
    return "\n".join(lines)


def parse_latex(source_dir: Path, arxiv_id: str = "") -> Paper:
    """Parse a LaTeX source directory into a structured Paper.

    Args:
        source_dir: Directory containing the LaTeX source files.
        arxiv_id: The arxiv ID for reference.

    Returns:
        A Paper object with extracted structure and content.
    """
    logger.info("Parsing LaTeX source from %s", source_dir)

    # Find and read the main .tex file
    main_tex = _find_main_tex(source_dir)
    logger.info("Main tex file: %s", main_tex.relative_to(source_dir))

    raw_text = main_tex.read_text(errors="ignore")

    # Resolve \input and \include directives
    full_text = _resolve_inputs(raw_text, main_tex.parent)

    # Strip comments
    full_text = _strip_comments(full_text)

    # Expand simple macros (e.g. \def\method{Quest\xspace})
    # Must happen before extracting title/authors so macro names are resolved.
    full_text = _expand_simple_macros(full_text)

    # Extract metadata
    title = _extract_title(full_text)
    authors = _extract_authors(full_text)
    abstract = _extract_abstract(full_text)

    # Extract sections and figures
    sections, figures = _extract_sections(full_text, source_dir)

    # Remove bibliography sections from content
    for section in sections:
        if BIBLIOGRAPHY_RE.search(section.content):
            # Truncate at bibliography
            bib_match = BIBLIOGRAPHY_RE.search(section.content)
            if bib_match:
                section.content = section.content[: bib_match.start()].strip()

    # Generate TOC
    toc = _generate_toc(sections)

    # Filter out bibliography/acknowledgement sections from main processing
    # (keep them for reference but mark them)
    skip_titles = {"references", "bibliography", "acknowledgements", "acknowledgment"}
    for s in sections:
        if s.title.lower() in skip_titles:
            s.level = 99  # mark as appendix-level

    # Deduplicate figures by id (LaTeX \input inlining can cause duplicates)
    seen_ids: set[str] = set()
    unique_figures: list[Figure] = []
    for fig in figures:
        if fig.id not in seen_ids:
            seen_ids.add(fig.id)
            unique_figures.append(fig)
    figures = unique_figures

    logger.info(
        "Parsed paper: '%s' with %d sections and %d figures",
        title,
        len(sections),
        len(figures),
    )

    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        sections=sections,
        figures=figures,
        toc=toc,
        source_dir=source_dir,
    )
