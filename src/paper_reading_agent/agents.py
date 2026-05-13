"""Agent definitions - summary, section, vision, and final assembly agents."""

from __future__ import annotations

import logging

from .config import Language, VisionMode
from .llm import LLMClient
from .models import Figure, Paper, Section

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates — English
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM_PROMPT_EN = """\
You are an expert academic paper analyst. Your task is to provide a clear, \
structured summary of a research paper. Focus on:

1. **Problem**: What problem does the paper address?
2. **Approach**: What is the key idea or methodology?
3. **Key Contributions**: What are the main contributions claimed?
4. **Results**: What are the most important results?

Write in a concise, technical style suitable for researchers in the field. \
The summary should be 3-5 paragraphs and capture the essence of the paper.
"""

SUMMARY_USER_TEMPLATE_EN = """\
## Paper: {title}

### Authors
{authors}

### Abstract
{abstract}

### Paper Structure (Table of Contents)
{toc}

### Key Content Highlights
{content_highlights}

Please provide a comprehensive summary of this paper.
"""

SECTION_SYSTEM_PROMPT_EN = """\
You are an expert academic paper analyst. Your task is to summarize a \
specific section of a research paper. You will be given:

1. The overall paper summary for context
2. The paper's table of contents for structural understanding
3. The section content to summarize

Provide a clear, detailed summary that:
- Explains the key ideas and arguments in this section
- Connects this section to the paper's overall narrative
- Highlights important definitions, theorems, or results
- Notes any figures and their significance (figure descriptions are provided inline)

Write in a concise, technical style. Aim for 2-4 paragraphs unless the section \
is very brief or very long.
"""

SECTION_USER_TEMPLATE_EN = """\
## Paper: {title}

### Overall Summary
{overall_summary}

### Table of Contents
{toc}

---

## Section: {section_number} {section_title}

### Section Content
{section_content}

Please summarize this section in the context of the paper above.
"""

VISION_PROMPT_EN = """\
This is a figure from an academic paper. Please provide a detailed description \
that covers:

1. **Type**: What type of figure is this (e.g., architecture diagram, plot, table, \
schematic, flowchart)?
2. **Key Elements**: What are the main visual elements and their relationships?
3. **Data/Trends**: If it's a plot, what are the key data trends and comparisons shown?
4. **Labels**: What are the important labels, axes, or annotations?
5. **Significance**: What does this figure contribute to the paper's argument?

Be specific and thorough so that a reader can understand the figure without seeing it.
"""

FINAL_SYSTEM_PROMPT_EN = """\
You are an expert academic paper summarizer and editor. Your task is to \
assemble a coherent, well-structured markdown document from:

1. An overall paper summary
2. Individual section summaries
3. Figure descriptions with image file paths and display widths

Your output should be a complete, self-contained markdown document that \
presents the paper's content in a clear, readable format. Requirements:

- Start with a title, authors, and abstract section
- Include the overall summary
- Present each section's summary with appropriate heading levels
- **Insert figure images** at the most relevant location in the document using \
HTML img tags: `<img src="image_path" alt="caption" width="N%">`. Each figure \
has an associated image file path and a suggested width percentage — use them. \
Place the image near the paragraph that discusses the figure, not in a separate \
section at the end. If no width is provided, omit the width attribute.
- Use proper markdown formatting (headers, lists, emphasis, etc.)
- Add a brief "Key Takeaways" section at the end
- Do NOT fabricate content that is not supported by the provided summaries
- Keep the document focused and avoid redundancy
"""

FINAL_USER_TEMPLATE_EN = """\
## Paper Metadata
- **Title**: {title}
- **Authors**: {authors}
- **Arxiv ID**: {arxiv_id}

## Abstract
{abstract}

## Overall Summary
{overall_summary}

## Section Summaries
{section_summaries}

## Figure Descriptions
{figure_descriptions}

Please assemble these components into a well-structured markdown document.
"""


# ---------------------------------------------------------------------------
# Prompt templates — Chinese
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM_PROMPT_ZH = """\
你是一位专业的学术论文分析专家。你的任务是对研究论文提供清晰、结构化的摘要。重点关注：

1. **问题**：论文解决了什么问题？
2. **方法**：核心思路或方法论是什么？
3. **主要贡献**：论文声称的主要贡献有哪些？
4. **结果**：最重要的结果是什么？

请用简洁、专业的学术语言撰写，适合该领域的研究人员阅读。 \
摘要应为3-5段，准确概括论文的核心内容。
"""

SUMMARY_USER_TEMPLATE_ZH = """\
## 论文：{title}

### 作者
{authors}

### 摘要
{abstract}

### 论文结构（目录）
{toc}

### 关键内容要点
{content_highlights}

请对这篇论文进行全面摘要。
"""

SECTION_SYSTEM_PROMPT_ZH = """\
你是一位专业的学术论文分析专家。你的任务是总结研究论文的特定章节。你将获得：

1. 论文整体摘要作为背景
2. 论文目录以了解结构
3. 需要总结的章节内容

请提供清晰、详细的摘要：
- 解释该章节的核心观点和论证
- 将该章节与论文整体脉络联系起来
- 突出重要的定义、定理或结果
- 说明图表及其意义（图表描述已内联提供）

请用简洁、专业的学术语言撰写。一般2-4段，除非章节特别简短或冗长。
"""

SECTION_USER_TEMPLATE_ZH = """\
## 论文：{title}

### 整体摘要
{overall_summary}

### 目录
{toc}

---

## 章节：{section_number} {section_title}

### 章节内容
{section_content}

请在上述论文背景下总结该章节。
"""

VISION_PROMPT_ZH = """\
这是来自一篇学术论文的图表。请提供详细描述，包括：

1. **类型**：这是什么类型的图表（如架构图、折线图、表格、示意图、流程图）？
2. **关键元素**：主要视觉元素及其关系是什么？
3. **数据/趋势**：如果是图表，显示了哪些关键数据趋势和对比？
4. **标签**：有哪些重要的标签、坐标轴或注释？
5. **意义**：该图表对论文的论点有何贡献？

请具体、详细地描述，使读者无需看到图表也能理解其内容。
"""

FINAL_SYSTEM_PROMPT_ZH = """\
你是一位专业的学术论文摘要编辑。你的任务是将以下内容整合为一份连贯、结构良好的 Markdown 文档：

1. 论文整体摘要
2. 各章节摘要
3. 图表描述、图片文件路径及显示宽度

你的输出应是一份完整、自包含的 Markdown 文档，以清晰、可读的格式呈现论文内容。要求：

- 以标题、作者和摘要开头
- 包含整体摘要
- 使用适当的标题层级呈现各章节摘要
- **插入图表图片**：在文档中最相关的位置使用 HTML img 标签 \
`<img src="图片路径" alt="说明" width="N%">` 插入图片。每个图表都有关联的 \
图片文件路径和建议宽度百分比——请直接使用。将图片放在讨论该图表的段落附近，\
而不是集中在末尾。如果没有提供宽度，则省略 width 属性。
- 使用规范的 Markdown 格式（标题、列表、强调等）
- 在末尾添加简短的"核心要点"部分
- 不得编造摘要中未提供的内容
- 保持文档紧凑，避免冗余
"""

FINAL_USER_TEMPLATE_ZH = """\
## 论文元信息
- **标题**：{title}
- **作者**：{authors}
- **Arxiv ID**：{arxiv_id}

## 摘要
{abstract}

## 整体摘要
{overall_summary}

## 各章节摘要
{section_summaries}

## 图表描述
{figure_descriptions}

请将这些内容整合为一份结构良好的 Markdown 文档。
"""


# ---------------------------------------------------------------------------
# Prompt selector
# ---------------------------------------------------------------------------

def _prompts(lang: Language):
    """Return the (system_prompt, user_template) pair for each agent by language."""
    if lang == Language.ZH:
        return {
            "summary": (SUMMARY_SYSTEM_PROMPT_ZH, SUMMARY_USER_TEMPLATE_ZH),
            "section": (SECTION_SYSTEM_PROMPT_ZH, SECTION_USER_TEMPLATE_ZH),
            "vision": VISION_PROMPT_ZH,
            "final": (FINAL_SYSTEM_PROMPT_ZH, FINAL_USER_TEMPLATE_ZH),
        }
    return {
        "summary": (SUMMARY_SYSTEM_PROMPT_EN, SUMMARY_USER_TEMPLATE_EN),
        "section": (SECTION_SYSTEM_PROMPT_EN, SECTION_USER_TEMPLATE_EN),
        "vision": VISION_PROMPT_EN,
        "final": (FINAL_SYSTEM_PROMPT_EN, FINAL_USER_TEMPLATE_EN),
    }


# ---------------------------------------------------------------------------
# Agent classes
# ---------------------------------------------------------------------------

class SummaryAgent:
    """Generates the overall paper summary."""

    def __init__(self, llm: LLMClient, model_ref: str, language: Language = Language.ZH) -> None:
        self.llm = llm
        self.model_ref = model_ref
        self.language = language

    async def run(self, paper: Paper) -> str:
        sys_prompt, user_template = _prompts(self.language)["summary"]

        highlights_parts = []
        for section in paper.sections:
            if section.level > 2:
                continue
            snippet = section.content[:500]
            if snippet.strip():
                highlights_parts.append(f"**{section.title}**: {snippet}...")

        content_highlights = "\n\n".join(highlights_parts)
        authors_text = ", ".join(paper.authors)

        user_msg = user_template.format(
            title=paper.title,
            authors=authors_text,
            abstract=paper.abstract,
            toc=paper.toc,
            content_highlights=content_highlights,
        )

        logger.info("Generating overall summary for '%s' (lang=%s)", paper.title, self.language.value)
        summary = await self.llm.complete(
            sys_prompt, user_msg, self.model_ref,
            debug_label="03_summary",
        )
        logger.info("Overall summary generated: %d chars", len(summary))
        return summary


class SectionAgent:
    """Generates summaries for individual paper sections."""

    def __init__(self, llm: LLMClient, model_ref: str, language: Language = Language.ZH) -> None:
        self.llm = llm
        self.model_ref = model_ref
        self.language = language

    async def run(self, paper: Paper, section: Section) -> str:
        sys_prompt, user_template = _prompts(self.language)["section"]

        section_content = section.content
        for fig in section.figures:
            if fig.description:
                section_content += (
                    f"\n\n[Figure: {fig.id}]\n"
                    f"Caption: {fig.caption}\n"
                    f"Description: {fig.description}\n"
                )

        section_number = f"{section.number} " if section.number else ""
        authors_text = ", ".join(paper.authors)

        user_msg = user_template.format(
            title=paper.title,
            overall_summary=paper.overall_summary or "Not yet available.",
            toc=paper.toc,
            section_number=section_number,
            section_title=section.title,
            section_content=section_content,
        )

        # Debug label per section
        debug_label = f"05_sections/sec_{section.id.replace(':', '_')}"

        logger.info("Summarizing section '%s %s' (%d chars, lang=%s)",
                     section_number, section.title, len(section.content), self.language.value)
        summary = await self.llm.complete(
            sys_prompt, user_msg, self.model_ref,
            debug_label=debug_label,
        )
        logger.info("Section summary generated: %d chars", len(summary))
        return summary


class VisionAgent:
    """Generates text descriptions of figures (api / mcp / skip)."""

    def __init__(self, llm: LLMClient, vision_mode: VisionMode, language: Language = Language.ZH) -> None:
        self.llm = llm
        self.vision_mode = vision_mode
        self.language = language

    async def run(self, figure: Figure) -> str:
        if self.vision_mode == VisionMode.SKIP:
            return self._caption_fallback(figure, reason="vision_mode=skip")

        if not figure.image_path or not figure.image_path.exists():
            logger.warning("Figure %s has no accessible image file", figure.id)
            return self._caption_fallback(figure, reason="image file not found")

        vision_prompt = _prompts(self.language)["vision"]
        debug_label = f"04_vision/fig_{figure.id.replace(':', '_')}"

        logger.info("Describing figure: %s (%s) via %s (lang=%s)",
                     figure.id, figure.image_path.name, self.vision_mode.value, self.language.value)
        return await self.llm.describe_image(
            image_path=figure.image_path,
            prompt=vision_prompt,
            caption=figure.caption,
            debug_label=debug_label,
        )

    @staticmethod
    def _caption_fallback(figure: Figure, reason: str = "") -> str:
        parts: list[str] = []
        if figure.caption:
            parts.append(f"[Image not described ({reason})]")
            parts.append(f"Caption: {figure.caption}")
        else:
            parts.append(f"[Image not described ({reason}), no caption available]")
        return "\n".join(parts)


class FinalAgent:
    """Assembles the final markdown document."""

    def __init__(self, llm: LLMClient, model_ref: str,
                 language: Language = Language.ZH,
                 max_tokens: int | None = None) -> None:
        self.llm = llm
        self.model_ref = model_ref
        self.language = language
        self.max_tokens = max_tokens

    async def run(self, paper: Paper, image_map: dict | None = None) -> str:
        sys_prompt, user_template = _prompts(self.language)["final"]

        summaries_parts = []
        for section in paper.sections:
            if section.level != 1:
                continue
            section_number = f"{section.number} " if section.number else ""
            summary = section.summary or "[No summary available]"
            summaries_parts.append(
                f"## {section_number}{section.title}\n\n{summary}"
            )

        section_summaries = "\n\n".join(summaries_parts)

        fig_parts = []
        for fig in paper.figures:
            desc = fig.description or "[No description available]"
            caption = fig.caption or "No caption"
            img_path = image_map.get(fig.id) if image_map else None
            width_info = f"- Width: {fig.width_percent:.0f}%" if fig.width_percent else ""
            if img_path:
                fig_parts.append(
                    f"**Figure {fig.id}**\n"
                    f"- Caption: {caption}\n"
                    f"- Image path: `{img_path}`\n"
                    f"{width_info}\n"
                    f"- Description: {desc}"
                )
            else:
                fig_parts.append(f"**Figure {fig.id}**\n- Caption: {caption}\n- Description: {desc}")

        figure_descriptions = "\n\n".join(fig_parts)
        authors_text = ", ".join(paper.authors)

        user_msg = user_template.format(
            title=paper.title,
            authors=authors_text,
            arxiv_id=paper.arxiv_id,
            abstract=paper.abstract,
            overall_summary=paper.overall_summary or "Not available.",
            section_summaries=section_summaries,
            figure_descriptions=figure_descriptions,
        )

        logger.info("Assembling final document for '%s' (lang=%s)", paper.title, self.language.value)
        markdown = await self.llm.complete(
            sys_prompt, user_msg, self.model_ref,
            debug_label="06_final",
            max_tokens=self.max_tokens,
        )
        logger.info("Final document assembled: %d chars", len(markdown))
        return markdown
