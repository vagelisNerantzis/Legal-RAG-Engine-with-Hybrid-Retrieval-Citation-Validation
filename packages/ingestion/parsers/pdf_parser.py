"""
parsers/pdf_parser.py
─────────────────────
Fallback parser for Greek law PDFs (e.g. from elib.aade.gr).

Uses pdfplumber for layout-aware text extraction, then applies the same
regex-based article boundary detection as the HTML parser.

Use HTMLLawParser as the primary parser; this is the fallback only.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path
from typing import Optional, Union

import pdfplumber

from .html_parser import (
    ARTICLE_RE,
    CHAPTER_RE,
    _clean_text,
    _extract_amendment_note,
    _parse_paragraphs,
)
from .structure import Article, Chapter, Law

log = logging.getLogger(__name__)


class PDFLawParser:
    """
    Parses a Greek law PDF into the canonical Law structure.

    Limitations:
    - PDF text extraction quality depends heavily on the PDF source.
    - Headers are detected by font size heuristics (pdfplumber) + regex.
    - If font metadata is unavailable, falls back to regex-only detection.
    """

    def parse(
        self,
        pdf_path: Union[str, Path],
        law_id: str,
        pillar: str,
        codified_as_of: date,
        source_url: str,
        fek_reference: Optional[str] = None,
    ) -> Law:
        pdf_path = Path(pdf_path)
        log.info("Parsing PDF: %s", pdf_path)

        law = Law(
            law_id=law_id,
            pillar=pillar,
            title=f"Νόμος {law_id}",
            fek_reference=fek_reference,
            codified_as_of=codified_as_of,
            source_url=source_url,
        )

        current_chapter: Optional[Chapter] = None
        current_article: Optional[Article] = None
        article_buffer: list[str] = []

        def flush_article() -> None:
            nonlocal current_article
            if current_article is None:
                return
            body = _clean_text("\n".join(article_buffer))
            clean_body, amendment = _extract_amendment_note(body)
            current_article.body = clean_body
            current_article.amendment_notes = amendment
            current_article.paragraphs = _parse_paragraphs(clean_body)
            if current_chapter:
                current_chapter.articles.append(current_article)
            else:
                law.articles.append(current_article)
            article_buffer.clear()
            current_article = None

        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                words = page.extract_words(x_tolerance=3, y_tolerance=3)
                if not words:
                    continue

                # Group words into lines by their top-y coordinate
                lines = _group_words_to_lines(words)

                for line in lines:
                    text = _clean_text(line)
                    if not text:
                        continue

                    chapter_match = CHAPTER_RE.match(text)
                    if chapter_match:
                        flush_article()
                        current_chapter = Chapter(
                            number=chapter_match.group(2),
                            title=text,
                        )
                        law.chapters.append(current_chapter)
                        continue

                    article_match = ARTICLE_RE.match(text)
                    if article_match:
                        flush_article()
                        current_article = Article(
                            number=article_match.group(1),
                            title=None,
                            body="",
                        )
                        continue

                    if current_article is not None:
                        article_buffer.append(text)

        flush_article()

        log.info(
            "PDF parsed: %s → %d articles",
            pdf_path.name,
            len(law.all_articles()),
        )
        return law


def _group_words_to_lines(words: list[dict], y_tolerance: float = 3.0) -> list[str]:
    """Group pdfplumber word dicts into text lines by y-coordinate."""
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (round(w["top"] / y_tolerance), w["x0"]))
    lines: list[str] = []
    current_y = round(words_sorted[0]["top"] / y_tolerance)
    current_line: list[str] = []

    for w in words_sorted:
        y = round(w["top"] / y_tolerance)
        if y != current_y:
            lines.append(" ".join(current_line))
            current_line = [w["text"]]
            current_y = y
        else:
            current_line.append(w["text"])

    if current_line:
        lines.append(" ".join(current_line))

    return lines
