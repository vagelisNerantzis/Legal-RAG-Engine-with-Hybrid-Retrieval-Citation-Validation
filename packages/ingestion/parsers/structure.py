"""
structure.py
────────────
Canonical intermediate representation of a Greek law document.

All parsers (HTML, PDF) must produce these dataclasses.
The chunker consumes these dataclasses to produce LawChunk records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass
class Paragraph:
    """A numbered paragraph (παράγραφος) within an article."""

    number: str                   # "1", "2", "α", "β" …
    text: str
    amendment_note: Optional[str] = None  # e.g. "Αντικαταστάθηκε με Ν.5104/2024"


@dataclass
class Article:
    """
    An article (Άρθρο) — the primary legal unit.

    An article without sub-paragraphs has its full text in `body`.
    An article with explicit numbered paragraphs has them in `paragraphs`.
    """

    number: str                        # "1", "15", "72Α" …
    title: Optional[str]               # "Φορολογητέο εισόδημα" or None
    body: str                          # Full raw text of the article
    paragraphs: list[Paragraph] = field(default_factory=list)
    amendment_notes: Optional[str] = None

    @property
    def is_long(self) -> bool:
        """Heuristic: articles over 600 tokens should be sub-chunked."""
        return len(self.body.split()) > 450  # ~600 tokens at 1.3 words/token


@dataclass
class Chapter:
    """A chapter or part (Κεφάλαιο / Μέρος) grouping articles."""

    number: str              # "Α", "Β", "Ι", "ΙΙ" …
    title: str
    articles: list[Article] = field(default_factory=list)


@dataclass
class Law:
    """
    Root of the document tree for a single codified law.

    Produced by a fetcher + parser pair; consumed by the chunker.
    """

    law_id: str                  # "N4172_2013"
    pillar: str                  # "KFE" | "KFD" | "VAT" | "ENFIA"
    title: str                   # Full title of the law
    fek_reference: Optional[str] # "ΦΕΚ Α' 167/23.7.2013"
    codified_as_of: date         # Date of the latest codified edition
    source_url: str
    chapters: list[Chapter] = field(default_factory=list)
    # Articles not assigned to a chapter (some laws have no chapter structure)
    articles: list[Article] = field(default_factory=list)

    def all_articles(self) -> list[Article]:
        """Flat list of all articles, regardless of chapter nesting."""
        result: list[Article] = list(self.articles)
        for chapter in self.chapters:
            result.extend(chapter.articles)
        return result
