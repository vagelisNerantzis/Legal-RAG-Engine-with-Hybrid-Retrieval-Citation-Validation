"""
chunkers/article_chunker.py
────────────────────────────
Converts a parsed Law into a flat list of LawChunk records ready for
embedding and indexing.

Chunking strategy:
  L0 — one record per Article (always created, regardless of length)
  L1 — one record per Paragraph for long articles (>450 words)
       L1 chunks carry parent_chunk_id → L0 chunk

This guarantees:
  - Every retrieval result can be traced back to a full article
  - Long articles don't flood the LLM context with a single oversized chunk
  - Short articles are never over-split
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from ..parsers.structure import Article, Law, Paragraph

log = logging.getLogger(__name__)

LONG_ARTICLE_WORD_THRESHOLD = 450  # above this → also create L1 chunks


@dataclass
class LawChunk:
    """
    A single indexable unit.  Mirrors the law_chunks DB table schema.
    """

    chunk_id: str
    law_id: str
    pillar: str
    article_number: str
    article_title: Optional[str]
    paragraph_number: Optional[str]
    parent_chunk_id: Optional[str]
    codified_as_of: date
    source_url: str
    fek_reference: Optional[str]
    text: str
    token_count: int
    chunk_level: int               # 0 = article, 1 = paragraph
    amendment_notes: Optional[str]
    embedding: Optional[list[float]] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "law_id": self.law_id,
            "pillar": self.pillar,
            "article_number": self.article_number,
            "article_title": self.article_title,
            "paragraph_number": self.paragraph_number,
            "parent_chunk_id": self.parent_chunk_id,
            "codified_as_of": self.codified_as_of.isoformat(),
            "source_url": self.source_url,
            "fek_reference": self.fek_reference,
            "text": self.text,
            "token_count": self.token_count,
            "chunk_level": self.chunk_level,
            "amendment_notes": self.amendment_notes,
        }

    @property
    def metadata(self) -> dict:
        """Metadata dict for LangChain Document objects."""
        return {k: v for k, v in self.to_dict().items() if k != "text"}


def _chunk_id(law_id: str, article_number: str, paragraph_number: Optional[str]) -> str:
    """
    Deterministic chunk ID.
    Format: {law_id}_ART{article_number}[_P{paragraph_number}]
    """
    base = f"{law_id}_ART{article_number.upper()}"
    if paragraph_number:
        base += f"_P{paragraph_number.upper()}"
    return base


def _approx_token_count(text: str) -> int:
    """Rough token estimate: words × 1.3 (empirical for Greek)."""
    return int(len(text.split()) * 1.3)


class ArticleChunker:
    """
    Converts a Law object into a list of LawChunk records.

    One L0 chunk is always created per Article.
    L1 chunks are created for Paragraphs of articles exceeding the word
    threshold, or for articles that have explicit paragraph structure.
    """

    def chunk(self, law: Law) -> list[LawChunk]:
        chunks: list[LawChunk] = []
        all_articles = law.all_articles()

        log.info("Chunking %s: %d articles …", law.law_id, len(all_articles))

        for article in all_articles:
            l0_chunk = self._make_l0_chunk(article, law)
            chunks.append(l0_chunk)

            # Create L1 chunks if article is long OR has explicit paragraphs
            if article.paragraphs and (
                article.is_long or len(article.paragraphs) > 1
            ):
                for para in article.paragraphs:
                    l1_chunk = self._make_l1_chunk(para, article, law, l0_chunk.chunk_id)
                    if l1_chunk:
                        chunks.append(l1_chunk)

        l0_count = sum(1 for c in chunks if c.chunk_level == 0)
        l1_count = sum(1 for c in chunks if c.chunk_level == 1)
        log.info(
            "Chunking complete: %d L0 (articles) + %d L1 (paragraphs) = %d total",
            l0_count,
            l1_count,
            len(chunks),
        )
        return chunks

    def _make_l0_chunk(self, article: Article, law: Law) -> LawChunk:
        cid = _chunk_id(law.law_id, article.number, None)
        return LawChunk(
            chunk_id=cid,
            law_id=law.law_id,
            pillar=law.pillar,
            article_number=article.number,
            article_title=article.title,
            paragraph_number=None,
            parent_chunk_id=None,
            codified_as_of=law.codified_as_of,
            source_url=law.source_url,
            fek_reference=law.fek_reference,
            text=article.body,
            token_count=_approx_token_count(article.body),
            chunk_level=0,
            amendment_notes=article.amendment_notes,
        )

    def _make_l1_chunk(
        self,
        para: Paragraph,
        article: Article,
        law: Law,
        parent_chunk_id: str,
    ) -> Optional[LawChunk]:
        if not para.text.strip():
            return None

        cid = _chunk_id(law.law_id, article.number, para.number)
        text = para.text

        return LawChunk(
            chunk_id=cid,
            law_id=law.law_id,
            pillar=law.pillar,
            article_number=article.number,
            article_title=article.title,
            paragraph_number=para.number,
            parent_chunk_id=parent_chunk_id,
            codified_as_of=law.codified_as_of,
            source_url=law.source_url,
            fek_reference=law.fek_reference,
            text=text,
            token_count=_approx_token_count(text),
            chunk_level=1,
            amendment_notes=para.amendment_note,
        )
