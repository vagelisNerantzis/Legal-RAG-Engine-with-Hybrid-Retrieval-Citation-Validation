"""
tests/unit/test_article_chunker.py
────────────────────────────────────
Unit tests for the article chunker.
"""

from __future__ import annotations

from datetime import date

import pytest

from packages.ingestion.chunkers.article_chunker import ArticleChunker, LawChunk, _chunk_id
from packages.ingestion.parsers.structure import Article, Chapter, Law, Paragraph


def make_law(articles: list[Article]) -> Law:
    return Law(
        law_id="N4172_2013",
        pillar="KFE",
        title="Test Law",
        fek_reference=None,
        codified_as_of=date(2026, 1, 2),
        source_url="https://example.com",
        articles=articles,
    )


class TestChunkId:
    def test_l0_chunk_id(self):
        cid = _chunk_id("N4172_2013", "15", None)
        assert cid == "N4172_2013_ART15"

    def test_l1_chunk_id(self):
        cid = _chunk_id("N4172_2013", "15", "1")
        assert cid == "N4172_2013_ART15_P1"

    def test_uppercase_article_number(self):
        cid = _chunk_id("N4172_2013", "72a", None)
        assert cid == "N4172_2013_ART72A"


class TestArticleChunker:
    def setup_method(self):
        self.chunker = ArticleChunker()

    def test_creates_l0_chunk_per_article(self):
        articles = [
            Article(number="1", title="Πεδίο", body="Σύντομο άρθρο."),
            Article(number="2", title="Ορισμοί", body="Ορισμοί νόμου."),
        ]
        law = make_law(articles)
        chunks = self.chunker.chunk(law)
        l0_chunks = [c for c in chunks if c.chunk_level == 0]
        assert len(l0_chunks) == 2

    def test_l0_chunk_metadata(self):
        law = make_law([Article(number="15", title="Συντελεστές", body="Κείμενο άρθρου.")])
        chunks = self.chunker.chunk(law)
        l0 = chunks[0]
        assert l0.chunk_id == "N4172_2013_ART15"
        assert l0.law_id == "N4172_2013"
        assert l0.pillar == "KFE"
        assert l0.chunk_level == 0
        assert l0.parent_chunk_id is None

    def test_no_l1_for_short_article(self):
        """Short articles (< threshold) should not generate L1 chunks."""
        law = make_law([Article(number="1", title="Σύντομο", body="Σύντομο κείμενο άρθρου.")])
        chunks = self.chunker.chunk(law)
        assert all(c.chunk_level == 0 for c in chunks)

    def test_l1_chunks_have_parent_id(self):
        long_text = "Παράγραφος κειμένου. " * 50
        paras = [
            Paragraph(number="1", text=long_text),
            Paragraph(number="2", text=long_text),
        ]
        article = Article(number="15", title="Μακρύ", body=long_text * 10, paragraphs=paras)
        law = make_law([article])
        chunks = self.chunker.chunk(law)

        l1_chunks = [c for c in chunks if c.chunk_level == 1]
        assert len(l1_chunks) == 2
        for l1 in l1_chunks:
            assert l1.parent_chunk_id == "N4172_2013_ART15"

    def test_token_count_positive(self):
        law = make_law([Article(number="1", title=None, body="Κείμενο νόμου με αρκετές λέξεις.")])
        chunks = self.chunker.chunk(law)
        assert chunks[0].token_count > 0

    def test_empty_law_produces_no_chunks(self):
        law = make_law([])
        chunks = self.chunker.chunk(law)
        assert len(chunks) == 0
