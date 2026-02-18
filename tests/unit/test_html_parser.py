"""
tests/unit/test_html_parser.py
───────────────────────────────
Unit tests for the HTML parser.

Tests use synthetic HTML that mirrors the e-nomothesia.gr structure.
No network calls; no database access.
"""

from __future__ import annotations

from datetime import date

import pytest

from packages.ingestion.fetchers.enomothesia import _extract_codified_date
from packages.ingestion.parsers.html_parser import HTMLLawParser


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_HTML = """
<html>
<head><title>Νόμος 4172/2013 - ΚΦΕ</title></head>
<body>
<div class="nomostext">
  <h1>Κώδικας Φορολογίας Εισοδήματος</h1>
  <p>Κωδικοποιημένη έκδοση έως 02.01.2026</p>

  <h2>ΚΕΦΑΛΑΙΟ Α - Φορολογία εισοδήματος φυσικών προσώπων</h2>

  <h3>Άρθρο 1 – Πεδίο εφαρμογής</h3>
  <p>Ο παρών Κώδικας εφαρμόζεται για τον προσδιορισμό του φορολογητέου
  εισοδήματος των φυσικών και νομικών προσώπων.</p>

  <h3>Άρθρο 15 – Φορολογικοί συντελεστές</h3>
  <p>1. Το εισόδημα από μισθωτή εργασία και συντάξεις υπόκειται σε φόρο
  με βάση την ακόλουθη κλίμακα.</p>
  <p>2. Για εισόδημα έως 10.000 ευρώ εφαρμόζεται συντελεστής 9%.</p>
  <p>3. Για εισόδημα από 10.001 έως 20.000 ευρώ εφαρμόζεται συντελεστής 22%.</p>
</div>
</body>
</html>
"""


# ── Tests: _extract_codified_date ─────────────────────────────────────────────

class TestExtractCodifiedDate:
    def test_extracts_date_from_standard_phrase(self):
        date_str = _extract_codified_date(SAMPLE_HTML)
        assert date_str == "02.01.2026"

    def test_raises_when_no_date_found(self):
        with pytest.raises(ValueError, match="Could not extract codified date"):
            _extract_codified_date("<html><body>No date here</body></html>")

    def test_handles_lowercase_keyword(self):
        html = "<html><body><p>κωδικοποιημένη έκδοση έως 15.03.2025</p></body></html>"
        assert _extract_codified_date(html) == "15.03.2025"


# ── Tests: HTMLLawParser ──────────────────────────────────────────────────────

class TestHTMLLawParser:
    def setup_method(self):
        self.parser = HTMLLawParser()
        self.law = self.parser.parse(
            html=SAMPLE_HTML,
            law_id="N4172_2013",
            pillar="KFE",
            codified_as_of=date(2026, 1, 2),
            source_url="https://example.com/n4172",
        )

    def test_law_metadata(self):
        assert self.law.law_id == "N4172_2013"
        assert self.law.pillar == "KFE"
        assert self.law.codified_as_of == date(2026, 1, 2)

    def test_parses_articles(self):
        articles = self.law.all_articles()
        assert len(articles) >= 2

    def test_article_numbers_extracted(self):
        article_numbers = [a.number for a in self.law.all_articles()]
        assert "1" in article_numbers
        assert "15" in article_numbers

    def test_article_title_extracted(self):
        articles = {a.number: a for a in self.law.all_articles()}
        assert articles["15"].title is not None
        assert "συντελεστ" in articles["15"].title.lower()

    def test_article_body_not_empty(self):
        for article in self.law.all_articles():
            assert article.body.strip(), f"Article {article.number} has empty body"

    def test_chapter_detection(self):
        assert len(self.law.chapters) >= 1
        assert "Α" in self.law.chapters[0].number or "Φορολογ" in self.law.chapters[0].title
