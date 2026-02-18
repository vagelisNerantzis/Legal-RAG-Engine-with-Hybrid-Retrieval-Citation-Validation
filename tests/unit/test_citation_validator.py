"""
tests/unit/test_citation_validator.py
───────────────────────────────────────
Unit tests for the citation validator (guardrails).
"""

from __future__ import annotations

import pytest

from packages.rag.guardrails import (
    add_disclaimer,
    check_input,
    validate_citations,
)


class TestCheckInput:
    def test_valid_tax_query_greek_passes(self):
        result = check_input("Ποιος είναι ο φορολογικός συντελεστής εισοδήματος;")
        assert result.passed is True

    def test_valid_tax_query_english_passes(self):
        result = check_input("What are the income tax rates for individuals?")
        assert result.passed is True

    def test_empty_query_rejected(self):
        result = check_input("")
        assert result.passed is False

    def test_out_of_scope_rejected(self):
        result = check_input("What was the football match result yesterday?")
        assert result.passed is False

    def test_out_of_scope_greek_rejected(self):
        result = check_input("Ποιο είναι το αποτέλεσμα του ποδοσφαιρικού αγώνα;")
        assert result.passed is False

    def test_long_query_rejected(self):
        result = check_input("a" * 2001)
        assert result.passed is False

    def test_kfe_keyword_passes(self):
        result = check_input("What does the KFE say about depreciation?")
        assert result.passed is True

    def test_greek_tax_keyword_passes(self):
        result = check_input("Τι προβλέπει ο ΚΦΕ για τις αποσβέσεις;")
        assert result.passed is True


class TestValidateCitations:
    def test_no_hallucination_when_article_retrieved(self):
        answer = "According to Άρθρο 15 of the law…"
        chunk_ids = ["N4172_2013_ART15", "N4172_2013_ART16"]
        result = validate_citations(answer, chunk_ids)
        assert result == []

    def test_detects_hallucinated_article(self):
        answer = "According to Άρθρο 99 of the law…"
        chunk_ids = ["N4172_2013_ART15", "N4172_2013_ART16"]
        result = validate_citations(answer, chunk_ids)
        assert "Article 99" in result

    def test_no_citations_in_answer(self):
        answer = "General answer without citations."
        result = validate_citations(answer, ["N4172_2013_ART15"])
        assert result == []

    def test_multiple_citations_one_hallucinated(self):
        answer = "Άρθρο 15 and Άρθρο 42 state that…"
        chunk_ids = ["N4172_2013_ART15"]
        result = validate_citations(answer, chunk_ids)
        assert any("42" in h for h in result)
        assert not any("15" in h for h in result)


class TestAddDisclaimer:
    def test_disclaimer_added_when_absent(self):
        answer = "Income tax is defined in Article 15."
        result = add_disclaimer(answer)
        assert "legal advice" in result.lower()

    def test_disclaimer_not_duplicated(self):
        answer = "Answer. This does not constitute legal advice."
        result = add_disclaimer(answer)
        assert result.lower().count("legal advice") == 1
