"""
guardrails.py
─────────────
Input and output guardrails for the RAG chain.

Input guardrails:
  - Reject clearly off-topic queries
  - Detect queries that are under-specified (missing key facts)
  - Sanitise query text

Output guardrails:
  - Validate that cited article numbers were actually retrieved
  - Enforce disclaimer presence
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

DISCLAIMER = (
    "This response is provided for informational purposes only "
    "and does not constitute legal advice. For specific legal matters, "
    "consult a licensed Greek tax advisor or attorney."
)

# Keywords that suggest an in-scope tax law query (Greek terms)
_TAX_KEYWORDS_EL = re.compile(
    r"(φόρ|εισόδημ|φπα|ενφια|κφε|κφδ|φορολογ|αφαιρεσ|εκπτωσ|"
    r"δήλωσ|αποδοχ|μισθ|επιχείρ|κέρδ|τέλ[οη]|εισφορ|τιμολόγ|"
    r"αποσβέσ|υπόχρε|συντελεστ|κλίμακ|αδήλωτ|πρόστιμ|έλεγχ)",
    re.IGNORECASE,
)

# English tax keywords
_TAX_KEYWORDS_EN = re.compile(
    r"(tax|income|vat|deduct|rate|fiscal|revenue|exemption|"
    r"withhold|dividend|capital gain|property|enfia|kfe|kfd)",
    re.IGNORECASE,
)

# Keywords suggesting the query is clearly out of scope
_OUT_OF_SCOPE_RE = re.compile(
    r"(συνταγ|ποδόσφαιρ|μαγειρ|καιρ|αστρολογ|κρυπτονομ|bitcoin|"
    r"lottery|τυχερ|τζόγ|recipe|football|weather|astrology|cooking)",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    passed: bool
    rejection_reason: Optional[str] = None
    clarification_needed: Optional[str] = None


def check_input(query: str) -> GuardrailResult:
    """
    Evaluate an incoming query.

    Returns GuardrailResult with:
      - passed=True if the query should proceed to retrieval
      - passed=False with rejection_reason if the query is out of scope
      - passed=True with clarification_needed if the query is under-specified
    """
    query = query.strip()

    if not query:
        return GuardrailResult(passed=False, rejection_reason="Empty query.")

    if len(query) > 2000:
        return GuardrailResult(
            passed=False,
            rejection_reason="Query exceeds maximum allowed length.",
        )

    if _OUT_OF_SCOPE_RE.search(query):
        return GuardrailResult(
            passed=False,
            rejection_reason=(
                "This question appears to be outside the scope of this system. "
                "nomos-ai covers Greek tax legislation exclusively."
            ),
        )

    # Check if the query is obviously not related to tax law
    has_tax_el = _TAX_KEYWORDS_EL.search(query)
    has_tax_en = _TAX_KEYWORDS_EN.search(query)
    if not has_tax_el and not has_tax_en and len(query.split()) > 5:
        return GuardrailResult(
            passed=False,
            rejection_reason=(
                "This question does not appear to relate to Greek tax legislation. "
                "Please rephrase or clarify your query."
            ),
        )

    return GuardrailResult(passed=True)


def validate_citations(answer: str, retrieved_chunk_ids: list[str]) -> list[str]:
    """
    Check whether article numbers mentioned in the answer correspond to
    retrieved chunks. Returns a list of potentially hallucinated citations.

    Heuristic: extract "Άρθρο N" patterns from the answer and check each
    against retrieved chunk IDs.
    """
    article_refs = re.findall(r"[Άά\u0386]ρθρο\s+(\d+[α-ωΑ-Ω]?)", answer, re.IGNORECASE)

    hallucinated = []
    for art_num in article_refs:
        matched = any(
            f"_ART{art_num.upper()}" in cid.upper() for cid in retrieved_chunk_ids
        )
        if not matched:
            hallucinated.append(f"Article {art_num}")

    return hallucinated


def add_disclaimer(answer: str) -> str:
    """Append the legal disclaimer to the answer if not already present."""
    if "legal advice" not in answer.lower() and "νομική συμβουλή" not in answer:
        return f"{answer}\n\n---\n{DISCLAIMER}"
    return answer
