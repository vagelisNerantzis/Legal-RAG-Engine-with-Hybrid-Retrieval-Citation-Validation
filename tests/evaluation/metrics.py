"""
tests/evaluation/metrics.py
────────────────────────────
Evaluation metrics for the RAG system.

Metrics computed:
  - hit@1:               Top-1 retrieved article matches an expected article
  - hit@3:               At least one of top-3 matches an expected article
  - mrr:                 Mean Reciprocal Rank of first relevant article
  - citation_precision:  Fraction of retrieved articles that are expected
  - hallucination_rate:  Fraction of answers with ≥1 hallucinated citation
"""

from __future__ import annotations


def _reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for i, art in enumerate(retrieved, 1):
        if art in relevant:
            return 1.0 / i
    return 0.0


def _hit_at_k(retrieved: list[str], relevant: list[str], k: int) -> bool:
    return any(art in relevant for art in retrieved[:k])


def _citation_precision(retrieved: list[str], expected: list[str]) -> float:
    if not retrieved:
        return 0.0
    return sum(1 for a in retrieved if a in expected) / len(retrieved)


def compute_metrics(results: list[dict]) -> dict:
    """
    Compute aggregate metrics over a list of evaluation result records.

    Each record must have:
      - retrieved_articles: list[str]   article numbers retrieved
      - expected_articles: list[str]    gold standard article numbers
      - hallucinated_citations: list[str]
    """
    if not results:
        return {}

    # Filter to cases where expected_articles is non-empty
    cases_with_gold = [r for r in results if r.get("expected_articles")]
    n = len(cases_with_gold)

    if n == 0:
        return {"warning": "No test cases have expected_articles defined."}

    hit1 = sum(
        _hit_at_k(r["retrieved_articles"], r["expected_articles"], 1)
        for r in cases_with_gold
    ) / n

    hit3 = sum(
        _hit_at_k(r["retrieved_articles"], r["expected_articles"], 3)
        for r in cases_with_gold
    ) / n

    mrr = sum(
        _reciprocal_rank(r["retrieved_articles"], r["expected_articles"])
        for r in cases_with_gold
    ) / n

    citation_precision = sum(
        _citation_precision(r["retrieved_articles"], r["expected_articles"])
        for r in cases_with_gold
    ) / n

    hallucination_rate = sum(
        1 for r in results if r.get("hallucinated_citations")
    ) / len(results)

    return {
        "n_cases_with_gold": n,
        "n_cases_total": len(results),
        "hit@1": hit1,
        "hit@3": hit3,
        "mrr": mrr,
        "citation_precision": citation_precision,
        "hallucination_rate": hallucination_rate,
    }
