"""
routers/ask.py
──────────────
POST /ask — main Q&A endpoint.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException

from apps.api.middleware.audit import write_audit_log
from apps.api.schemas.models import (
    AskRequest,
    AskResponse,
    CitationOut,
    RetrievalTraceOut,
)
from packages.rag.chains.qa_chain import QAChain

router = APIRouter()

# Chain is instantiated once per process (lazy-loaded on first request)
_chain: QAChain | None = None


def _get_chain() -> QAChain:
    global _chain
    if _chain is None:
        _chain = QAChain(top_k=8)
    return _chain


@router.post("/ask", response_model=AskResponse, summary="Ask a tax law question")
async def ask(request: AskRequest) -> AskResponse:
    """
    Submit a natural-language question about Greek tax law.

    Returns an answer with mandatory legal citations, retrieval traces,
    and a corpus freshness indicator.
    """
    start = time.monotonic()
    chain = _get_chain()

    # Determine law_id filter from pillar
    pillar_to_law = {
        "KFE": "N4172_2013",
        "KFD": "N5104_2024",
        "VAT": "N2859_2000",
        "ENFIA": "N4223_2013",
    }
    law_id = pillar_to_law.get(request.pillar.upper()) if request.pillar else None

    chain.law_id = law_id
    chain.pillar = request.pillar

    result = chain.ask(query=request.query, session_id=request.session_id)

    latency_ms = int((time.monotonic() - start) * 1000)

    # Write audit log (fire-and-forget, errors don't break the response)
    write_audit_log(request.query, result, latency_ms)

    if result.error in ("guardrail_rejected",):
        # Return 200 with error field populated — not an HTTP error
        pass

    return AskResponse(
        query_id=result.query_id,
        answer=result.answer,
        citations=[
            CitationOut(
                law_display=c.law_display,
                article_number=c.article_number,
                article_title=c.article_title,
                codified_as_of=c.codified_as_of,
                source_url=c.source_url,
                formatted=c.format(),
            )
            for c in result.citations
        ],
        retrieval_traces=[
            RetrievalTraceOut(**t.to_dict())
            for t in result.retrieval_traces
        ],
        corpus_stale=result.corpus_stale,
        model_id=result.model_id,
        hallucinated_citations=result.hallucinated_citations,
        clarification_needed=result.clarification_needed,
        error=result.error,
    )
