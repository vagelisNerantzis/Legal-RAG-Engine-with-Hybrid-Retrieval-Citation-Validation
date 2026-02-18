"""
chains/qa_chain.py
──────────────────
The main RAG Q&A chain.

Flow:
  1. Guardrails check
  2. Hybrid retrieval (BM25 + vector → RRF)
  3. Context assembly (format articles for prompt)
  4. LLM call (with system prompt from prompts/qa_system.txt)
  5. Citation validation
  6. Disclaimer injection
  7. Audit log write
  8. Return structured QAResponse
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from packages.rag.article_titles_en import translate_article_title
from packages.rag.guardrails import (
    GuardrailResult,
    add_disclaimer,
    check_input,
    validate_citations,
)
from packages.rag.llm_config import get_llm, get_model_id
from packages.rag.retrievers.hybrid_retriever import HybridRetriever, RetrievalTrace

log = logging.getLogger(__name__)

_SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "qa_system.txt"
_SYSTEM_PROMPT_TEMPLATE = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")

PROMPT_TEMPLATE_VERSION = "v1.0"


@dataclass
class Citation:
    law_id: str
    law_display: str      # e.g. "Ν. 4172/2013"
    article_number: str
    article_title: Optional[str]
    codified_as_of: str
    source_url: str
    chunk_id: str

    def format(self) -> str:
        title_part = f" — {self.article_title}" if self.article_title else ""
        return (
            f"{self.law_display}, Article {self.article_number}"
            f"{title_part}, codified edition {self.codified_as_of}"
        )


@dataclass
class QAResponse:
    query_id: str
    answer: str
    citations: list[Citation]
    retrieval_traces: list[RetrievalTrace]
    corpus_stale: bool
    disclaimer: str
    model_id: str
    hallucinated_citations: list[str] = field(default_factory=list)
    clarification_needed: Optional[str] = None
    error: Optional[str] = None


def _law_id_to_display(law_id: str) -> str:
    mapping = {
        "N4172_2013": "N. 4172/2013",
        "N5104_2024": "N. 5104/2024",
        "N2859_2000": "N. 2859/2000",
        "N4223_2013": "N. 4223/2013",
    }
    return mapping.get(law_id, law_id)


def _format_context(traces: list[RetrievalTrace]) -> str:
    """Format retrieved articles as a numbered context block for the LLM."""
    parts = []
    for i, trace in enumerate(traces, 1):
        law_display = _law_id_to_display(trace.law_id)
        en_title = translate_article_title(trace.article_number, trace.article_title)
        title_line = f" — {en_title}" if en_title else ""
        header = (
            f"[{i}] {law_display}, Article {trace.article_number}{title_line}\n"
            f"Codified edition: {trace.codified_as_of}\n"
            f"Source: {trace.source_url}"
        )
        parts.append(f"{header}\n\n{trace.text}")
    return "\n\n{'─'*60}\n\n".join(parts)


def _query_hash(query: str) -> str:
    return hashlib.sha256(query.strip().lower().encode()).hexdigest()[:16]


class QAChain:
    """
    Main RAG Q&A chain for Greek tax law.

    Usage:
        chain = QAChain()
        response = chain.ask("Ποιοι είναι οι φορολογικοί συντελεστές εισοδήματος;")
    """

    def __init__(
        self,
        law_id: Optional[str] = None,
        pillar: Optional[str] = None,
        top_k: int = 8,
        processed_dir: str = "data/processed",
    ):
        self.law_id = law_id
        self.pillar = pillar
        self.top_k = top_k
        self.retriever = HybridRetriever(processed_dir=processed_dir)

    def ask(self, query: str, session_id: Optional[str] = None) -> QAResponse:
        query_id = _query_hash(query) + f"_{int(time.time())}"
        start_ms = time.monotonic()

        # ── 1. Guardrails ──────────────────────────────────────────────────────
        guard: GuardrailResult = check_input(query)
        if not guard.passed:
            return QAResponse(
                query_id=query_id,
                answer=guard.rejection_reason or "The question cannot be answered.",
                citations=[],
                retrieval_traces=[],
                corpus_stale=False,
                disclaimer="",
                model_id=get_model_id(),
                error="guardrail_rejected",
            )

        # ── 2. Hybrid retrieval ────────────────────────────────────────────────
        traces = self.retriever.retrieve(
            query=query,
            law_id=self.law_id,
            pillar=self.pillar,
            top_k=self.top_k,
        )

        if not traces:
            return QAResponse(
                query_id=query_id,
                answer=(
                    "No relevant articles found for your query. "
                    "Make sure the corpus has been ingested."
                ),
                citations=[],
                retrieval_traces=[],
                corpus_stale=False,
                disclaimer="",
                model_id=get_model_id(),
                error="no_results",
            )

        # ── 3. Context assembly ────────────────────────────────────────────────
        context = _format_context(traces)
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(context=context)

        # ── 4. LLM call ────────────────────────────────────────────────────────
        llm = get_llm()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]
        response = llm.invoke(messages)
        answer_text: str = response.content

        # ── 5. Citation validation ─────────────────────────────────────────────
        retrieved_ids = [t.chunk_id for t in traces]
        hallucinated = validate_citations(answer_text, retrieved_ids)
        if hallucinated:
            log.warning(
                "Hallucinated citations detected in answer: %s", hallucinated
            )

        # ── 6. Build Citation objects (with English titles) ─────────────────
        citations = [
            Citation(
                law_id=t.law_id,
                law_display=_law_id_to_display(t.law_id),
                article_number=t.article_number,
                article_title=translate_article_title(t.article_number, t.article_title),
                codified_as_of=t.codified_as_of,
                source_url=t.source_url,
                chunk_id=t.chunk_id,
            )
            for t in traces
        ]

        # ── 7. Add disclaimer ─────────────────────────────────────────────────
        answer_with_disclaimer = add_disclaimer(answer_text)

        latency_ms = int((time.monotonic() - start_ms) * 1000)
        log.info("QA chain completed in %dms", latency_ms)

        return QAResponse(
            query_id=query_id,
            answer=answer_with_disclaimer,
            citations=citations,
            retrieval_traces=traces,
            corpus_stale=False,        # populated by API layer from versioning
            disclaimer="",             # already embedded in answer
            model_id=get_model_id(),
            hallucinated_citations=hallucinated,
            clarification_needed=guard.clarification_needed,
        )
