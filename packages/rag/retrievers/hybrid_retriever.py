"""
retrievers/hybrid_retriever.py
────────────────────────────────
Hybrid retriever combining BM25 (lexical) and pgvector (semantic) results
via Reciprocal Rank Fusion (RRF).

Why RRF:
  - Rank-based: robust to scale differences between BM25 (unbounded)
    and cosine similarity (0–1)
  - No hyperparameter tuning needed in production
  - Consistent top-k behaviour across query types

RRF formula: score(d) = Σ 1 / (k + rank(d))
where k=60 (standard, from the original RRF paper).

The hybrid retriever also emits a RetrievalTrace per chunk, enabling
the "why was this retrieved?" explainability feature.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import text

from packages.ingestion.db import get_engine

from .bm25_retriever import BM25Result, BM25Retriever
from .vector_retriever import VectorResult, VectorRetriever

log = logging.getLogger(__name__)

RRF_K = int(os.getenv("RRF_K", "60"))


@dataclass
class RetrievalTrace:
    """Full provenance for a single retrieved chunk."""

    chunk_id: str
    law_id: str
    pillar: str
    article_number: str
    article_title: Optional[str]
    codified_as_of: str
    source_url: str
    text: str

    # Retrieval scores
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_matched_terms: list[str] = field(default_factory=list)

    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None

    rrf_score: float = 0.0
    final_rank: int = 0

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "law_id": self.law_id,
            "article_number": self.article_number,
            "article_title": self.article_title,
            "codified_as_of": self.codified_as_of,
            "source_url": self.source_url,
            "bm25_rank": self.bm25_rank,
            "bm25_score": self.bm25_score,
            "bm25_matched_terms": self.bm25_matched_terms,
            "vector_rank": self.vector_rank,
            "vector_score": self.vector_score,
            "rrf_score": round(self.rrf_score, 6),
            "final_rank": self.final_rank,
        }


class HybridRetriever:
    """
    Hybrid BM25 + vector retriever with RRF fusion.

    Usage:
        retriever = HybridRetriever()
        traces = retriever.retrieve("Ποιος ο φορολογικός συντελεστής για εισόδημα 20000€;",
                                    law_id="N4172_2013", top_k=5)
        for t in traces:
            print(t.article_number, t.rrf_score)
    """

    def __init__(
        self,
        processed_dir: str = "data/processed",
        bm25_top_k: int = 15,
        vector_top_k: int = 15,
    ):
        self.bm25_retriever = BM25Retriever(processed_dir=processed_dir)
        self.vector_retriever = VectorRetriever()
        self.bm25_top_k = bm25_top_k
        self.vector_top_k = vector_top_k

    def retrieve(
        self,
        query: str,
        law_id: Optional[str] = None,
        pillar: Optional[str] = None,
        top_k: int = 8,
    ) -> list[RetrievalTrace]:
        """
        Retrieve top-k chunks using hybrid RRF.

        Args:
            query:   User query in Greek or English
            law_id:  Optional filter (e.g. "N4172_2013")
            pillar:  Optional filter (e.g. "KFE")
            top_k:   Number of final results to return

        Returns:
            List of RetrievalTrace objects sorted by RRF score descending.
        """
        # ── BM25 retrieval ────────────────────────────────────────────────────
        bm25_results: list[BM25Result] = []
        if law_id:
            try:
                bm25_results = self.bm25_retriever.retrieve(
                    query, law_id=law_id, top_k=self.bm25_top_k
                )
            except FileNotFoundError as e:
                log.warning("BM25 index not available: %s — using vector-only.", e)

        # ── Vector retrieval ──────────────────────────────────────────────────
        vector_results = self.vector_retriever.retrieve(
            query,
            law_id=law_id,
            pillar=pillar,
            top_k=self.vector_top_k,
            chunk_level=0,
        )

        # ── Build trace map ───────────────────────────────────────────────────
        traces: dict[str, RetrievalTrace] = {}

        # Populate from vector results (they carry the text)
        for vr in vector_results:
            traces[vr.chunk_id] = RetrievalTrace(
                chunk_id=vr.chunk_id,
                law_id=vr.law_id,
                pillar=vr.pillar,
                article_number=vr.article_number,
                article_title=vr.article_title,
                codified_as_of=vr.codified_as_of,
                source_url=vr.source_url,
                text=vr.text,
                vector_rank=vr.rank,
                vector_score=vr.score,
            )

        # Populate from BM25 results (fetch text from DB if not already in map)
        for br in bm25_results:
            if br.chunk_id not in traces:
                # Fetch chunk text from DB
                chunk_data = self._fetch_chunk(br.chunk_id)
                if chunk_data is None:
                    continue
                traces[br.chunk_id] = RetrievalTrace(**chunk_data)
            t = traces[br.chunk_id]
            t.bm25_rank = br.rank
            t.bm25_score = br.score
            t.bm25_matched_terms = br.matched_terms

        # ── Apply RRF ─────────────────────────────────────────────────────────
        for trace in traces.values():
            rrf = 0.0
            if trace.vector_rank is not None:
                rrf += 1.0 / (RRF_K + trace.vector_rank)
            if trace.bm25_rank is not None:
                rrf += 1.0 / (RRF_K + trace.bm25_rank)
            trace.rrf_score = rrf

        # ── Sort and return top-k ─────────────────────────────────────────────
        ranked = sorted(traces.values(), key=lambda t: t.rrf_score, reverse=True)[:top_k]
        for i, t in enumerate(ranked):
            t.final_rank = i

        log.info(
            "Hybrid retrieval: %d BM25 + %d vector → %d after RRF → top %d",
            len(bm25_results),
            len(vector_results),
            len(traces),
            len(ranked),
        )
        return ranked

    def _fetch_chunk(self, chunk_id: str) -> Optional[dict]:
        """Fetch a single chunk's metadata and text from the DB."""
        sql = text("""
            SELECT chunk_id, law_id, pillar, article_number, article_title,
                   codified_as_of::text, source_url, text
            FROM   law_chunks
            WHERE  chunk_id = :chunk_id
        """)
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(sql, {"chunk_id": chunk_id}).fetchone()
        if row is None:
            return None
        return {
            "chunk_id": row.chunk_id,
            "law_id": row.law_id,
            "pillar": row.pillar,
            "article_number": row.article_number,
            "article_title": row.article_title,
            "codified_as_of": row.codified_as_of,
            "source_url": row.source_url,
            "text": row.text,
        }
