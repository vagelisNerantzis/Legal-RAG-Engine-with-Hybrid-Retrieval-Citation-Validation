"""
retrievers/vector_retriever.py
────────────────────────────────
Semantic retriever using pgvector cosine similarity.

Queries are prefixed with "query: " per intfloat/multilingual-e5-large
instruction-tuning requirements. This significantly improves recall vs
embedding the raw query text.

Supports optional filtering by law_id and pillar.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import text

from packages.ingestion.db import get_engine
from packages.ingestion.embedder import get_embedding_model

log = logging.getLogger(__name__)


@dataclass
class VectorResult:
    chunk_id: str
    score: float        # cosine similarity (0–1, higher is better)
    rank: int
    law_id: str
    pillar: str
    article_number: str
    article_title: Optional[str]
    codified_as_of: str
    source_url: str
    text: str


class VectorRetriever:
    """
    Retrieves chunks by semantic similarity using pgvector.
    """

    def retrieve(
        self,
        query: str,
        law_id: Optional[str] = None,
        pillar: Optional[str] = None,
        top_k: int = 15,
        chunk_level: int = 0,        # 0 = articles only; None = all levels
    ) -> list[VectorResult]:
        """
        Return top-k chunks by cosine similarity to the query embedding.

        Args:
            query:       Natural language query
            law_id:      Optional filter (e.g. "N4172_2013")
            pillar:      Optional filter (e.g. "KFE")
            top_k:       Number of results
            chunk_level: 0 = article-level chunks only (recommended for RAG)
        """
        model = get_embedding_model()
        query_embedding = model.encode(
            f"query: {query}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        # Build WHERE clause
        filters = ["embedding IS NOT NULL"]
        params: dict = {
            "embedding": str(query_embedding),
            "top_k": top_k,
        }
        if law_id:
            filters.append("law_id = :law_id")
            params["law_id"] = law_id
        if pillar:
            filters.append("pillar = :pillar")
            params["pillar"] = pillar
        if chunk_level is not None:
            filters.append("chunk_level = :chunk_level")
            params["chunk_level"] = chunk_level

        where_clause = " AND ".join(filters)

        sql = text(f"""
            SELECT
                chunk_id,
                law_id,
                pillar,
                article_number,
                article_title,
                codified_as_of::text,
                source_url,
                text,
                1 - (embedding <=> CAST(:embedding AS vector)) AS similarity
            FROM law_chunks
            WHERE {where_clause}
            ORDER BY embedding <=> CAST(:embedding AS vector)
            LIMIT :top_k
        """)

        engine = get_engine()
        with engine.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results = [
            VectorResult(
                chunk_id=r.chunk_id,
                score=float(r.similarity),
                rank=i,
                law_id=r.law_id,
                pillar=r.pillar,
                article_number=r.article_number,
                article_title=r.article_title,
                codified_as_of=r.codified_as_of,
                source_url=r.source_url,
                text=r.text,
            )
            for i, r in enumerate(rows)
        ]

        log.debug(
            "Vector top-%d for '%s…': %s",
            top_k,
            query[:40],
            [r.chunk_id for r in results],
        )
        return results
