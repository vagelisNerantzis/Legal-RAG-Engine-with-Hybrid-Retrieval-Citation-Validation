"""
schemas/models.py
─────────────────
Pydantic request and response models for the FastAPI API.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── /ask ──────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="User question in Greek or English")
    pillar: Optional[str] = Field(None, description="Filter by law pillar: KFE | KFD | VAT | ENFIA")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")

    model_config = {"json_schema_extra": {"example": {
        "query": "What are the income tax rates for individuals?",
        "pillar": "KFE",
    }}}


class CitationOut(BaseModel):
    law_display: str         # "N. 4172/2013"
    article_number: str
    article_title: Optional[str]
    codified_as_of: str
    source_url: str
    formatted: str           # Full citation string ready for display


class RetrievalTraceOut(BaseModel):
    chunk_id: str
    law_id: str
    article_number: str
    article_title: Optional[str]
    bm25_rank: Optional[int]
    bm25_score: Optional[float]
    bm25_matched_terms: list[str]
    vector_rank: Optional[int]
    vector_score: Optional[float]
    rrf_score: float
    final_rank: int


class AskResponse(BaseModel):
    query_id: str
    answer: str
    citations: list[CitationOut]
    retrieval_traces: list[RetrievalTraceOut]
    corpus_stale: bool
    model_id: str
    hallucinated_citations: list[str] = Field(default_factory=list)
    clarification_needed: Optional[str] = None
    error: Optional[str] = None


# ── /sources ──────────────────────────────────────────────────────────────────

class CorpusSourceOut(BaseModel):
    law_id: str
    pillar: str
    title: str
    codified_as_of: str
    chunk_count: Optional[int]
    source_url: Optional[str]
    fetched_at: Optional[datetime]
    is_current: bool


class SourcesResponse(BaseModel):
    sources: list[CorpusSourceOut]
    total_chunks: int


# ── /health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str                      # "ok" | "degraded" | "unavailable"
    database: bool
    corpus_loaded: bool
    corpus_stale: bool
    indexed_laws: list[str]
    api_version: str = "0.1.0"
