"""
middleware/audit.py
───────────────────
Writes a row to the audit_log table after every successful /ask response.
Called explicitly from the /ask router (not as HTTP middleware) so it
has access to the full QAResponse data.
"""

from __future__ import annotations

import hashlib
import logging

from sqlalchemy import text

from packages.ingestion.db import get_engine
from packages.rag.chains.qa_chain import QAResponse

log = logging.getLogger(__name__)


def write_audit_log(request_query: str, response: QAResponse, latency_ms: int) -> None:
    """
    Persist an audit log entry.  Non-blocking: errors are logged but not raised.
    """
    try:
        engine = get_engine()
        sql = text("""
            INSERT INTO audit_log (
                query_id, query_hash, session_id, pillar_filter,
                retrieved_chunk_ids, rrf_scores, prompt_template_ver,
                model_id, response_hash, latency_ms
            ) VALUES (
                :query_id, :query_hash, :session_id, :pillar_filter,
                :retrieved_chunk_ids, :rrf_scores::jsonb, :prompt_template_ver,
                :model_id, :response_hash, :latency_ms
            )
            ON CONFLICT (query_id) DO NOTHING
        """)

        import json

        rrf_scores = {
            t.chunk_id: t.rrf_score for t in response.retrieval_traces
        }
        response_hash = hashlib.sha256(response.answer.encode()).hexdigest()[:16]
        query_hash = hashlib.sha256(request_query.strip().lower().encode()).hexdigest()[:16]

        with engine.begin() as conn:
            conn.execute(sql, {
                "query_id": response.query_id,
                "query_hash": query_hash,
                "session_id": None,
                "pillar_filter": None,
                "retrieved_chunk_ids": [t.chunk_id for t in response.retrieval_traces],
                "rrf_scores": json.dumps(rrf_scores),
                "prompt_template_ver": "v1.0",
                "model_id": response.model_id,
                "response_hash": response_hash,
                "latency_ms": latency_ms,
            })
    except Exception as exc:
        log.error("Failed to write audit log: %s", exc, exc_info=True)
