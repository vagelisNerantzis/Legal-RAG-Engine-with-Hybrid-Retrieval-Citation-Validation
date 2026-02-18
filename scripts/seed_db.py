"""
seed_db.py
──────────
Initialize the PostgreSQL schema for nomos-ai.
Creates all tables and required extensions.
Safe to re-run (uses CREATE IF NOT EXISTS patterns).

Usage:
    python scripts/seed_db.py
"""

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging

import psycopg
from psycopg.rows import dict_row

from packages.ingestion.db import get_db_url

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

DDL = """
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Enable UUID generation
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ── law_chunks ────────────────────────────────────────────────────────────────
-- Stores every indexed chunk (L0 = full article, L1 = sub-paragraph).
CREATE TABLE IF NOT EXISTS law_chunks (
    chunk_id         TEXT        PRIMARY KEY,
    law_id           TEXT        NOT NULL,
    pillar           TEXT        NOT NULL,
    article_number   TEXT        NOT NULL,
    article_title    TEXT,
    paragraph_number TEXT,
    parent_chunk_id  TEXT        REFERENCES law_chunks(chunk_id) ON DELETE CASCADE,
    codified_as_of   DATE        NOT NULL,
    source_url       TEXT,
    fek_reference    TEXT,
    text             TEXT        NOT NULL,
    token_count      INT,
    chunk_level      SMALLINT    NOT NULL DEFAULT 0,   -- 0=article, 1=paragraph
    amendment_notes  TEXT,
    embedding        vector(1024),
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_law_chunks_law_id
    ON law_chunks (law_id);

CREATE INDEX IF NOT EXISTS idx_law_chunks_pillar_codified
    ON law_chunks (pillar, codified_as_of);

CREATE INDEX IF NOT EXISTS idx_law_chunks_article
    ON law_chunks (law_id, article_number);

-- IVFFlat index for approximate nearest-neighbour search.
-- lists=100 is appropriate for corpora up to ~1 million vectors.
CREATE INDEX IF NOT EXISTS idx_law_chunks_embedding
    ON law_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);


-- ── corpus_versions ───────────────────────────────────────────────────────────
-- Tracks each ingestion run; enables corpus freshness checks and reproducibility.
CREATE TABLE IF NOT EXISTS corpus_versions (
    id               SERIAL      PRIMARY KEY,
    law_id           TEXT        NOT NULL,
    pillar           TEXT        NOT NULL,
    codified_as_of   DATE        NOT NULL,
    source_url       TEXT,
    checksum_sha256  TEXT,
    chunk_count      INT,
    status           TEXT        NOT NULL DEFAULT 'current',
    fetched_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_corpus_versions_law_id
    ON corpus_versions (law_id, status);


-- ── audit_log ─────────────────────────────────────────────────────────────────
-- Immutable record of every query: what was retrieved, which model answered.
CREATE TABLE IF NOT EXISTS audit_log (
    query_id               UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    query_hash             TEXT        NOT NULL,
    session_id             TEXT,
    pillar_filter          TEXT,
    retrieved_chunk_ids    TEXT[]      NOT NULL DEFAULT '{}',
    rrf_scores             JSONB,
    prompt_template_ver    TEXT,
    model_id               TEXT,
    response_hash          TEXT,
    corpus_version_used    TEXT,
    latency_ms             INT,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_log_query_hash
    ON audit_log (query_hash);

CREATE INDEX IF NOT EXISTS idx_audit_log_created_at
    ON audit_log (created_at DESC);
"""


def seed(database_url: str) -> None:
    log.info("Connecting to database …")
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        log.info("Running DDL …")
        conn.execute(DDL)
        conn.commit()
    log.info("Schema initialised successfully.")


def main() -> None:
    url = get_db_url()
    # psycopg3 uses postgresql:// — strip the +psycopg driver suffix if present
    raw_url = url.replace("postgresql+psycopg://", "postgresql://")
    seed(raw_url)


if __name__ == "__main__":
    main()
