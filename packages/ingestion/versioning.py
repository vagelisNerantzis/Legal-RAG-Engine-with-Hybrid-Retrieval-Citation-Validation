"""
versioning.py
─────────────
Corpus version tracking.

Every ingestion run is recorded in the corpus_versions table.
Before running ingestion, we check whether the codified date from the
source is newer than the last recorded version. This prevents unnecessary
re-indexing and enables corpus freshness checks at query time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import text

from .db import get_engine

log = logging.getLogger(__name__)


@dataclass
class CorpusVersion:
    law_id: str
    pillar: str
    codified_as_of: date
    status: str
    fetched_at: Optional[datetime] = None
    chunk_count: Optional[int] = None
    source_url: Optional[str] = None


def get_current_version(law_id: str) -> Optional[CorpusVersion]:
    """Return the most recent 'current' corpus version for a law, or None."""
    sql = text("""
        SELECT law_id, pillar, codified_as_of, status, fetched_at,
               chunk_count, source_url
        FROM   corpus_versions
        WHERE  law_id = :law_id AND status = 'current'
        ORDER  BY fetched_at DESC
        LIMIT  1
    """)
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(sql, {"law_id": law_id}).fetchone()
    if row is None:
        return None
    return CorpusVersion(
        law_id=row.law_id,
        pillar=row.pillar,
        codified_as_of=row.codified_as_of,
        status=row.status,
        fetched_at=row.fetched_at,
        chunk_count=row.chunk_count,
        source_url=row.source_url,
    )


def needs_reindex(law_id: str, new_codified_as_of: date) -> bool:
    """
    Return True if the corpus should be re-indexed.

    True when:
    - No record exists for this law (first ingestion)
    - The new codified date is more recent than the stored one
    """
    current = get_current_version(law_id)
    if current is None:
        log.info("No existing corpus for %s — first ingestion.", law_id)
        return True
    if new_codified_as_of > current.codified_as_of:
        log.info(
            "Corpus for %s is outdated: stored=%s, new=%s — re-indexing.",
            law_id,
            current.codified_as_of,
            new_codified_as_of,
        )
        return True
    log.info(
        "Corpus for %s is current (codified_as_of=%s) — skipping.",
        law_id,
        current.codified_as_of,
    )
    return False


def record_version(
    law_id: str,
    pillar: str,
    codified_as_of: date,
    source_url: str,
    chunk_count: int,
    checksum: str,
) -> None:
    """
    Insert a new corpus_versions record and mark previous ones as 'superseded'.
    This is done atomically in a single transaction.
    """
    engine = get_engine()
    with engine.begin() as conn:
        # Supersede previous records
        conn.execute(
            text("""
                UPDATE corpus_versions
                SET    status = 'superseded'
                WHERE  law_id = :law_id AND status = 'current'
            """),
            {"law_id": law_id},
        )
        # Insert new current record
        conn.execute(
            text("""
                INSERT INTO corpus_versions
                    (law_id, pillar, codified_as_of, source_url,
                     chunk_count, checksum_sha256, status, fetched_at)
                VALUES
                    (:law_id, :pillar, :codified_as_of, :source_url,
                     :chunk_count, :checksum, 'current', :fetched_at)
            """),
            {
                "law_id": law_id,
                "pillar": pillar,
                "codified_as_of": codified_as_of,
                "source_url": source_url,
                "chunk_count": chunk_count,
                "checksum": checksum,
                "fetched_at": datetime.now(tz=timezone.utc),
            },
        )
    log.info("Corpus version recorded: %s @ %s", law_id, codified_as_of)


def get_all_versions() -> list[CorpusVersion]:
    """Return all current corpus versions (one per law). Used by /sources API."""
    sql = text("""
        SELECT DISTINCT ON (law_id)
               law_id, pillar, codified_as_of, status, fetched_at,
               chunk_count, source_url
        FROM   corpus_versions
        WHERE  status = 'current'
        ORDER  BY law_id, fetched_at DESC
    """)
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()
    return [
        CorpusVersion(
            law_id=r.law_id,
            pillar=r.pillar,
            codified_as_of=r.codified_as_of,
            status=r.status,
            fetched_at=r.fetched_at,
            chunk_count=r.chunk_count,
            source_url=r.source_url,
        )
        for r in rows
    ]
