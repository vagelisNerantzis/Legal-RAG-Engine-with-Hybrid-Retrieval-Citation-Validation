"""
routers/health.py
─────────────────
GET /health — system health check.
"""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.schemas.models import HealthResponse
from packages.ingestion.db import health_check
from packages.ingestion.versioning import get_all_versions

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health() -> HealthResponse:
    """
    Returns:
    - Database connectivity
    - Whether any corpus is loaded
    - Whether corpus versions are current
    - List of indexed laws
    """
    db_ok = health_check()

    versions = []
    if db_ok:
        try:
            versions = get_all_versions()
        except Exception:
            pass

    corpus_loaded = len(versions) > 0
    indexed_laws = [v.law_id for v in versions]

    # Corpus is stale if any version is not 'current'
    corpus_stale = any(v.status != "current" for v in versions)

    if not db_ok:
        status = "unavailable"
    elif not corpus_loaded:
        status = "degraded"
    else:
        status = "ok"

    return HealthResponse(
        status=status,
        database=db_ok,
        corpus_loaded=corpus_loaded,
        corpus_stale=corpus_stale,
        indexed_laws=indexed_laws,
    )
