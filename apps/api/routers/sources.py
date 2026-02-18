"""
routers/sources.py
──────────────────
GET /sources — list indexed laws with corpus metadata.
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from apps.api.schemas.models import CorpusSourceOut, SourcesResponse
from packages.ingestion.db import get_engine
from packages.ingestion.versioning import get_all_versions

router = APIRouter()

_LAW_TITLES = {
    "N4172_2013": "Income Tax Code / ΚΦΕ (N. 4172/2013)",
    "N5104_2024": "Tax Procedures Code / ΚΦΔ (N. 5104/2024)",
    "N2859_2000": "VAT Code / ΦΠΑ (N. 2859/2000)",
    "N4223_2013": "Property Tax / ENFIA (N. 4223/2013)",
}


@router.get("/sources", response_model=SourcesResponse, summary="List indexed law corpus")
async def sources() -> SourcesResponse:
    """
    Returns metadata for all indexed laws:
    version date, article count, last ingestion timestamp.
    """
    versions = get_all_versions()

    engine = get_engine()
    with engine.connect() as conn:
        total_row = conn.execute(text("SELECT COUNT(*) FROM law_chunks WHERE chunk_level = 0")).fetchone()
    total_chunks = total_row[0] if total_row else 0

    return SourcesResponse(
        sources=[
            CorpusSourceOut(
                law_id=v.law_id,
                pillar=v.pillar,
                title=_LAW_TITLES.get(v.law_id, v.law_id),
                codified_as_of=str(v.codified_as_of),
                chunk_count=v.chunk_count,
                source_url=v.source_url,
                fetched_at=v.fetched_at,
                is_current=(v.status == "current"),
            )
            for v in versions
        ],
        total_chunks=total_chunks,
    )
