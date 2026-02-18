"""
pipeline.py
───────────
Orchestrates the full ingestion pipeline for a single law.

Entry point: run_ingestion(law_id, force=False)

Pipeline stages:
  1. Fetch  — download latest HTML from e-nomothesia.gr
  2. Detect — compare codified date with stored version
  3. Parse  — HTML → Law/Chapter/Article structure
  4. Chunk  — Law → LawChunk list (L0 + L1)
  5. Embed  — batch embed all chunks
  6. Index  — upsert to pgvector + build BM25 index
  7. Record — update corpus_versions table
"""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path
from typing import Optional

from .chunkers.article_chunker import ArticleChunker
from .embedder import build_bm25_index, embed_chunks, upsert_chunks_to_db
from .fetchers.enomothesia import EnomothesiaFetcher, _decode_html, _parse_greek_date
from .parsers.html_parser import HTMLLawParser
from .versioning import needs_reindex, record_version

log = logging.getLogger(__name__)

# Law metadata registry — extend as new laws are added
LAW_REGISTRY: dict[str, dict] = {
    "KFE": {
        "law_id": "N4172_2013",
        "pillar": "KFE",
        "fek_reference": "FEK A' 167/23.7.2013",
        "title": "Income Tax Code / KFE (N. 4172/2013)",
    },
    "KFD": {
        "law_id": "N5104_2024",
        "pillar": "KFD",
        "fek_reference": "FEK A' 58/2024",
        "title": "Tax Procedures Code / KFD (N. 5104/2024)",
    },
    "VAT": {
        "law_id": "N2859_2000",
        "pillar": "VAT",
        "fek_reference": "FEK A' 248/7.11.2000",
        "title": "VAT Code (N. 2859/2000)",
    },
    "ENFIA": {
        "law_id": "N4223_2013",
        "pillar": "ENFIA",
        "fek_reference": "FEK A' 287/31.12.2013",
        "title": "Property Tax / ENFIA (N. 4223/2013)",
    },
}


def run_ingestion(
    pillar: str,
    force: bool = False,
    raw_data_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
) -> Optional[int]:
    """
    Run the full ingestion pipeline for the given pillar.

    Args:
        pillar:        One of "KFE", "KFD", "VAT", "ENFIA"
        force:         Skip version check and re-index regardless
        raw_data_dir:  Directory for raw HTML snapshots
        processed_dir: Directory for BM25 index and processed JSONL

    Returns:
        Number of chunks indexed, or None if ingestion was skipped.
    """
    if pillar not in LAW_REGISTRY:
        raise ValueError(f"Unknown pillar '{pillar}'. Valid: {list(LAW_REGISTRY)}")

    meta = LAW_REGISTRY[pillar]
    law_id = meta["law_id"]
    fek_reference = meta.get("fek_reference")

    # ── 1. Fetch ───────────────────────────────────────────────────────────────
    fetcher = EnomothesiaFetcher(raw_data_dir=raw_data_dir)
    date_str, source_url = fetcher.get_codified_date_and_url(law_id)
    codified_as_of: date = _parse_greek_date(date_str)
    log.info("Source codified_as_of: %s", codified_as_of)

    # ── 2. Version check ───────────────────────────────────────────────────────
    if not force and not needs_reindex(law_id, codified_as_of):
        log.info("Ingestion skipped — corpus is current.")
        return None

    # ── 3. Fetch full document ─────────────────────────────────────────────────
    fetch_result = fetcher.fetch(law_id)

    # ── 4. Parse ───────────────────────────────────────────────────────────────
    parser = HTMLLawParser()
    html_text = _decode_html(fetch_result.content)
    law = parser.parse(
        html=html_text,
        law_id=law_id,
        pillar=meta["pillar"],
        codified_as_of=codified_as_of,
        source_url=source_url,
        fek_reference=fek_reference,
    )

    if len(law.all_articles()) == 0:
        raise RuntimeError(
            f"Parser produced 0 articles for {law_id}. "
            "Inspect the raw snapshot and update html_parser.py."
        )

    # ── 5. Chunk ───────────────────────────────────────────────────────────────
    chunker = ArticleChunker()
    chunks = chunker.chunk(law)

    # ── 6. Embed ───────────────────────────────────────────────────────────────
    chunks = embed_chunks(chunks)

    # ── 7a. Upsert to pgvector ─────────────────────────────────────────────────
    count = upsert_chunks_to_db(chunks)

    # ── 7b. Build BM25 index ───────────────────────────────────────────────────
    build_bm25_index(chunks, law_id=law_id, processed_dir=processed_dir)

    # ── 8. Record version ──────────────────────────────────────────────────────
    record_version(
        law_id=law_id,
        pillar=meta["pillar"],
        codified_as_of=codified_as_of,
        source_url=source_url,
        chunk_count=count,
        checksum=fetch_result.checksum,
    )

    log.info(
        "Ingestion complete: %s @ %s — %d chunks indexed.",
        law_id,
        codified_as_of,
        count,
    )
    return count
