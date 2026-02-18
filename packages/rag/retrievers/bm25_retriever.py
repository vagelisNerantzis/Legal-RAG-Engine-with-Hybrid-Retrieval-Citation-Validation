"""
retrievers/bm25_retriever.py
─────────────────────────────
BM25 retriever that loads the pre-built BM25Okapi index from disk and
returns ranked chunk IDs with scores for a given query.

Greek tokenisation mirrors the tokenisation used during index building
(see embedder.py:_tokenise) so that scores are comparable.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

_INDEX_CACHE: dict[str, dict] = {}


def _normalise_greek(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = "".join(c if c.isalpha() or c.isspace() else " " for c in text)
    return text


def _tokenise(text: str) -> list[str]:
    return _normalise_greek(text).split()


@dataclass
class BM25Result:
    chunk_id: str
    score: float
    rank: int
    matched_terms: list[str]


class BM25Retriever:
    """
    Loads a BM25 index from disk and returns ranked results for a query.

    The index file is expected at: {processed_dir}/bm25_{law_id}.pkl
    Index files are cached in memory after first load.
    """

    def __init__(self, processed_dir: str | Path = "data/processed"):
        self.processed_dir = Path(processed_dir)

    def _load_index(self, law_id: str) -> dict:
        if law_id not in _INDEX_CACHE:
            index_path = self.processed_dir / f"bm25_{law_id}.pkl"
            if not index_path.exists():
                raise FileNotFoundError(
                    f"BM25 index not found at {index_path}. "
                    "Run ingestion first: python scripts/ingest.py --law KFE"
                )
            log.info("Loading BM25 index: %s", index_path)
            _INDEX_CACHE[law_id] = joblib.load(index_path)
        return _INDEX_CACHE[law_id]

    def retrieve(
        self,
        query: str,
        law_id: str,
        top_k: int = 15,
    ) -> list[BM25Result]:
        """
        Return top-k BM25 results for the query against the given law.

        Args:
            query:  Natural language query (Greek or English)
            law_id: e.g. "N4172_2013"
            top_k:  Number of results to return

        Returns:
            List of BM25Result, sorted by score descending.
        """
        index_data = self._load_index(law_id)
        bm25: BM25Okapi = index_data["bm25"]
        chunk_ids: list[str] = index_data["chunk_ids"]

        query_tokens = _tokenise(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)

        # Get top-k indices by score
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                break  # remaining scores are zero — no point returning them
            results.append(
                BM25Result(
                    chunk_id=chunk_ids[idx],
                    score=float(scores[idx]),
                    rank=rank,
                    matched_terms=[t for t in query_tokens if t in bm25.idf],
                )
            )

        log.debug("BM25 top-%d for '%s…': %s", top_k, query[:40], [r.chunk_id for r in results])
        return results

    def invalidate_cache(self, law_id: Optional[str] = None) -> None:
        """Force reload of index on next retrieval (call after re-ingestion)."""
        if law_id:
            _INDEX_CACHE.pop(law_id, None)
        else:
            _INDEX_CACHE.clear()
