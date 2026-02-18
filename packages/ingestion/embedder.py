"""
embedder.py
───────────
Batch-embeds LawChunk records and writes them to PostgreSQL (pgvector)
and builds/updates the BM25 index.

Embedding model: intfloat/multilingual-e5-large
  - 1024-dimensional vectors
  - Requires "query: " prefix for queries, "passage: " prefix for documents
  - Supports Greek natively

BM25 index:
  - Serialised with joblib to data/processed/bm25_{law_id}.pkl
  - Greek tokenisation: lowercase + accent normalisation
"""

from __future__ import annotations

import logging
import os
import unicodedata
from pathlib import Path
from typing import Optional

import joblib
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sqlalchemy import text
from tqdm import tqdm

from .chunkers.article_chunker import LawChunk
from .db import get_engine

log = logging.getLogger(__name__)

_EMBEDDING_MODEL: Optional[SentenceTransformer] = None


def get_embedding_model() -> SentenceTransformer:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        model_name = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
        device = os.getenv("EMBEDDING_DEVICE", "cpu")
        log.info("Loading embedding model: %s on %s …", model_name, device)
        _EMBEDDING_MODEL = SentenceTransformer(model_name, device=device)
    return _EMBEDDING_MODEL


def _normalise_greek(text: str) -> str:
    """
    Normalise Greek text for BM25 tokenisation.
    - Lowercase
    - Strip diacritics (tonos/oxia) for accent-insensitive matching
    - Remove punctuation
    """
    text = text.lower()
    # Decompose and remove combining characters (accents)
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    # Remove punctuation
    text = "".join(c if c.isalpha() or c.isspace() else " " for c in text)
    return text


def _tokenise(text: str) -> list[str]:
    return _normalise_greek(text).split()


def embed_chunks(
    chunks: list[LawChunk],
    batch_size: Optional[int] = None,
) -> list[LawChunk]:
    """
    Embed each chunk's text using the multilingual-e5-large model.
    Documents are prefixed with "passage: " per model requirements.
    Mutates chunks in-place (sets .embedding) and returns the list.
    """
    model = get_embedding_model()
    bs = batch_size or int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

    texts = [f"passage: {chunk.text}" for chunk in chunks]
    log.info("Embedding %d chunks (batch_size=%d) …", len(texts), bs)

    all_embeddings = model.encode(
        texts,
        batch_size=bs,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    for chunk, emb in zip(chunks, all_embeddings):
        chunk.embedding = emb.tolist()

    log.info("Embedding complete.")
    return chunks


def upsert_chunks_to_db(chunks: list[LawChunk]) -> int:
    """
    Upsert embedded LawChunk records into law_chunks table.
    Uses INSERT … ON CONFLICT (chunk_id) DO UPDATE to be idempotent.
    Returns number of rows upserted.
    """
    engine = get_engine()

    upsert_sql = text("""
        INSERT INTO law_chunks (
            chunk_id, law_id, pillar, article_number, article_title,
            paragraph_number, parent_chunk_id, codified_as_of, source_url,
            fek_reference, text, token_count, chunk_level, amendment_notes,
            embedding
        ) VALUES (
            :chunk_id, :law_id, :pillar, :article_number, :article_title,
            :paragraph_number, :parent_chunk_id, :codified_as_of, :source_url,
            :fek_reference, :text, :token_count, :chunk_level, :amendment_notes,
            CAST(:embedding AS vector)
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            text             = EXCLUDED.text,
            token_count      = EXCLUDED.token_count,
            embedding        = EXCLUDED.embedding,
            codified_as_of   = EXCLUDED.codified_as_of,
            amendment_notes  = EXCLUDED.amendment_notes,
            ingested_at      = now()
    """)

    count = 0
    with engine.begin() as conn:
        for chunk in tqdm(chunks, desc="Upserting to DB"):
            if chunk.embedding is None:
                log.warning("Chunk %s has no embedding; skipping DB upsert.", chunk.chunk_id)
                continue
            params = chunk.to_dict()
            params["embedding"] = str(chunk.embedding)  # pgvector accepts '[...]' string
            conn.execute(upsert_sql, params)
            count += 1

    log.info("Upserted %d chunks to law_chunks.", count)
    return count


def build_bm25_index(
    chunks: list[LawChunk],
    law_id: str,
    processed_dir: str | Path = "data/processed",
) -> Path:
    """
    Build a BM25Okapi index from chunk texts and serialise to disk.
    Stores a parallel list of chunk_ids for lookup.

    Returns the path to the saved index file.
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    log.info("Building BM25 index for %s (%d chunks) …", law_id, len(chunks))

    tokenised = [_tokenise(chunk.text) for chunk in chunks]
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    bm25 = BM25Okapi(tokenised)

    index_data = {"bm25": bm25, "chunk_ids": chunk_ids}
    index_path = processed_dir / f"bm25_{law_id}.pkl"
    joblib.dump(index_data, index_path)

    log.info("BM25 index saved → %s", index_path)
    return index_path
