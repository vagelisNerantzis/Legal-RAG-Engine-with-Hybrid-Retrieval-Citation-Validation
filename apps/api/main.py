"""
apps/api/main.py
────────────────
FastAPI application factory for nomos-ai.

Endpoints:
  POST /ask          — Q&A with citations
  GET  /sources      — corpus metadata
  GET  /health       — system health
  GET  /docs         — OpenAPI (auto-generated)
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

from apps.api.routers import ask, health, sources

app = FastAPI(
    title="nomos-ai",
    description=(
        "Production-grade RAG system for Greek Tax Law. "
        "Answers questions with mandatory legal citations from official codified sources."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow Streamlit UI on port 8501
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(ask.router, tags=["Q&A"])
app.include_router(sources.router, tags=["Corpus"])
app.include_router(health.router, tags=["System"])


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "nomos-ai", "docs": "/docs", "health": "/health"}
