"""
db.py
─────
Database connection utilities shared across the ingestion package.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

load_dotenv()


def get_db_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. "
            "Copy .env.example to .env and fill in the value."
        )
    return url


@lru_cache(maxsize=1)
def get_engine():
    return create_engine(get_db_url(), pool_pre_ping=True)


def get_session():
    Session = sessionmaker(bind=get_engine())
    return Session()


def health_check() -> bool:
    """Return True if the database is reachable."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
