"""
fetchers/base.py
────────────────
Abstract base fetcher with retry logic and raw-snapshot persistence.

All concrete fetchers inherit from BaseFetcher and implement `fetch()`.
Raw HTML/PDF snapshots are written to:
    data/raw/{law_id}/{YYYYMMDD_HHMMSS}/source.html  (or .pdf)
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _get(url: str, timeout: int = 15) -> httpx.Response:
    headers = {
        "User-Agent": (
            "nomos-ai/0.1 (Greek tax law RAG; "
            "contact: see project README)"
        ),
        "Accept-Language": "el,en;q=0.8",
    }
    response = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    response.raise_for_status()
    return response


class FetchResult:
    """Container for a raw fetched document."""

    def __init__(
        self,
        content: bytes,
        content_type: str,
        url: str,
        fetched_at: datetime,
        snapshot_path: Optional[Path] = None,
    ):
        self.content = content
        self.content_type = content_type
        self.url = url
        self.fetched_at = fetched_at
        self.snapshot_path = snapshot_path

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.content).hexdigest()

    @property
    def is_pdf(self) -> bool:
        return "pdf" in self.content_type.lower()

    def text(self, encoding: str = "utf-8") -> str:
        return self.content.decode(encoding, errors="replace")


class BaseFetcher(ABC):
    """
    Abstract fetcher.

    Subclasses implement `fetch()` which returns a FetchResult.
    The base class handles raw snapshot persistence.
    """

    def __init__(self, raw_data_dir: str | Path = "data/raw"):
        self.raw_data_dir = Path(raw_data_dir)

    def fetch_and_save(self, url: str, law_id: str) -> FetchResult:
        log.info("Fetching %s …", url)
        response = _get(url)

        now = datetime.now(tz=timezone.utc)
        result = FetchResult(
            content=response.content,
            content_type=response.headers.get("content-type", "text/html"),
            url=url,
            fetched_at=now,
        )

        snapshot_path = self._save_snapshot(result, law_id, now)
        result.snapshot_path = snapshot_path
        log.info("Snapshot saved → %s  (sha256: %s…)", snapshot_path, result.checksum[:12])
        return result

    def _save_snapshot(self, result: FetchResult, law_id: str, ts: datetime) -> Path:
        ext = "pdf" if result.is_pdf else "html"
        folder = self.raw_data_dir / law_id / ts.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"source.{ext}"
        path.write_bytes(result.content)
        return path

    @abstractmethod
    def get_codified_date_and_url(self, law_id: str) -> tuple[str, str]:
        """
        Return (codified_date_str, canonical_url) for the given law_id.

        codified_date_str must be parseable as a date, e.g. "02.01.2026".
        """

    @abstractmethod
    def fetch(self, law_id: str) -> FetchResult:
        """Fetch the law document and return a FetchResult."""
