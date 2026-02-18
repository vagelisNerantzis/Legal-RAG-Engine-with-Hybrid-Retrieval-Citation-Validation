"""
fetchers/enomothesia.py
───────────────────────
Fetcher for Greek tax law sources.

Primary source: publicrevenue.gr (AADE) — free, open access.
The HTML is in windows-1253 encoding with LibreOffice-generated markup.

It does NOT carry a "κωδικοποιημένη έκδοση" date, so we use the fetch
date as codified_as_of and detect changes via SHA-256 checksum.

Supports fallback to a local file (data/raw/kfe_source.html) when the
server is unreachable.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

from .base import BaseFetcher, FetchResult

log = logging.getLogger(__name__)

# Maps law_id → canonical URL
LAW_URLS: dict[str, str] = {
    "N4172_2013": (
        "http://www.publicrevenue.gr/kpi/static/doc/"
        "egkuglioi_n4172/kvdikasforologiaseisodimatos.html"
    ),
}

# Regex for "DD.MM.YYYY"
_DATE_RE = re.compile(r"(\d{2}\.\d{2}\.\d{4})")
_CODIFIED_PHRASE_RE = re.compile(
    r"[Κκ]ωδικοποιη.{1,5}(?:η)?\s+έκδοση\s+έως\s+(\d{2}\.\d{2}\.\d{4})",
    re.IGNORECASE,
)


def _parse_greek_date(date_str: str) -> date:
    """Parse 'DD.MM.YYYY' → date object."""
    day, month, year = date_str.split(".")
    return date(int(year), int(month), int(day))


def _decode_html(raw: bytes) -> str:
    """Decode HTML bytes, handling windows-1253 (publicrevenue.gr)."""
    head = raw[:2000].lower()
    if b"windows-1253" in head or b"charset=windows-1253" in head:
        return raw.decode("windows-1253", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("windows-1253", errors="replace")


def _load_local_file_bytes(raw_data_dir: Path) -> bytes | None:
    """Look for a pre-downloaded HTML file in data/raw/. Returns raw bytes."""
    # Prefer the original windows-1253 file (known encoding).
    # kfe_source_utf8.html may have charset mismatch in <meta> tag.
    candidates = [
        raw_data_dir / "kfe_source.html",
        raw_data_dir / "kfe_source_utf8.html",
    ]
    for path in candidates:
        if path.exists():
            log.info("Loading local file: %s", path)
            return path.read_bytes()
    return None


class EnomothesiaFetcher(BaseFetcher):
    """
    Fetcher for Greek tax law HTML pages.
    Falls back to local file if the server is unreachable.
    """

    def __init__(self, raw_data_dir: str | Path = "data/raw"):
        super().__init__(raw_data_dir)

    def get_codified_date_and_url(self, law_id: str) -> tuple[str, str]:
        url = LAW_URLS.get(law_id)
        if not url:
            raise ValueError(f"Unknown law_id '{law_id}'.")

        # Try live fetch, fall back to local
        html = self._fetch_html(law_id, url)

        # Try to find an explicit codification date in the HTML
        date_str = _try_extract_codified_date(html)
        if date_str:
            return date_str, url

        # No explicit date — use today
        today_str = date.today().strftime("%d.%m.%Y")
        log.info("No codification date in HTML. Using fetch date: %s", today_str)
        return today_str, url

    def fetch(self, law_id: str) -> FetchResult:
        url = LAW_URLS.get(law_id)
        if not url:
            raise ValueError(f"Unknown law_id '{law_id}'.")

        # Try live, fall back to local file
        try:
            return self.fetch_and_save(url, law_id)
        except Exception as e:
            log.warning("Live fetch failed: %s — trying local file.", e)
            raw = _load_local_file_bytes(self.raw_data_dir)
            if raw is None:
                raise
            return FetchResult(
                content=raw,
                content_type="text/html",
                url=url,
                fetched_at=datetime.now(tz=timezone.utc),
            )

    def _fetch_html(self, law_id: str, url: str) -> str:
        """Fetch HTML text, falling back to local file on failure."""
        try:
            result = self.fetch_and_save(url, law_id)
            return _decode_html(result.content)
        except Exception as e:
            log.warning("Live fetch failed: %s — trying local file.", e)
            raw = _load_local_file_bytes(self.raw_data_dir)
            if raw is None:
                raise
            return _decode_html(raw)


def _try_extract_codified_date(html: str) -> str | None:
    """Try to find an explicit codification date; return None if absent."""
    soup = BeautifulSoup(html, "html.parser")
    full_text = soup.get_text(" ", strip=True)
    match = _CODIFIED_PHRASE_RE.search(full_text)
    if match:
        return match.group(1)
    return None


def _extract_codified_date(html: str) -> str:
    """Extract codification date or raise. Used by tests."""
    result = _try_extract_codified_date(html)
    if result:
        return result
    raise ValueError("Could not extract codified date from HTML.")
