"""
scripts/ingest.py
─────────────────
CLI entry point for the ingestion pipeline.

Usage:
    python scripts/ingest.py --law KFE
    python scripts/ingest.py --law KFE --force
    python scripts/ingest.py --law KFE KFD --force

Options:
    --law       Pillar code(s): KFE | KFD | VAT | ENFIA  (required)
    --force     Re-index even if corpus is current
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)

from packages.ingestion.pipeline import LAW_REGISTRY, run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="nomos-ai ingestion pipeline")
    parser.add_argument(
        "--law",
        nargs="+",
        required=True,
        choices=list(LAW_REGISTRY.keys()),
        help="Pillar code(s) to ingest",
        metavar="PILLAR",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-indexing even if corpus version is current",
    )
    args = parser.parse_args()

    for pillar in args.law:
        print(f"\n{'='*60}")
        print(f"  Ingesting: {pillar}")
        print(f"{'='*60}")
        try:
            count = run_ingestion(pillar=pillar, force=args.force)
            if count is None:
                print(f"  [OK] {pillar}: skipped (corpus already current)")
            else:
                print(f"  [OK] {pillar}: {count} chunks indexed")
        except Exception as exc:
            logging.error("Ingestion failed for %s: %s", pillar, exc, exc_info=True)
            sys.exit(1)

    print("\n[OK] Ingestion complete.")


if __name__ == "__main__":
    main()
