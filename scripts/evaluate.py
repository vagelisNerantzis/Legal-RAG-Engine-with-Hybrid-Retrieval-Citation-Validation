"""
scripts/evaluate.py
───────────────────
Run the evaluation suite against the live system.

Usage:
    python scripts/evaluate.py --law KFE
    python scripts/evaluate.py --law KFE --output results/eval_20260217.json

The test set is read from data/evaluation/test_set_{law}.jsonl
Each record: {"question": "...", "expected_articles": ["15", "16"], "category": "..."}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

from packages.rag.chains.qa_chain import QAChain
from packages.rag.llm_config import get_model_id
from tests.evaluation.metrics import compute_metrics


def load_test_set(law: str) -> list[dict]:
    path = Path(f"data/evaluation/test_set_{law.lower()}.jsonl")
    if not path.exists():
        raise FileNotFoundError(
            f"Test set not found: {path}\n"
            "Create it with 30-50 Q&A pairs in JSONL format."
        )
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="nomos-ai evaluation runner")
    parser.add_argument("--law", required=True, choices=["KFE", "KFD", "VAT", "ENFIA"])
    parser.add_argument("--output", default=None, help="Path to save JSON results")
    args = parser.parse_args()

    test_set = load_test_set(args.law)
    log.info("Loaded %d test cases for %s", len(test_set), args.law)

    law_id_map = {
        "KFE": "N4172_2013",
        "KFD": "N5104_2024",
        "VAT": "N2859_2000",
        "ENFIA": "N4223_2013",
    }

    chain = QAChain(law_id=law_id_map[args.law], top_k=8)

    results = []
    for i, case in enumerate(test_set, 1):
        question = case["question"]
        expected_articles = case.get("expected_articles", [])
        category = case.get("category", "unknown")

        log.info("[%d/%d] %s…", i, len(test_set), question[:60])

        response = chain.ask(question)

        retrieved_articles = [t.article_number for t in response.retrieval_traces]

        results.append({
            "question": question,
            "category": category,
            "expected_articles": expected_articles,
            "retrieved_articles": retrieved_articles,
            "answer": response.answer,
            "citations": [c.format() for c in response.citations],
            "hallucinated_citations": response.hallucinated_citations,
            "model_id": response.model_id,
        })

    # Compute metrics
    metrics = compute_metrics(results)

    output = {
        "law": args.law,
        "model_id": get_model_id(),
        "timestamp": datetime.utcnow().isoformat(),
        "n_cases": len(results),
        "metrics": metrics,
        "results": results,
    }

    # Print summary
    print(f"\n{'='*50}")
    print(f"  Evaluation Results — {args.law}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v:.3f}" if isinstance(v, float) else f"  {k:30s}: {v}")
    print(f"{'='*50}\n")

    # Save output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Results saved → %s", out_path)
    else:
        default_path = Path(f"results/eval_{args.law}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json")
        default_path.parent.mkdir(parents=True, exist_ok=True)
        default_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Results saved → %s", default_path)


if __name__ == "__main__":
    main()
