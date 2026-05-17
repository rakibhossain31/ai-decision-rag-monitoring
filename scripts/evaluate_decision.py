from __future__ import annotations

import argparse
import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config
from ai_decision_rag.evaluation.decision_evaluator import evaluate_decision_logic
from ai_decision_rag.monitoring.metrics_store import MetricsStore
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a proposed decision against indexed evidence.")
    parser.add_argument("--decision", required=True, help="Decision text")
    parser.add_argument("--name", default="Command line decision")
    parser.add_argument("--criteria", default="", help="Comma-separated criteria")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    criteria = [x.strip() for x in args.criteria.split(",") if x.strip()]
    config = load_config()
    index = TfidfVectorStore.load(config.index_path)
    store = MetricsStore(config.monitoring_db)

    start = time.perf_counter()
    sources = index.search(args.name + " " + args.decision + " " + " ".join(criteria), top_k=args.top_k)
    recommendation, support_level, risk_level, confidence, coverage, missing, reasoning = evaluate_decision_logic(
        args.name, args.decision, criteria, sources, config.approve_threshold, config.review_threshold
    )
    latency_ms = (time.perf_counter() - start) * 1000
    event_id = store.new_event_id("dec")
    store.log_decision(event_id, args.name, latency_ms, confidence, coverage, recommendation, risk_level)

    print("Event ID:", event_id)
    print("Recommendation:", recommendation)
    print("Support level:", support_level)
    print("Risk level:", risk_level)
    print("Confidence:", confidence)
    print("Evidence coverage:", coverage)
    print("Missing criteria:", missing)
    print("Reasoning:", reasoning)


if __name__ == "__main__":
    main()
