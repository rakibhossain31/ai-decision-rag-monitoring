from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config
from ai_decision_rag.rag.answering import generate_grounded_answer
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore
from ai_decision_rag.monitoring.metrics_store import MetricsStore
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the indexed documents.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    config = load_config()
    index = TfidfVectorStore.load(config.index_path)
    store = MetricsStore(config.monitoring_db)

    start = time.perf_counter()
    sources = index.search(args.question, args.top_k)
    answer, confidence, warnings = generate_grounded_answer(args.question, sources, config.min_relevance_score)
    latency_ms = (time.perf_counter() - start) * 1000
    event_id = store.new_event_id("qry")
    store.log_query(event_id, args.question, latency_ms, sources[0].score if sources else 0, confidence, len(sources), len(warnings))

    print("Event ID:", event_id)
    print("Confidence:", confidence)
    print("Answer:\n", answer)
    if warnings:
        print("Warnings:", warnings)


if __name__ == "__main__":
    main()
