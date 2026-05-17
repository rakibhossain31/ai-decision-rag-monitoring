from __future__ import annotations

import json
import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config, ensure_artifact_dirs
from ai_decision_rag.evaluation.decision_evaluator import evaluate_decision_logic
from ai_decision_rag.evaluation.rag_evaluator import evaluate_rag, load_eval_set
from ai_decision_rag.monitoring.metrics_store import MetricsStore
from ai_decision_rag.monitoring.quality_report import build_monitoring_report
from ai_decision_rag.pipelines.indexing import build_index
from ai_decision_rag.rag.answering import generate_grounded_answer


def main() -> None:
    config = load_config()
    ensure_artifact_dirs(config)
    print("1. Building index from sample documents...")
    index = build_index(config.sample_docs_dir, config)
    print(f"   Indexed {len(index.chunks)} chunks.")

    store = MetricsStore(config.monitoring_db)

    print("2. Asking sample question...")
    question = "What controls are required before approving a high-risk AI decision?"
    start = time.perf_counter()
    sources = index.search(question, top_k=4)
    answer, confidence, warnings = generate_grounded_answer(question, sources, config.min_relevance_score)
    latency_ms = (time.perf_counter() - start) * 1000
    qid = store.new_event_id("qry")
    store.log_query(qid, question, latency_ms, sources[0].score if sources else 0, confidence, len(sources), len(warnings))
    print("   Question event:", qid)
    print("   Answer:", answer[:500] + ("..." if len(answer) > 500 else ""))

    print("3. Evaluating sample decision...")
    decision_name = "Launch automated eligibility scoring"
    decision_text = "Approve automated eligibility scoring for customer retention offers."
    criteria = ["human review", "audit log", "fairness check", "documented evidence"]
    start = time.perf_counter()
    decision_sources = index.search(decision_name + " " + decision_text + " " + " ".join(criteria), top_k=5)
    rec, support, risk, conf, coverage, missing, reasoning = evaluate_decision_logic(
        decision_name, decision_text, criteria, decision_sources, config.approve_threshold, config.review_threshold
    )
    d_latency = (time.perf_counter() - start) * 1000
    did = store.new_event_id("dec")
    store.log_decision(did, decision_name, d_latency, conf, coverage, rec, risk)
    print("   Decision event:", did)
    print("   Recommendation:", rec)
    print("   Reasoning:", reasoning)

    print("4. Logging sample feedback...")
    store.log_feedback(qid, 5, "Demo answer contained useful citations.", "")

    print("5. Running RAG evaluation...")
    eval_rows = load_eval_set("data/evaluation/eval_set.jsonl")
    eval_report = evaluate_rag(index, eval_rows)
    config.evaluation_report.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print("   Evaluation report saved to", config.evaluation_report)

    print("6. Building monitoring report...")
    monitoring_report = build_monitoring_report(store)
    print("   Monitoring summary:", json.dumps(monitoring_report["summary"], indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
