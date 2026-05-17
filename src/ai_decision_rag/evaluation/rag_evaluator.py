from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import json
import time

from ai_decision_rag.retrieval.vector_store import TfidfVectorStore
from ai_decision_rag.rag.answering import generate_grounded_answer


def load_eval_set(path: str | Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    p = Path(path)
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate_rag(index: TfidfVectorStore, eval_rows: List[Dict[str, object]], top_k: int = 4) -> Dict[str, object]:
    results = []
    latencies = []
    retrieval_hits = 0
    keyword_recalls = []
    citation_coverage = 0

    for row in eval_rows:
        question = str(row["question"])
        expected_keywords = [str(x).lower() for x in row.get("expected_keywords", [])]
        expected_source = str(row.get("expected_source", "")).lower()
        start = time.perf_counter()
        sources = index.search(question, top_k=top_k)
        answer, confidence, warnings = generate_grounded_answer(question, sources)
        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        source_hit = any(expected_source and expected_source in s.source.lower() for s in sources)
        if source_hit:
            retrieval_hits += 1

        answer_lower = answer.lower()
        if expected_keywords:
            keyword_recalls.append(sum(1 for kw in expected_keywords if kw in answer_lower) / len(expected_keywords))
        else:
            keyword_recalls.append(1.0)

        if sources and "[" in answer and "]" in answer:
            citation_coverage += 1

        results.append(
            {
                "question": question,
                "answer": answer,
                "confidence": confidence,
                "warnings": warnings,
                "retrieval_source_hit": source_hit,
                "latency_ms": round(latency_ms, 2),
                "top_score": round(sources[0].score if sources else 0.0, 4),
            }
        )

    n = max(1, len(eval_rows))
    report = {
        "num_questions": len(eval_rows),
        "retrieval_hit_rate": round(retrieval_hits / n, 4),
        "answer_keyword_recall": round(sum(keyword_recalls) / n, 4),
        "citation_coverage": round(citation_coverage / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "results": results,
    }
    return report
