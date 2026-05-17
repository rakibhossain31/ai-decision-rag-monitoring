from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import json

from ai_decision_rag.monitoring.metrics_store import MetricsStore


def build_monitoring_report(store: MetricsStore, output_path: str | Path = "artifacts/reports/monitoring_report.json") -> Dict[str, object]:
    summary = store.summary()
    queries = store.fetch_table("query_events")
    decisions = store.fetch_table("decision_events")
    feedback = store.fetch_table("feedback")

    recommendations = []
    if summary["low_score_queries"]:
        recommendations.append("Review low-score queries and add better documents or improve chunking.")
    if summary["avg_feedback_rating"] and summary["avg_feedback_rating"] < 4:
        recommendations.append("Analyze feedback comments and update prompts, retrieval settings, or source documents.")
    if not recommendations:
        recommendations.append("No major monitoring issue detected in the current log sample.")

    report = {
        "summary": summary,
        "recent_query_events": queries[:20],
        "recent_decision_events": decisions[:20],
        "recent_feedback": feedback[:20],
        "recommendations": recommendations,
    }
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
