from __future__ import annotations

from pathlib import Path
import json
import sqlite3

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "artifacts" / "monitoring" / "events.db"
EVAL_REPORT = ROOT / "artifacts" / "reports" / "evaluation_report.json"

st.set_page_config(page_title="AI Decision RAG Monitoring", layout="wide")
st.title("AI Decision Evaluation and Monitoring Dashboard")
st.caption("Shows usage, quality signals, feedback, and evaluation results for the RAG decision-support system.")


def load_table(table: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY created_at DESC", conn)

query_df = load_table("query_events")
decision_df = load_table("decision_events")
feedback_df = load_table("feedback")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Query Events", len(query_df))
c2.metric("Decision Events", len(decision_df))
c3.metric("Feedback Events", len(feedback_df))
if not query_df.empty:
    c4.metric("Avg Query Confidence", round(float(query_df["confidence"].mean()), 3))
else:
    c4.metric("Avg Query Confidence", "N/A")

st.subheader("Query Monitoring")
if query_df.empty:
    st.info("No query events yet. Run `python scripts/run_demo.py` first.")
else:
    st.dataframe(query_df, use_container_width=True)
    st.line_chart(query_df.sort_values("created_at")[["latency_ms", "confidence", "top_score"]])

st.subheader("Decision Monitoring")
if decision_df.empty:
    st.info("No decision events yet.")
else:
    st.dataframe(decision_df, use_container_width=True)
    st.bar_chart(decision_df["recommendation"].value_counts())

st.subheader("Feedback")
if feedback_df.empty:
    st.info("No feedback yet.")
else:
    st.dataframe(feedback_df, use_container_width=True)
    st.bar_chart(feedback_df["rating"].value_counts().sort_index())

st.subheader("Evaluation Report")
if EVAL_REPORT.exists():
    report = json.loads(EVAL_REPORT.read_text(encoding="utf-8"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Retrieval Hit Rate", report.get("retrieval_hit_rate"))
    m2.metric("Keyword Recall", report.get("answer_keyword_recall"))
    m3.metric("Citation Coverage", report.get("citation_coverage"))
    m4.metric("Avg Latency ms", report.get("avg_latency_ms"))
    st.json(report)
else:
    st.info("No evaluation report found. Run `python scripts/evaluate_rag.py --eval-file data/evaluation/eval_set.jsonl`.")
