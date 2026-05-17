from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import sqlite3
import time
import uuid


class MetricsStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_events (
                    event_id TEXT PRIMARY KEY,
                    created_at REAL,
                    question TEXT,
                    latency_ms REAL,
                    top_score REAL,
                    confidence REAL,
                    num_sources INTEGER,
                    warning_count INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_events (
                    event_id TEXT PRIMARY KEY,
                    created_at REAL,
                    decision_name TEXT,
                    latency_ms REAL,
                    confidence REAL,
                    evidence_coverage REAL,
                    recommendation TEXT,
                    risk_level TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL,
                    event_id TEXT,
                    rating INTEGER,
                    comment TEXT,
                    corrected_answer TEXT
                )
                """
            )

    @staticmethod
    def new_event_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def log_query(self, event_id: str, question: str, latency_ms: float, top_score: float, confidence: float, num_sources: int, warning_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO query_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, time.time(), question, latency_ms, top_score, confidence, num_sources, warning_count),
            )

    def log_decision(self, event_id: str, decision_name: str, latency_ms: float, confidence: float, evidence_coverage: float, recommendation: str, risk_level: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO decision_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, time.time(), decision_name, latency_ms, confidence, evidence_coverage, recommendation, risk_level),
            )

    def log_feedback(self, event_id: str, rating: int, comment: str, corrected_answer: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO feedback(created_at, event_id, rating, comment, corrected_answer) VALUES (?, ?, ?, ?, ?)",
                (time.time(), event_id, rating, comment, corrected_answer or ""),
            )

    def summary(self) -> Dict[str, object]:
        with self._connect() as conn:
            q_count = conn.execute("SELECT COUNT(*) FROM query_events").fetchone()[0]
            d_count = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0]
            f_count = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            avg_latency = conn.execute("SELECT AVG(latency_ms) FROM query_events").fetchone()[0] or 0
            avg_confidence = conn.execute("SELECT AVG(confidence) FROM query_events").fetchone()[0] or 0
            avg_feedback = conn.execute("SELECT AVG(rating) FROM feedback").fetchone()[0] or 0
            low_score_queries = conn.execute("SELECT COUNT(*) FROM query_events WHERE top_score < 0.08").fetchone()[0]
        return {
            "query_events": q_count,
            "decision_events": d_count,
            "feedback_events": f_count,
            "avg_query_latency_ms": round(float(avg_latency), 2),
            "avg_query_confidence": round(float(avg_confidence), 4),
            "avg_feedback_rating": round(float(avg_feedback), 2),
            "low_score_queries": int(low_score_queries),
        }

    def fetch_table(self, table: str) -> List[Dict[str, object]]:
        allowed = {"query_events", "decision_events", "feedback"}
        if table not in allowed:
            raise ValueError(f"Unsupported table: {table}")
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]
