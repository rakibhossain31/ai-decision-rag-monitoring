from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml


@dataclass(frozen=True)
class AppConfig:
    artifact_dir: Path
    index_path: Path
    monitoring_db: Path
    evaluation_report: Path
    sample_docs_dir: Path
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40
    default_top_k: int = 4
    min_relevance_score: float = 0.05
    approve_threshold: float = 0.72
    review_threshold: float = 0.42
    low_score_threshold: float = 0.08
    high_latency_ms: int = 1500


def load_config(path: str | Path = "configs/config.yaml") -> AppConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    paths = data.get("paths", {})
    chunking = data.get("chunking", {})
    retrieval = data.get("retrieval", {})
    decision = data.get("decision", {})
    monitoring = data.get("monitoring", {})
    return AppConfig(
        artifact_dir=Path(paths.get("artifact_dir", "artifacts")),
        index_path=Path(paths.get("index_path", "artifacts/index/vector_store.joblib")),
        monitoring_db=Path(paths.get("monitoring_db", "artifacts/monitoring/events.db")),
        evaluation_report=Path(paths.get("evaluation_report", "artifacts/reports/evaluation_report.json")),
        sample_docs_dir=Path(paths.get("sample_docs_dir", "data/sample_docs")),
        chunk_size_words=int(chunking.get("chunk_size_words", 180)),
        chunk_overlap_words=int(chunking.get("chunk_overlap_words", 40)),
        default_top_k=int(retrieval.get("default_top_k", 4)),
        min_relevance_score=float(retrieval.get("min_relevance_score", 0.05)),
        approve_threshold=float(decision.get("approve_threshold", 0.72)),
        review_threshold=float(decision.get("review_threshold", 0.42)),
        low_score_threshold=float(monitoring.get("low_score_threshold", 0.08)),
        high_latency_ms=int(monitoring.get("high_latency_ms", 1500)),
    )


def ensure_artifact_dirs(config: AppConfig) -> None:
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    config.index_path.parent.mkdir(parents=True, exist_ok=True)
    config.monitoring_db.parent.mkdir(parents=True, exist_ok=True)
    config.evaluation_report.parent.mkdir(parents=True, exist_ok=True)
