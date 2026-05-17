from __future__ import annotations

from pathlib import Path
import os
import shutil
import time
from typing import List

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ai_decision_rag.core.config import load_config, ensure_artifact_dirs
from ai_decision_rag.core.schemas import (
    DecisionEvaluationRequest,
    DecisionEvaluationResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from ai_decision_rag.evaluation.decision_evaluator import evaluate_decision_logic
from ai_decision_rag.monitoring.metrics_store import MetricsStore
from ai_decision_rag.pipelines.indexing import build_index
from ai_decision_rag.rag.answering import generate_grounded_answer
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore

config = load_config()
ensure_artifact_dirs(config)
store = MetricsStore(config.monitoring_db)
index = None


def get_index() -> TfidfVectorStore:
    global index
    if index is not None:
        return index
    if config.index_path.exists():
        index = TfidfVectorStore.load(config.index_path)
        return index
    raise HTTPException(status_code=400, detail="No index found. Upload documents or run scripts/ingest_documents.py first.")


def check_api_key(x_api_key: str | None = Header(default=None)) -> None:
    required = os.getenv("APP_API_KEY")
    if required and x_api_key != required:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


app = FastAPI(title="AI Decision RAG Monitoring API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        idx = get_index()
        loaded = True
        chunks = len(idx.chunks)
    except Exception:
        loaded = False
        chunks = 0
    return HealthResponse(status="ok", index_loaded=loaded, indexed_chunks=chunks)


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...), x_api_key: str | None = Header(default=None)):
    check_api_key(x_api_key)
    upload_dir = config.artifact_dir / "uploaded_docs"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for file in files:
        dest = upload_dir / Path(file.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        saved.append(str(dest))
    global index
    index = build_index(upload_dir, config)
    return {"status": "indexed", "files": saved, "chunks": len(index.chunks)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, x_api_key: str | None = Header(default=None)) -> QueryResponse:
    check_api_key(x_api_key)
    start = time.perf_counter()
    idx = get_index()
    sources = idx.search(req.question, top_k=req.top_k)
    answer, confidence, warnings = generate_grounded_answer(req.question, sources, min_score=config.min_relevance_score)
    latency_ms = (time.perf_counter() - start) * 1000
    event_id = store.new_event_id("qry")
    top_score = sources[0].score if sources else 0.0
    store.log_query(event_id, req.question, latency_ms, top_score, confidence, len(sources), len(warnings))
    return QueryResponse(
        event_id=event_id,
        question=req.question,
        answer=answer,
        confidence=confidence,
        citations=sources,
        warnings=warnings,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/decision/evaluate", response_model=DecisionEvaluationResponse)
def evaluate_decision(req: DecisionEvaluationRequest, x_api_key: str | None = Header(default=None)) -> DecisionEvaluationResponse:
    check_api_key(x_api_key)
    start = time.perf_counter()
    idx = get_index()
    search_text = req.decision_name + " " + req.decision_text + " " + " ".join(req.criteria)
    sources = idx.search(search_text, top_k=req.top_k)
    recommendation, support_level, risk_level, confidence, coverage, missing, reasoning = evaluate_decision_logic(
        req.decision_name,
        req.decision_text,
        req.criteria,
        sources,
        approve_threshold=config.approve_threshold,
        review_threshold=config.review_threshold,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    event_id = store.new_event_id("dec")
    store.log_decision(event_id, req.decision_name, latency_ms, confidence, coverage, recommendation, risk_level)
    return DecisionEvaluationResponse(
        event_id=event_id,
        decision_name=req.decision_name,
        recommendation=recommendation,
        support_level=support_level,
        risk_level=risk_level,
        confidence=confidence,
        evidence_coverage=coverage,
        missing_criteria=missing,
        reasoning=reasoning,
        citations=sources,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest, x_api_key: str | None = Header(default=None)) -> FeedbackResponse:
    check_api_key(x_api_key)
    store.log_feedback(req.event_id, req.rating, req.comment, req.corrected_answer or "")
    return FeedbackResponse(status="stored", event_id=req.event_id)


@app.get("/metrics")
def metrics():
    return store.summary()
