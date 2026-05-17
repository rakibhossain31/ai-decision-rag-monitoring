from pathlib import Path

from ai_decision_rag.core.config import load_config
from ai_decision_rag.ingestion.chunker import chunk_text
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore
from ai_decision_rag.rag.answering import generate_grounded_answer
from ai_decision_rag.evaluation.decision_evaluator import evaluate_decision_logic


def test_chunk_text_creates_chunks():
    text = " ".join(["policy"] * 250)
    chunks = chunk_text("test.txt", text, chunk_size_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert chunks[0].source == "test.txt"


def test_vector_store_search_and_answer():
    chunks = chunk_text("policy.md", "High-risk AI decisions require human review, audit log, fairness check, and privacy review.", 50, 5)
    store = TfidfVectorStore().fit(chunks)
    results = store.search("What is required for high-risk AI decisions?", top_k=1)
    assert len(results) == 1
    answer, confidence, warnings = generate_grounded_answer("What is required?", results)
    assert "policy.md" in answer
    assert confidence >= 0


def test_decision_evaluator_returns_recommendation():
    chunks = chunk_text("policy.md", "The approval requires human review, audit log, fairness check, documented evidence, and privacy review.", 50, 5)
    store = TfidfVectorStore().fit(chunks)
    sources = store.search("Approve automated eligibility scoring human review audit log fairness check documented evidence", 3)
    rec, support, risk, conf, coverage, missing, reasoning = evaluate_decision_logic(
        "Approve scoring", "Approve automated eligibility scoring", ["human review", "audit log", "fairness check", "documented evidence"], sources
    )
    assert rec in {"approve_with_controls", "human_review_required", "do_not_approve_yet"}
    assert 0 <= conf <= 1
    assert 0 <= coverage <= 1


def test_config_loads():
    config = load_config("configs/config.yaml")
    assert config.default_top_k > 0
