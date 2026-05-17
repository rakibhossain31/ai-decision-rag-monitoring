from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float = 0.0


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=4, ge=1, le=10)


class QueryResponse(BaseModel):
    event_id: str
    question: str
    answer: str
    confidence: float
    citations: List[SourceChunk]
    warnings: List[str]
    latency_ms: float


class DecisionEvaluationRequest(BaseModel):
    decision_name: str = Field(..., min_length=3)
    decision_text: str = Field(..., min_length=10)
    criteria: List[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=10)


class DecisionEvaluationResponse(BaseModel):
    event_id: str
    decision_name: str
    recommendation: str
    support_level: str
    risk_level: str
    confidence: float
    evidence_coverage: float
    missing_criteria: List[str]
    reasoning: str
    citations: List[SourceChunk]
    latency_ms: float


class FeedbackRequest(BaseModel):
    event_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: str = ""
    corrected_answer: Optional[str] = ""


class FeedbackResponse(BaseModel):
    status: str
    event_id: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    indexed_chunks: int
