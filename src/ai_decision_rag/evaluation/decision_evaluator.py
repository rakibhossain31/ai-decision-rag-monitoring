from __future__ import annotations

from typing import List, Tuple
from ai_decision_rag.core.schemas import SourceChunk, DecisionEvaluationResponse
from ai_decision_rag.core.text_utils import tokenize

RISK_TERMS = {
    "prohibited", "ban", "banned", "must not", "not allowed", "violation", "risk", "high-risk",
    "sensitive", "privacy", "bias", "discrimination", "unsafe", "illegal", "harm",
}


def criterion_supported(criterion: str, evidence_text: str) -> bool:
    terms = [t for t in tokenize(criterion) if len(t) > 2]
    if not terms:
        return False
    evidence_terms = set(tokenize(evidence_text))
    hits = sum(1 for t in terms if t in evidence_terms)
    return hits / max(1, len(terms)) >= 0.5


def evaluate_decision_logic(
    decision_name: str,
    decision_text: str,
    criteria: List[str],
    sources: List[SourceChunk],
    approve_threshold: float = 0.72,
    review_threshold: float = 0.42,
) -> Tuple[str, str, str, float, float, List[str], str]:
    evidence_text = " ".join(s.text for s in sources)
    missing = [c for c in criteria if not criterion_supported(c, evidence_text)]
    coverage = 1.0 if not criteria else (len(criteria) - len(missing)) / len(criteria)
    avg_score = sum(s.score for s in sources) / max(1, len(sources))
    top_score = max((s.score for s in sources), default=0.0)

    evidence_lower = evidence_text.lower()
    risk_hits = [term for term in RISK_TERMS if term in evidence_lower]
    risk_penalty = min(0.25, 0.04 * len(risk_hits))
    confidence = max(0.0, min(1.0, 0.55 * coverage + 0.35 * min(1.0, top_score * 2.0) + 0.10 * min(1.0, avg_score * 3.0) - risk_penalty))

    if confidence >= approve_threshold and coverage >= 0.75:
        recommendation = "approve_with_controls"
        support_level = "strong"
        risk_level = "medium" if risk_hits else "low"
    elif confidence >= review_threshold:
        recommendation = "human_review_required"
        support_level = "partial"
        risk_level = "high" if risk_hits else "medium"
    else:
        recommendation = "do_not_approve_yet"
        support_level = "weak"
        risk_level = "high"

    reasoning_parts = [
        f"Evidence coverage is {coverage:.0%}.",
        f"Top retrieval score is {top_score:.3f}.",
    ]
    if missing:
        reasoning_parts.append("Missing or weakly supported criteria: " + ", ".join(missing) + ".")
    else:
        reasoning_parts.append("All listed criteria appear to have supporting evidence in the retrieved documents.")
    if risk_hits:
        reasoning_parts.append("Risk terms found in evidence: " + ", ".join(sorted(risk_hits)[:8]) + ".")
    reasoning_parts.append("This is decision support only and should be reviewed by a responsible human for high-impact use.")

    return recommendation, support_level, risk_level, round(confidence, 4), round(coverage, 4), missing, " ".join(reasoning_parts)
