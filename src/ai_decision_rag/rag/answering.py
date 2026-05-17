from __future__ import annotations

from typing import List, Tuple
from ai_decision_rag.core.schemas import SourceChunk
from ai_decision_rag.core.text_utils import keyword_overlap_score, split_sentences, safe_preview


def generate_grounded_answer(question: str, sources: List[SourceChunk], min_score: float = 0.05) -> Tuple[str, float, List[str]]:
    """Generate a citation-grounded extractive answer.

    The answer is intentionally conservative. It only uses retrieved text.
    """
    warnings: List[str] = []
    if not sources:
        return "I could not find relevant evidence in the indexed documents.", 0.0, ["No sources retrieved."]

    top_score = max((s.score for s in sources), default=0.0)
    if top_score < min_score:
        warnings.append("Low retrieval score. The answer may not be well supported by the documents.")

    sentence_candidates = []
    for source in sources:
        for sentence in split_sentences(source.text):
            overlap = keyword_overlap_score(question, sentence)
            combined = 0.7 * source.score + 0.3 * overlap
            sentence_candidates.append((combined, sentence, source))

    sentence_candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    used_sources = set()
    for _, sentence, source in sentence_candidates:
        if len(selected) >= 4:
            break
        preview = safe_preview(sentence, 450)
        citation = f"[{source.source} | {source.chunk_id}]"
        selected.append(f"{preview} {citation}")
        used_sources.add(source.chunk_id)

    if not selected:
        selected = [f"The most relevant evidence found is: {safe_preview(sources[0].text, 550)} [{sources[0].source} | {sources[0].chunk_id}]"]

    confidence = min(1.0, max(0.0, top_score * 2.0))
    if len(used_sources) <= 1 and len(sources) > 1:
        warnings.append("Answer relies heavily on one document chunk.")

    answer = "Based on the indexed documents, " + " ".join(selected)
    return answer, round(confidence, 4), warnings
