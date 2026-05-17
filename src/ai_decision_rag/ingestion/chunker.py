from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List
from ai_decision_rag.core.text_utils import normalize_text


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str
    chunk_index: int
    word_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def chunk_text(source: str, text: str, chunk_size_words: int = 180, overlap_words: int = 40) -> List[DocumentChunk]:
    cleaned = normalize_text(text)
    words = cleaned.split()
    if not words:
        return []
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be smaller than chunk_size_words")

    chunks: List[DocumentChunk] = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(len(words), start + chunk_size_words)
        chunk_words = words[start:end]
        chunk_id = f"{source}::chunk-{idx:04d}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                source=source,
                text=" ".join(chunk_words),
                chunk_index=idx,
                word_count=len(chunk_words),
            )
        )
        if end == len(words):
            break
        start = max(0, end - overlap_words)
        idx += 1
    return chunks
