from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_decision_rag.core.schemas import SourceChunk
from ai_decision_rag.ingestion.chunker import DocumentChunk


class TfidfVectorStore:
    """Simple local vector store for portfolio/demo RAG.

    It is not a replacement for a production vector database, but it is easy to run
    in CI and local machines.
    """

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
        self.matrix = None
        self.chunks: List[DocumentChunk] = []

    @property
    def is_ready(self) -> bool:
        return self.matrix is not None and len(self.chunks) > 0

    def fit(self, chunks: List[DocumentChunk]) -> "TfidfVectorStore":
        if not chunks:
            raise ValueError("Cannot build index with zero chunks")
        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)
        return self

    def search(self, query: str, top_k: int = 4) -> List[SourceChunk]:
        if not self.is_ready:
            raise RuntimeError("Vector store is not indexed yet. Run ingestion first.")
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).ravel()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[SourceChunk] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                SourceChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    text=chunk.text,
                    score=float(scores[int(idx)]),
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)

    @staticmethod
    def load(path: str | Path) -> "TfidfVectorStore":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Index not found: {p}")
        obj = joblib.load(p)
        if not isinstance(obj, TfidfVectorStore):
            raise TypeError("Loaded object is not a TfidfVectorStore")
        return obj
