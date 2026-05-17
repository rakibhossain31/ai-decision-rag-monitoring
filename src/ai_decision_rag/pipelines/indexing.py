from __future__ import annotations

from pathlib import Path
from typing import List

from ai_decision_rag.core.config import AppConfig, ensure_artifact_dirs
from ai_decision_rag.ingestion.loaders import find_documents, load_document
from ai_decision_rag.ingestion.chunker import chunk_text, DocumentChunk
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore


def build_index(input_path: str | Path, config: AppConfig) -> TfidfVectorStore:
    ensure_artifact_dirs(config)
    docs = find_documents(input_path)
    chunks: List[DocumentChunk] = []
    for doc in docs:
        source, text = load_document(doc)
        chunks.extend(
            chunk_text(
                source=source,
                text=text,
                chunk_size_words=config.chunk_size_words,
                overlap_words=config.chunk_overlap_words,
            )
        )
    if not chunks:
        raise ValueError(f"No chunks created from input path: {input_path}")
    index = TfidfVectorStore().fit(chunks)
    index.save(config.index_path)
    return index
