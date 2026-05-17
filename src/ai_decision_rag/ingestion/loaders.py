from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple
import pandas as pd

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".pdf"}


def load_document(path: str | Path) -> Tuple[str, str]:
    """Return source name and extracted text."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {p}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext in {".txt", ".md"}:
        return p.name, p.read_text(encoding="utf-8", errors="ignore")

    if ext == ".csv":
        df = pd.read_csv(p)
        rows = []
        for idx, row in df.iterrows():
            values = "; ".join(f"{col}: {row[col]}" for col in df.columns)
            rows.append(f"Row {idx + 1}. {values}")
        return p.name, "\n".join(rows)

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Install pypdf to read PDFs: pip install pypdf") from exc
        reader = PdfReader(str(p))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append(f"Page {i + 1}. {text}")
        return p.name, "\n".join(pages)

    raise ValueError(f"Unsupported file type: {ext}")


def find_documents(input_path: str | Path) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = [x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in SUPPORTED_EXTENSIONS]
        return sorted(files)
    raise FileNotFoundError(f"Input path does not exist: {p}")
