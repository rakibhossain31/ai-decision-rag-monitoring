from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config
from ai_decision_rag.pipelines.indexing import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local RAG index from documents.")
    parser.add_argument("--input", default="data/sample_docs", help="File or folder containing documents")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    index = build_index(args.input, config)
    print(f"Indexed {len(index.chunks)} chunks from {args.input}")
    print(f"Saved index to {config.index_path}")


if __name__ == "__main__":
    main()
