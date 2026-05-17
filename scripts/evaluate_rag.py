from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config, ensure_artifact_dirs
from ai_decision_rag.evaluation.rag_evaluator import evaluate_rag, load_eval_set
from ai_decision_rag.retrieval.vector_store import TfidfVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG quality on a JSONL evaluation set.")
    parser.add_argument("--eval-file", default="data/evaluation/eval_set.jsonl")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    config = load_config()
    ensure_artifact_dirs(config)
    index = TfidfVectorStore.load(config.index_path)
    rows = load_eval_set(args.eval_file)
    report = evaluate_rag(index, rows, top_k=args.top_k)
    config.evaluation_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved report to {config.evaluation_report}")


if __name__ == "__main__":
    main()
