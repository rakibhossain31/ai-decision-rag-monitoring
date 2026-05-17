from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ai_decision_rag.core.config import load_config
from ai_decision_rag.monitoring.metrics_store import MetricsStore
from ai_decision_rag.monitoring.quality_report import build_monitoring_report


def main() -> None:
    config = load_config()
    store = MetricsStore(config.monitoring_db)
    report = build_monitoring_report(store)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
