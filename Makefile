.PHONY: install test demo api dashboard evaluate monitor reset

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=src pytest -q

demo:
	PYTHONPATH=src python scripts/run_demo.py

api:
	PYTHONPATH=src uvicorn ai_decision_rag.app.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	PYTHONPATH=src streamlit run dashboards/streamlit_dashboard.py

evaluate:
	PYTHONPATH=src python scripts/evaluate_rag.py --eval-file data/evaluation/eval_set.jsonl

monitor:
	PYTHONPATH=src python scripts/monitor_usage.py

reset:
	PYTHONPATH=src python scripts/reset_artifacts.py
