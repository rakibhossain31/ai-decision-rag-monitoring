# AI-Powered Decision Evaluation and Monitoring System

A production-style Retrieval-Augmented Generation (RAG) project that reads documents, answers questions with citations, evaluates business/technical decisions against evidence, logs usage, collects feedback, and monitors quality signals.

This project is designed for a portfolio or resume. It runs locally without paid APIs by using a TF-IDF retrieval engine and a grounded extractive answer generator. It also includes extension points for LLM providers.

## What problem does it solve?

Organizations often make decisions based on long documents: policies, reports, research papers, contracts, product requirements, audit notes, or governance documents. This system helps a user:

1. upload documents,
2. ask questions about the documents,
3. receive answers with citations,
4. evaluate whether a decision is supported by evidence,
5. track system quality and usage over time,
6. collect feedback for improvement.

## Core workflow

```text
Documents
  -> ingestion
  -> chunking
  -> searchable index
  -> question answering with citations
  -> decision evaluation
  -> monitoring and feedback
```

## Features

- Document ingestion for TXT, Markdown, CSV, and PDF files.
- Automatic document chunking with overlap.
- Local RAG using TF-IDF retrieval, so the project works without an API key.
- Evidence-grounded answers with source citations.
- Decision evaluation endpoint that returns support level, risk level, confidence, and evidence.
- Evaluation script for retrieval quality, answer keyword coverage, citation coverage, and latency.
- SQLite-based monitoring store for query events, decision events, and feedback.
- Streamlit dashboard for usage, quality, latency, feedback, and evaluation reports.
- FastAPI service with interactive Swagger docs.
- Docker and Docker Compose support.
- GitHub Actions CI.
- Sample documents and demo script.

## Project structure

```text
AI-Decision-RAG-Monitoring/
├── .github/workflows/ci.yml
├── configs/config.yaml
├── data/sample_docs/
├── data/evaluation/eval_set.jsonl
├── dashboards/streamlit_dashboard.py
├── scripts/
├── src/ai_decision_rag/
├── tests/
├── artifacts/.gitkeep
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
├── requirements-minimal.txt
├── SYSTEM_CARD.md
└── README.md
```

## Quick start

### 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the demo

```bash
python scripts/run_demo.py
```

This will:

- index the sample documents,
- ask a sample question,
- evaluate a sample decision,
- create monitoring logs,
- create an evaluation report.

### 3. Start API

```bash
PYTHONPATH=src uvicorn ai_decision_rag.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/health
http://127.0.0.1:8000/metrics
```

### 4. Start dashboard

```bash
PYTHONPATH=src streamlit run dashboards/streamlit_dashboard.py
```

## Main scripts

### Ingest documents

```bash
python scripts/ingest_documents.py --input data/sample_docs
```

### Ask a question from command line

```bash
python scripts/ask_question.py --question "What are the rules for approving a high-risk AI decision?"
```

### Evaluate a decision

```bash
python scripts/evaluate_decision.py \
  --decision "Approve automated customer eligibility decisions" \
  --criteria "human review, audit log, fairness check, documented evidence"
```

### Run evaluation

```bash
python scripts/evaluate_rag.py --eval-file data/evaluation/eval_set.jsonl
```

### Generate monitoring report

```bash
python scripts/monitor_usage.py
```

### Reset generated artifacts

```bash
python scripts/reset_artifacts.py
```

## API examples

### Query endpoint

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What evidence is needed before making a high-risk decision?","top_k":4}'
```

### Decision evaluation endpoint

```bash
curl -X POST "http://127.0.0.1:8000/decision/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
    "decision_name":"Launch automated eligibility scoring",
    "decision_text":"We will approve automated eligibility scoring for customer retention offers.",
    "criteria":["human review", "audit log", "fairness check", "documented evidence"],
    "top_k":5
  }'
```

### Feedback endpoint

```bash
curl -X POST "http://127.0.0.1:8000/feedback" \
  -H "Content-Type: application/json" \
  -d '{"event_id":"demo", "rating":5, "comment":"Good cited answer", "corrected_answer":""}'
```

## Run with Docker

```bash
docker compose up --build
```

API:

```text
http://127.0.0.1:8000/docs
```

Dashboard:

```text
http://127.0.0.1:8501
```

## How to describe this project on a resume

**AI-Powered Decision Evaluation and Monitoring System**  
Python, FastAPI, Streamlit, Scikit-learn, SQLite, Docker, GitHub Actions, RAG

- Built a production-style RAG system that ingests documents, answers questions with citations, and evaluates decisions against retrieved evidence.
- Implemented document chunking, TF-IDF retrieval, grounded answer generation, evidence scoring, decision risk assessment, monitoring logs, feedback collection, and evaluation reports.
- Deployed the system with FastAPI and Streamlit, packaged with Docker, and added CI testing through GitHub Actions.

## Notes

This project intentionally has a local/offline mode. That makes it easy to run in GitHub Codespaces, local machines, and CI without requiring paid API keys.
