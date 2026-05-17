# System Card: AI-Powered Decision Evaluation and Monitoring System

## Purpose

This system helps users search documents, answer questions with citations, and evaluate whether a proposed decision is supported by document evidence.

## Intended users

- Analysts
- Students
- Researchers
- Product managers
- Governance teams
- ML/AI portfolio reviewers

## Intended use

The system is intended for educational, portfolio, and internal decision-support workflows.

## Not intended for

- Legal advice
- Medical advice
- Financial advice
- Automated high-stakes decisions without human review
- Replacing domain experts

## Data used

The project includes synthetic sample documents created for demonstration. Users may add their own PDF, TXT, Markdown, or CSV files.

## Model and method

The default implementation uses:

- document chunking,
- TF-IDF vectorization,
- cosine similarity retrieval,
- extractive answer generation,
- heuristic decision evaluation,
- SQLite monitoring.

This makes the project reproducible without API keys.

## Key risks

- Retrieved evidence may be incomplete.
- Answers are only as good as the uploaded documents.
- The system may miss relevant information if the wording differs strongly from the question.
- Decision evaluation is a support tool, not a final authority.

## Safeguards

- Every answer includes citations.
- The system reports confidence and evidence coverage.
- Low-evidence responses are flagged.
- Feedback can be collected.
- Monitoring tracks latency, retrieval scores, and usage.

## Recommended human review

All high-impact decisions should be reviewed by a qualified person before action is taken.
