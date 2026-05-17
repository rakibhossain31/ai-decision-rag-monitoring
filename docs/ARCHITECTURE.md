# Architecture Guide

## Simple explanation

This project is an AI document assistant. It does not guess from memory. It first searches uploaded documents, then answers using the best matching pieces of text.

## Main parts

```text
1. Document ingestion
   Reads TXT, Markdown, CSV, and PDF files.

2. Chunking
   Breaks long documents into smaller searchable parts.

3. Indexing
   Converts chunks into searchable numeric representations using TF-IDF.

4. Retrieval
   Finds the most relevant chunks for a user question or decision.

5. Answer generation
   Builds a conservative answer from the retrieved chunks and includes citations.

6. Decision evaluation
   Checks whether a proposed decision has supporting evidence and required controls.

7. Monitoring
   Logs latency, confidence, retrieval score, recommendations, and feedback.

8. Dashboard
   Shows usage and quality metrics in Streamlit.
```

## Data flow

```text
User documents
  -> loader
  -> chunker
  -> vector index
  -> retriever
  -> answer or decision evaluator
  -> monitoring database
  -> dashboard and reports
```

## Why this is realistic

Real AI systems need more than a model. They need evidence, evaluation, feedback, and monitoring. This project includes all of those pieces in a local, easy-to-run form.
