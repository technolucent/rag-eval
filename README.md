# Evaluated RAG System

Production-ready document Q&A system with evaluation, access control, and deployment.

## Problem

Need a reliable RAG system that can be evaluated, secured, and deployed.

## Solution

- SQLite-backed document store
- FAISS vector search + hybrid (BM25)
- Role-based access (admin/user)
- Input guardrails
- Automated benchmark (50 queries)
- FastAPI endpoint + Docker

## Results

| Metric | Value |
|--------|-------|
| Test queries | 50 |
| Precision@1 | 100% |
| Access control | Working |
| Guardrails | Active |

## Architecture

User request goes to FastAPI, then through guardrails and role check, then to the vector store, and returns the response. Documents are loaded from SQLite.

## Quick Start

```bash
pip install -r requirements.txt
python Database_Retrieval.py
uvicorn api:app --reload

## Docker
docker build -t rag-eval .
docker run -p 8000:8000 rag-eval

## API Example
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "role": "user"}'