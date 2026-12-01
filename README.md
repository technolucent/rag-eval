# Evaluated RAG System

Advanced RAG system with citations, evaluation, hybrid search, role-based access, and guardrails.

## Features
- Citations
- Precision@1 evaluation (50 queries — 100%)
- Hybrid search (BM25 + Vector)
- Role-based access control (admin / user)
- Guardrails (length + blocked keywords)
- Docs stored in SQLite

## Files
- `app.py` — Interactive retrieval with citations
- `eval.py` / `eval_50.py` — Precision@1 evaluation
- `hybrid.py` — Hybrid search demo
- `guardrails.py` — Input validation
- `rbac.py` — Role-based access
- `Database_Retrieval.py` — DB setup

## Setup
pip install -r requirements.txt
python Database_Retrieval.py


## How to run
python app.py
python eval_50.py
python hybrid.py
python guardrails.py
python rbac.py



## Evaluation Results
50 test queries
Precision@1: 50/50 (100%)
Docs loaded from SQLite database

## API
```bash
uvicorn api:app --reload

## cURL
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "role": "user"}'


## Docker
docker build -t rag-api .
docker run -p 8000:8000 rag-api