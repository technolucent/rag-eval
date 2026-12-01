from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sqlite3
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

app = FastAPI(title="RAG API")

def load_docs(role="public"):
    conn = sqlite3.connect("docs.db")
    if role == "admin":
        rows = conn.execute("SELECT id, content FROM documents").fetchall()
    else:
        rows = conn.execute("SELECT id, content FROM documents WHERE role = 'public'").fetchall()
    conn.close()
    return rows

def get_vectorstore(role="public"):
    docs = load_docs(role)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = []
    for doc_id, text in docs:
        chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))
    return FAISS.from_documents(chunks, embeddings)

class Query(BaseModel):
    question: str
    role: str = "user"

@app.post("/ask")
def ask(q: Query):
    if len(q.question.strip()) < 2:
        raise HTTPException(status_code=400, detail="Query too short")
    vs = get_vectorstore("admin" if q.role == "admin" else "public")
    results = vs.similarity_search(q.question, k=2)
    return {
        "question": q.question,
        "answers": [{"source": r.metadata["source"], "content": r.page_content} for r in results]
    }

@app.get("/")
def root():
    return {"message": "RAG API running"}