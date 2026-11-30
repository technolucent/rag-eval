from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import numpy as np

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs_content = [
    ("doc1", "LangChain is a framework for building LLM applications with chains and agents."),
    ("doc2", "RAG combines retrieval of relevant documents with generation for better answers."),
    ("doc3", "Hugging Face hosts thousands of open source models and datasets."),
    ("doc4", "FAISS is a library for efficient similarity search and clustering of dense vectors."),
    ("doc5", "Python is the most popular language for AI and machine learning development."),
    ("doc6", "Vector databases store embeddings for fast semantic search."),
]

texts = [t for _, t in docs_content]
sources = [s for s, _ in docs_content]

# BM25
tokenized = [t.lower().split() for t in texts]
bm25 = BM25Okapi(tokenized)

# Vector
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks = []
for doc_id, text in docs_content:
    chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))
vectorstore = FAISS.from_documents(chunks, embeddings)

def hybrid_search(query, k=2, alpha=0.5):
    # Vector scores
    vec_results = vectorstore.similarity_search_with_score(query, k=len(texts))
    vec_scores = {r.metadata["source"]: 1 / (1 + s) for r, s in vec_results}

    # BM25 scores
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_dict = {sources[i]: bm25_scores[i] for i in range(len(sources))}
    max_bm = max(bm25_scores) or 1
    bm25_norm = {k: v / max_bm for k, v in bm25_dict.items()}

    # Combine
    combined = {}
    for src in sources:
        combined[src] = alpha * vec_scores.get(src, 0) + (1 - alpha) * bm25_norm.get(src, 0)

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
    return ranked

print("Hybrid search ready. Type query:")
while True:
    q = input("\nYou: ")
    if q.lower() in ["exit", "quit"]:
        break
    results = hybrid_search(q)
    print("Results:")
    for src, score in results:
        print(f"  [{src}] score={score:.3f}")