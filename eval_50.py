import sqlite3
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def load_docs():
    conn = sqlite3.connect("docs.db")
    rows = conn.execute("SELECT id, content FROM documents").fetchall()
    conn.close()
    return rows

docs_content = load_docs()
print(docs_content)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks = []
for doc_id, text in docs_content:
    chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))
vectorstore = FAISS.from_documents(chunks, embeddings)

# 50 test cases (expected source)
tests = [
    ("What is LangChain?", "doc1"),
    ("LangChain framework?", "doc1"),
    ("What are chains and agents?", "doc1"),
    ("What is RAG?", "doc2"),
    ("Retrieval augmented generation?", "doc2"),
    ("How does RAG work?", "doc2"),
    ("What is Hugging Face?", "doc3"),
    ("Where are open source models?", "doc3"),
    ("Hugging Face datasets?", "doc3"),
    ("What is FAISS?", "doc4"),
    ("Similarity search library?", "doc4"),
    ("FAISS clustering?", "doc4"),
    ("What language for AI?", "doc5"),
    ("Python machine learning?", "doc5"),
    ("Popular AI language?", "doc5"),
    ("What stores embeddings?", "doc6"),
    ("Vector database?", "doc6"),
    ("Semantic search storage?", "doc6"),
    ("LLM applications framework?", "doc1"),
    ("Document retrieval with generation?", "doc2"),
    ("Open source models host?", "doc3"),
    ("Efficient similarity search?", "doc4"),
    ("AI development language?", "doc5"),
    ("Embeddings storage?", "doc6"),
    ("Building LLM apps?", "doc1"),
    ("Better answers with retrieval?", "doc2"),
    ("Thousands of models?", "doc3"),
    ("Dense vectors search?", "doc4"),
    ("Most popular for ML?", "doc5"),
    ("Fast semantic search?", "doc6"),
    ("Chains and agents tool?", "doc1"),
    ("Combines retrieval and generation?", "doc2"),
    ("Models and datasets platform?", "doc3"),
    ("Library for similarity search?", "doc4"),
    ("Language for machine learning?", "doc5"),
    ("Database for embeddings?", "doc6"),
    ("Framework for LLM?", "doc1"),
    ("RAG for better answers?", "doc2"),
    ("Open source models?", "doc3"),
    ("FAISS for search?", "doc4"),
    ("Python for AI development?", "doc5"),
    ("Vector DB for search?", "doc6"),
    ("What helps build LLM applications?", "doc1"),
    ("What improves answers with retrieval?", "doc2"),
    ("Where to find open models?", "doc3"),
    ("Tool for dense vector search?", "doc4"),
    ("Best language for ML?", "doc5"),
    ("Where are embeddings stored?", "doc6"),
    ("LangChain use case?", "doc1"),
    ("RAG definition?", "doc2"),
]

correct = 0
for query, expected in tests:
    results = vectorstore.similarity_search(query, k=3)
    got = results[0].metadata["source"]
    if got == expected:
        correct += 1

print(f"Precision@1: {correct}/{len(tests)} = {correct/len(tests):.0%}")