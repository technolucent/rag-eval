from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs_content = [
    ("doc1", "LangChain is a framework for building LLM applications with chains and agents."),
    ("doc2", "RAG combines retrieval of relevant documents with generation for better answers."),
    ("doc3", "Hugging Face hosts thousands of open source models and datasets."),
    ("doc4", "FAISS is a library for efficient similarity search and clustering of dense vectors."),
    ("doc5", "Python is the most popular language for AI and machine learning development."),
    ("doc6", "Vector databases store embeddings for fast semantic search."),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks = []
for doc_id, text in docs_content:
    chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))

vectorstore = FAISS.from_documents(chunks, embeddings)

# Test questions with expected source
tests = [
    ("What is LangChain?", "doc1"),
    ("What is RAG?", "doc2"),
    ("What is FAISS?", "doc4"),
    ("What language is used for AI?", "doc5"),
    ("What stores embeddings?", "doc6"),
]

correct = 0
for query, expected in tests:
    results = vectorstore.similarity_search(query, k=1)
    got = results[0].metadata["source"]
    hit = got == expected
    correct += hit
    print(f"Q: {query}")
    print(f"  Expected: {expected} | Got: {got} | {'✓' if hit else '✗'}")

print(f"\nPrecision@1: {correct}/{len(tests)} = {correct/len(tests):.0%}")