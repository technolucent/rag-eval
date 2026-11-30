from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

print("Loading embeddings...")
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
    doc_chunks = splitter.create_documents([text], metadatas=[{"source": doc_id}])
    chunks.extend(doc_chunks)

print("Building vector store...")
vectorstore = FAISS.from_documents(chunks, embeddings)

print("\nAsk questions (type 'exit' to quit):")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit", ""]:
        break
    results = vectorstore.similarity_search(query, k=2)
    print("Bot:")
    for i, r in enumerate(results, 1):
        print(f"  [{r.metadata['source']}] {r.page_content}")

print("Done.")