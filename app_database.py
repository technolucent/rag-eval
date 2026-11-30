import sqlite3
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def load_docs():
    conn = sqlite3.connect("docs.db")
    c = conn.cursor()
    c.execute("SELECT id, content FROM documents")
    rows = c.fetchall()
    conn.close()
    return rows

print("Loading docs from database...")
docs_content = load_docs()

print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks = []
for doc_id, text in docs_content:
    chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))

print("Building vector store...")
vectorstore = FAISS.from_documents(chunks, embeddings)

print("\nAsk questions (type 'exit' to quit):")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit", ""]:
        break
    results = vectorstore.similarity_search(query, k=2)
    print("Bot:")
    for r in results:
        print(f"  [{r.metadata['source']}] {r.page_content}")

print("Done.")