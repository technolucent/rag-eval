import sqlite3
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def load_docs(role="public"):
    conn = sqlite3.connect("docs.db")
    if role == "admin":
        rows = conn.execute("SELECT id, content FROM documents").fetchall()
    else:
        rows = conn.execute("SELECT id, content FROM documents WHERE role = 'public'").fetchall()
    conn.close()
    return rows

def check_guardrails(query):
    if not query or len(query.strip()) < 2:
        return False, "Query too short"
    if len(query) > 500:
        return False, "Query too long"
    blocked = ["hack", "exploit", "password"]
    if any(w in query.lower() for w in blocked):
        return False, "Blocked content"
    return True, "OK"

# Add a private doc for admin
conn = sqlite3.connect("docs.db")
conn.execute("INSERT OR IGNORE INTO documents VALUES (?, ?, ?)",
             ("doc_private", "Admin only: Internal API keys and system config.", "admin"))
conn.commit()
conn.close()

print("Role-based RAG")
role = input("Enter role (admin/user): ").strip().lower() or "user"

docs_content = load_docs(role)
print(f"Loaded {len(docs_content)} docs for role '{role}'")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
chunks = []
for doc_id, text in docs_content:
    chunks.extend(splitter.create_documents([text], metadatas=[{"source": doc_id}]))

vectorstore = FAISS.from_documents(chunks, embeddings)

print("\nAsk questions:")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        break
    ok, msg = check_guardrails(query)
    if not ok:
        print(f"Blocked: {msg}")
        continue
    results = vectorstore.similarity_search(query, k=2)
    print("Bot:")
    for r in results:
        print(f"  [{r.metadata['source']}] {r.page_content}")

print("Done.")