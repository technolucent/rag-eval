import sqlite3

print("Initializing database...")
conn = sqlite3.connect("docs.db")
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS documents
             (id TEXT PRIMARY KEY, content TEXT, role TEXT DEFAULT 'public')""")

samples = [
    ("doc1", "LangChain is a framework for building LLM applications with chains and agents.", "public"),
    ("doc2", "RAG combines retrieval of relevant documents with generation for better answers.", "public"),
    ("doc3", "Hugging Face hosts thousands of open source models and datasets.", "public"),
    ("doc4", "FAISS is a library for efficient similarity search and clustering of dense vectors.", "public"),
    ("doc5", "Python is the most popular language for AI and machine learning development.", "public"),
    ("doc6", "Vector databases store embeddings for fast semantic search.", "public"),
]
c.executemany("INSERT OR IGNORE INTO documents VALUES (?, ?, ?)", samples)
conn.commit()

print("Database ready. Docs count:", c.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
conn.close()
print("Done.")