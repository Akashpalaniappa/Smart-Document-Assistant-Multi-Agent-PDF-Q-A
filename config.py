"""
Central configuration for the Smart Document Assistant.
Keeping every tunable in one place makes the project easy to demo and explain in interviews.
"""
import os

# ---- Ollama (local LLM) ----
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")  # run `ollama pull llama3.1` first

# ---- Embeddings (free, local, no API key) ----
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # sentence-transformers, 384-dim, fast on CPU

# ---- Chunking ----
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 150      # overlap between consecutive chunks

# ---- Retrieval ----
TOP_K = 4                # number of chunks retrieved per question

# ---- Storage ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
CHROMA_COLLECTION = "documents"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ---- Summary agent ----
SUMMARY_CHUNK_BATCH = 6  # how many chunks to summarize together in map step
