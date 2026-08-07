# 📄 Smart Document Assistant — Multi-Agent PDF Q&A System

A fully local, free, open-source RAG system that answers questions about
PDF documents using a 4-agent architecture, a locally hosted LLM (via
Ollama), and semantic search (ChromaDB). No API keys, no cloud costs.

## Architecture

```
                     ┌─────────────────┐
   PDF upload  ───▶  │   Reader Agent   │  extracts text per page, splits
                     │  (reader_agent)  │  into overlapping chunks
                     └────────┬─────────┘
                              │ chunks
                              ▼
                     ┌─────────────────┐
                     │  Search Agent    │  embeds chunks (MiniLM) and
                     │ (search_agent)   │  stores/queries them in ChromaDB
                     └───┬─────────┬────┘
                         │         │
             retrieval   │         │  retrieval
                         ▼         ▼
           ┌─────────────────┐  ┌─────────────────┐
           │  Summary Agent   │  │    Q&A Agent     │
           │ (summary_agent)  │  │   (qa_agent)     │
           │  map-reduce      │  │  grounded, cites │
           │  summarization   │  │  page numbers    │
           └─────────────────┘  └─────────────────┘
                         │         │
                         ▼         ▼
                  ┌──────────────────────┐
                  │   Orchestrator        │  coordinates all 4 agents
                  └───────────┬──────────┘
                              │
                  ┌───────────┴───────────┐
                  │   FastAPI (main.py)    │  REST API
                  └───────────┬───────────┘
                              │
                  ┌───────────┴───────────┐
                  │  Streamlit (app.py)    │  chat UI
                  └────────────────────────┘
```

**Why 4 agents instead of one script?** Splitting by responsibility
(extraction, indexing, summarization, question-answering) mirrors how
production RAG systems are actually decomposed — each agent can be
tested, scaled, or swapped independently (e.g. replace ChromaDB with
FAISS by only touching `search_agent.py` / `vector_store.py`).

## Tech stack (100% free)

| Component        | Tool                                  |
|-------------------|----------------------------------------|
| LLM               | Ollama, running Llama 3.1 8B locally  |
| Embeddings        | sentence-transformers `all-MiniLM-L6-v2` |
| Vector DB         | ChromaDB (local, persistent)          |
| PDF parsing       | pdfplumber                            |
| Backend API       | FastAPI                               |
| Frontend          | Streamlit                             |

## Setup

### 1. Install Ollama and pull a model
```bash
# https://ollama.com/download
ollama pull llama3.1
ollama serve   # keep this running in a terminal
```

### 2. Install Python dependencies
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the backend
```bash
uvicorn main:app --reload --port 8000
```

### 4. Run the frontend (new terminal)
```bash
streamlit run app.py
```

Open the Streamlit URL it prints (usually `http://localhost:8501`),
upload a PDF, and start asking questions.

## API reference

| Method | Endpoint      | Body                                        | Description                        |
|--------|---------------|----------------------------------------------|-------------------------------------|
| POST   | `/upload`     | multipart file                              | Runs Reader + Search agents         |
| POST   | `/summarize`  | `{"doc_id": "..."}`                         | Runs Summary agent (map-reduce)     |
| POST   | `/ask`        | `{"question": "...", "doc_id": "..."}`      | Runs Q&A agent (retrieval + LLM)    |
| POST   | `/search`     | `{"query": "...", "doc_id": "...", "top_k": 5}` | Raw semantic search, no LLM call |
| GET    | `/documents`  | —                                            | Lists indexed document IDs          |

## Project structure

```
smart-doc-assistant/
├── agents/
│   ├── reader_agent.py     # PDF extraction + chunking
│   ├── search_agent.py     # ChromaDB indexing + retrieval
│   ├── summary_agent.py    # Map-reduce summarization
│   └── qa_agent.py         # Grounded Q&A with citations
├── vector_store.py         # ChromaDB wrapper
├── llm_client.py           # Ollama API wrapper
├── orchestrator.py         # Coordinates all agents
├── config.py                # Central settings
├── main.py                  # FastAPI backend
├── app.py                   # Streamlit frontend
├── requirements.txt
└── data/
    ├── uploads/              # saved PDFs
    └── chroma_db/            # persistent vector index
```

## How it answers grounded (no hallucination)

The Q&A Agent's system prompt explicitly restricts the model to the
retrieved context and instructs it to say when an answer isn't in the
document, and to cite page numbers — this is what "grounded Q&A" means
in RAG terminology, and is worth demonstrating live in an interview by
asking a question the PDF doesn't cover.

## Possible extensions (good "future work" talking points)

- Swap ChromaDB for FAISS to compare latency/recall (search_agent.py is
  the only file that would need to change)
- Add a re-ranking step (cross-encoder) between retrieval and generation
  for higher precision
- Add conversation memory so follow-up questions understand context
- Add RAGAS evaluation to measure faithfulness/answer relevancy
- Containerize with Docker Compose (FastAPI + Streamlit + Ollama services)
- Add streaming responses (Ollama supports `stream: true`) for a
  ChatGPT-like typing effect in Streamlit
