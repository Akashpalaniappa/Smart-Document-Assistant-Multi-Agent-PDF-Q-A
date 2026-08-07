"""
Orchestrator
------------
The coordination layer of the multi-agent system. It owns one instance
of each agent and exposes simple high-level operations (upload, summarize,
ask, search) that the API layer calls. This is the "conductor" -- it does
not do any NLP work itself, it only routes data between agents in the
right order:

    PDF file
       |
       v
   ReaderAgent  -->  chunks
       |
       v
   SearchAgent  -->  indexes chunks in ChromaDB
       |
       +--> SummaryAgent  --> document summary   (on demand)
       +--> QAAgent (uses SearchAgent internally) --> grounded answers
"""
import uuid
import os

from agents.reader_agent import ReaderAgent
from agents.search_agent import SearchAgent
from agents.summary_agent import SummaryAgent
from agents.qa_agent import QAAgent
from config import UPLOAD_DIR


class Orchestrator:
    def __init__(self):
        self.reader = ReaderAgent()
        self.search = SearchAgent()
        self.summarizer = SummaryAgent()
        self.qa = QAAgent(search_agent=self.search)
        # doc_id -> chunks, kept in memory for this session so /summarize
        # doesn't need to re-read the PDF from disk
        self._doc_chunks_cache = {}

    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        doc_id = str(uuid.uuid4())[:8]
        save_path = os.path.join(UPLOAD_DIR, f"{doc_id}_{filename}")
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        chunks = self.reader.process(save_path, doc_id)
        if not chunks:
            raise ValueError("No extractable text found in this PDF (it may be a scanned image).")

        self.search.index_chunks(chunks)
        self._doc_chunks_cache[doc_id] = chunks

        return {
            "doc_id": doc_id,
            "filename": filename,
            "num_chunks": len(chunks),
            "num_pages": max(c.page for c in chunks),
        }

    def summarize_document(self, doc_id: str) -> str:
        chunks = self._doc_chunks_cache.get(doc_id)
        if chunks is None:
            raise ValueError("Document not found in this session. Please re-upload.")
        return self.summarizer.summarize(chunks)

    def ask_question(self, question: str, doc_id: str = None) -> dict:
        return self.qa.answer(question, doc_id=doc_id)

    def search_document(self, query: str, doc_id: str = None, top_k: int = 5):
        return self.search.search(query, doc_id=doc_id, top_k=top_k)

    def list_documents(self):
        return self.search.list_documents()
