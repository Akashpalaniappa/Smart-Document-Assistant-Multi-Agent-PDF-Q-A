"""
Search Agent
------------
Responsibility: own the vector index. Indexes chunks produced by the
Reader Agent and performs semantic retrieval for the Q&A Agent.

This agent is the only one that talks to ChromaDB directly -- other
agents go through it, which keeps the vector store implementation
swappable (e.g. FAISS instead of Chroma) without touching QA/Summary code.
"""
from typing import List
from vector_store import VectorStore
from agents.reader_agent import Chunk
from config import TOP_K


class SearchAgent:
    def __init__(self):
        self.store = VectorStore()

    def index_chunks(self, chunks: List[Chunk]):
        self.store.add_chunks(chunks)

    def search(self, query: str, doc_id: str = None, top_k: int = TOP_K):
        return self.store.query(query, top_k=top_k, doc_id=doc_id)

    def list_documents(self):
        return self.store.list_docs()

    def remove_document(self, doc_id: str):
        self.store.delete_doc(doc_id)
