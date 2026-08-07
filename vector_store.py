"""
Vector store wrapper around ChromaDB with a local sentence-transformers
embedding function. This is the shared memory that the Search Agent
writes to and reads from -- fully local, no API costs.
"""
import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks):
        """chunks: list of agents.reader_agent.Chunk"""
        if not chunks:
            return
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"page": c.page, "doc_id": c.doc_id} for c in chunks],
        )

    def query(self, query_text: str, top_k: int, doc_id: str = None):
        where = {"doc_id": doc_id} if doc_id else None
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where,
        )
        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({"text": doc, "page": meta.get("page"), "doc_id": meta.get("doc_id"), "score": 1 - dist})
        return hits

    def delete_doc(self, doc_id: str):
        self.collection.delete(where={"doc_id": doc_id})

    def list_docs(self):
        data = self.collection.get()
        doc_ids = set(m["doc_id"] for m in data.get("metadatas", []) if m)
        return sorted(doc_ids)
