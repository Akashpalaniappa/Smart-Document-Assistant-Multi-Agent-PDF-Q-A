"""
Reader Agent
------------
Responsibility: turn a raw PDF file into clean, overlapping text chunks
that downstream agents (Search, Summary, Q&A) can work with.

Design note: this agent does NOT call the LLM. Keeping it purely
mechanical (extraction + splitting) makes it fast, deterministic, and
easy to unit test in isolation -- a good talking point in interviews
about separating concerns in a multi-agent system.
"""
import pdfplumber
from dataclasses import dataclass
from typing import List
from config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page: int
    doc_id: str


class ReaderAgent:
    def extract_text_by_page(self, pdf_path: str) -> List[dict]:
        """Returns [{'page': int, 'text': str}, ...] for every page with text."""
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"page": i, "text": text})
        return pages

    def chunk_text(self, text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
        """Simple sliding-window character chunker with overlap."""
        chunks = []
        start = 0
        text = text.replace("\n", " ").strip()
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    def process(self, pdf_path: str, doc_id: str) -> List[Chunk]:
        """
        Full pipeline: extract per-page text, then chunk each page,
        tagging every chunk with its source page number for citations.
        """
        pages = self.extract_text_by_page(pdf_path)
        all_chunks: List[Chunk] = []
        counter = 0
        for page_data in pages:
            page_chunks = self.chunk_text(page_data["text"])
            for c in page_chunks:
                counter += 1
                all_chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}_chunk_{counter}",
                        text=c,
                        page=page_data["page"],
                        doc_id=doc_id,
                    )
                )
        return all_chunks
