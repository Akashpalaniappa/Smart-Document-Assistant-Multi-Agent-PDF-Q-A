"""
Summary Agent
-------------
Responsibility: produce a document-level summary from the chunks
produced by the Reader Agent. Uses a map-reduce strategy so it scales
to documents longer than the LLM's context window:

  1. MAP    -> summarize each batch of chunks independently
  2. REDUCE -> summarize the summaries into one final summary

This is a standard pattern worth mentioning in interviews when asked
"how would you summarize a 200-page PDF with an 8B local model".
"""
from typing import List
from agents.reader_agent import Chunk
from llm_client import generate
from config import SUMMARY_CHUNK_BATCH

MAP_SYSTEM = "You summarize excerpts from a document concisely and factually, in 3-5 bullet points."
REDUCE_SYSTEM = (
    "You combine several partial summaries of the same document into one "
    "coherent, well-structured final summary with a short overview paragraph "
    "followed by key points as bullets. Do not add information not present "
    "in the partial summaries."
)


class SummaryAgent:
    def _batch(self, chunks: List[Chunk], size: int):
        for i in range(0, len(chunks), size):
            yield chunks[i:i + size]

    def summarize(self, chunks: List[Chunk]) -> str:
        if not chunks:
            return "No text could be extracted from this document."

        # ---- MAP step ----
        partial_summaries = []
        for batch in self._batch(chunks, SUMMARY_CHUNK_BATCH):
            batch_text = "\n\n".join(c.text for c in batch)
            prompt = f"Summarize the following excerpt:\n\n{batch_text}"
            summary = generate(prompt, system=MAP_SYSTEM, temperature=0.2)
            partial_summaries.append(summary)

        # Single batch was enough -- no reduce step needed
        if len(partial_summaries) == 1:
            return partial_summaries[0]

        # ---- REDUCE step ----
        combined = "\n\n".join(f"Partial summary {i+1}:\n{s}" for i, s in enumerate(partial_summaries))
        final_prompt = f"Combine these partial summaries into one final document summary:\n\n{combined}"
        final_summary = generate(final_prompt, system=REDUCE_SYSTEM, temperature=0.2)
        return final_summary
