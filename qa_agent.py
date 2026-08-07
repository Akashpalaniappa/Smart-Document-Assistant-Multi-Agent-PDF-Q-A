"""
Q&A Agent
---------
Responsibility: take a user question, retrieve grounding context via the
Search Agent, and produce an answer strictly from that context using the
local Ollama model. Explicitly instructed to say "not found in document"
rather than hallucinate -- this is the core "grounded Q&A" guarantee.
"""
from agents.search_agent import SearchAgent
from llm_client import generate

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer ONLY using the provided "
    "context excerpts from the user's document. If the answer is not "
    "contained in the context, say clearly that the document does not "
    "contain that information. Always cite the page number(s) your answer "
    "comes from, like (p. 3). Do not use outside knowledge."
)


class QAAgent:
    def __init__(self, search_agent: SearchAgent = None):
        self.search_agent = search_agent or SearchAgent()

    def answer(self, question: str, doc_id: str = None, top_k: int = 4) -> dict:
        hits = self.search_agent.search(question, doc_id=doc_id, top_k=top_k)

        if not hits:
            return {
                "answer": "No relevant content was found in the document for this question.",
                "sources": [],
            }

        context_block = "\n\n".join(
            f"[Excerpt from page {h['page']}]\n{h['text']}" for h in hits
        )

        prompt = (
            f"Context excerpts:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer the question using only the context above, and cite page numbers."
        )

        answer_text = generate(prompt, system=SYSTEM_PROMPT, temperature=0.1)

        return {
            "answer": answer_text,
            "sources": [{"page": h["page"], "score": round(h["score"], 3)} for h in hits],
        }
