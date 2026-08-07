"""
Thin wrapper around the local Ollama server.
Every agent calls through this single function so the LLM backend can be
swapped later (e.g. to a different local model) without touching agent code.
"""
import requests
from config import OLLAMA_HOST, OLLAMA_MODEL


def generate(prompt: str, system: str = "", temperature: float = 0.2) -> str:
    """
    Calls the local Ollama /api/generate endpoint (non-streaming) and
    returns the plain text response.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Could not reach Ollama. Make sure it's running: `ollama serve` "
            f"and that the model is pulled: `ollama pull {OLLAMA_MODEL}`"
        )
