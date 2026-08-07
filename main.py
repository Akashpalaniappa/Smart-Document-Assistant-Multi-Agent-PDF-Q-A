"""
FastAPI backend for the Smart Document Assistant.

Run with:
    uvicorn main:app --reload --port 8000

Endpoints:
    POST /upload        -> upload a PDF, returns doc_id
    POST /summarize      -> summarize a document by doc_id
    POST /ask             -> ask a grounded question
    POST /search           -> raw semantic search (debug/demo endpoint)
    GET  /documents         -> list indexed documents
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from orchestrator import Orchestrator

app = FastAPI(title="Smart Document Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = Orchestrator()


class AskRequest(BaseModel):
    question: str
    doc_id: Optional[str] = None


class SummarizeRequest(BaseModel):
    doc_id: str


class SearchRequest(BaseModel):
    query: str
    doc_id: Optional[str] = None
    top_k: int = 5


@app.get("/")
def root():
    return {"status": "ok", "service": "Smart Document Assistant"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    try:
        content = await file.read()
        result = orchestrator.upload_document(content, file.filename)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    try:
        summary = orchestrator.summarize_document(req.doc_id)
        return {"doc_id": req.doc_id, "summary": summary}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = orchestrator.ask_question(req.question, doc_id=req.doc_id)
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/search")
def search(req: SearchRequest):
    results = orchestrator.search_document(req.query, doc_id=req.doc_id, top_k=req.top_k)
    return {"query": req.query, "results": results}


@app.get("/documents")
def list_documents():
    return {"documents": orchestrator.list_documents()}
