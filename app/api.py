# app/api.py
import os, time
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.rag_pipeline import answer_query

load_dotenv()

app = FastAPI(title="Legal Copilot RAG API", version="1.0.0")

# Enable CORS for local dev tools (Streamlit, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = None
    temperature: Optional[float] = 0.1

class Citation(BaseModel):
    index: int
    case_name: Optional[str] = None
    url: Optional[str] = None
    court: Optional[str] = None
    date_filed: Optional[str] = None
    chunk_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    elapsed_ms: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    t0 = time.monotonic()
    res = answer_query(req.query, k=req.k, temperature=req.temperature or 0.1)
    # Build structured citations from returned chunks
    citations: List[Citation] = []
    for i, ch in enumerate(res.get("chunks", []), start=1):
        m = ch.get("metadata") or {}
        url = m.get("absolute_url")
        if url and isinstance(url, str) and url.startswith("/"):
            url = "https://www.courtlistener.com" + url
        citations.append(Citation(
            index=i,
            case_name=m.get("case_name"),
            url=url,
            court=m.get("court"),
            date_filed=m.get("date_filed"),
            chunk_id=ch.get("id"),
        ))
    elapsed = (time.monotonic() - t0) * 1000.0
    return QueryResponse(answer=res["answer"], citations=citations, elapsed_ms=elapsed)

# Run (dev): uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
