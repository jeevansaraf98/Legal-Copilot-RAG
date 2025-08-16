import os, re
from typing import Dict, Any, List
from dotenv import load_dotenv
from src.retriever.retriever import retrieve
from src.generator.llm_interface import get_llm

load_dotenv()

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))
EXCERPT_CHARS = int(os.getenv("EXCERPT_CHARS", "900"))

SYSTEM_PROMPT = (
    "You are a cautious legal research assistant. Use ONLY the provided CONTEXT to answer. "
    "Cite sources inline as [1], [2] matching the DOC numbers. Do NOT provide legal advice."
)

def _format_context(chunks: List[Dict]) -> str:
    lines = []
    for i, ch in enumerate(chunks, start=1):
        m = ch.get("metadata") or {}
        url = m.get("absolute_url")
        excerpt = (ch.get("text") or "").strip()
        if len(excerpt) > EXCERPT_CHARS:
            excerpt = excerpt[:EXCERPT_CHARS] + " …"
        lines.append(
            f"[DOC {i}]\n"
            f"Case: {m.get('case_name') or 'Unknown'} | Court: {m.get('court') or 'Unknown'} | Date: {m.get('date_filed') or 'Unknown'}\n"
            f"URL: {url}\n"
            f"Excerpt:\n{excerpt}\n"
        )
    return "\n".join(lines)

def _sources_from_chunks(chunks: List[Dict]) -> str:
    seen = set()
    lines = []
    for i, ch in enumerate(chunks, start=1):
        m = ch.get("metadata") or {}
        name = m.get("case_name") or "Unknown case"
        url = m.get("absolute_url") or ""
        key = (name, url)
        if key in seen:  # de-dup
            continue
        seen.add(key)
        lines.append(f"[{i}] {name} — {url}")
    return "\n".join(lines)

def build_prompt(query: str, retrieved: List[Dict]) -> List[Dict[str, str]]:
    n = len(retrieved)
    context = _format_context(retrieved)
    user_msg = (
        f"QUESTION:\n{query}\n\n"
        f"CONTEXT (numbered):\n{context}\n\n"
        f"Instructions:\n"
        f"- Use ONLY this context.\n"
        f"- Use inline citations ONLY from [1..{n}]. "
        f"If there is only one document, use only [1]. "
        f"Do not write 'DOC 1'.\n"
        f"- If the answer is not in the context, say so."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

def _strip_model_sources(text: str) -> str:
    # remove any model-made 'Sources:' section to avoid conflicts
    m = re.search(r"\n+Sources\s*:.*$", text, flags=re.IGNORECASE | re.DOTALL)
    return text[:m.start()] if m else text

# --- in src/rag_pipeline.py ---
def answer_query(query: str, k: int = None, temperature: float = 0.1) -> Dict[str, Any]:
    k = k or RETRIEVAL_K
    chunks = retrieve(query, k=k)
    if not chunks:
        return {"answer": "No results found in the index. Try re-indexing or broadening the query.", "chunks": []}

    messages = build_prompt(query, chunks)
    llm = get_llm()
    model_text = llm.generate(messages, temperature=temperature).strip()

    import re

    def _cap_citations_to_doc_count(text: str, n_docs: int) -> str:
    # Turn (DOC 1) -> [1]
        text = re.sub(r'\(?\bDOC\s*(\d+)\)?', r'[\1]', text, flags=re.IGNORECASE)
    # Drop any [number] where number > n_docs or < 1
        def repl(m):
            num = int(m.group(1))
            return f'[{num}]' if 1 <= num <= n_docs else ''
        text = re.sub(r'\[(\d+)\]', repl, text)
    # Remove stray bracketed tokens like [n], [see], [2022]
        text = re.sub(r'\[(?!\d+\])[^]]+\]', '', text)
    # Clean spaces
        return re.sub(r'\s{2,}', ' ', text).strip()

    model_text = _cap_citations_to_doc_count(model_text, len(chunks))


    def _normalize_citations(text: str) -> str:
    # Turn any 'DOC 1' or '(DOC 1)' into [1]
        text = re.sub(r'\(?\bDOC\s*(\d+)\)?', r'[\1]', text, flags=re.IGNORECASE)
    # Remove bracketed tokens that are NOT numeric citations, e.g., [n], [see], [2022]
        text = re.sub(r'\[(?!\d+\])[^]]+\]', '', text)
    # Clean extra spaces
        text = re.sub(r'\s{2,}', ' ', text).strip()
        return text

    model_text = _normalize_citations(model_text)
    

    # keep this to remove any model-made “Sources:” blocks
    model_text = _strip_model_sources(model_text)

    # ⬇️ Return just the answer text; NO concatenated sources here
    return {"answer": model_text, "chunks": chunks}

