from typing import List, Dict, Optional
import os, numpy as np
from chromadb import PersistentClient

DB_DIR = os.getenv("VECTORSTORE_DIR", "data/vectorstore")
COLL_NAME = "legal_cases"

# Tunables (also overridable via .env)
MMR_ENABLE = os.getenv("RETRIEVER_MMR", "1") == "1"
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.5"))  # 1=relevance only, 0=diversity only
MMR_CANDIDATES = int(os.getenv("MMR_CANDIDATES", "20"))  # pool before MMR
PER_CASE_MAX = int(os.getenv("PER_CASE_MAX", "1"))  # per-case cap after MMR (1–2 is typical)

def _get_collection():
    client = PersistentClient(path=DB_DIR)
    return client.get_collection(name=COLL_NAME)

def _mmr(query_emb: np.ndarray, doc_embs: np.ndarray, k: int, lamb: float) -> List[int]:
    """Return indices of selected docs using Maximal Marginal Relevance."""
    # cosine sims
    q = query_emb / (np.linalg.norm(query_emb) + 1e-12)
    D = doc_embs / (np.linalg.norm(doc_embs, axis=1, keepdims=True) + 1e-12)
    sim_to_q = D @ q
    selected, candidates = [], list(range(len(D)))
    # greedy selection
    for _ in range(min(k, len(D))):
        if not selected:
            i = int(np.argmax(sim_to_q))
            selected.append(i); candidates.remove(i); continue
        # diversity term: max sim to any selected
        sel_mat = D[selected]
        diversity = np.max(sel_mat @ D.T, axis=0)
        # MMR score
        mmr_score = lamb * sim_to_q - (1 - lamb) * diversity
        mmr_score[selected] = -1e9
        i = int(np.argmax(mmr_score))
        selected.append(i); candidates.remove(i)
    return selected

def _cap_per_case(items: List[Dict], per_case_max: int) -> List[Dict]:
    if per_case_max <= 0: 
        return items
    out, seen = [], {}
    for ch in items:
        meta = ch.get("metadata") or {}
        key = meta.get("case_name") or meta.get("doc_id") or "unknown"
        seen.setdefault(key, 0)
        if seen[key] < per_case_max:
            out.append(ch)
            seen[key] += 1
    return out

def retrieve(query: str, k: int = 6) -> List[Dict]:
    coll = _get_collection()
    # fetch a wider pool; include embeddings for MMR
    n_pool = max(k, MMR_CANDIDATES) if MMR_ENABLE else k
    res = coll.query(
        query_texts=[query],
        n_results=n_pool,
        include=["documents", "metadatas", "distances", "embeddings"]
    )
    if not res or not res.get("ids") or not res["ids"][0]:
        return []
    docs = []
    for i in range(len(res["ids"][0])):
        docs.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "score": res.get("distances", [[None]])[0][i],
            "embedding": np.array(res["embeddings"][0][i], dtype="float32") if "embeddings" in res else None
        })

    if MMR_ENABLE:
        q_emb = np.array(res["embeddings_query"][0], dtype="float32") if "embeddings_query" in res else None
        # if query embedding not returned, recompute by querying again with "include=['embeddings']" is not supported;
        # Chroma returns query embedding implicitly; if not, fallback to top-k
        if q_emb is not None and all(d["embedding"] is not None for d in docs):
            idxs = _mmr(q_emb, np.stack([d["embedding"] for d in docs]), k, MMR_LAMBDA)
            docs = [docs[i] for i in idxs]
        else:
            docs = docs[:k]
    else:
        docs = docs[:k]

    # Per-case de-dup cap
    docs = _cap_per_case(docs, PER_CASE_MAX)
    # drop embeddings before returning
    for d in docs: d.pop("embedding", None)
    return docs
