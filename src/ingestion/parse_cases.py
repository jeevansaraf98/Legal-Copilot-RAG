import os, json, glob, hashlib
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("COURTLISTENER_API_KEY")
RAW_DIR = os.getenv("DATA_RAW_DIR", "data/raw")
PROC_DIR = os.getenv("DATA_PROCESSED_DIR", "data/processed")
os.makedirs(PROC_DIR, exist_ok=True)

HEADERS = {"Authorization": f"Token {API_KEY}"} if API_KEY else {}
BASE = "https://www.courtlistener.com"

def _clean_html(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n")

def _chunk(text: str, chunk_chars=900, overlap=150):
    text = (text or "").strip()
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_chars, n)
        chunks.append(text[start:end])
        if end == n: break
        start = end - overlap
    return chunks

def _sha(text: str, extra: str = "") -> str:
    import hashlib
    return hashlib.sha1((text[:1000] + extra).encode("utf-8")).hexdigest()[:16]

def _get_json(url: str):
    if not url:
        return None
    if url.startswith("/"):
        url = urljoin(BASE, url)
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()

def _cluster_meta(opinion: dict, cache: dict):
    """Fetch cluster JSON for nice metadata; cache by URL."""
    cluster_url = opinion.get("cluster")
    if not cluster_url:
        return {}
    if cluster_url not in cache:
        cache[cluster_url] = _get_json(cluster_url) or {}
    cl = cache[cluster_url] or {}
    # fields vary across versions; try multiple keys
    case_name = cl.get("case_name") or cl.get("caseName") or opinion.get("case_name")
    absolute_url = cl.get("absolute_url") or opinion.get("absolute_url")
    date_filed = cl.get("date_filed") or opinion.get("date_filed")
    court_url = cl.get("court") or opinion.get("court")  # often a URL like /api/rest/v3/courts/scotus/
    court_slug = None
    if isinstance(court_url, str):
        court_slug = court_url.strip("/").split("/")[-1]  # scotus, ca9, etc.
    return {
        "case_name": case_name,
        "absolute_url": absolute_url,
        "date_filed": date_filed,
        "court": court_slug,
        "cluster_id": cl.get("id"),
    }

def load_batches():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "cases_batch_*.json")))
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            yield json.load(f)

def main():
    out_jsonl = os.path.join(PROC_DIR, "corpus.jsonl")
    meta_out = os.path.join(PROC_DIR, "docs_meta.json")
    total_docs, total_chunks = 0, 0
    cluster_cache = {}

    with open(out_jsonl, "w", encoding="utf-8") as out:
        for batch in load_batches():
            for rec in batch.get("results", []):
                # text: prefer plain_text; else strip HTML
                text = rec.get("plain_text") or _clean_html(
                    rec.get("html_with_citations") or rec.get("html") or ""
                )
                if not text.strip():
                    continue

                # metadata via cluster
                meta = _cluster_meta(rec, cluster_cache)
                # normalize URL
                url = meta.get("absolute_url")
                if url and url.startswith("/"):
                    meta["absolute_url"] = urljoin(BASE, url)

                # stable ids
                doc_id = str(rec.get("id") or meta.get("cluster_id") or _sha(text, meta.get("case_name") or ""))

                # chunk
                chunks = _chunk(text, chunk_chars=int(os.getenv("CHUNK_SIZE", "900")),
                                overlap=int(os.getenv("CHUNK_OVERLAP", "150")))
                for idx, ch in enumerate(chunks):
                    row = {"id": f"{doc_id}::chunk{idx}", "text": ch, "metadata": {
                        "doc_id": doc_id,
                        "case_name": meta.get("case_name"),
                        "date_filed": meta.get("date_filed"),
                        "court": meta.get("court"),
                        "absolute_url": meta.get("absolute_url"),
                    }}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")

                total_docs += 1
                total_chunks += len(chunks)

    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "total_source_docs": total_docs,
            "total_chunks": total_chunks
        }, f, indent=2)

    print(f"[OK] Wrote {total_chunks} chunks from {total_docs} opinions → {out_jsonl}")
    print(f"[OK] Meta → {meta_out}")

if __name__ == "__main__":
    main()
