# ⚖️ Legal Copilot (RAG) — CourtListener + Chroma + Ollama

A **domain-specific Legal Copilot** built on publicly available court opinions from [CourtListener (Free Law Project)](https://www.courtlistener.com/).  
This project demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline for case law research and Q&A.

> **Disclaimer**: This tool is **not legal advice**. It is for **research, educational, and demo purposes only**.


## 🚀 Features

- **Ingests real case opinions** via the CourtListener REST API.  
- **Cleans & enriches metadata** (case name, date, court, canonical URL).  
- **Splits cases into chunks (~900 chars)** and stores them in **ChromaDB** with **MiniLM embeddings**.  
- **Retrieves context with MMR (Maximal Marginal Relevance)** + per-case cap to avoid redundancy.  
- **Generates concise answers** with inline numeric citations `[1..N]` using a local **Ollama model**.  
- **Serves results** through a **FastAPI backend** and a **Streamlit chat UI** with a "Sources" panel**. 


## 📂 Repository Structure

legal-copilot-rag/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example                       # sample env file (copy to .env)
│
├── data/
│   ├── raw/                           # CourtListener JSON batches (ingested)
│   ├── processed/                     # corpus.jsonl + docs_meta.json
│   └── vectorstore/                   # Chroma DB (created by build_index)
│
├── src/
│   ├── ingestion/
│   │   ├── fetch_cases.py             # pulls opinions via CourtListener API
│   │   └── parse_cases.py             # cleans text + enriches metadata + chunks
│   ├── embeddings/
│   │   └── build_index.py             # builds Chroma index from corpus.jsonl
│   ├── retriever/
│   │   └── retriever.py               # MMR + per-case de-dup retrieval
│   ├── generator/
│   │   └── llm_interface.py           # local LLM via Ollama (default)
│   ├── rag_pipeline.py                # prompt, post-processing, orchestration
│   
│
├── app/
   ├── api.py                         # FastAPI backend (/health, /query)
   └── ui_streamlit.py                # Streamlit chat UI


## ⚡ Quickstart

### 0) Prerequisites
- **Python** 3.9+ (3.11 recommended)  
- **[Ollama](https://ollama.com/)** installed locally  
  - Pull a model:
    ```bash
    ollama pull qwen2.5:1.5b-instruct   # fast & steady
    # alternatives:
    ollama pull phi3:mini
    ollama pull llama3.2:1b
    ```
- **CourtListener API key** (free from Free Law Project)  

---

### 1) Setup

```bash
git clone <your-repo-url> legal-copilot-rag
cd legal-copilot-rag
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # edit .env and add your values
```


### 2) Ingest (pull raw opinions)

# Set COURTLISTENER_API_KEY inside .env first
```bash
python src/ingestion/fetch_cases.py     # saves data/raw/cases_batch_*.json
```

### 3) Preprocess (clean + enrich + chunk)
```bash
python src/ingestion/parse_cases.py     # writes data/processed/corpus.jsonl
```

### 4) Embed & index (Chroma)
```bash
python src/embeddings/build_index.py    # builds data/vectorstore/
```

### 5) Run API & UI (two terminals)


Terminal A — API
```bash
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
```

Terminal B — UI
```bash
streamlit run app/ui_streamlit.py --server.port 8501
```


## 🏗️ How It Works (Architecture)

CourtListener API ──► raw JSON (opinions)
        │
        ▼
parse_cases.py        # plain text + cluster metadata (case_name, date, court, URL)
        │
        ▼
corpus.jsonl          # chunked docs (~900 chars, with metadata)
        │
        ▼
build_index.py        # embeddings (MiniLM) → Chroma (persistent)
        │
        ▼
retriever.py          # Chroma query → MMR rerank + per-case cap
        │
        ▼
rag_pipeline.py       # prompt build + post-process citations; calls Ollama LLM
        │
   ┌────┴────┐
   ▼         ▼
FastAPI     Streamlit UI



## 🖥️ CLI Smoke Tests

Ask a question straight from the CLI (no UI):
```bash
python run_rag.py "When may the court accept a Rule 41(a)(1)(A) stipulation dismissing FLSA claims without prejudice?"
```
You’ll see an ANSWER and a DEBUG block listing the top retrieved chunks.