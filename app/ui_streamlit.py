# app/ui_streamlit.py
import os
import requests
import streamlit as st
from dotenv import load_dotenv

# local fallback import
def _local_answer(query: str, k: int, temperature: float):
    from src.rag_pipeline import answer_query
    return answer_query(query, k=k, temperature=temperature)

load_dotenv()

st.set_page_config(page_title="Legal Copilot (RAG)", layout="wide")
st.title("⚖️ Legal Copilot — RAG")

# Sidebar controls
st.sidebar.header("Settings")
use_api = st.sidebar.toggle("Use FastAPI backend", value=True)
api_url = st.sidebar.text_input("API URL", os.getenv("API_URL", "http://localhost:8000"))
k = st.sidebar.slider("Top-K chunks", 1, 6, int(os.getenv("RETRIEVAL_K", "3")))
temperature = st.sidebar.slider("LLM temperature", 0.0, 1.0, float(os.getenv("LLM_TEMPERATURE", "0.1")))
st.sidebar.caption("Tip: lower K and temperature for speed + determinism.")

# Prompt box
query = st.text_input("Ask a legal question (the model will only use indexed cases):", "")
ask = st.button("Ask")

# Conversation area
if "history" not in st.session_state:
    st.session_state.history = []

def render_answer(block):
    st.markdown("### Answer")
    st.markdown(block["answer"])

    if block.get("citations"):
        st.markdown("### Sources")
        for c in block["citations"]:
            line = f"[{c['index']}] {c.get('case_name') or 'Unknown'} — {c.get('url') or ''}"
            st.markdown(f"- {line}")

    if block.get("elapsed_ms") is not None:
        st.caption(f"Elapsed: {block['elapsed_ms']:.0f} ms")

    # Expandable: retrieved chunks
    with st.expander("Show retrieved chunks"):
        for c in block.get("citations", []):
            st.write(f"**[{c['index']}] {c.get('case_name') or 'Unknown'}** | Court: {c.get('court') or 'Unknown'} | Date: {c.get('date_filed') or 'Unknown'}")
            st.write(c.get("url") or "")
        st.caption("Chunks shown above correspond to citations [n].")

if ask and query.strip():
    try:
        if use_api:
            resp = requests.post(f"{api_url.rstrip('/')}/query",
                                 json={"query": query, "k": k, "temperature": temperature},
                                 timeout=120)
            resp.raise_for_status()
            data = resp.json()
            st.session_state.history.append(data)
        else:
            res = _local_answer(query, k=k, temperature=temperature)
            # normalize to API-like dict for rendering
            citations = []
            for i, ch in enumerate(res.get("chunks", []), start=1):
                m = ch.get("metadata") or {}
                url = m.get("absolute_url")
                if url and url.startswith("/"):
                    url = "https://www.courtlistener.com" + url
                citations.append({
                    "index": i,
                    "case_name": m.get("case_name"),
                    "url": url,
                    "court": m.get("court"),
                    "date_filed": m.get("date_filed"),
                })
            st.session_state.history.append({"answer": res["answer"], "citations": citations, "elapsed_ms": None})
    except Exception as e:
        st.error(f"Error: {e}")

# Render history (latest on top)
for block in reversed(st.session_state.history[-6:]):
    render_answer(block)
