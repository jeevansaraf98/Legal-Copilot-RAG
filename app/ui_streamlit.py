import os
import uuid
import requests
from datetime import datetime
from typing import Dict, Any, List, Optional

import streamlit as st
from dotenv import load_dotenv

# Local fallback (when not using API)
def _local_answer(query: str, k: int, temperature: float):
    from src.rag_pipeline import answer_query
    return answer_query(query, k=k, temperature=temperature)

load_dotenv()

# ----------------------------- Helpers -----------------------------

def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except Exception:
        return default

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except Exception:
        return default

def new_chat(name: Optional[str] = None) -> str:
    """Create a new chat and return its id."""
    chat_id = str(uuid.uuid4())
    if "chats" not in st.session_state:
        st.session_state.chats = {}
    st.session_state.chats[chat_id] = {
        "name": name or "New chat",
        "created": datetime.utcnow().isoformat() + "Z",
        "messages": []  # each: {role: "user"/"assistant", content: str, citations?: list, elapsed_ms?: float}
    }
    st.session_state.current_chat_id = chat_id
    return chat_id

def get_current_chat() -> Dict[str, Any]:
    if "chats" not in st.session_state or not st.session_state.chats:
        new_chat("New chat")
    if "current_chat_id" not in st.session_state or st.session_state.current_chat_id not in st.session_state.chats:
        # pick any existing chat
        st.session_state.current_chat_id = list(st.session_state.chats.keys())[0]
    return st.session_state.chats[st.session_state.current_chat_id]

def render_sources(citations: List[Dict[str, Any]]):
    if not citations:
        return
    st.markdown("**Sources**")
    for c in citations:
        label = f"[{c.get('index')}] {c.get('case_name') or 'Unknown'}"
        url = c.get("url") or ""
        st.markdown(f"- {label}" + (f" — {url}" if url else ""))

def ask_backend(query: str, use_api: bool, api_url: str, k: int, temperature: float) -> Dict[str, Any]:
    if use_api:
        resp = requests.post(
            f"{api_url.rstrip('/')}/query",
            json={"query": query, "k": k, "temperature": temperature},
            timeout=120
        )
        resp.raise_for_status()
        return resp.json()
    # Local pipeline fallback
    res = _local_answer(query, k=k, temperature=temperature)
    citations = []
    for i, ch in enumerate(res.get("chunks", []), start=1):
        m = ch.get("metadata") or {}
        url = m.get("absolute_url")
        if isinstance(url, str) and url.startswith("/"):
            url = "https://www.courtlistener.com" + url
        citations.append({
            "index": i,
            "case_name": m.get("case_name"),
            "url": url,
            "court": m.get("court"),
            "date_filed": m.get("date_filed"),
        })
    return {"answer": res["answer"], "citations": citations, "elapsed_ms": None}

# ----------------------------- UI -----------------------------

st.set_page_config(page_title="Legal Copilot (RAG)", page_icon="⚖️", layout="wide")

# Minimal CSS polish
st.markdown(
    """
    <style>
    .small { font-size: 0.85rem; color: #666; }
    .sidebar-title { font-weight: 600; margin-top: 0.5rem; }
    .chat-name-input { width: 100%; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("⚖️ Legal Copilot — RAG ")

# Initialize chat state
if "chats" not in st.session_state:
    new_chat("Welcome")

chat = get_current_chat()

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("### Conversations")
    if st.button("➕ New chat", use_container_width=True):
        new_chat("New chat")
        st.rerun()

    # List chats
    if st.session_state.chats:
        # radio with chat titles
        chat_ids = list(st.session_state.chats.keys())
        options = []
        for cid in chat_ids:
            name = st.session_state.chats[cid]["name"]
            if not name or name == "New chat":
                # derive from first user message if available
                msgs = st.session_state.chats[cid]["messages"]
                if msgs:
                    for m in msgs:
                        if m.get("role") == "user" and m.get("content"):
                            name = (m["content"][:30] + "…") if len(m["content"]) > 30 else m["content"]
                            break
            options.append(name or "New chat")
        idx = chat_ids.index(st.session_state.current_chat_id)
        sel = st.radio(
            label="",
            options=list(range(len(chat_ids))),
            index=idx,
            format_func=lambda i: options[i],
            label_visibility="collapsed"
        )
        st.session_state.current_chat_id = chat_ids[sel]
        chat = get_current_chat()

        # rename & delete current chat
        st.text_input("Rename chat", value=chat["name"], key="rename_chat_input")
        if st.session_state.rename_chat_input != chat["name"]:
            chat["name"] = st.session_state.rename_chat_input

        cols = st.columns(2)
        with cols[0]:
            if st.button("🧹 Clear chat", use_container_width=True):
                chat["messages"] = []
                st.rerun()
        with cols[1]:
            if st.button("🗑️ Delete chat", type="secondary", use_container_width=True):
                cid = st.session_state.current_chat_id
                st.session_state.chats.pop(cid, None)
                if not st.session_state.chats:
                    new_chat("New chat")
                st.rerun()

    st.markdown("---")
    st.markdown("### Settings")

    use_api = st.toggle("Use FastAPI backend", value=True)
    api_url = st.text_input("API URL", os.getenv("API_URL", "http://localhost:8000"))

    k_default = _env_int("RETRIEVAL_K", 3)
    k = st.slider("Top-K chunks", 1, 6, k_default)
    temperature = st.slider("LLM temperature", 0.0, 1.0, _env_float("LLM_TEMPERATURE", 0.1))
    st.caption("Tip: lower K & temperature for speed and determinism.")

# ----------------------------- Message History -----------------------------

# Replay conversation
for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("role") == "assistant" and msg.get("citations"):
            render_sources(msg["citations"])
        if msg.get("elapsed_ms") is not None:
            st.markdown(f"<span class='small'>Elapsed: {msg['elapsed_ms']:.0f} ms</span>", unsafe_allow_html=True)

# ----------------------------- Chat Input -----------------------------

prompt = st.chat_input("Ask a legal question (answers will use only the indexed cases)")

if prompt:
    # 1) append user message
    chat["messages"].append({"role": "user", "content": prompt})

    # 2) call backend
    try:
        data = ask_backend(prompt, use_api=use_api, api_url=api_url, k=k, temperature=temperature)
        answer = data.get("answer", "").strip() or "_No answer returned._"
        citations = data.get("citations", [])
        elapsed = data.get("elapsed_ms")

        # 3) append assistant message
        chat["messages"].append({
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "elapsed_ms": elapsed
        })

    except Exception as e:
        chat["messages"].append({
            "role": "assistant",
            "content": f"Error: {e}",
            "citations": [],
            "elapsed_ms": None
        })

    # 4) Persist & refresh UI
    st.session_state.chats[st.session_state.current_chat_id] = chat
    st.rerun()
