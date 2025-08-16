import os
import requests
from typing import List, Dict
from dotenv import load_dotenv

# Load .env so env vars are available even when this module is imported directly
load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()


class _BaseLLM:
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        raise NotImplementedError


# ---------- Ollama (fast local, no API key) ----------
class OllamaChat(_BaseLLM):
    def __init__(self):
        self.base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        options = {
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0.1")),
            "num_predict": int(os.getenv("LLM_MAX_NEW_TOKENS", "192")),
            "top_p": float(os.getenv("LLM_TOP_P", "0.9")),
        }
        try:
            r = requests.post(
                f"{self.base}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False, "options": options},
                timeout=600,
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as e:
            # Graceful fallback message (won't crash your run)
            return f"[Ollama error] {e}\n\n(If the server isn’t running, start it and/or pull the model.)"


# ---------- Fallback (no real generation) ----------
class EchoLLM(_BaseLLM):
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        return "[EchoLLM fallback]\n\n" + messages[-1]["content"][:1200]


def get_llm() -> _BaseLLM:
    if PROVIDER == "ollama":
        return OllamaChat()
    return EchoLLM()
