"""Paths, API keys and LLM provider settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FOLDERS = ["uploads", "bronze", "silver", "gold", "sttm", "profiles",
           "reports", "traces", "audit", "memory"]
DIRS = {name: DATA / name for name in FOLDERS}
for _d in DIRS.values():
    _d.mkdir(parents=True, exist_ok=True)

SAMPLE_DIR = DATA / "sample"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "offline").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


def get_llm():
    """Return a chat model for the configured provider, or None for offline mode.

    Offline mode (or a missing API key) makes every agent run its tools in a
    fixed order instead of letting an LLM decide - the pipeline still works.
    """
    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).lower()
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(model=GROQ_MODEL, temperature=0)
    if provider == "gemini" and os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
    return None


def llm_mode() -> str:
    return "LLM agents (" + LLM_PROVIDER + ")" if get_llm() else "offline (deterministic tool order)"
