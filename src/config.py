"""Configuration and Gemini LLM factory.

Centralizes environment variables, default settings, and creation of the
ChatGoogleGenerativeAI client so the rest of the graph stays clean.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load variables from .env into os.environ (does not override existing env vars)
load_dotenv()

DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
DEFAULT_SYSTEM_PROMPT: str = (
    "You are Lumen, a helpful, concise, and friendly AI assistant."
)

# Common Gemini models shown in the Streamlit sidebar dropdown.
# You can always override via GEMINI_MODEL in .env or the custom input in the UI.
AVAILABLE_MODELS: list[str] = list(
    dict.fromkeys([DEFAULT_MODEL, "gemini-2.5-flash", "gemini-2.5-pro"])
)


def has_api_key() -> bool:
    """Return True when a non-placeholder GOOGLE_API_KEY is configured."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    return bool(key) and key != "your_gemini_api_key_here"


def get_api_key() -> str:
    """Return GOOGLE_API_KEY or raise a clear error if missing."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key from https://aistudio.google.com/apikey"
        )
    return key


@lru_cache(maxsize=8)
def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    """Return a cached ChatGoogleGenerativeAI instance.

    Caching avoids rebuilding the HTTP client on every chat turn while still
    letting you switch models or temperatures from the Streamlit sidebar.
    """
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=get_api_key(),
    )
