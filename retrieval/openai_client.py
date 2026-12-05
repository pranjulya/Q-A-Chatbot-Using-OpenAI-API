"""Shared OpenAI client construction and model settings.

Both the CLI and the Streamlit app build their clients here, so a missing or
placeholder ``OPENAI_API_KEY`` produces one clear message instead of an SDK
traceback.
"""
from __future__ import annotations

import os

from openai import OpenAI

DEFAULT_CHAT_MODEL = "gpt-6-luna"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# Value shipped in configs/settings.example.env.
_PLACEHOLDER_KEY = "sk-your-key"


class MissingApiKeyError(RuntimeError):
    """Raised when OPENAI_API_KEY is unset, empty, or still the example placeholder."""


def default_chat_model() -> str:
    """Chat model from the CHAT_MODEL env var (e.g. set in .env), else the default."""
    return os.getenv("CHAT_MODEL", "").strip() or DEFAULT_CHAT_MODEL


def default_embedding_model() -> str:
    """Embedding model from the EMBEDDING_MODEL env var, else the default."""
    return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == _PLACEHOLDER_KEY:
        raise MissingApiKeyError(
            "OPENAI_API_KEY is not set. Copy configs/settings.example.env to .env, "
            "replace the placeholder with your key from "
            "https://platform.openai.com/api-keys, and try again."
        )
    return OpenAI(api_key=api_key)
