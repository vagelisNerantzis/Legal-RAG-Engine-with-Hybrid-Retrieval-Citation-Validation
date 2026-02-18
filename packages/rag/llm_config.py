"""
llm_config.py
─────────────
Provider-agnostic LLM factory.

Reads LLM_PROVIDER from environment and returns the appropriate
LangChain chat model instance.

Supported providers:
  - openai     (default) → gpt-4o-mini
  - anthropic            → claude-sonnet-4-5-20250929
  - ollama               → local model (e.g. llama3.2)

Usage:
    from packages.rag.llm_config import get_llm
    llm = get_llm()
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=1)
def get_llm() -> Any:
    """Return a configured LangChain chat model instance."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL")

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or "gpt-4o-mini",
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model or "claude-sonnet-4-5-20250929",
            temperature=0,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )

    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(
            model=model or "llama3.2",
            base_url=base_url,
            temperature=0,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER='{provider}'. "
            "Valid options: openai, anthropic, ollama"
        )


def get_model_id() -> str:
    """Return a human-readable model identifier for audit logging."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "")
    defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-sonnet-4-5-20250929",
        "ollama": "llama3.2",
    }
    return f"{provider}/{model or defaults.get(provider, 'unknown')}"
