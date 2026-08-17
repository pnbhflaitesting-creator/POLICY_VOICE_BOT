"""LLM provider adapters.

Each adapter exposes:  answer(question, items, history, system, model, max_tokens) -> str

Providers are imported lazily by name so that a missing SDK for an unused
provider never breaks the app.
"""
from typing import Callable, Dict, List

Item = Dict
Turn = Dict  # {"question": str, "answer": str}


def get_provider(name: str) -> Callable:
    name = (name or "").lower()
    if name == "anthropic":
        from . import anthropic_provider
        return anthropic_provider.answer
    if name == "openai":
        from . import openai_provider
        return openai_provider.answer
    if name in ("gemini", "google"):
        from . import gemini_provider
        return gemini_provider.answer
    raise RuntimeError(
        f"Unknown provider '{name}'. Set POLICY_BOT_PROVIDER to "
        "'anthropic', 'openai', or 'gemini'."
    )
