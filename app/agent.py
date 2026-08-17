"""Answer questions using retrieval (RAG) + the configured LLM provider."""
from typing import Dict, List, Tuple

from . import config, providers, retriever


def _build_context(chunks: List[Dict]) -> str:
    if not chunks:
        return ""
    return "\n\n".join(
        f"[From {c['source']}]\n{c['text']}" for c in chunks
    )


def answer(question: str, history: List[Dict]) -> str:
    """Retrieve relevant policy chunks, then ask the provider using only those."""
    chunks, images = retriever.search(question, config.TOP_K)
    context = _build_context(chunks)
    provider_answer = providers.get_provider(config.PROVIDER)
    return provider_answer(
        question=question,
        context=context,
        images=images,
        history=history,
        system=config.SYSTEM_PROMPT,
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
    )
