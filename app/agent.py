"""Answer questions from the policy using the configured LLM provider."""
from typing import Dict, List

from . import config, policy, providers


def answer(question: str, history: List[Dict]) -> str:
    """Answer a question from the policy, using recent history for context."""
    provider_answer = providers.get_provider(config.PROVIDER)
    items = policy.get_items()
    return provider_answer(
        question=question,
        items=items,
        history=history,
        system=config.SYSTEM_PROMPT,
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
    )
