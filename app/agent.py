"""Claude-powered answering over the loaded policy documents."""
import copy
from typing import Dict, List

import anthropic

from . import config, policy

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not config.ANTHROPIC_API_KEY:
            # The SDK also picks up ANTHROPIC_API_KEY from the environment; this
            # gives a clearer error if it is genuinely missing.
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add "
                "your key from https://console.anthropic.com/"
            )
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _client


def _policy_content(question: str) -> List[Dict]:
    """Build the user-turn content: policy documents (cached) + the question."""
    blocks = copy.deepcopy(policy.get_blocks())
    if not blocks:
        blocks = [{
            "type": "text",
            "text": "(No policy documents have been loaded yet.)",
        }]
    # Cache the (large, stable) policy prefix so repeated questions are cheap.
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    blocks.append({
        "type": "text",
        "text": f"\nQuestion: {question}",
    })
    return blocks


def answer(question: str, history: List[Dict]) -> str:
    """Answer a question from the policy, using recent history for context."""
    client = _get_client()

    messages: List[Dict] = []
    for turn in history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": _policy_content(question)})

    response = client.messages.create(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        system=config.SYSTEM_PROMPT,
        messages=messages,
    )

    parts = [b.text for b in response.content if b.type == "text"]
    return "\n".join(parts).strip() or "Sorry, I could not generate an answer."
