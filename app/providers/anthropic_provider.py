"""Claude (Anthropic) provider adapter — answers from retrieved context."""
from typing import Dict, List

from .. import config

_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        key = config.provider_key("anthropic")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env "
                "(get one at https://console.anthropic.com/)."
            )
        _client = anthropic.Anthropic(api_key=key, timeout=90.0, max_retries=1)
    return _client


def _content(context: str, images: List[Dict], question: str) -> List[Dict]:
    blocks: List[Dict] = [{
        "type": "text",
        "text": "Relevant policy excerpts:\n\n" + (context or "(none found)"),
    }]
    for it in images:
        if it["kind"] == "image":
            blocks.append({"type": "text", "text": f"--- Policy image: {it['filename']} ---"})
            blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": it["media_type"], "data": it["b64"]},
            })
        elif it["kind"] == "pdf":
            blocks.append({
                "type": "document",
                "source": {"type": "base64", "media_type": it["media_type"], "data": it["b64"]},
                "title": it["filename"],
            })
    blocks.append({"type": "text", "text": f"\nQuestion: {question}"})
    return blocks


def answer(question: str, context: str, images: List[Dict], history: List[Dict],
           system: str, model: str, max_tokens: int) -> str:
    client = _get_client()
    messages: List[Dict] = []
    for turn in history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": _content(context, images, question)})

    resp = client.messages.create(
        model=model, max_tokens=max_tokens, system=system, messages=messages,
    )
    parts = [b.text for b in resp.content if b.type == "text"]
    return "\n".join(parts).strip() or "Sorry, I could not generate an answer."
