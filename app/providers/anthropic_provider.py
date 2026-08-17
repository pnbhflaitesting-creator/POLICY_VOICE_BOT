"""Claude (Anthropic) provider adapter — multimodal, with policy prompt caching."""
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


def _content(items: List[Dict], question: str) -> List[Dict]:
    blocks: List[Dict] = []
    for it in items:
        if it["kind"] == "text":
            blocks.append({
                "type": "text",
                "text": f"--- Policy document: {it['filename']} ---\n{it['text']}",
            })
        elif it["kind"] == "image":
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
    if not blocks:
        blocks.append({"type": "text", "text": "(No policy documents have been loaded yet.)"})
    # Cache the large, stable policy prefix so repeated questions are cheap.
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    blocks.append({"type": "text", "text": f"\nQuestion: {question}"})
    return blocks


def answer(question: str, items: List[Dict], history: List[Dict],
           system: str, model: str, max_tokens: int) -> str:
    client = _get_client()
    messages: List[Dict] = []
    for turn in history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": _content(items, question)})

    resp = client.messages.create(
        model=model, max_tokens=max_tokens, system=system, messages=messages,
    )
    parts = [b.text for b in resp.content if b.type == "text"]
    return "\n".join(parts).strip() or "Sorry, I could not generate an answer."
