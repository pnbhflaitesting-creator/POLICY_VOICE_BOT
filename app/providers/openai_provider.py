"""OpenAI provider adapter — answers from retrieved context (multimodal)."""
from typing import Dict, List

from .. import config

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = config.provider_key("openai")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to .env "
                "(get one at https://platform.openai.com/api-keys)."
            )
        _client = OpenAI(api_key=key, timeout=90.0, max_retries=1)
    return _client


def _content(context: str, images: List[Dict], question: str) -> List[Dict]:
    parts: List[Dict] = [{
        "type": "text",
        "text": "Relevant policy excerpts:\n\n" + (context or "(none found)"),
    }]
    for it in images:
        if it["kind"] == "image":
            parts.append({"type": "text", "text": f"--- Policy image: {it['filename']} ---"})
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{it['media_type']};base64,{it['b64']}"},
            })
        elif it["kind"] == "pdf":
            parts.append({
                "type": "file",
                "file": {
                    "filename": it["filename"],
                    "file_data": f"data:application/pdf;base64,{it['b64']}",
                },
            })
    parts.append({"type": "text", "text": f"\nQuestion: {question}"})
    return parts


def answer(question: str, context: str, images: List[Dict], history: List[Dict],
           system: str, model: str, max_tokens: int) -> str:
    client = _get_client()
    messages: List[Dict] = [{"role": "system", "content": system}]
    for turn in history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": _content(context, images, question)})

    resp = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip() or \
        "Sorry, I could not generate an answer."
