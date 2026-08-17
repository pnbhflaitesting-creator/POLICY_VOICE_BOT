"""Google Gemini provider adapter — multimodal via the google-genai SDK.

Text, images, and PDFs all go in as inline parts; Gemini reads them natively.
"""
import base64
from typing import Dict, List

from .. import config

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai
        from google.genai import types
        key = config.provider_key("gemini")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to .env "
                "(get one at https://aistudio.google.com/apikey)."
            )
        # timeout is in milliseconds
        _client = genai.Client(
            api_key=key, http_options=types.HttpOptions(timeout=90_000))
    return _client


def _final_parts(items: List[Dict], question: str):
    from google.genai import types
    parts = []
    for it in items:
        if it["kind"] == "text":
            parts.append(types.Part.from_text(
                text=f"--- Policy document: {it['filename']} ---\n{it['text']}"))
        else:  # image or pdf
            parts.append(types.Part.from_text(
                text=f"--- Policy {it['kind']}: {it['filename']} ---"))
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(it["b64"]), mime_type=it["media_type"]))
    if not parts:
        parts.append(types.Part.from_text(text="(No policy documents have been loaded yet.)"))
    parts.append(types.Part.from_text(text=f"\nQuestion: {question}"))
    return parts


def answer(question: str, items: List[Dict], history: List[Dict],
           system: str, model: str, max_tokens: int) -> str:
    client = _get_client()
    from google.genai import types

    contents = []
    for turn in history:
        contents.append(types.Content(
            role="user", parts=[types.Part.from_text(text=turn["question"])]))
        contents.append(types.Content(
            role="model", parts=[types.Part.from_text(text=turn["answer"])]))
    contents.append(types.Content(role="user", parts=_final_parts(items, question)))

    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens),
    )
    return (resp.text or "").strip() or "Sorry, I could not generate an answer."
