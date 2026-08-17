"""Load policy files into provider-neutral items.

A policy can be text, markdown, PDF, or images (photos, charts, graphs). All
supported LLM providers (Claude, OpenAI, Gemini) read these natively, so there
is no separate OCR/parse step — each provider adapter formats these items into
its own message shape.

Item shape:
  text : {"filename", "kind": "text", "text": "..."}
  image: {"filename", "kind": "image", "b64": "...", "media_type": "image/png"}
  pdf  : {"filename", "kind": "pdf",   "b64": "...", "media_type": "application/pdf"}
"""
import base64
import threading
from pathlib import Path
from typing import Dict, List

from . import config

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv"}
IMAGE_EXTS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
PDF_EXTS = {".pdf"}

_lock = threading.Lock()
_items: List[Dict] = []


def _file_to_item(path: Path):
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        return {
            "filename": path.name,
            "kind": "text",
            "text": path.read_text(encoding="utf-8", errors="replace"),
        }
    if ext in IMAGE_EXTS:
        return {
            "filename": path.name,
            "kind": "image",
            "b64": base64.standard_b64encode(path.read_bytes()).decode("utf-8"),
            "media_type": IMAGE_EXTS[ext],
        }
    if ext in PDF_EXTS:
        return {
            "filename": path.name,
            "kind": "pdf",
            "b64": base64.standard_b64encode(path.read_bytes()).decode("utf-8"),
            "media_type": "application/pdf",
        }
    return None


def is_supported(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in TEXT_EXTS or ext in IMAGE_EXTS or ext in PDF_EXTS


def load_policies() -> List[Dict]:
    """(Re)scan the policy directory and rebuild the cached items."""
    config.POLICY_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict] = []
    for path in sorted(config.POLICY_DIR.iterdir()):
        if not path.is_file():
            continue
        item = _file_to_item(path)
        if item is not None:
            items.append(item)
    with _lock:
        _items.clear()
        _items.extend(items)
    return get_docs()


def get_items() -> List[Dict]:
    with _lock:
        return list(_items)


def get_docs() -> List[Dict]:
    """Lightweight list for the UI (no file bytes)."""
    with _lock:
        return [{"filename": i["filename"], "kind": i["kind"]} for i in _items]
