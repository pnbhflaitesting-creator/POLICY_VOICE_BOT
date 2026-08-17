"""Load policy files and turn them into Claude content blocks.

A policy can be text, markdown, PDF, or images (photos, charts, graphs).
Claude reads all of these natively, so there is no separate OCR/parse step.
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
# Cached content blocks + a description of what is loaded.
_blocks: List[Dict] = []
_docs: List[Dict] = []


def _file_to_block(path: Path):
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        text = path.read_text(encoding="utf-8", errors="replace")
        block = {
            "type": "text",
            "text": f"--- Policy document: {path.name} ---\n{text}",
        }
        return block, {"filename": path.name, "kind": "text"}
    if ext in IMAGE_EXTS:
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": IMAGE_EXTS[ext],
                "data": data,
            },
        }
        return block, {"filename": path.name, "kind": "image"}
    if ext in PDF_EXTS:
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        block = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": data,
            },
            "title": path.name,
        }
        return block, {"filename": path.name, "kind": "pdf"}
    return None, None


def is_supported(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in TEXT_EXTS or ext in IMAGE_EXTS or ext in PDF_EXTS


def load_policies() -> List[Dict]:
    """(Re)scan the policy directory and rebuild the cached content blocks."""
    config.POLICY_DIR.mkdir(parents=True, exist_ok=True)
    blocks: List[Dict] = []
    docs: List[Dict] = []
    for path in sorted(config.POLICY_DIR.iterdir()):
        if not path.is_file():
            continue
        block, meta = _file_to_block(path)
        if block is not None:
            # Label images/PDFs with a leading text block so Claude knows the source.
            if meta["kind"] in ("image", "pdf"):
                blocks.append({
                    "type": "text",
                    "text": f"--- Policy document ({meta['kind']}): {path.name} ---",
                })
            blocks.append(block)
            docs.append(meta)
    with _lock:
        _blocks.clear()
        _blocks.extend(blocks)
        _docs.clear()
        _docs.extend(docs)
    return docs


def get_blocks() -> List[Dict]:
    with _lock:
        return list(_blocks)


def get_docs() -> List[Dict]:
    with _lock:
        return list(_docs)
