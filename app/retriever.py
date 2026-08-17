"""In-memory vector index over policy chunks + top-K retrieval.

Built once when policies load/upload (the expensive step), then each question
only embeds the query and does a cheap cosine search — so the per-request LLM
call receives a small, relevant context instead of the whole policy.
"""
import threading
from typing import Dict, List, Tuple

import numpy as np

from . import chunking, config, embeddings

_lock = threading.Lock()
_chunks: List[Dict] = []      # [{"source", "text"}]
_images: List[Dict] = []      # image / scanned-pdf items, always included
_matrix = None                # (n_chunks, dim) normalized
_embedder = None
_mode = "tfidf"


def build(items: List[Dict]) -> Dict:
    """(Re)build the index from policy items. Returns a small status summary."""
    global _chunks, _images, _matrix, _embedder, _mode
    chunks: List[Dict] = []
    images: List[Dict] = []
    for it in items:
        if it["kind"] == "image":
            images.append(it)
            continue
        text = chunking.extract_text(it)
        if not text.strip():
            if it["kind"] == "pdf":  # scanned/no-text PDF → send it as-is
                images.append(it)
            continue
        for c in chunking.chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            chunks.append({"source": it["filename"], "text": c})

    embedder, mode = embeddings.get_embedder()
    matrix = embedder.index([c["text"] for c in chunks]) if chunks else None

    with _lock:
        _chunks, _images, _matrix, _embedder, _mode = chunks, images, matrix, embedder, mode

    return {"chunks": len(chunks), "always_included": len(images), "embeddings": mode}


def status() -> Dict:
    with _lock:
        return {"chunks": len(_chunks), "always_included": len(_images), "embeddings": _mode}


def search(question: str, k: int) -> Tuple[List[Dict], List[Dict]]:
    """Return (top-k relevant chunks, images-to-include)."""
    with _lock:
        chunks, images, matrix, embedder = _chunks, _images, _matrix, _embedder
    if not chunks or matrix is None or embedder is None:
        return [], images
    qv = embedder.query(question)
    sims = matrix @ qv
    top = np.argsort(-sims)[:k]
    return [chunks[i] for i in top], images
