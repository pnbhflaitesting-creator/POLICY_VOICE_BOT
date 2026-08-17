"""Extract text from policy items and split it into overlapping chunks."""
import base64
import io
import re
from typing import Dict, List


def extract_text(item: Dict) -> str:
    """Return the plain text of a policy item ('' for images / scanned PDFs)."""
    if item["kind"] == "text":
        return item.get("text", "")
    if item["kind"] == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(base64.b64decode(item["b64"])))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            return ""
    return ""  # images have no extractable text


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> List[str]:
    """Split text into ~`size`-char chunks on paragraph boundaries, with overlap."""
    text = (text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paras:
        if len(cur) + len(p) + 2 <= size:
            cur = (cur + "\n\n" + p).strip()
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if len(p) <= size:
            cur = p
        else:  # a single huge paragraph — split by words
            buf = ""
            for w in p.split():
                if len(buf) + len(w) + 1 <= size:
                    buf = (buf + " " + w).strip()
                else:
                    chunks.append(buf)
                    buf = w
            cur = buf
    if cur:
        chunks.append(cur)

    if overlap > 0 and len(chunks) > 1:
        out = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            out.append(tail + "\n" + chunks[i])
        chunks = out
    return chunks
