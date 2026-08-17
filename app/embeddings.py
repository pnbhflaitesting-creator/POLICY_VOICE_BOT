"""Pluggable text embedders for retrieval.

- TfidfEmbedder: pure-Python TF-IDF vectors — no external API, never hangs.
- OpenAIEmbedder / GeminiEmbedder: semantic embeddings (higher quality).

All embedders return L2-normalized vectors so cosine similarity is a dot product.
Interface:
    index(docs: list[str]) -> np.ndarray   # (n_docs, dim); also fits any state
    query(text: str)       -> np.ndarray   # (dim,) in the same space
"""
import math
import re
from typing import List

import numpy as np

from . import config

_TOKEN = re.compile(r"[a-z0-9]+")


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class TfidfEmbedder:
    """Bag-of-words TF-IDF vectors fitted on the corpus. No network calls."""

    def __init__(self):
        self.vocab = {}
        self.idf = None

    @staticmethod
    def _tok(text: str) -> List[str]:
        return _TOKEN.findall(text.lower())

    def index(self, docs: List[str]) -> np.ndarray:
        tokenized = [self._tok(d) for d in docs]
        df = {}
        for toks in tokenized:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        n_docs = max(len(docs), 1)
        self.idf = np.zeros(len(self.vocab))
        for w, i in self.vocab.items():
            self.idf[i] = math.log((1 + n_docs) / (1 + df[w])) + 1.0
        if not docs:
            return np.zeros((0, len(self.vocab)))
        return np.vstack([self._vec(t) for t in tokenized])

    def _vec(self, toks: List[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for w in toks:
            j = self.vocab.get(w)
            if j is not None:
                v[j] += 1.0
        if v.sum() > 0:
            v *= self.idf
            norm = np.linalg.norm(v)
            if norm > 0:
                v /= norm
        return v

    def query(self, text: str) -> np.ndarray:
        return self._vec(self._tok(text))


class OpenAIEmbedder:
    MODEL = "text-embedding-3-small"

    def __init__(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=config.provider_key("openai"),
                              timeout=90.0, max_retries=1)

    def _embed(self, texts: List[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self.MODEL, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=float)

    def index(self, docs: List[str]) -> np.ndarray:
        if not docs:
            return np.zeros((0, 1))
        parts = [self._embed(docs[i:i + 100]) for i in range(0, len(docs), 100)]
        return _l2(np.vstack(parts))

    def query(self, text: str) -> np.ndarray:
        return _l2(self._embed([text]))[0]


class GeminiEmbedder:
    MODEL = "text-embedding-004"

    def __init__(self):
        from google import genai
        self._client = genai.Client(api_key=config.provider_key("gemini"))

    def _embed(self, texts: List[str]) -> np.ndarray:
        resp = self._client.models.embed_content(model=self.MODEL, contents=texts)
        return np.array([e.values for e in resp.embeddings], dtype=float)

    def index(self, docs: List[str]) -> np.ndarray:
        if not docs:
            return np.zeros((0, 1))
        parts = [self._embed(docs[i:i + 100]) for i in range(0, len(docs), 100)]
        return _l2(np.vstack(parts))

    def query(self, text: str) -> np.ndarray:
        return _l2(self._embed([text]))[0]


def get_embedder():
    """Pick an embedder based on POLICY_BOT_EMBEDDINGS (default: tfidf)."""
    mode = config.EMBEDDINGS
    if mode == "auto":
        if config.provider_key("openai"):
            mode = "openai"
        elif config.provider_key("gemini"):
            mode = "gemini"
        else:
            mode = "tfidf"
    if mode == "openai":
        return OpenAIEmbedder(), "openai"
    if mode in ("gemini", "google"):
        return GeminiEmbedder(), "gemini"
    return TfidfEmbedder(), "tfidf"
