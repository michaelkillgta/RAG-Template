"""Dense embedding backends: hashed offline vectors or BGE-M3."""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from retrieval.tokenize import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class HashedEmbedder:
    """
    Deterministic hashing embedder for offline sample evaluation and tests.

    This is a stand-in for BGE-M3 when the local checkpoint or GPU is absent.
    Production and full-dataset runs should use BGEEmbedder.
    """

    name = "hashed-offline"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        grams = tokens + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(value * value for value in vec))
        if norm == 0.0:
            return vec
        return [value / norm for value in vec]


_BGE_SINGLETON: "BGEEmbedder | None" = None


class BGEEmbedder:
    """BGE-M3 embedder using the repo's existing embed.py loader."""

    name = "bge-m3"

    def __init__(self) -> None:
        import embed

        self._model = embed.load_model()
        self._embed = embed.embed_chunks

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, self._model)


def resolve_embedder(name: str = "auto") -> Embedder:
    """
    Choose an embedder.

    auto: BGE-M3 when the local checkpoint (or Modal sidecar) is available,
    otherwise the hashed offline embedder.
    """
    requested = (name or "auto").strip().lower()
    if requested in {"hashed", "hashed-offline", "offline"}:
        return HashedEmbedder()
    if requested in {"bge-m3", "bge", "dense"}:
        return _bge_embedder()
    if requested != "auto":
        raise ValueError(
            f"Unknown embedder '{name}'. Use auto, bge-m3, or hashed-offline."
        )

    try:
        from config import BGE_M3_MODEL_PATH, RAG_SIDECAR_URL

        if RAG_SIDECAR_URL or BGE_M3_MODEL_PATH.exists():
            return _bge_embedder()
    except Exception:
        pass
    return HashedEmbedder()


def _bge_embedder() -> BGEEmbedder:
    global _BGE_SINGLETON
    if _BGE_SINGLETON is None:
        _BGE_SINGLETON = BGEEmbedder()
    return _BGE_SINGLETON
