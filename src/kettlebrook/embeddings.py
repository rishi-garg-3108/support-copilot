"""Embedding backends behind one tiny interface.

- FastEmbedEmbedder: real dense model (BAAI/bge-small-en-v1.5, 384 dims, ONNX, runs on CPU, free).
- HashingEmbedder:   offline keyword stand-in. NOT semantic. Exists so the pipeline can be tested without
                     downloading a model, and as a crude lexical baseline to compare the real model against.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Protocol

from . import config

STOPWORDS = set(
    "a an the and or of to in on for with at by from is are was were be been it this that these those my i me you your "
    "do does did can could would should how what when where which who whom why if as but not no so than then there "
    "about into over after before up out we our us have has had".split()
)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the model's query instruction where the model defines one
        return next(iter(self._model.query_embed(text))).tolist()


class HashingEmbedder:
    name = "hashing-lexical"
    dim = 2048

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]

    def _vec(self, text: str) -> list[float]:
        toks = self._tokens(text)
        counts: dict[int, float] = {}
        for t in toks:
            i = zlib.crc32(t.encode()) % self.dim
            counts[i] = counts.get(i, 0.0) + 1.0
        for a, b in zip(toks, toks[1:]):
            i = zlib.crc32(f"{a} {b}".encode()) % self.dim
            counts[i] = counts.get(i, 0.0) + 0.7
        vec = [0.0] * self.dim
        for i, c in counts.items():
            vec[i] = 1.0 + math.log(c)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embedder() -> Embedder:
    if config.EMBEDDER == "hashing":
        return HashingEmbedder()
    return FastEmbedEmbedder(config.EMBED_MODEL)
