"""Cross-encoder reranking.

An embedding model reads the question and each passage SEPARATELY, so it can compare many passages quickly.
A cross-encoder reads the question and one passage TOGETHER. It is usually more accurate but much slower,
so it only re-orders the best candidates that the first search found.
"""
from __future__ import annotations

from typing import Protocol

from . import config


class Reranker(Protocol):
    name: str

    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text. Higher is better; the values are not probabilities."""
        return [float(s) for s in self._model.rerank(query, texts)]


def get_reranker() -> Reranker:
    return CrossEncoderReranker(config.RERANK_MODEL)
