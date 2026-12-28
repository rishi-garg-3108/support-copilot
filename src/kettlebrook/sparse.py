"""BM25-style sparse vectors, the keyword half of hybrid search.

A sparse vector stores a weight only for the words a text actually contains.
- Here we compute the term-frequency part of BM25: repeating a word helps less each time,
  and long chunks are penalised.
- Qdrant adds the other part, IDF (rare words count more), using the whole collection.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import models

K1 = 1.2  # how quickly repeated words stop adding score
B = 0.75  # how strongly long chunks are penalised
AVG_TOKENS = 30  # average words per chunk in this corpus, after removing stopwords

STOPWORDS = set(
    "a an the and or of to in on for with at by from is are was were be been it this that these those my i me you your "
    "do does did can could would should how what when where which who whom why if as but not no so than then there "
    "about into over after before up out we our us have has had".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # crude plural stripping, so "refunds" matches "refund"
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def _vector(weights: dict[str, float]) -> models.SparseVector:
    # each word is hashed to a number; colliding words share a slot
    slots: dict[int, float] = {}
    for word, weight in weights.items():
        i = zlib.crc32(word.encode())
        slots[i] = slots.get(i, 0.0) + weight
    return models.SparseVector(indices=list(slots), values=list(slots.values()))


def sparse_document(text: str) -> models.SparseVector:
    tokens = tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / AVG_TOKENS)
    return _vector({w: tf * (K1 + 1) / (tf + norm) for w, tf in Counter(tokens).items()})


def sparse_query(text: str) -> models.SparseVector:
    return _vector({w: 1.0 for w in set(tokenize(text))})
