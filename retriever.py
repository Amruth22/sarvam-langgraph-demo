"""Tiny in-memory retriever using bag-of-words cosine similarity.

Intentionally minimal — the point of the demo is the LangGraph + Sarvam
orchestration, not the retrieval method. A production version would swap
this for a real vector DB (Qdrant / Chroma) + sentence-transformers.
"""
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple

_token_re = re.compile(r"[a-zA-Z']+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _token_re.findall(text)]


def _cosine(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    num = sum(a[t] * b[t] for t in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


class TinyRetriever:
    def __init__(self, corpus_path: Path):
        raw = corpus_path.read_text(encoding="utf-8")
        self.passages: List[str] = [p.strip() for p in raw.split("\n\n") if p.strip()]
        self.vectors: List[Counter] = [Counter(_tokenize(p)) for p in self.passages]

    def top_k(self, query: str, k: int = 2) -> List[Tuple[str, float]]:
        qv = Counter(_tokenize(query))
        scored = [(self.passages[i], _cosine(qv, v)) for i, v in enumerate(self.vectors)]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]
