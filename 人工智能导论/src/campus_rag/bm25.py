"""BM25 稀疏检索（Okapi BM25，纯 Python 实现）。"""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence, Tuple

from .text import tokenize


class BM25:
    def __init__(self, corpus_tokens: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [list(tokens) for tokens in corpus_tokens]
        self.doc_len = [len(tokens) for tokens in self.documents]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.freqs = [Counter(tokens) for tokens in self.documents]
        self.doc_freq: Counter = Counter()
        for tokens in self.documents:
            for token in set(tokens):
                self.doc_freq[token] += 1
        self.n_docs = len(self.documents)
        self.idf: dict[str, float] = {}
        for token, df in self.doc_freq.items():
            self.idf[token] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score(self, query: str, index: int) -> float:
        tokens = tokenize(query)
        if not tokens:
            return 0.0
        freq = self.freqs[index]
        length = self.doc_len[index]
        total = 0.0
        for token in tokens:
            tf = freq.get(token, 0)
            if tf == 0:
                continue
            idf = self.idf.get(token, 0.0)
            denominator = tf + self.k1 * (1 - self.b + self.b * length / max(1e-6, self.avgdl))
            total += idf * tf * (self.k1 + 1) / denominator
        return total

    def search(self, query: str, top_k: int = 50) -> List[Tuple[int, float]]:
        scored = [(index, self.score(query, index)) for index in range(self.n_docs)]
        scored = [(index, value) for index, value in scored if value > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
