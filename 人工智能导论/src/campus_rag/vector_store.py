"""稠密向量索引：等价于 FAISS IndexFlatIP 的精确内积检索与本地持久化。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.ids: List[str] = []

    def add(self, vectors: np.ndarray, ids: List[str]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[0] != len(ids):
            raise ValueError("向量数量与 id 数量不一致")
        self.vectors = vectors if self.vectors.size == 0 else np.vstack([self.vectors, vectors])
        self.ids.extend(ids)

    def search(self, query: np.ndarray, top_k: int = 50) -> List[Tuple[str, float]]:
        if not len(self.ids):
            return []
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        scores = self.vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def save(self, directory: str | Path, prefix: str = "index") -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / f"{prefix}.npy", self.vectors)
        (directory / f"{prefix}.ids.json").write_text(
            json.dumps(self.ids, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path, dim: int, prefix: str = "index") -> "VectorStore":
        directory = Path(directory)
        store = cls(dim)
        store.vectors = np.load(directory / f"{prefix}.npy").astype(np.float32)
        store.ids = json.loads((directory / f"{prefix}.ids.json").read_text(encoding="utf-8"))
        return store
