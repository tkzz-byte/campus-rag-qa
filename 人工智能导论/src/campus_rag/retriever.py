"""检索器：BM25 稀疏检索、稠密向量检索与 RRF 混合检索。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .bm25 import BM25
from .chunker import Chunk
from .text import tokenize
from .vector_store import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float = 0.0
    dense: float = 0.0

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "score": round(float(self.score), 4),
            "bm25": round(float(self.bm25), 4),
            "dense": round(float(self.dense), 4),
        }


class Retriever:
    def __init__(self, chunks: Sequence[Chunk], dense_store: VectorStore | None = None) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.chunk_map: Dict[str, Chunk] = {chunk.id: chunk for chunk in self.chunks}
        self.bm25 = BM25([tokenize(chunk.embed_text) for chunk in self.chunks])
        self.dense_store = dense_store

    # -- 单路检索 -------------------------------------------------------
    def search_bm25(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        return self.bm25.search(query, top_k=top_k)

    def search_dense(self, query: str, embedder, top_k: int) -> List[Tuple[str, float]]:
        if self.dense_store is None:
            raise RuntimeError("稠密索引尚未构建")
        vector = embedder.encode([query])[0]
        return self.dense_store.search(vector, top_k=top_k)

    # -- 统一入口 -------------------------------------------------------
    def search(
        self,
        query: str,
        mode: str,
        embedder,
        top_k: int = 5,
        candidate_k: int = 50,
        rrf_k: int = 60,
    ) -> List[Hit]:
        mode = (mode or "hybrid").lower()
        if mode == "bm25":
            return [self._hit(index, score) for index, score in self.search_bm25(query, candidate_k)[:top_k]]

        dense_results = self.search_dense(query, embedder, candidate_k)
        if mode == "dense":
            return [self._hit_by_id(chunk_id, score) for chunk_id, score in dense_results[:top_k]]

        bm25_results = self.search_bm25(query, candidate_k)
        fused = self._rrf(bm25_results, dense_results, rrf_k)
        hits: List[Hit] = []
        for chunk_id, score, bm25_score, dense_score in fused[:top_k]:
            hit = self._hit_by_id(chunk_id, score)
            hit.bm25 = bm25_score
            hit.dense = dense_score
            hits.append(hit)
        return hits

    # -- 内部工具 -------------------------------------------------------
    def _rrf(
        self,
        bm25_results: List[Tuple[int, float]],
        dense_results: List[Tuple[str, float]],
        rrf_k: int,
    ) -> List[Tuple[str, float, float, float]]:
        fused: Dict[str, float] = {}
        bm25_scores: Dict[str, float] = {}
        dense_scores: Dict[str, float] = {}
        for rank, (index, score) in enumerate(bm25_results):
            chunk_id = self.chunks[index].id
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            bm25_scores[chunk_id] = score
        for rank, (chunk_id, score) in enumerate(dense_results):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            dense_scores[chunk_id] = score
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        return [
            (chunk_id, score, bm25_scores.get(chunk_id, 0.0), dense_scores.get(chunk_id, 0.0))
            for chunk_id, score in ordered
        ]

    def _hit(self, index: int, score: float) -> Hit:
        chunk = self.chunks[index]
        return Hit(chunk=chunk, score=score, bm25=score)

    def _hit_by_id(self, chunk_id: str, score: float) -> Hit:
        return Hit(chunk=self.chunk_map[chunk_id], score=score, dense=score)
