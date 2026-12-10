"""重排序：交叉编码器优先，词面覆盖重排作为离线降级方案。"""
from __future__ import annotations

import logging
from typing import List

from .config import RetrievalConfig
from .retriever import Hit
from .text import compact, tokenize, normalize

logger = logging.getLogger(__name__)


class LexicalReranker:
    """基于词面覆盖与短语命中的轻量重排序，完全离线、确定性。"""

    name = "lexical-coverage"

    def rerank(self, query: str, hits: List[Hit], top_n: int) -> List[Hit]:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return hits[:top_n]
        query_text = compact(query)
        for hit in hits:
            chunk_tokens = set(tokenize(hit.chunk.embed_text))
            overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
            phrase_bonus = 0.1 if len(query_text) >= 3 and query_text in compact(hit.chunk.embed_text) else 0.0
            section_bonus = 0.05 if normalize(hit.chunk.section) and normalize(hit.chunk.section) in query else 0.0
            hit.score = overlap + phrase_bonus + section_bonus
        return sorted(hits, key=lambda item: item.score, reverse=True)[:top_n]


class CrossEncoderReranker:
    """基于 BGE reranker 的交叉编码器重排序。"""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # 延迟导入

        self.model = CrossEncoder(model_name)
        self.name = model_name

    def rerank(self, query: str, hits: List[Hit], top_n: int) -> List[Hit]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.embed_text) for hit in hits]
        scores = self.model.predict(pairs)
        for hit, score in zip(hits, scores):
            hit.score = float(score)
        return sorted(hits, key=lambda item: item.score, reverse=True)[:top_n]


def get_reranker(config: RetrievalConfig):
    try:
        return CrossEncoderReranker(config.rerank_model)
    except Exception as exc:
        logger.warning("交叉编码器不可用（%s），重排序降级为词面覆盖方案", exc)
        return LexicalReranker()
