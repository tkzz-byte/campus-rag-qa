"""中文文本向量化。

默认优先使用 BGE 中文模型（sentence-transformers）；若环境未安装或模型不可用，
自动降级为「字符 n-gram 特征哈希」向量器，保证系统在纯 CPU、离线环境下也能
完整跑通检索、评测与实验流程。降级实现是确定性的，便于结果复现。
"""
from __future__ import annotations

import hashlib
import logging
from typing import List, Sequence

import numpy as np

from .config import EmbeddingConfig
from .text import char_ngrams

logger = logging.getLogger(__name__)


class HashingEmbedder:
    """字符 n-gram 特征哈希向量器（离线降级方案）。"""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.name = f"hashing-charngram-{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[int, int] = {}
            for gram in char_ngrams(text):
                digest = hashlib.md5(gram.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                counts[index] = counts.get(index, 0) + 1
            for index, count in counts.items():
                matrix[row, index] = 1.0 + np.log(count)
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix


class BGEEmbedder:
    """基于 sentence-transformers 的 BGE 中文向量器。"""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # 延迟导入

        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(config: EmbeddingConfig | None = None):
    config = config or EmbeddingConfig()
    backend = (config.backend or "auto").lower()
    if backend in {"auto", "bge"}:
        try:
            return BGEEmbedder(config.model)
        except Exception as exc:  # 模型缺失、无网络、依赖未安装等
            if backend == "bge":
                raise
            logger.warning("BGE 向量模型不可用（%s），降级为特征哈希向量器", exc)
    return HashingEmbedder(config.dim)


class CachedEmbedder:
    """对编码结果做内存缓存，避免评测阶段重复计算。"""

    def __init__(self, base) -> None:
        self.base = base
        self.name = base.name
        self.dim = base.dim
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        missing: List[str] = []
        for text in texts:
            if text not in self._cache:
                missing.append(text)
        if missing:
            vectors = self.base.encode(missing)
            for text, vector in zip(missing, vectors):
                self._cache[text] = vector
        return np.vstack([self._cache[text] for text in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)
