"""RAG 主流程：离线索引构建与在线问答。"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List

from .chunker import Chunk, chunk_corpus
from .config import PROJECT_ROOT, Config
from .embedding import CachedEmbedder, get_embedder
from .generator import AnswerGenerator
from .llm import build_llm
from .loader import load_corpus
from .reranker import get_reranker
from .retriever import Hit, Retriever
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, config: Config | None = None, root: str | Path | None = None, llm=None) -> None:
        self.config = config or Config.load()
        self.root = Path(root) if root else PROJECT_ROOT
        self.embedder = CachedEmbedder(get_embedder(self.config.embedding))
        self.chunks: List[Chunk] = []
        self.retriever: Retriever | None = None
        self._reranker = None
        self.llm = llm if llm is not None else build_llm(self.config.generation)
        self.generator = AnswerGenerator(self.config.generation, llm=self.llm)

    # -- 索引 -----------------------------------------------------------
    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker(self.config.retrieval)
        return self._reranker

    def index_dir(self) -> Path:
        slug = self.embedder.name.replace("/", "_").replace("\\", "_")
        return self.config.artifact_path() / f"index_{self.config.chunk.size}_{slug}"

    def build(self, force: bool = False) -> dict:
        index_dir = self.index_dir()
        if not force and (index_dir / "chunks.json").exists():
            self.load()
            return self.stats()

        documents = load_corpus(self.config.corpus_dir())
        if not documents:
            raise RuntimeError(f"语料目录为空：{self.config.corpus_dir()}")
        chunks = chunk_corpus(
            documents,
            size=self.config.chunk.size,
            overlap=self.config.chunk.overlap,
            min_size=self.config.chunk.min_size,
        )
        vectors = self.embedder.encode([chunk.embed_text for chunk in chunks])
        store = VectorStore(dim=self.embedder.dim)
        store.add(vectors, [chunk.id for chunk in chunks])
        store.save(index_dir)

        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(
            json.dumps([chunk.to_dict() for chunk in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        meta = {
            "chunk_size": self.config.chunk.size,
            "overlap": self.config.chunk.overlap,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "documents": len(documents),
            "chunks": len(chunks),
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        self.chunks = chunks
        self.retriever = Retriever(chunks, store)
        logger.info("索引构建完成：%s 个文档，%s 个分块，向量维度 %s", len(documents), len(chunks), self.embedder.dim)
        return self.stats()

    def load(self) -> dict:
        index_dir = self.index_dir()
        chunks_path = index_dir / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"索引不存在：{index_dir}，请先运行 build")
        self.chunks = [Chunk.from_dict(raw) for raw in json.loads(chunks_path.read_text(encoding="utf-8"))]
        store = VectorStore.load(index_dir, dim=self.embedder.dim)
        self.retriever = Retriever(self.chunks, store)
        return self.stats()

    def ensure(self) -> "RAGPipeline":
        if self.retriever is None:
            index_dir = self.index_dir()
            if (index_dir / "chunks.json").exists():
                self.load()
            else:
                self.build()
        return self

    def get_chunk(self, chunk_id: str) -> dict | None:
        self.ensure()
        for chunk in self.chunks:
            if chunk.id == chunk_id:
                return chunk.to_dict()
        return None

    def stats(self) -> dict:
        corpus = self.config.corpus_dir()
        documents = {chunk.doc_id for chunk in self.chunks}
        return {
            "documents": len(documents),
            "chunks": len(self.chunks),
            "chunk_size": self.config.chunk.size,
            "overlap": self.config.chunk.overlap,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "index_dir": str(self.index_dir()),
            "corpus_dir": str(corpus),
        }

    # -- 问答 -----------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None, mode: str | None = None, rerank: bool | None = None) -> List[Hit]:
        self.ensure()
        retrieval = self.config.retrieval
        top_k = top_k or retrieval.top_k
        mode = mode or retrieval.mode
        rerank = retrieval.rerank if rerank is None else rerank
        hits = self.retriever.search(
            question,
            mode=mode,
            embedder=self.embedder,
            top_k=max(retrieval.candidate_k, top_k) if rerank else top_k,
            candidate_k=retrieval.candidate_k,
            rrf_k=retrieval.rrf_k,
        )
        if rerank:
            hits = self.reranker.rerank(question, hits, top_n=top_k)
        return hits

    def ask(self, question: str, top_k: int | None = None, mode: str | None = None, rerank: bool | None = None) -> dict:
        started = time.perf_counter()
        hits = self.retrieve(question, top_k=top_k, mode=mode, rerank=rerank)
        retrieval_ms = (time.perf_counter() - started) * 1000

        generation_started = time.perf_counter()
        answer = self.generator.generate(question, hits, top_k=top_k or self.config.retrieval.top_k)
        generation_ms = (time.perf_counter() - generation_started) * 1000

        return {
            "question": question,
            "answer": answer.text,
            "refused": answer.refused,
            "reason": answer.reason,
            "citations": answer.citations,
            "retrieved": [hit.to_dict() for hit in hits],
            "coverage": round(answer.coverage, 4),
            "backend": answer.backend,
            "retrieval_ms": round(retrieval_ms, 2),
            "generation_ms": round(generation_ms, 2),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
