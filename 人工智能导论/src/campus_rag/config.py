"""项目配置。

配置文件使用 YAML，字段与下方 dataclass 一一对应。未给出的字段回落到默认值，
因此实验脚本只需要覆盖发生变化的项。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ChunkConfig:
    size: int = 512
    overlap: int = 64
    min_size: int = 40


@dataclass
class EmbeddingConfig:
    backend: str = "auto"  # auto | bge | hashing
    model: str = "BAAI/bge-base-zh-v1.5"
    dim: int = 768


@dataclass
class RetrievalConfig:
    mode: str = "hybrid"  # bm25 | dense | hybrid
    candidate_k: int = 50
    top_k: int = 5
    rrf_k: int = 60
    rerank: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"


@dataclass
class GenerationConfig:
    backend: str = "auto"  # auto | openai | offline
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    timeout: int = 60
    refusal_threshold: float = 0.18


@dataclass
class ExperimentConfig:
    repeats: int = 1
    seed: int = 42
    chunk_sizes: List[int] = field(default_factory=lambda: [256, 512, 1024])
    retrieval_modes: List[str] = field(default_factory=lambda: ["bm25", "dense", "hybrid"])
    rerank_flags: List[bool] = field(default_factory=lambda: [False, True])


@dataclass
class Config:
    data_dir: str = "data"
    artifact_dir: str = "artifacts"
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        raw = raw or {}
        return cls(
            data_dir=raw.get("data_dir", "data"),
            artifact_dir=raw.get("artifact_dir", "artifacts"),
            chunk=ChunkConfig(**raw.get("chunk", {})),
            embedding=EmbeddingConfig(**raw.get("embedding", {})),
            retrieval=RetrievalConfig(**raw.get("retrieval", {})),
            generation=GenerationConfig(**raw.get("generation", {})),
            experiment=ExperimentConfig(**raw.get("experiment", {})),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        if path is None:
            path = PROJECT_ROOT / "configs" / "default.yaml"
        path = Path(path)
        if not path.exists():
            return cls()
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def corpus_dir(self) -> Path:
        return self.resolve(self.data_dir) / "raw"

    def qa_path(self) -> Path:
        return self.resolve(self.data_dir) / "qa" / "testset.jsonl"

    def artifact_path(self) -> Path:
        return self.resolve(self.artifact_dir)
