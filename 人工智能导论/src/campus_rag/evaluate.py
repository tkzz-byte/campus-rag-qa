"""自动化评测流水线：批量问答、指标计算与结果落盘。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .chunker import Chunk
from .config import Config
from .loader import load_qa
from .metrics import aggregate, answer_core, answer_relevance, faithfulness, recall_at_k, reciprocal_rank
from .pipeline import RAGPipeline


def expand_gold(chunks: Sequence[Chunk], labels: Sequence[Sequence[str]]) -> List[str]:
    gold: List[str] = []
    for doc_id, section_keyword in labels:
        for chunk in chunks:
            if chunk.doc_id == doc_id and section_keyword in chunk.section:
                gold.append(chunk.id)
    return gold


def evaluate(
    pipeline: RAGPipeline,
    qa_path: str | Path | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
    repeats: int = 1,
    limit: int | None = None,
) -> Dict[str, object]:
    qa_path = Path(qa_path) if qa_path else pipeline.config.qa_path()
    items = load_qa(qa_path)
    if limit:
        items = items[:limit]
    pipeline.ensure()

    records: List[dict] = []
    started = time.perf_counter()
    for item in items:
        latencies: List[float] = []
        result = None
        for _ in range(max(1, repeats)):
            result = pipeline.ask(item["question"], mode=mode, rerank=rerank)
            latencies.append(result["latency_ms"])
        assert result is not None

        retrieved_ids = [hit["chunk_id"] for hit in result["retrieved"]]
        gold_ids = expand_gold(pipeline.chunks, item.get("gold", []))
        context_texts = [
            next(chunk.text for chunk in pipeline.chunks if chunk.id == chunk_id)
            for chunk_id in retrieved_ids
            if any(chunk.id == chunk_id for chunk in pipeline.chunks)
        ]
        record = {
            "id": item.get("id"),
            "question": item["question"],
            "type": item.get("type", "fact"),
            "answerable": bool(item.get("answerable", True)),
            "refused": bool(result["refused"]),
            "answer": result["answer"],
            "coverage": result["coverage"],
            "gold_ids": gold_ids,
            "retrieved_ids": retrieved_ids,
            "recall_at_5": recall_at_k(retrieved_ids, gold_ids, k=5),
            "mrr_at_10": reciprocal_rank(retrieved_ids, gold_ids, k=10),
            "faithfulness": (
                faithfulness(answer_core(result["answer"]), context_texts) if not result["refused"] else 0.0
            ),
            "answer_relevance": (
                answer_relevance(item["question"], answer_core(result["answer"]), pipeline.embedder)
                if not result["refused"]
                else 0.0
            ),
            "latency_ms": sum(latencies) / len(latencies),
        }
        records.append(record)

    elapsed = time.perf_counter() - started
    types = sorted({record["type"] for record in records})
    by_type = {}
    for type_name in types:
        subset = [record for record in records if record["type"] == type_name]
        by_type[type_name] = aggregate(subset)

    return {
        "config": {
            "chunk_size": pipeline.config.chunk.size,
            "overlap": pipeline.config.chunk.overlap,
            "mode": mode or pipeline.config.retrieval.mode,
            "rerank": pipeline.config.retrieval.rerank if rerank is None else rerank,
            "embedder": pipeline.embedder.name,
            "top_k": pipeline.config.retrieval.top_k,
            "candidate_k": pipeline.config.retrieval.candidate_k,
        },
        "overall": aggregate(records),
        "by_type": by_type,
        "elapsed_seconds": round(elapsed, 2),
        "records": records,
    }


def save_report(report: Dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
