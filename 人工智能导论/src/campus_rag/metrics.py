"""评测指标：检索层、生成层、拒答层与系统层。"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .text import tokenize

_ANSWER_PREFIX = re.compile(r"根据《[^》]*》「[^」]*」：")
_CITATION = re.compile(r"\[\d+\]")


def answer_core(text: str) -> str:
    """去掉引用标注与“根据某文档”前缀，只保留答案主张本身。"""
    text = _ANSWER_PREFIX.sub("", text or "")
    return _CITATION.sub("", text).strip()


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return 1.0 if gold & set(retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 10) -> float:
    gold = set(gold_ids)
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in gold:
            return 1.0 / rank
    return 0.0


def faithfulness(answer: str, context_texts: Sequence[str]) -> float:
    """忠实度代理指标：答案中的内容 token 被检索上下文支持的比例。

    正式评测阶段将替换为 RAGAS 思路的 LLM-as-a-Judge 评分，并由人工抽检校准；
    该代理指标用于离线、零成本的快速自检。
    """
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 1.0
    context_tokens = set()
    for text in context_texts:
        context_tokens.update(tokenize(text))
    supported = answer_tokens & context_tokens
    return len(supported) / len(answer_tokens)


def answer_relevance(question: str, answer: str, embedder) -> float:
    if not question or not answer:
        return 0.0
    vectors = embedder.encode([question, answer])
    return float(np.dot(vectors[0], vectors[1]))


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def aggregate(records: List[dict]) -> Dict[str, float]:
    answerable = [item for item in records if item["answerable"]]
    unanswerable = [item for item in records if not item["answerable"]]
    answered = [item for item in answerable if not item["refused"]]

    recall = np.mean([item["recall_at_5"] for item in answerable]) if answerable else 0.0
    mrr = np.mean([item["mrr_at_10"] for item in answerable]) if answerable else 0.0
    faith = np.mean([item["faithfulness"] for item in answered]) if answered else 0.0
    relevance = np.mean([item["answer_relevance"] for item in answered]) if answered else 0.0
    refusal_acc = (
        np.mean([1.0 if item["refused"] else 0.0 for item in unanswerable]) if unanswerable else 0.0
    )
    false_refusal = (
        np.mean([1.0 if item["refused"] else 0.0 for item in answerable]) if answerable else 0.0
    )
    latencies = [item["latency_ms"] for item in records]

    return {
        "queries": len(records),
        "recall@5": round(float(recall), 4),
        "mrr@10": round(float(mrr), 4),
        "faithfulness": round(float(faith), 4),
        "answer_relevance": round(float(relevance), 4),
        "hallucination_rate": round(float(1.0 - faith), 4),
        "refusal_accuracy": round(float(refusal_acc), 4),
        "false_refusal_rate": round(float(false_refusal), 4),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
        "answered_rate": round(len(answered) / len(answerable), 4) if answerable else 0.0,
    }
