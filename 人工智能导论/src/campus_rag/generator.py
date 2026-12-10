"""答案生成：引用标注、拒答判定与离线抽取式降级。"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Sequence

from .chunker import Chunk
from .config import GenerationConfig
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE, build_context_block
from .retriever import Hit
from .text import snippet, split_sentences, tokenize

logger = logging.getLogger(__name__)

REFUSAL_MARKERS = ("无法回答", "未提供", "没有相关", "无法确定", "资料中没有", "知识库中未")
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Context:
    ref: int
    chunk: Chunk
    score: float

    def to_citation(self) -> dict:
        return {
            "ref": self.ref,
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "snippet": snippet(self.chunk.text),
            "score": round(float(self.score), 4),
        }


@dataclass
class GeneratedAnswer:
    text: str
    refused: bool
    citations: List[dict] = field(default_factory=list)
    reason: str = ""
    backend: str = "offline-extractive"
    coverage: float = 0.0


class AnswerGenerator:
    def __init__(self, config: GenerationConfig | None = None, llm=None) -> None:
        self.config = config or GenerationConfig()
        self.llm = llm

    # -- 对外接口 -------------------------------------------------------
    def generate(self, question: str, hits: Sequence[Hit], top_k: int = 5) -> GeneratedAnswer:
        contexts = [
            Context(ref=index + 1, chunk=hit.chunk, score=hit.score)
            for index, hit in enumerate(hits[:top_k])
        ]
        coverage = self._coverage(question, contexts)
        if not contexts or coverage < self.config.refusal_threshold:
            return GeneratedAnswer(
                text="根据现有知识库资料无法回答该问题。建议补充相关文件，或咨询对应职能部门。",
                refused=True,
                citations=[],
                reason=f"检索证据不足（覆盖度 {coverage:.2f} < 阈值 {self.config.refusal_threshold:.2f}）",
                coverage=coverage,
            )

        if self.llm is not None:
            try:
                text = self.llm.chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": USER_TEMPLATE.format(
                                contexts=build_context_block(contexts), question=question
                            ),
                        },
                    ]
                )
                return self._postprocess(text, contexts, coverage)
            except Exception as exc:
                logger.warning("在线大模型调用失败（%s），降级为离线抽取式回答", exc)

        return self._extractive(question, contexts, coverage)

    # -- 内部实现 -------------------------------------------------------
    @staticmethod
    def _coverage(question: str, contexts: Sequence[Context]) -> float:
        query_tokens = set(tokenize(question))
        if not query_tokens:
            return 0.0
        best = 0.0
        for context in contexts:
            chunk_tokens = set(tokenize(context.chunk.embed_text))
            best = max(best, len(query_tokens & chunk_tokens) / len(query_tokens))
        return best

    def _postprocess(self, text: str, contexts: Sequence[Context], coverage: float) -> GeneratedAnswer:
        text = (text or "").strip()
        if not text or any(marker in text for marker in REFUSAL_MARKERS):
            return GeneratedAnswer(
                text=text or "根据现有资料无法回答该问题。",
                refused=True,
                citations=[],
                reason="生成模型判定资料不足",
                backend="llm",
                coverage=coverage,
            )

        refs = {int(value) for value in CITATION_RE.findall(text)}
        citations = [context.to_citation() for context in contexts if context.ref in refs]
        if not citations:
            # 引用强制绑定：模型漏标时回落到得分最高的片段
            citations = [contexts[0].to_citation()]
            text = f"{text} [1]"
        return GeneratedAnswer(
            text=text,
            refused=False,
            citations=citations,
            reason="",
            backend="llm",
            coverage=coverage,
        )

    def _extractive(self, question: str, contexts: Sequence[Context], coverage: float) -> GeneratedAnswer:
        query_tokens = set(tokenize(question))
        pool = []
        for context in contexts:
            for sentence in split_sentences(context.chunk.text):
                if len(sentence) < 8:
                    continue
                sentence_tokens = set(tokenize(sentence))
                gain = query_tokens & sentence_tokens
                if gain:
                    pool.append((gain, sentence, context))

        # 贪心集合覆盖：每轮选择能带来最多新 query token 的句子
        selected = []
        covered = set()
        used = set()
        while len(selected) < 3:
            best = None
            best_key = None
            for gain, sentence, context in pool:
                if sentence in used:
                    continue
                new_tokens = gain - covered
                if not new_tokens:
                    continue
                key = (len(new_tokens), len(gain) / max(1, len(query_tokens)))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (gain, sentence, context)
            if best is None:
                break
            gain, sentence, context = best
            used.add(sentence)
            covered |= gain
            selected.append((context, sentence))

        if not selected:
            context = contexts[0]
            selected = [(context, split_sentences(context.chunk.text)[0])]

        parts = []
        for context, sentence in selected:
            parts.append(f"根据《{context.chunk.title}》「{context.chunk.section}」：{sentence}[{context.ref}]")
        text = "；".join(parts) + "。"
        citations = []
        used = {context.ref for context, _ in selected}
        for context in contexts:
            if context.ref in used:
                citations.append(context.to_citation())
        return GeneratedAnswer(
            text=text,
            refused=False,
            citations=citations,
            reason="",
            backend="offline-extractive",
            coverage=coverage,
        )
