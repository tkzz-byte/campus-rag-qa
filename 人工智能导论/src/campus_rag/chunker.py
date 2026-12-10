"""语义分块：标题层级优先，长度兜底，块间保留重叠。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .loader import Document
from .text import normalize, split_sentences


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    index: int

    @property
    def embed_text(self) -> str:
        return f"{self.title}｜{self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "text": self.text,
            "index": self.index,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Chunk":
        return cls(**raw)


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return [text] if text else []

    pieces: List[str] = []
    buffer: List[str] = []
    length = 0

    for sentence in sentences:
        if len(sentence) > size:
            if buffer:
                pieces.append("".join(buffer))
                buffer, length = [], 0
            for start in range(0, len(sentence), size):
                pieces.append(sentence[start : start + size])
            continue

        if buffer and length + len(sentence) > size:
            pieces.append("".join(buffer))
            tail: List[str] = []
            tail_len = 0
            for prev in reversed(buffer):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev)
            buffer, length = tail, tail_len

        buffer.append(sentence)
        length += len(sentence)

    if buffer:
        pieces.append("".join(buffer))
    return [piece.strip() for piece in pieces if piece.strip()]


def chunk_document(document: Document, size: int = 512, overlap: int = 64, min_size: int = 40) -> List[Chunk]:
    chunks: List[Chunk] = []
    for heading, body in document.sections:
        body = normalize(body)
        if not body:
            continue
        pieces = [body] if len(body) <= size else _split_text(body, size, overlap)
        for piece in pieces:
            if len(piece) < min_size and chunks:
                # 过短的尾块并入同一章节的上一块，避免碎片化
                previous = chunks[-1]
                if previous.doc_id == document.doc_id and previous.section == heading:
                    previous.text = f"{previous.text}{piece}"
                    previous.index = len(chunks) - 1
                    previous.id = f"{document.doc_id}::{previous.index}"
                    continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document.doc_id}::{index}",
                    doc_id=document.doc_id,
                    title=document.title,
                    section=heading,
                    text=piece,
                    index=index,
                )
            )
    return chunks


def chunk_corpus(documents: List[Document], size: int = 512, overlap: int = 64, min_size: int = 40) -> List[Chunk]:
    chunks: List[Chunk] = []
    for document in documents:
        start = len(chunks)
        doc_chunks = chunk_document(document, size=size, overlap=overlap, min_size=min_size)
        for offset, chunk in enumerate(doc_chunks):
            chunk.index = start + offset
            chunk.id = f"{document.doc_id}::{chunk.index}"
        chunks.extend(doc_chunks)
    return chunks
