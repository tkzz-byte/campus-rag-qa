"""语料读取：将 Markdown/TXT 文档解析为「标题 + 章节」结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .text import normalize

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    sections: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(body for _, body in self.sections)


def load_document(path: str | Path) -> Document:
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    doc_id = path.stem
    title = doc_id
    sections: List[Tuple[str, str]] = []
    current = "正文"
    buffer: List[str] = []
    title_found = False

    def flush() -> None:
        body = normalize("\n".join(buffer))
        buffer.clear()
        if body:
            sections.append((current, body))

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            flush()
            current = stripped[3:].strip() or "正文"
            continue
        if stripped.startswith("# ") and not title_found:
            flush()
            title = stripped[2:].strip() or doc_id
            title_found = True
            continue
        if stripped.startswith("### "):
            buffer.append(stripped[4:].strip())
            continue
        buffer.append(line)
    flush()
    return Document(doc_id=doc_id, title=title, path=str(path), sections=sections)


def load_corpus(corpus_dir: str | Path) -> List[Document]:
    corpus_dir = Path(corpus_dir)
    docs: List[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            doc = load_document(path)
            if doc.sections:
                docs.append(doc)
    return docs


def load_qa(path: str | Path) -> List[dict]:
    import json

    items: List[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
