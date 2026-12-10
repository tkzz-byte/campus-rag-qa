"""文本规范化、分词、句子切分与字符 n-gram 工具。

中文分词默认不依赖第三方词典：以「汉字二元组 + 英文/数字词」作为检索与
统计的基本单元。该做法对校园通知、制度类短文本足够稳定，且完全离线可复现。
"""
from __future__ import annotations

import re
from typing import Iterable, List

_CJK = re.compile(r"[\u4e00-\u9fff]")
_RUN = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+")
_SENT_SPLIT = re.compile(r"[。！？!?；;\n]+")
_SPACE = re.compile(r"\s+")

STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "在", "是", "为", "对", "把", "被", "有",
    "无", "这", "那", "其", "之", "等", "我", "你", "他", "她", "它", "们",
    "请问", "如何", "怎么", "什么", "哪些", "多少", "是否", "可以", "需要",
    "以及", "一个", "进行", "我们", "学校", "规定",
}


def normalize(text: str) -> str:
    if not text:
        return ""
    # 仅折叠全角英文字母与数字，保留中文标点（NFKC 会把「，：；」转成半角）
    text = "".join(_fold_width(char) for char in text)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    return text.strip()


def _fold_width(char: str) -> str:
    code = ord(char)
    if 0xFF10 <= code <= 0xFF19 or 0xFF21 <= code <= 0xFF3A or 0xFF41 <= code <= 0xFF5A:
        return chr(code - 0xFEE0)
    return char


def tokenize(text: str) -> List[str]:
    """返回用于 BM25 / 词面覆盖计算的 token 序列。"""
    text = normalize(text).lower()
    tokens: List[str] = []
    for run in _RUN.findall(text):
        if _CJK.match(run):
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    return [tok for tok in tokens if not (len(tok) == 1 and tok in STOPWORDS)]


def char_ngrams(text: str, sizes: Iterable[int] = (2, 3)) -> List[str]:
    """字符 n-gram，用于离线特征哈希向量化。"""
    compact = _SPACE.sub("", normalize(text).lower())
    grams: List[str] = []
    for n in sizes:
        if len(compact) >= n:
            grams.extend(compact[i : i + n] for i in range(len(compact) - n + 1))
    return grams


def split_sentences(text: str) -> List[str]:
    parts = [part.strip() for part in _SENT_SPLIT.split(normalize(text))]
    return [part for part in parts if part]


def compact(text: str) -> str:
    return _SPACE.sub(" ", normalize(text))


def snippet(text: str, limit: int = 120) -> str:
    text = compact(text)
    return text if len(text) <= limit else text[:limit] + "…"
