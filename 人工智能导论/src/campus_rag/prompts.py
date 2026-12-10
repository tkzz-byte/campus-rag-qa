"""生成阶段的 Prompt 模板。"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "你是校园知识问答助手。你只能依据「检索到的资料」回答问题，不得使用资料以外的知识，"
    "也不得编造文号、日期、金额或联系方式。\n"
    "回答要求：\n"
    "1. 先给出直接结论，再补充依据，语言简洁；\n"
    "2. 每一条关键结论后用 [编号] 标注对应的资料序号，编号必须来自给定资料；\n"
    "3. 如果资料不足以回答，直接输出「根据现有资料无法回答该问题」，不要猜测。"
)

USER_TEMPLATE = (
    "【检索资料】\n"
    "{contexts}\n\n"
    "【学生问题】\n"
    "{question}\n\n"
    "请依据上述资料作答，并按要求标注引用编号。"
)


def build_context_block(contexts) -> str:
    lines = []
    for context in contexts:
        lines.append(f"[{context.ref}] 《{context.chunk.title}》｜{context.chunk.section}\n{context.chunk.text}")
    return "\n\n".join(lines)
