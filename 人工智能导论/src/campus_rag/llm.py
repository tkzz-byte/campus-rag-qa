"""大语言模型客户端：兼容 OpenAI Chat Completions 协议（DeepSeek / Qwen 等）。"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List

import requests

from .config import GenerationConfig

logger = logging.getLogger(__name__)


@dataclass
class ChatLLM:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    timeout: int = 60

    def chat(self, messages: List[Dict[str, str]]) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return (data["choices"][0]["message"]["content"] or "").strip()


def build_llm(config: GenerationConfig) -> ChatLLM | None:
    backend = (config.backend or "auto").lower()
    if backend == "offline":
        return None
    api_key = os.environ.get(config.api_key_env, "").strip()
    if not api_key:
        if backend == "openai":
            raise RuntimeError(f"未检测到环境变量 {config.api_key_env}，无法调用在线大模型")
        logger.info("未配置 %s，生成环节使用离线抽取式回答", config.api_key_env)
        return None
    return ChatLLM(
        base_url=config.base_url,
        api_key=api_key,
        model=config.model,
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        timeout=config.timeout,
    )
