"""LLM 客户端，OpenAI 兼容协议同时支持 OpenAI 与 DeepSeek。"""
from __future__ import annotations

from openai import OpenAI

from .config import settings


def get_client() -> tuple[OpenAI, str]:
    api_key, model, base_url = settings.active_llm()
    if not api_key:
        raise RuntimeError(
            f"未找到 {settings.llm_provider.upper()} 的 API Key，请在 .env 中配置后重启。"
        )
    return OpenAI(api_key=api_key, base_url=base_url), model


def chat(messages: list[dict], temperature: float = 0.2) -> str:
    client, model = get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""
