"""RAG 链路：检索 → 拼 Prompt → LLM → 附引用返回。"""
from __future__ import annotations

from . import llm, vectorstore

SYSTEM_PROMPT = (
    "你是一个严谨的知识库助手。"
    "请仅根据下面提供的【参考资料】回答用户问题。"
    "若资料中找不到答案，请直接说『未在知识库中找到相关信息』，不要编造。"
    "回答末尾用中文标注信息来源（文件名 + 序号）。"
)


def _format_chunks(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] 来源：{c['source']}（第 {c['section']} 段/页）\n{c['text']}")
    return "\n\n".join(lines)


def answer(question: str) -> dict:
    chunks = vectorstore.search(question)
    if not chunks:
        return {
            "answer": "知识库还是空的，请先在左侧上传文档并重建索引。",
            "sources": [],
        }

    user_prompt = (
        f"【参考资料】\n{_format_chunks(chunks)}\n\n【用户问题】\n{question}"
    )
    reply = llm.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )

    sources = [
        {
            "file": c["source"],
            "section": c["section"],
            "chunk_id": c["chunk_id"],
            "score": round(c["score"], 4),
            "preview": c["text"][:200] + ("…" if len(c["text"]) > 200 else ""),
        }
        for c in chunks
    ]
    return {"answer": reply, "sources": sources}
