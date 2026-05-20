"""文本切分。包装 LangChain 的 RecursiveCharacterTextSplitter，保留来源元数据。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings


@dataclass
class Chunk:
    text: str
    source: str       # 来源文件
    section: int      # 页号或段落号
    chunk_id: int     # 全局 chunk 序号


def split_documents(
    docs: Iterable[tuple[str, int, str]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )
    chunks: list[Chunk] = []
    next_id = 0
    for filename, section, text in docs:
        for piece in splitter.split_text(text):
            chunks.append(Chunk(text=piece, source=filename, section=section, chunk_id=next_id))
            next_id += 1
    return chunks
