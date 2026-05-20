"""文档加载：PDF、DOCX、TXT。统一返回 (filename, page_or_section_index, text) 列表。"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from pypdf import PdfReader
import docx


def load_pdf(path: Path) -> list[tuple[str, int, str]]:
    out: list[tuple[str, int, str]] = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            out.append((path.name, i + 1, text))
    return out


def load_docx(path: Path) -> list[tuple[str, int, str]]:
    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    # 把整篇当一节，让 splitter 切分；多节也是合理的，这里取简
    text = "\n".join(paragraphs).strip()
    return [(path.name, 1, text)] if text else []


def load_txt(path: Path) -> list[tuple[str, int, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(path.name, 1, text)] if text else []


_SUFFIX_DISPATCH = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_txt,
}


def load_path(path: Path) -> list[tuple[str, int, str]]:
    suffix = path.suffix.lower()
    if suffix not in _SUFFIX_DISPATCH:
        raise ValueError(f"暂不支持的格式: {suffix}（{path.name}）")
    return _SUFFIX_DISPATCH[suffix](path)


def load_many(paths: Iterable[Path]) -> list[tuple[str, int, str]]:
    out: list[tuple[str, int, str]] = []
    for p in paths:
        out.extend(load_path(p))
    return out
