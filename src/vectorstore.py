"""FAISS 向量索引读写。Embedding 使用本地 sentence-transformers，避免外部 API。"""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .config import INDEX_DIR, settings
from .splitter import Chunk

_INDEX_FILE = INDEX_DIR / "store.faiss"
_META_FILE = INDEX_DIR / "store.pkl"

_embedder = None


def _get_embedder():
    """延迟加载 sentence-transformers，避免无谓的首次启动开销。"""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def _embed(texts: list[str]) -> np.ndarray:
    vecs = _get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


def build_index(chunks: list[Chunk]) -> None:
    if not chunks:
        raise ValueError("没有可索引的 chunks")
    embeddings = _embed([c.text for c in chunks])
    index = faiss.IndexFlatIP(embeddings.shape[1])  # 余弦（向量已归一化）
    index.add(embeddings)
    faiss.write_index(index, str(_INDEX_FILE))
    with _META_FILE.open("wb") as f:
        pickle.dump([asdict(c) for c in chunks], f)


def has_index() -> bool:
    return _INDEX_FILE.exists() and _META_FILE.exists()


def _load_index() -> tuple[faiss.Index, list[dict]]:
    index = faiss.read_index(str(_INDEX_FILE))
    with _META_FILE.open("rb") as f:
        meta = pickle.load(f)
    return index, meta


def search(query: str, top_k: int | None = None) -> list[dict]:
    if not has_index():
        return []
    top_k = top_k or settings.retrieve_top_k
    index, meta = _load_index()
    qv = _embed([query])
    scores, idxs = index.search(qv, top_k)
    out: list[dict] = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(meta):
            continue
        item = dict(meta[idx])
        item["score"] = float(score)
        out.append(item)
    return out


def index_stats() -> dict:
    if not has_index():
        return {"chunks": 0, "files": []}
    _, meta = _load_index()
    files = sorted({m["source"] for m in meta})
    return {"chunks": len(meta), "files": files}


def reset_index() -> None:
    for p in (_INDEX_FILE, _META_FILE):
        if p.exists():
            p.unlink()
