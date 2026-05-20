"""切分器的基本性质测试。"""
from src.splitter import split_documents


def test_split_preserves_source():
    docs = [("a.txt", 1, "段一。段二。段三。" * 50)]
    chunks = split_documents(docs, chunk_size=80, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(c.source == "a.txt" for c in chunks)
    assert {c.chunk_id for c in chunks} == set(range(len(chunks)))


def test_split_empty_returns_empty():
    assert split_documents([]) == []
