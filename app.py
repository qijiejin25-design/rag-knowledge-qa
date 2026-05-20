"""Streamlit 入口：左侧管理知识库，右侧问答。"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src import loaders, qa_chain, splitter, vectorstore
from src.config import UPLOAD_DIR, settings

st.set_page_config(page_title="RAG 知识库问答", page_icon="📚", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []  # list[(question, answer_dict)]

with st.sidebar:
    st.header("📚 知识库管理")
    st.caption(f"当前 LLM：**{settings.llm_provider}**")

    stats = vectorstore.index_stats()
    st.metric("已索引文档片段", stats["chunks"])
    if stats["files"]:
        with st.expander("已入库文件", expanded=False):
            for f in stats["files"]:
                st.write("• ", f)

    uploaded = st.file_uploader(
        "上传 PDF / Word / TXT",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    col_b1, col_b2 = st.columns(2)
    if col_b1.button("🔄 重建索引", use_container_width=True):
        files: list[Path] = []
        if uploaded:
            for f in uploaded:
                dest = UPLOAD_DIR / f.name
                dest.write_bytes(f.getvalue())
                files.append(dest)
        # 把 uploads/ 下所有文件一起入库
        files = list(UPLOAD_DIR.glob("*"))
        if not files:
            st.warning("先上传文档再重建。")
        else:
            with st.spinner("解析、切分并嵌入中（首次会下载模型）……"):
                docs = loaders.load_many(files)
                chunks = splitter.split_documents(docs)
                vectorstore.build_index(chunks)
            st.success(f"完成，共索引 {len(chunks)} 个片段。")
            st.rerun()

    if col_b2.button("🗑️ 清空索引", use_container_width=True):
        vectorstore.reset_index()
        st.success("索引已清空。")
        st.rerun()

st.title("📖 知识库问答")
st.caption("基于本地文档的检索增强问答：FAISS + sentence-transformers + OpenAI/DeepSeek")

# 历史
for q, ans in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(ans["answer"])
        if ans["sources"]:
            with st.expander("📎 引用片段", expanded=False):
                for i, s in enumerate(ans["sources"], 1):
                    st.markdown(
                        f"**[{i}] {s['file']}** · 第 {s['section']} 段/页 · "
                        f"相似度 {s['score']}\n\n> {s['preview']}"
                    )

question = st.chat_input("请输入你的问题……")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("思考中……"):
            try:
                result = qa_chain.answer(question)
            except RuntimeError as e:
                result = {"answer": f"❌ {e}", "sources": []}
            except Exception as e:  # 网络、API 错误等
                result = {"answer": f"❌ 调用 LLM 失败：{e}", "sources": []}
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("📎 引用片段", expanded=True):
                for i, s in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**[{i}] {s['file']}** · 第 {s['section']} 段/页 · "
                        f"相似度 {s['score']}\n\n> {s['preview']}"
                    )
    st.session_state.history.append((question, result))
