# 架构与设计说明

## 整体流程

```
┌──────────┐  upload   ┌──────────┐  split    ┌──────────┐
│ Streamlit│ ────────► │ Loaders  │ ────────► │ Splitter │
│   UI     │           │ pdf/docx │           │ (Lang-   │
└────┬─────┘           │  txt     │           │ chain)   │
     │                 └──────────┘           └────┬─────┘
     │                                             │
     │           ┌─────────────┐    embed   ┌──────▼─────┐
     │ ask Q ──► │  qa_chain   │  ◄──────── │ vectorstore│
     │           │  (Prompt +  │  retrieve  │   FAISS    │
     │ ◄──────── │  cite docs) │  ────────► │            │
     │ answer    └──────┬──────┘            └────────────┘
     │                  │ chat
     │                  ▼
     │            ┌──────────┐
     └─────────── │   LLM    │  OpenAI / DeepSeek
                  └──────────┘
```

## 模块职责

| 模块 | 职责 |
|------|------|
| `loaders.py` | 不同格式 → 文本，统一返回 `(file, section, text)` |
| `splitter.py` | 长文本 → chunks，保留来源元数据 |
| `vectorstore.py` | 嵌入 + FAISS 索引读写 |
| `llm.py` | 屏蔽 OpenAI / DeepSeek 差异（OpenAI 兼容协议） |
| `qa_chain.py` | 检索 → Prompt 拼装 → 调用 LLM → 附引用 |
| `app.py` | Streamlit 前端，多轮对话 + 知识库管理 |

## 几个设计决定

### 为什么用本地 embedding 而不是 OpenAI Embedding？

- 国内访问稳定性 + 零额外费用
- sentence-transformers 多语言模型对中文足够好
- 缺点：首次启动需要下载模型，~ 200MB

### 为什么用 FAISS 而不是 Chroma / Pinecone？

- 单机就够用；零运维
- 文件持久化简单（一个 `.faiss` + 一个 `.pkl` 元数据）

### 为什么强制引用？

LLM 直接回答容易出现幻觉。Prompt 要求"未在知识库中找到相关信息"则明示不知道，
并在 UI 中始终展示 Top-k 引用，便于人工核对。
