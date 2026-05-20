# 基于 LLM + RAG 的知识库问答系统

[![CI](https://github.com/qijiejin25-design/rag-knowledge-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/qijiejin25-design/rag-knowledge-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![FAISS](https://img.shields.io/badge/FAISS-CPU-orange)

一个支持 **PDF / Word / TXT** 文档导入的检索增强（RAG）问答系统，前端使用 Streamlit，向量检索基于 FAISS，文本切分与链路编排使用 LangChain，LLM 通过 OpenAI 兼容协议接入（同时支持 OpenAI 和 DeepSeek）。

## 功能特性

- **多格式文档解析**：`.pdf` / `.docx` / `.txt` 一键上传入库
- **可控的文本切分**：基于 LangChain `RecursiveCharacterTextSplitter`，可配置 chunk 大小与重叠
- **本地向量索引**：FAISS 持久化到本地磁盘，免外部依赖
- **本地嵌入模型**：默认使用 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，无需 OpenAI Embedding 配额，中英文都能用
- **LLM 适配**：通过环境变量在 OpenAI 和 DeepSeek 之间切换（同一份 OpenAI 兼容 SDK）
- **带引用的回答**：每次回答附带 Top-k 检索到的原文片段（来源文件 + 内容），降低幻觉
- **会话式 UI**：Streamlit 多轮对话界面，左侧管理知识库、右侧问答

## 技术栈

| 类别 | 选型 |
|------|------|
| LLM 编排 | LangChain (langchain, langchain-community) |
| 向量数据库 | FAISS (faiss-cpu) |
| 嵌入模型 | sentence-transformers 多语言 MiniLM |
| 文档解析 | pypdf、python-docx |
| Web UI | Streamlit |
| LLM 接入 | openai SDK（兼容 OpenAI / DeepSeek） |

## 目录结构

```
rag-knowledge-qa/
├── app.py                # Streamlit 入口
├── requirements.txt
├── .env.example          # 复制为 .env 并填入 API Key
├── src/
│   ├── config.py         # 环境变量与默认配置
│   ├── loaders.py        # PDF / DOCX / TXT 加载
│   ├── splitter.py       # 文本切分
│   ├── vectorstore.py    # FAISS 索引读写
│   ├── llm.py            # OpenAI / DeepSeek 客户端
│   ├── retriever.py      # 检索逻辑
│   └── qa_chain.py       # Prompt + 引用拼装
├── data/
│   ├── sample/           # 示例文档
│   └── index/            # FAISS 索引（运行时生成）
└── tests/
    └── test_splitter.py
```

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> 首次运行会下载 ~ 200MB 的 sentence-transformers 多语言模型，请耐心等待。

### 2. 配置 LLM API

复制 `.env.example` 为 `.env`，按需修改：

```bash
cp .env.example .env
```

**用 OpenAI：**
```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxxxx
OPENAI_MODEL=gpt-4o-mini
```

**用 DeepSeek（推荐，国内访问稳定且便宜）：**
```
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-xxxxx
DEEPSEEK_MODEL=deepseek-chat
```

### 3. 启动

```bash
streamlit run app.py
```

打开浏览器访问 http://localhost:8501

## 使用流程

1. 在左侧「知识库管理」上传 PDF / Word / TXT 文档
2. 点击「重建索引」生成 FAISS 向量库
3. 在右侧问答区输入问题
4. 系统返回：回答 + Top-k 引用片段（点击展开查看原文）

## 设计要点

### Prompt

```
你是一个严谨的知识库助手。请仅根据下面提供的【参考资料】回答用户问题。
若资料中找不到答案，请直接说"未在知识库中找到相关信息"，不要编造。
回答末尾用中文标注信息来源（文件名 + 序号）。

【参考资料】
{retrieved_chunks}

【用户问题】
{question}
```

### 引用返回结构

```json
{
  "answer": "……",
  "sources": [
    {"file": "员工手册.pdf", "chunk_id": 12, "preview": "原文片段……", "score": 0.78}
  ]
}
```

## 测试

```bash
pytest tests/ -q
```

## 后续可扩展

- 支持 Markdown / HTML / 网页爬取
- 接入 BM25 + 向量混合检索
- 多用户多知识库隔离
- 引入 Re-ranker 提升 Top-k 准确率
- 异步加载、流式输出
