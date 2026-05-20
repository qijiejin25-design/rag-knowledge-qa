"""集中读取环境变量，避免散落在各模块。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "data" / "index"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"


@dataclass
class Settings:
    llm_provider: str = os.environ.get("LLM_PROVIDER", "deepseek").lower()

    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_model: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    deepseek_api_key: str = os.environ.get("DEEPSEEK_API_KEY", "")
    deepseek_model: str = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    deepseek_base_url: str = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    embedding_model: str = os.environ.get(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    chunk_size: int = int(os.environ.get("CHUNK_SIZE", 500))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", 80))
    retrieve_top_k: int = int(os.environ.get("RETRIEVE_TOP_K", 4))

    def active_llm(self) -> tuple[str, str, str]:
        """返回 (api_key, model, base_url)。供 LLM 客户端使用。"""
        if self.llm_provider == "openai":
            return self.openai_api_key, self.openai_model, self.openai_base_url
        if self.llm_provider == "deepseek":
            return self.deepseek_api_key, self.deepseek_model, self.deepseek_base_url
        raise ValueError(f"未知的 LLM_PROVIDER: {self.llm_provider}")


settings = Settings()
INDEX_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
