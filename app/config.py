"""Cấu hình hệ thống sử dụng đường dẫn tương đối và biến môi trường (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _resolve_path(raw: str, default: Path) -> Path:
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    index_dir: Path = BASE_DIR / "data" / "index"
    sqlite_path: Path = BASE_DIR / "data" / "index" / "rag_store.sqlite"
    vectors_path: Path = BASE_DIR / "data" / "index" / "vectors_fp16.npy"
    manifest_path: Path = BASE_DIR / "data" / "index" / "index_manifest.json"
    web_dir: Path = BASE_DIR / "web"

    # Embedding ONNX nhẹ (FastEmbed)
    enable_dense: bool = os.getenv("ENABLE_DENSE", "true").strip().lower() not in {"0", "false", "no", "off"}
    embed_model_name: str = os.getenv(
        "EMBED_MODEL_NAME",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    # LLM Backend: extractive | openai_compat | local_qwen_lora
    llm_backend: str = os.getenv("LLM_BACKEND", "extractive").strip().lower()
    llm_api_base: str = os.getenv("LLM_API_BASE", "http://localhost:11434/v1").rstrip("/")
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5:3b").strip()
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))

    # Local Qwen + LoRA (tùy chọn)
    local_llm_model_id: str = os.getenv("LOCAL_LLM_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
    local_lora_path: Path = _resolve_path(
        os.getenv("LOCAL_LORA_PATH", "models/qwen-tax-lora"),
        BASE_DIR / "models" / "qwen-tax-lora",
    )

    # Server
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))

    # Nguồn dữ liệu gốc (CHỈ ĐỌC để backup)
    legacy_chunks_path: Path = (
        BASE_DIR.parent / "congtytnhhS.C.O.M" / "rag_thue" / "chunks.jsonl"
    )


settings = Settings()
