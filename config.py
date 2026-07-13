"""Global configuration via pydantic-settings.

Core principle (from the dev manual): local and deployed run the SAME code.
The only difference is the `.env` file — change a few env vars and the system
runs on a server without touching a single line of code.

Usage:
    from config import settings
    settings.chat_model        # "deepseek-chat"
    settings.deepseek_api_key  # loaded from .env (never hardcoded)

Layer 6 uses the LLM section; the embedding/vector section is shared with
Layers 4–5. Secrets live only in `.env` (gitignored); `.env.example` documents
the keys without real values.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- LLM provider (Layer 6) ---------------------------------------------
    # Provider selector: "deepseek" | "ollama" | "openai".
    # generation/llm.py reads this to decide which client to build.
    llm_provider: str = "deepseek"

    # Chat model name. DeepSeek: "deepseek-chat". Ollama local: "qwen3:8b".
    chat_model: str = "deepseek-chat"

    # DeepSeek is OpenAI-API-compatible: same SDK, different base_url.
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"

    # Ollama (local dev fallback). No key needed.
    ollama_base_url: str = "http://localhost:11434"

    # OpenAI (optional, for future swap). Left empty in local phase.
    openai_api_key: str = ""

    # Generation parameters
    llm_temperature: float = 0.0      # financial Q&A: deterministic, no creativity
    llm_max_tokens: int = 1024
    llm_max_retries: int = 2          # retry on malformed JSON output

    # --- Embedding / vector store (Layers 4–5) ------------------------------
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    vector_store: str = "chroma"
    chroma_path: str = "./data/chroma_db"

    # --- Retrieval parameters (Layer 5) -------------------------------------
    retrieval_top_k_first: int = 20
    retrieval_top_k_final: int = 5

    # --- Chunking parameters (Layer 3) --------------------------------------
    chunk_size_child: int = 200
    chunk_size_parent: int = 800

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
