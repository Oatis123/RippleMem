"""Configuration dataclasses with automatic environment variable resolution."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .embeddings import UsageEvent

UsageCallback = Callable[["UsageEvent"], None]

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "ollama": "embeddinggemma:300m",
    "openrouter": "openai/text-embedding-3-small",
    "openai": "text-embedding-3-small",
    "openai_compatible": "text-embedding-3-small",
}

DEFAULT_LLM_MODELS: dict[str, str] = {
    "openrouter": "google/gemma-3-27b-it",
    "openai": "gpt-4o-mini",
    "ollama": "gemma3:12b",
    "openai_compatible": "gpt-4o-mini",
}

VALID_PROVIDERS = frozenset({"ollama", "openrouter", "openai", "openai_compatible"})


def _env_str(*names: str) -> str | None:
    """Return the first non-empty stripped environment variable among names."""
    for name in names:
        val = os.getenv(name)
        if val is not None and val.strip():
            return val.strip()
    return None


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _resolve_provider(
    explicit_provider: str | None,
    env_var: str,
    explicit_base_url: str | None,
    explicit_api_key: str | None,
) -> str:
    provider = (explicit_provider or _env_str(env_var) or "").lower()
    if provider:
        if provider not in VALID_PROVIDERS:
            raise ValueError(
                f"Unknown provider {provider!r}. Available: {sorted(VALID_PROVIDERS)}"
            )
        return provider

    if explicit_base_url:
        return "openai_compatible"
    if explicit_api_key or _env_str("RIPPLEMEM_API_KEY", "OPENROUTER_API_KEY"):
        return "openrouter"
    if _env_str("OPENAI_API_KEY"):
        return "openai"
    return "ollama"


def _resolve_api_key(provider: str, explicit_key: str | None, specific_env: str) -> str | None:
    if explicit_key:
        return explicit_key
    if provider == "openrouter":
        return _env_str(specific_env, "RIPPLEMEM_API_KEY", "OPENROUTER_API_KEY")
    if provider == "openai":
        return _env_str(specific_env, "RIPPLEMEM_API_KEY", "OPENAI_API_KEY")
    if provider == "openai_compatible":
        return _env_str(specific_env, "RIPPLEMEM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")
    return None


@dataclass
class RippleMemConfig:
    """Configuration for RippleMem storage, retrieval thresholds, and embedding backend.

    Resolution priority for every backend/path setting:
        1. Explicit argument passed to ``RippleMemConfig(...)``
        2. Environment variable (``RIPPLEMEM_*``, ``OPENROUTER_API_KEY``, ``OPENAI_API_KEY``)
        3. Library default
    """

    data_dir: Path | str | None = None
    vector_db_path: Path | str | None = None
    lexical_db_path: Path | str | None = None
    graph_path: Path | str | None = None

    # Embedding backend settings
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    ollama_host: str | None = None
    ollama_warmup_steps: int | None = None
    collection_name: str = "ripplemem"

    # Graph & similarity thresholds
    dedup_threshold: float = 0.95
    vector_threshold: float = 0.6
    vector_query_k: int = 5
    edge_level2_threshold: float = 0.75
    edge_level3_threshold: float = 0.85
    lexical_threshold: float = 0.35
    lexical_limit: int = 3
    stop_words: set[str] | None = None

    # Optional usage telemetry hook
    on_usage: UsageCallback | None = None

    def __post_init__(self) -> None:
        raw_dir = self.data_dir or _env_str("RIPPLEMEM_DATA_DIR") or "./ripplemem_data"
        self.data_dir = Path(raw_dir)
        self.vector_db_path = (
            Path(self.vector_db_path) if self.vector_db_path is not None else self.data_dir / "db"
        )
        self.lexical_db_path = (
            Path(self.lexical_db_path)
            if self.lexical_db_path is not None
            else self.data_dir / "lexical.db"
        )
        self.graph_path = (
            Path(self.graph_path) if self.graph_path is not None else self.data_dir / "graph.json"
        )

        self.embedding_base_url = self.embedding_base_url or _env_str(
            "RIPPLEMEM_EMBEDDING_BASE_URL"
        )
        self.embedding_provider = _resolve_provider(
            self.embedding_provider,
            "RIPPLEMEM_EMBEDDING_PROVIDER",
            self.embedding_base_url,
            self.embedding_api_key,
        )
        self.embedding_model = (
            self.embedding_model
            or _env_str("RIPPLEMEM_EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]
        )
        if self.embedding_base_url is None and self.embedding_provider == "openrouter":
            self.embedding_base_url = OPENROUTER_BASE_URL

        self.embedding_api_key = _resolve_api_key(
            self.embedding_provider,
            self.embedding_api_key,
            "RIPPLEMEM_EMBEDDING_API_KEY",
        )
        self.ollama_host = self.ollama_host or _env_str("RIPPLEMEM_OLLAMA_HOST")
        if self.ollama_warmup_steps is None:
            self.ollama_warmup_steps = _env_int("RIPPLEMEM_OLLAMA_WARMUP_STEPS", 0)

    @classmethod
    def from_env(cls, **overrides: Any) -> RippleMemConfig:
        """Create a config from environment variables with optional keyword overrides."""
        return cls(**overrides)


@dataclass
class LLMConfig:
    """Configuration for LLM-powered extractors (FactExtractor & EventExtractor).

    Works with OpenRouter, OpenAI, local Ollama (via its ``/v1`` endpoint),
    or any other OpenAI-compatible inference server.
    """

    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    ollama_host: str | None = None
    temperature: float = 0.0
    timeout: float = 60.0
    on_usage: UsageCallback | None = None

    def __post_init__(self) -> None:
        self.base_url = self.base_url or _env_str("RIPPLEMEM_LLM_BASE_URL")
        self.provider = _resolve_provider(
            self.provider,
            "RIPPLEMEM_LLM_PROVIDER",
            self.base_url,
            self.api_key,
        )
        self.model = (
            self.model or _env_str("RIPPLEMEM_LLM_MODEL") or DEFAULT_LLM_MODELS[self.provider]
        )
        self.ollama_host = self.ollama_host or _env_str("RIPPLEMEM_OLLAMA_HOST")

        if self.base_url is None:
            if self.provider == "openrouter":
                self.base_url = OPENROUTER_BASE_URL
            elif self.provider == "ollama":
                host = (self.ollama_host or "http://localhost:11434").rstrip("/")
                self.base_url = f"{host}/v1"

        if self.provider == "ollama":
            self.api_key = self.api_key or "ollama"
        else:
            self.api_key = _resolve_api_key(
                self.provider,
                self.api_key,
                "RIPPLEMEM_LLM_API_KEY",
            )

    @classmethod
    def from_env(cls, **overrides: Any) -> LLMConfig:
        """Create an LLMConfig from environment variables with optional overrides."""
        return cls(**overrides)
