"""Pluggable embedding backends for cloud (OpenAI-compatible / OpenRouter) and local (Ollama)."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .config import RippleMemConfig, UsageCallback

logger = logging.getLogger("ripplemem.embeddings")


@dataclass(frozen=True)
class UsageEvent:
    """Telemetry payload passed to optional ``on_usage`` callbacks."""

    operation: str
    model: str
    purpose: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    served_model: str | None = None
    duration_ms: float | None = None


def _safe_collection_key(provider: str, model: str) -> str:
    """Build a short ChromaDB-safe key so different embedding models never share a collection."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{provider}_{model}").strip("_").lower()
    if len(slug) <= 32:
        return slug
    digest = hashlib.sha1(f"{provider}:{model}".encode()).hexdigest()[:8]
    return f"{slug[:23]}_{digest}"


def _emit_usage(callback: UsageCallback | None, event: UsageEvent) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception as exc:
        logger.warning("Usage callback raised an error: %s", exc)


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by all RippleMem embedding providers."""

    model_name: str
    collection_key: str

    def embed_passage(self, text: str) -> list[float]:
        """Return an embedding vector for a stored memory passage."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Return an embedding vector for a recall search query."""
        ...

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of stored memory passages."""
        ...


class OpenAICompatibleEmbedder:
    """Embedding provider backed by any OpenAI-compatible API (OpenRouter, OpenAI, vLLM, etc.)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None,
        base_url: str | None = None,
        provider_label: str = "openai_compatible",
        on_usage: UsageCallback | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                f"Provider '{provider_label}' requires an API key. "
                "Pass embedding_api_key in RippleMemConfig or set "
                "RIPPLEMEM_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for cloud embeddings. "
                "Install it with: pip install ripplemem[openai]"
            ) from exc

        self.model_name = model
        self.collection_key = _safe_collection_key(provider_label, model)
        self._on_usage = on_usage
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def _embed(self, inputs: list[str], *, purpose: str) -> list[list[float]]:
        if not inputs:
            return []
        started = time.perf_counter()
        response = self._client.embeddings.create(input=inputs, model=self.model_name)
        duration_ms = (time.perf_counter() - started) * 1000.0

        usage = response.usage
        extra = (usage.model_extra or {}) if usage else {}
        _emit_usage(
            self._on_usage,
            UsageEvent(
                operation="memory_embedding",
                model=self.model_name,
                purpose=purpose,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=0,
                cost_usd=extra.get("cost"),
                served_model=response.model,
                duration_ms=duration_ms,
            ),
        )
        sorted_items = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in sorted_items]

    def embed_passage(self, text: str) -> list[float]:
        return self._embed([text], purpose="passage")[0]

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], purpose="query")[0]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, purpose="passage_batch")


class OllamaEmbedder:
    """Local embedding provider backed by Ollama."""

    def __init__(
        self,
        model: str,
        *,
        host: str | None = None,
        warmup_steps: int = 0,
        on_usage: UsageCallback | None = None,
    ) -> None:
        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                "The 'ollama' package is required for local Ollama embeddings. "
                "Install it with: pip install ripplemem[ollama]"
            ) from exc

        self.model_name = model
        self.collection_key = _safe_collection_key("ollama", model)
        self._on_usage = on_usage
        self._client = ollama.Client(host=host) if host else ollama.Client()

        for _ in range(max(0, warmup_steps)):
            self._single("title: none | text: Model warmup", purpose="warmup")

    def _format_text(self, text: str, *, is_query: bool) -> str:
        if "gemma" in self.model_name.lower():
            prefix = "query: " if is_query else "passage: "
            return f"{prefix}{text}"
        return text

    def _single(self, prompt: str, *, purpose: str) -> list[float]:
        started = time.perf_counter()
        response = self._client.embeddings(model=self.model_name, prompt=prompt)
        duration_ms = (time.perf_counter() - started) * 1000.0
        _emit_usage(
            self._on_usage,
            UsageEvent(
                operation="memory_embedding",
                model=self.model_name,
                purpose=purpose,
                input_tokens=response.get("prompt_eval_count"),
                output_tokens=0,
                cost_usd=0.0,
                served_model=self.model_name,
                duration_ms=duration_ms,
            ),
        )
        return response["embedding"]

    def embed_passage(self, text: str) -> list[float]:
        return self._single(self._format_text(text, is_query=False), purpose="passage")

    def embed_query(self, text: str) -> list[float]:
        return self._single(self._format_text(text, is_query=True), purpose="query")

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_passage(text) for text in texts]


def create_embedder(config: RippleMemConfig) -> Embedder:
    """Instantiate the configured embedding backend from a RippleMemConfig."""
    provider = config.embedding_provider
    model = config.embedding_model
    assert provider is not None and model is not None

    if provider == "ollama":
        return OllamaEmbedder(
            model=model,
            host=config.ollama_host,
            warmup_steps=config.ollama_warmup_steps or 0,
            on_usage=config.on_usage,
        )

    return OpenAICompatibleEmbedder(
        model=model,
        api_key=config.embedding_api_key,
        base_url=config.embedding_base_url,
        provider_label=provider,
        on_usage=config.on_usage,
    )
