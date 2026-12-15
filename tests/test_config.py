"""Tests for RippleMemConfig and LLMConfig environment resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from ripplemem import LLMConfig, RippleMemConfig

_ENV_KEYS = (
    "RIPPLEMEM_DATA_DIR",
    "RIPPLEMEM_EMBEDDING_PROVIDER",
    "RIPPLEMEM_EMBEDDING_MODEL",
    "RIPPLEMEM_EMBEDDING_BASE_URL",
    "RIPPLEMEM_EMBEDDING_API_KEY",
    "RIPPLEMEM_API_KEY",
    "RIPPLEMEM_OLLAMA_HOST",
    "RIPPLEMEM_OLLAMA_WARMUP_STEPS",
    "RIPPLEMEM_LLM_PROVIDER",
    "RIPPLEMEM_LLM_MODEL",
    "RIPPLEMEM_LLM_BASE_URL",
    "RIPPLEMEM_LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_defaults_fall_back_to_ollama_when_no_keys() -> None:
    cfg = RippleMemConfig()
    assert cfg.embedding_provider == "ollama"
    assert cfg.embedding_model == "embeddinggemma:300m"
    assert cfg.ollama_warmup_steps == 0
    assert cfg.data_dir == Path("./ripplemem_data")


def test_env_auto_detects_openrouter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RIPPLEMEM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("RIPPLEMEM_EMBEDDING_MODEL", "perplexity/pplx-embed-v1-4b")

    cfg = RippleMemConfig()
    assert cfg.data_dir == tmp_path
    assert cfg.embedding_provider == "openrouter"
    assert cfg.embedding_model == "perplexity/pplx-embed-v1-4b"
    assert cfg.embedding_base_url == "https://openrouter.ai/api/v1"
    assert cfg.embedding_api_key == "sk-or-test"


def test_explicit_args_override_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    monkeypatch.setenv("RIPPLEMEM_EMBEDDING_PROVIDER", "openrouter")
    monkeypatch.setenv("RIPPLEMEM_EMBEDDING_MODEL", "openai/text-embedding-3-small")

    cfg = RippleMemConfig(
        data_dir=tmp_path,
        embedding_provider="ollama",
        embedding_model="mxbai-embed-large",
        ollama_host="http://127.0.0.1:11434",
        ollama_warmup_steps=3,
    )
    assert cfg.embedding_provider == "ollama"
    assert cfg.embedding_model == "mxbai-embed-large"
    assert cfg.ollama_host == "http://127.0.0.1:11434"
    assert cfg.ollama_warmup_steps == 3


def test_invalid_provider_raises() -> None:
    with pytest.raises(ValueError, match="Unknown provider"):
        RippleMemConfig(embedding_provider="invalid_backend")


def test_llm_config_resolves_ollama_and_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    local = LLMConfig(provider="ollama", ollama_host="http://localhost:11434")
    assert local.base_url == "http://localhost:11434/v1"
    assert local.api_key == "ollama"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-123")
    cloud = LLMConfig()
    assert cloud.provider == "openai"
    assert cloud.api_key == "sk-openai-123"
    assert cloud.model == "gpt-4o-mini"
