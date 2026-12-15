"""Shared offline test doubles for RippleMem tests (no network or Ollama required)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class FakeEmbedder:
    """Deterministic bag-of-tokens embedder with realistic cosine similarity."""

    def __init__(self, dim: int = 512, key: str = "fake_v1") -> None:
        self.dim = dim
        self.model_name = f"fake/{key}"
        self.collection_key = key
        self.fail_on_text: str | None = None

    def _vectorize(self, text: str) -> list[float]:
        if self.fail_on_text and self.fail_on_text in text:
            raise RuntimeError("Simulated embedding API failure")

        vec = [0.0] * self.dim
        tokens = re.findall(r"[а-яёa-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passage(self, text: str) -> list[float]:
        return self._vectorize(text)

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]


class FakeStructuredLLM:
    """Deterministic structured-output LLM double that records calls and returns queued schemas."""

    def __init__(self, responses: list[BaseModel]) -> None:
        self.model_name = "fake/llm-1"
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: type[TModel],
        operation: str,
        purpose: str = "",
    ) -> TModel:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_content": user_content,
                "schema": schema,
                "operation": operation,
                "purpose": purpose,
            }
        )
        if not self._responses:
            raise AssertionError("FakeStructuredLLM ran out of queued responses.")
        resp = self._responses.pop(0)
        assert isinstance(resp, schema), f"Expected {schema}, got {type(resp)}"
        return resp


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
