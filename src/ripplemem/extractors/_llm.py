"""Internal structured LLM client and dialog formatter for RippleMem extractors."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from ..config import LLMConfig, UsageCallback
from ..embeddings import UsageEvent

logger = logging.getLogger("ripplemem.extractors")

TModel = TypeVar("TModel", bound=BaseModel)


def _extract_text_content(content: Any) -> str:
    """Flatten plain strings or OpenAI/LangChain multimodal content blocks into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
        return "\n".join(parts)
    return str(content) if content is not None else ""


def format_dialog(
    messages: Sequence[Any],
    *,
    user_name: str = "User",
    assistant_name: str = "Assistant",
) -> str:
    """Format OpenAI-style dict messages or duck-typed message objects into a transcript string."""
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", "")).lower()
            content = _extract_text_content(msg.get("content", ""))
            speaker = msg.get("name")
        else:
            # Duck-typing support for LangChain BaseMessage or custom message classes.
            role = str(getattr(msg, "role", None) or getattr(msg, "type", "")).lower()
            content = _extract_text_content(getattr(msg, "content", ""))
            speaker = getattr(msg, "name", None)

        content = content.strip()
        if not content:
            continue

        if role in ("user", "human"):
            label = str(speaker) if speaker else user_name
            lines.append(f"{label}: {content}")
        elif role in ("assistant", "ai"):
            label = str(speaker) if speaker else assistant_name
            lines.append(f"{label}: {content}")
        elif role == "tool":
            lines.append(f"{assistant_name} [tool call]: {content}")

    return "\n".join(lines)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


@runtime_checkable
class StructuredLLMClient(Protocol):
    """Protocol for structured-output LLM backends used by RippleMem extractors."""

    model_name: str

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: type[TModel],
        operation: str,
        purpose: str = "",
    ) -> TModel:
        """Call the LLM and parse its response into ``schema``."""
        ...


class OpenAIStructuredLLM:
    """Structured-output LLM client using the official ``openai`` SDK.

    Compatible with OpenRouter, OpenAI, local Ollama (``/v1``), vLLM, and LiteLLM.
    Uses ``chat.completions.parse`` when supported and gracefully falls back to
    JSON extraction + Pydantic validation for models/endpoints without strict schema mode.
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        on_usage: UsageCallback | None = None,
    ) -> None:
        if not config.api_key:
            raise ValueError(
                f"LLM provider '{config.provider}' requires an API key. "
                "Pass api_key in LLMConfig or set RIPPLEMEM_LLM_API_KEY / "
                "RIPPLEMEM_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for RippleMem extractors. "
                "Install it with: pip install ripplemem[extractors]"
            ) from exc

        assert config.model is not None
        self.model_name = config.model
        self._config = config
        self._on_usage = on_usage or config.on_usage
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def _emit_usage(
        self,
        *,
        operation: str,
        purpose: str,
        response: Any,
        duration_ms: float,
    ) -> None:
        if self._on_usage is None:
            return
        usage = getattr(response, "usage", None)
        extra = (getattr(usage, "model_extra", None) or {}) if usage else {}
        try:
            self._on_usage(
                UsageEvent(
                    operation=operation,
                    model=self.model_name,
                    purpose=purpose,
                    input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                    cost_usd=extra.get("cost"),
                    served_model=getattr(response, "model", None),
                    duration_ms=duration_ms,
                )
            )
        except Exception as exc:
            logger.warning("Usage callback raised an error: %s", exc)

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: type[TModel],
        operation: str,
        purpose: str = "",
    ) -> TModel:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        parse_fn = getattr(self._client.chat.completions, "parse", None)
        if parse_fn is None:
            parse_fn = self._client.beta.chat.completions.parse

        started = time.perf_counter()
        try:
            response = parse_fn(
                model=self.model_name,
                messages=messages,
                response_format=schema,
                temperature=self._config.temperature,
            )
            duration_ms = (time.perf_counter() - started) * 1000.0
            self._emit_usage(
                operation=operation,
                purpose=purpose,
                response=response,
                duration_ms=duration_ms,
            )
            parsed = response.choices[0].message.parsed
            if parsed is not None:
                return parsed
            raw = response.choices[0].message.content or ""
            return schema.model_validate_json(_strip_json_fences(raw))
        except Exception as parse_exc:
            logger.debug(
                "Structured parse call failed (%s); falling back to json_object mode.",
                parse_exc,
            )

        started = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=self._config.temperature,
        )
        duration_ms = (time.perf_counter() - started) * 1000.0
        self._emit_usage(
            operation=operation,
            purpose=purpose,
            response=response,
            duration_ms=duration_ms,
        )
        raw = response.choices[0].message.content or ""
        return schema.model_validate_json(_strip_json_fences(raw))
