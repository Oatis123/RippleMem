"""Episodic event extractor for compressing dialog turns into searchable snapshots."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from ..config import LLMConfig, UsageCallback
from ..manager import RippleMem
from ._llm import OpenAIStructuredLLM, StructuredLLMClient, format_dialog
from .prompts import build_event_extractor_prompt

logger = logging.getLogger("ripplemem.extractors.events")


class EventSchema(BaseModel):
    """Structured output schema for an episodic dialog event snapshot."""

    event: str = Field(
        description=(
            "Dense text snapshot of an event from the dialog, optimized for vectorization. "
            "Format: [Tag1, Tag2, ...] Main text in second person."
        )
    )


class EventExtractor:
    """Compresses a conversation window into a single episodic memory node (``type='event'``)."""

    def __init__(
        self,
        memory: RippleMem,
        llm_config: LLMConfig | None = None,
        *,
        extractor_prompt: str | None = None,
        user_name: str = "User",
        assistant_name: str = "Assistant",
        memory_type: str = "event",
        llm_client: StructuredLLMClient | None = None,
        on_usage: UsageCallback | None = None,
        stats_role: str = "event_extraction",
    ) -> None:
        self.memory = memory
        self.user_name = user_name
        self.assistant_name = assistant_name
        self.memory_type = memory_type
        self.stats_role = stats_role

        self.extractor_prompt = (
            extractor_prompt
            if extractor_prompt is not None
            else build_event_extractor_prompt(user_name=user_name, assistant_name=assistant_name)
        )

        if llm_client is not None:
            self.llm: StructuredLLMClient = llm_client
        else:
            cfg = llm_config if llm_config is not None else LLMConfig()
            self.llm = OpenAIStructuredLLM(cfg, on_usage=on_usage or memory.config.on_usage)

    def extract(self, messages: Sequence[Any]) -> str | None:
        """Archive ``messages`` as an episodic event and return the saved ``node_id``."""
        transcript = format_dialog(
            messages,
            user_name=self.user_name,
            assistant_name=self.assistant_name,
        )
        if not transcript:
            logger.debug("Empty dialog transcript; skipping event extraction.")
            return None

        try:
            response = self.llm.invoke_structured(
                system_prompt=self.extractor_prompt,
                user_content=transcript,
                schema=EventSchema,
                operation=self.stats_role,
                purpose="extract_event",
            )
        except Exception as exc:
            logger.error("Event extraction LLM call failed: %s", exc)
            return None

        event_text = (response.event or "").strip()
        if not event_text:
            logger.warning("Event extractor returned an empty event; nothing saved.")
            return None

        saved_id = self.memory.remember(text=event_text, type=self.memory_type)
        if saved_id:
            logger.info("Event memory saved [%s]: %s...", saved_id[:8], event_text[:80])
        return saved_id
