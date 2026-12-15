"""LLM-powered fact and episodic event extractors for RippleMem."""

from ._llm import OpenAIStructuredLLM, StructuredLLMClient, format_dialog
from .events import EventExtractor, EventSchema
from .facts import (
    FactExtractionSchema,
    FactExtractor,
    MemoryReconciliationSchema,
    ReconciliationResult,
)
from .prompts import (
    DEFAULT_EVENT_EXTRACTOR_PROMPT,
    DEFAULT_FACT_EXTRACTOR_PROMPT,
    DEFAULT_FACT_RECONCILER_PROMPT,
    build_event_extractor_prompt,
    build_fact_extractor_prompt,
    build_fact_reconciler_prompt,
)

__all__ = [
    "DEFAULT_EVENT_EXTRACTOR_PROMPT",
    "DEFAULT_FACT_EXTRACTOR_PROMPT",
    "DEFAULT_FACT_RECONCILER_PROMPT",
    "EventExtractor",
    "EventSchema",
    "FactExtractionSchema",
    "FactExtractor",
    "MemoryReconciliationSchema",
    "OpenAIStructuredLLM",
    "ReconciliationResult",
    "StructuredLLMClient",
    "build_event_extractor_prompt",
    "build_fact_extractor_prompt",
    "build_fact_reconciler_prompt",
    "format_dialog",
]
